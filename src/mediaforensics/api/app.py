"""FastAPI service: REST API plus the bundled single-page web app."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib import resources
from typing import Annotated, Any, Union

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import Field

from mediaforensics import __version__, plugins
from mediaforensics.analyzer import Analyzer
from mediaforensics.config import Settings
from mediaforensics.errors import AnalysisError, FileTooLargeError
from mediaforensics.faceswap import FaceSwapScorer
from mediaforensics.imaging import decode, to_rgb
from mediaforensics.report.pdf import build_pdf
from mediaforensics.routing import UnsupportedMediaError, analyze_as, route_media
from mediaforensics.schemas import AnalysisResult, BaseAnalysis

logger = logging.getLogger(__name__)
STATIC_DIR = resources.files("mediaforensics.api") / "static"
THUMB_SIDE = 1024
UPLOAD_CHUNK = 1024 * 1024


def _any_analysis() -> Any:
    """Response type of ``POST /api/v1/analyze``: the result classes of every installed media."""
    types: list[Any] = [AnalysisResult]
    for media in plugins.MEDIA_PACKAGES:
        module = plugins.load_media_module(media, "schemas")
        cls = getattr(module, f"{media.capitalize()}AnalysisResult", None)
        if cls is not None:
            types.append(cls)
    if len(types) == 1:
        return AnalysisResult
    return Annotated[Union[tuple(types)], Field(discriminator="media_type")]  # noqa: UP007


AnyAnalysis = _any_analysis()


class ResultStore:
    """Small in-memory LRU of recent results, so reports can be downloaded later.

    Holds results of every media type, each with an optional attachment (the
    image thumbnail for images; whatever a media plug-in needs for its report).
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._items: OrderedDict[str, tuple[BaseAnalysis, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, result: BaseAnalysis, attachment: Any = None) -> None:
        with self._lock:
            self._items[result.id] = (result, attachment)
            self._items.move_to_end(result.id)
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)

    def get(self, key: str) -> tuple[BaseAnalysis, Any] | None:
        with self._lock:
            item = self._items.get(key)
            if item:
                self._items.move_to_end(key)
            return item


@dataclass
class ApiContext:
    """What the service shares with media plug-ins (see :mod:`mediaforensics.plugins`)."""

    settings: Settings
    store: ResultStore
    status: dict[str, dict[str, Any]] = field(default_factory=dict)
    # ``analyzers[<media>]()`` returns that media's lazily loaded analyzer. Plug-ins
    # register theirs so ``POST /api/v1/analyze`` shares the models with their routes.
    analyzers: dict[str, Callable[[], Any]] = field(default_factory=dict)


def _thumbnail(data: bytes) -> Image.Image | None:
    try:
        img = to_rgb(decode(data))
    except Exception:
        return None
    img.thumbnail((THUMB_SIDE, THUMB_SIDE))
    return img


def create_app(settings: Settings | None = None, analyzer: Analyzer | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = ResultStore(settings.result_cache_size)
    ctx = ApiContext(settings=settings, store=store)
    state: dict[str, Any] = {"analyzer": analyzer, "error": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if state["analyzer"] is None:
            try:
                state["analyzer"] = await run_in_threadpool(
                    Analyzer.from_settings, settings, settings.load_model
                )
            except Exception as exc:  # keep serving file forensics if the model fails
                logger.exception("model failed to load; serving file forensics only")
                state["error"] = str(exc)
                state["analyzer"] = Analyzer(settings, detector=None)
        yield

    app = FastAPI(
        title="MediaForensics API",
        version=__version__,
        description=(
            "Detects AI-generated images. Combines a CLIP-based detector with C2PA, IPTC/XMP, "
            "EXIF and PNG-chunk forensics, and returns an explainable verdict."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )

    @app.exception_handler(AnalysisError)
    async def _analysis_error(_: Request, exc: AnalysisError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(ModuleNotFoundError)
    async def _missing_package(request: Request, exc: ModuleNotFoundError) -> JSONResponse:
        """One package of an optional extra is missing, and this file needs it."""
        package = (exc.name or "").split(".")[0]
        if package not in plugins.EXTRA_PACKAGES:
            raise exc
        media = "video" if package == "cv2" or "/video/" in request.url.path else "audio"
        return await _analysis_error(request, plugins.missing_extra(media, package))

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    def _analyzer() -> Analyzer:
        current = state["analyzer"]
        if current is None:
            raise HTTPException(status_code=503, detail="The model is still loading.")
        return current  # type: ignore[no-any-return]

    def face_swap_status(current: Analyzer | None) -> dict[str, Any]:
        loaded = bool(current and current.face_swap and current.face_detector)
        if loaded:
            status = "loaded"
        elif not FaceSwapScorer.weights_present(settings.faceswap_weights_dir):
            status = "missing weights"
        else:
            status = "not loaded"
        return {"loaded": loaded, "status": status}

    @app.get("/api/health", tags=["service"])
    def health() -> dict[str, Any]:
        current = state["analyzer"]
        return {
            "status": "ok" if current is not None else "loading",
            "version": __version__,
            "model_loaded": bool(current and current.detector),
            "edit_detector_loaded": bool(current and current.edit_detector),
            "face_swap": face_swap_status(current),
            "model_error": state["error"],
            "max_upload_mb": settings.max_upload_mb,
            "media": {"image": True, **{m: ctx.status.get(m, {}) for m in mounted}},
        }

    @app.get("/api/v1/model", tags=["service"])
    def model_info() -> dict[str, Any]:
        current = _analyzer()
        detector = current.detector
        if detector is None:
            return {"loaded": False, "error": state["error"]}
        cfg = detector.probe.config
        edit = current.edit_detector
        edit_info: dict[str, Any] | None = None
        if edit is not None:
            ecfg = edit.probe.config
            edit_info = {
                "name": edit.name,
                "version": ecfg.version,
                "input": ecfg.input,
                "max_side": ecfg.max_side,
                "max_per_side": ecfg.max_per_side,
                "threshold": ecfg.threshold,
                "band_low": ecfg.band_low,
                "band_high": ecfg.band_high,
                "validation_metrics": ecfg.validation_metrics,
                "training": ecfg.training,
            }
        return {
            "loaded": True,
            "name": detector.name,
            "version": cfg.version,
            "backbone": cfg.backbone,
            "layers": cfg.layers,
            "runtime": detector.runtime,
            "threshold": cfg.threshold,
            "band_low": cfg.band_low,
            "band_high": cfg.band_high,
            "validation_metrics": cfg.validation_metrics,
            "training": cfg.training,
            "edit_detector": edit_info,
        }

    @app.post("/api/v1/analyze", response_model=AnyAnalysis, tags=["analysis"])
    async def analyze(
        file: Annotated[
            UploadFile,
            File(description="Image, video or audio file; it is routed by its content."),
        ],
        explain: Annotated[
            bool, Query(description="Also compute the relevance heatmap (images only).")
        ] = True,
    ) -> Any:
        limits = {"image": settings.max_upload_bytes}
        for media in mounted:
            mb = ctx.status.get(media, {}).get("max_upload_mb")
            if isinstance(mb, int):
                limits[media] = mb * 1024 * 1024
        biggest = max(limits.values())
        chunks: list[bytes] = []
        size = 0
        while chunk := await file.read(UPLOAD_CHUNK):
            size += len(chunk)
            if size > biggest:
                raise FileTooLargeError(f"File exceeds the {biggest // (1024 * 1024)} MB limit.")
            chunks.append(chunk)
        data = b"".join(chunks)
        name = file.filename or "upload"
        media_type = await run_in_threadpool(route_media, data, name)
        if media_type is None:
            raise UnsupportedMediaError(f"{name} is not a supported image, video or audio file.")
        if len(data) > limits.get(media_type, settings.max_upload_bytes):
            mb = limits.get(media_type, settings.max_upload_bytes) // (1024 * 1024)
            raise FileTooLargeError(f"File exceeds the {mb} MB limit.")
        if media_type == "image":
            current = _analyzer()
            result = await run_in_threadpool(current.analyze, data, name, explain)
            thumb = await run_in_threadpool(_thumbnail, data)
            store.put(result, thumb)
            return result
        getter = ctx.analyzers.get(media_type)
        if getter is None:
            raise UnsupportedMediaError(f"{media_type} analysis is not available on this server.")
        plugins.require_decoder(media_type)
        plugin_analyzer = await run_in_threadpool(getter)
        found, attachment = await run_in_threadpool(
            analyze_as, media_type, data, name, plugin_analyzer
        )
        store.put(found, attachment)
        return found

    def _image_item(analysis_id: str) -> tuple[AnalysisResult, Image.Image | None]:
        item = store.get(analysis_id)
        if item is None or not isinstance(item[0], AnalysisResult):
            raise HTTPException(status_code=404, detail="Unknown or expired analysis id.")
        return item[0], item[1]

    @app.get("/api/v1/analyses/{analysis_id}", response_model=AnalysisResult, tags=["analysis"])
    def get_analysis(analysis_id: str) -> AnalysisResult:
        return _image_item(analysis_id)[0]

    @app.get("/api/v1/analyses/{analysis_id}/report.pdf", tags=["analysis"])
    async def get_report(analysis_id: str) -> Response:
        result, thumb = _image_item(analysis_id)
        pdf = await run_in_threadpool(build_pdf, result, thumb)
        stem = result.file.filename.rsplit(".", 1)[0][:60] or "image"
        safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}-report.pdf"'},
        )

    # Video, audio, ...: each media package that exists adds its own routes.
    mounted: list[str] = []
    for media in plugins.MEDIA_PACKAGES:
        module = plugins.load_media_module(media, "api")
        if module is None:
            continue
        app.include_router(module.create_router(ctx), prefix=f"/api/v1/{media}", tags=[media])
        mounted.append(media)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app
