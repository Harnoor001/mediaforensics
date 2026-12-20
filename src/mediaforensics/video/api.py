"""REST routes for video analysis, mounted at ``/api/v1/video`` (see :mod:`mediaforensics.plugins`).

The models load lazily on the first request, so the service starts quickly
and the image endpoints work even if the video model cannot load.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from mediaforensics.errors import FileTooLargeError
from mediaforensics.plugins import require_decoder
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.schemas import VideoAnalysisResult

if TYPE_CHECKING:
    from mediaforensics.api.app import ApiContext

logger = logging.getLogger(__name__)
READ_CHUNK = 1024 * 1024
UI_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


def create_router(ctx: ApiContext, analyzer: VideoAnalyzer | None = None) -> APIRouter:
    settings = VideoSettings.from_env(ctx.settings)
    router = APIRouter()
    lock = threading.Lock()
    state: dict[str, Any] = {"analyzer": analyzer, "error": None}
    ctx.status["video"] = {
        "loaded": analyzer is not None and analyzer.detector is not None,
        "model_error": None,
        "max_upload_mb": settings.max_upload_mb,
        "max_duration_s": settings.max_duration_s,
    }

    def get_analyzer() -> VideoAnalyzer:
        with lock:
            if state["analyzer"] is None:
                try:
                    state["analyzer"] = VideoAnalyzer.from_settings(settings, settings.load_model)
                except Exception as exc:  # keep serving container forensics
                    logger.exception("video model failed to load; container forensics only")
                    state["error"] = str(exc)
                    state["analyzer"] = VideoAnalyzer.from_settings(settings, load_model=False)
            current: VideoAnalyzer = state["analyzer"]
            ctx.status["video"].update(
                {
                    "loaded": current.detector is not None,
                    "face_detector": current.face_detector is not None,
                    "face_probe": current.face_scorer is not None,
                    "face_swap": current.face_swap is not None,
                    "model_error": state["error"],
                }
            )
            return current

    ctx.analyzers["video"] = get_analyzer

    @router.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        """A small web page for video analysis (uses the image app's stylesheet)."""
        return FileResponse(str(UI_PAGE), media_type="text/html")

    @router.get("/model")
    def model_info() -> dict[str, Any]:
        """Video and face probe configuration and validation metrics."""
        current = get_analyzer()
        out: dict[str, Any] = {"loaded": current.detector is not None, "error": state["error"]}
        if current.detector is not None:
            cfg = current.detector.probe.config
            out["video"] = {
                "name": current.detector.name,
                "version": cfg.version,
                "backbone": cfg.backbone,
                "runtime": current.detector.runtime,
                "blocks": list(current.detector.blocks),
                "frames": current.detector.n_frames,
                "threshold": cfg.threshold,
                "band_low": cfg.band_low,
                "band_high": cfg.band_high,
                "validation_metrics": cfg.validation_metrics,
                "training": cfg.training,
            }
        if current.face_scorer is not None:
            fcfg = current.face_scorer.probe.config
            out["face"] = {
                "name": current.face_scorer.name,
                "version": fcfg.version,
                "threshold": fcfg.threshold,
                "band_low": fcfg.band_low,
                "band_high": fcfg.band_high,
                "validation_metrics": fcfg.validation_metrics,
                "training": fcfg.training,
            }
        return out

    @router.post("/analyze", response_model=VideoAnalysisResult)
    async def analyze(
        file: Annotated[
            UploadFile, File(description="Video to analyse (MP4, MOV, WebM, MKV, AVI).")
        ],
    ) -> VideoAnalysisResult:
        limit = settings.max_upload_bytes
        chunks: list[bytes] = []
        size = 0
        while True:
            chunk = await file.read(READ_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise FileTooLargeError(f"File exceeds the {settings.max_upload_mb} MB limit.")
            chunks.append(chunk)
        data = b"".join(chunks)
        require_decoder("video")
        current = await run_in_threadpool(get_analyzer)
        analysis = await run_in_threadpool(current.analyze, data, file.filename or "upload")
        ctx.store.put(analysis.result, analysis.poster)
        return analysis.result

    def _item(analysis_id: str) -> tuple[VideoAnalysisResult, Any]:
        item = ctx.store.get(analysis_id)
        if item is None or not isinstance(item[0], VideoAnalysisResult):
            raise HTTPException(status_code=404, detail="Unknown or expired analysis id.")
        return item[0], item[1]

    @router.get("/analyses/{analysis_id}", response_model=VideoAnalysisResult)
    def get_analysis(analysis_id: str) -> VideoAnalysisResult:
        return _item(analysis_id)[0]

    @router.get("/analyses/{analysis_id}/report.pdf")
    async def get_report(analysis_id: str) -> Response:
        from mediaforensics.video.report import build_video_pdf

        result, poster = _item(analysis_id)
        pdf = await run_in_threadpool(build_video_pdf, result, poster)
        stem = result.file.filename.rsplit(".", 1)[0][:60] or "video"
        safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}-report.pdf"'},
        )

    return router
