"""REST routes for audio, mounted at ``/api/v1/audio`` (see :mod:`mediaforensics.plugins`).

The speech model loads on the first request, not at start-up, so the image
service starts as fast as before. If the weights or the encoder cannot be
loaded, audio requests still get file forensics and ``/api/health`` reports
the error under ``media.audio``.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from mediaforensics.audio.config import AudioSettings
from mediaforensics.audio.schemas import AudioAnalysisResult
from mediaforensics.errors import FileTooLargeError
from mediaforensics.plugins import require_decoder

if TYPE_CHECKING:
    from mediaforensics.api.app import ApiContext
    from mediaforensics.audio.analyzer import AudioAnalyzer

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def default_factory(settings: AudioSettings) -> AudioAnalyzer:
    from mediaforensics.audio.analyzer import AudioAnalyzer

    return AudioAnalyzer.from_settings(settings, load_model=settings.load_model)


# Tests replace this to inject a stub detector.
analyzer_factory: Callable[[AudioSettings], AudioAnalyzer] = default_factory


def _settings(ctx: ApiContext) -> AudioSettings:
    settings = AudioSettings.from_env()
    if "MF_AUDIO_DATA_DIR" not in os.environ:
        settings = replace(settings, data_dir=ctx.settings.data_dir / "audio")
    return settings


def create_router(ctx: ApiContext) -> APIRouter:
    router = APIRouter()
    settings = _settings(ctx)
    state: dict[str, Any] = {"analyzer": None}
    lock = threading.Lock()
    status: dict[str, Any] = {
        "loaded": False,
        "model_error": None,
        "max_upload_mb": settings.max_upload_mb,
        "max_duration_s": settings.max_duration_s,
    }
    ctx.status["audio"] = status

    def get_analyzer() -> AudioAnalyzer:
        with lock:
            current: AudioAnalyzer | None = state["analyzer"]
            if current is None:
                try:
                    current = analyzer_factory(settings)
                except Exception as exc:  # serve file forensics if the model fails
                    from mediaforensics.audio.analyzer import AudioAnalyzer

                    logger.exception("audio model failed to load; serving file forensics only")
                    status["model_error"] = str(exc)
                    current = AudioAnalyzer(settings, detector=None)
                state["analyzer"] = current
                status["loaded"] = current.detector is not None
                if current.detector is not None:
                    status["runtime"] = current.detector.runtime
            return current

    ctx.analyzers["audio"] = get_analyzer

    @router.post("/analyze", response_model=AudioAnalysisResult)
    async def analyze(
        file: Annotated[
            UploadFile, File(description="Audio to analyse (WAV, FLAC, OGG, MP3, M4A, Opus, ...).")
        ],
        model: Annotated[bool, Query(description="Run the speech detector.")] = True,
    ) -> AudioAnalysisResult:
        limit = settings.max_upload_bytes
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise FileTooLargeError(f"File exceeds the {settings.max_upload_mb} MB limit.")
        require_decoder("audio")
        analyzer = await run_in_threadpool(get_analyzer)
        result = await run_in_threadpool(analyzer.analyze, data, file.filename or "upload", model)
        ctx.store.put(result, None)
        return result

    def _item(analysis_id: str) -> AudioAnalysisResult:
        item = ctx.store.get(analysis_id)
        if item is None or not isinstance(item[0], AudioAnalysisResult):
            raise HTTPException(status_code=404, detail="Unknown or expired audio analysis id.")
        return item[0]

    @router.get("/analyses/{analysis_id}", response_model=AudioAnalysisResult)
    def get_analysis(analysis_id: str) -> AudioAnalysisResult:
        return _item(analysis_id)

    @router.get("/analyses/{analysis_id}/report.pdf")
    async def get_report(analysis_id: str) -> Response:
        from mediaforensics.audio.report import build_audio_pdf

        result = _item(analysis_id)
        pdf = await run_in_threadpool(build_audio_pdf, result)
        stem = result.file.filename.rsplit(".", 1)[0][:60] or "audio"
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe}-audio-report.pdf"'},
        )

    @router.get("/app", include_in_schema=False)
    def web_page() -> FileResponse:
        """Small audio page (uses the main app's stylesheet)."""
        return FileResponse(str(STATIC_DIR / "audio.html"), media_type="text/html")

    @router.get("/model")
    def model_info() -> dict[str, Any]:
        """Describe the speech probe (reads its config; does not load the encoder)."""
        import json

        weights = settings.weights_dir
        cfg_path = weights / "config.json"
        if not cfg_path.is_file():
            return {"available": False, "weights": weights.name}
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        spec_path = weights / "audio.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else {}
        return {
            "available": True,
            "loaded": status["loaded"],
            "name": "speech-probe",
            "version": cfg.get("version"),
            "backbone": cfg.get("backbone"),
            "layers": cfg.get("layers"),
            "pooling": spec.get("pooling"),
            "window_s": spec.get("window_s"),
            "threshold": cfg.get("threshold"),
            "band_low": cfg.get("band_low"),
            "band_high": cfg.get("band_high"),
            "validation_metrics": cfg.get("validation_metrics"),
            "training": cfg.get("training"),
        }

    return router
