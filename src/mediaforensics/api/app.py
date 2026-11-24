"""FastAPI service.

Run with ``mediaforensics serve`` or ``uvicorn --factory mediaforensics.api.app:create_app``.
Uploads are analysed in memory and never written to disk or kept after the response.
"""

from __future__ import annotations

import secrets
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from mediaforensics import __version__
from mediaforensics.pipeline import ImageAnalyzer, UnsupportedMediaError
from mediaforensics.schemas import AnalysisReport
from mediaforensics.settings import Settings, get_settings

_CHUNK = 1024 * 1024


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(_CHUNK):
        total += len(chunk)
        if total > limit:
            raise HTTPException(413, f"File exceeds the {limit // _CHUNK} MB limit.")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(400, "Empty file.")
    return b"".join(chunks)


def create_app(settings: Settings | None = None, analyzer: ImageAnalyzer | None = None) -> FastAPI:
    settings = settings or get_settings()
    analyzer = analyzer or ImageAnalyzer(settings)

    app = FastAPI(
        title="mediaforensics",
        version=__version__,
        description="Detection of AI-generated and manipulated media.",
    )

    def require_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> None:
        keys = settings.api_key_list
        if not keys:
            return
        if x_api_key is None or not any(secrets.compare_digest(x_api_key, k) for k in keys):
            raise HTTPException(401, "Missing or invalid X-API-Key header.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "license_policy": settings.license_policy,
            "detectors": [analyzer.detector.status().model_dump()],
        }

    @app.post(
        "/v1/analyze/image",
        response_model=AnalysisReport,
        dependencies=[Depends(require_api_key)],
        responses={
            400: {"description": "Empty upload"},
            401: {"description": "Missing or invalid API key"},
            413: {"description": "Upload too large"},
            415: {"description": "Not a supported image"},
        },
    )
    async def analyze_image(file: Annotated[UploadFile, File()]) -> AnalysisReport:
        data = await _read_limited(file, settings.max_upload_bytes)
        try:
            return await run_in_threadpool(analyzer.analyze, data, file.filename or "upload")
        except UnsupportedMediaError as exc:
            raise HTTPException(415, str(exc)) from exc

    return app
