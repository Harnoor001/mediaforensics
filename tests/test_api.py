from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mediaforensics.api.app import create_app
from mediaforensics.pipeline import ImageAnalyzer
from mediaforensics.settings import Settings
from tests.conftest import REGISTRY, StubDetector, png_bytes


def client_for(tmp_path: Path, probability: float | None = 0.9, **kwargs: object) -> TestClient:
    settings = Settings(
        image_head_path=tmp_path / "none.npz",
        datasets_registry=REGISTRY,
        _env_file=None,  # type: ignore[call-arg]
        **kwargs,  # type: ignore[arg-type]
    )
    analyzer = ImageAnalyzer(settings, detector=StubDetector(probability))
    return TestClient(create_app(settings, analyzer))


def upload(client: TestClient, data: bytes, name: str = "x.png", **headers: str):  # type: ignore[no-untyped-def]
    return client.post(
        "/v1/analyze/image", files={"file": (name, data, "image/png")}, headers=headers
    )


def test_health(tmp_path: Path) -> None:
    body = client_for(tmp_path).get("/health").json()
    assert body["status"] == "ok"
    assert body["detectors"][0]["available"] is True


def test_analyze_image(tmp_path: Path) -> None:
    resp = upload(client_for(tmp_path), png_bytes(), "photo.png")
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "likely_ai_generated"
    assert body["file"]["filename"] == "photo.png"
    assert len(body["file"]["sha256"]) == 64
    assert body["thresholds"] == {"ai_threshold": 0.8, "real_threshold": 0.2}
    assert set(body["timings_ms"]) >= {"decode", "metadata", "model", "total"}


def test_declared_file_without_model(tmp_path: Path) -> None:
    params = "cat\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1"
    resp = upload(client_for(tmp_path, probability=None), png_bytes(text={"parameters": params}))
    assert resp.json()["verdict"] == "declared_ai_generated"


@pytest.mark.parametrize(("data", "status"), [(b"definitely not an image", 415), (b"", 400)])
def test_bad_uploads(tmp_path: Path, data: bytes, status: int) -> None:
    assert upload(client_for(tmp_path), data).status_code == status


def test_upload_limit(tmp_path: Path) -> None:
    client = client_for(tmp_path, max_upload_mb=1)
    assert upload(client, b"\0" * (1024 * 1024 + 1)).status_code == 413


def test_api_key_required_when_configured(tmp_path: Path) -> None:
    client = client_for(tmp_path, api_keys="k1, k2")
    assert upload(client, png_bytes()).status_code == 401
    assert upload(client, png_bytes(), **{"X-API-Key": "wrong"}).status_code == 401
    assert upload(client, png_bytes(), **{"X-API-Key": "k2"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_pixel_limit(tmp_path: Path) -> None:
    client = client_for(tmp_path, max_image_pixels=1000)
    resp = upload(client, png_bytes(size=(64, 48)))
    assert resp.status_code == 415
    assert "limit" in resp.json()["detail"]
