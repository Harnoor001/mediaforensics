from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from mediaforensics.analyzer import Analyzer
from mediaforensics.api.app import create_app
from mediaforensics.config import Settings

from .helpers import jpeg_bytes, noise_image


@pytest.fixture
def client(settings: Settings, analyzer: Analyzer) -> Iterator[TestClient]:
    with TestClient(create_app(settings, analyzer)) as c:
        yield c


def upload(client: TestClient, data: bytes, name: str = "a.jpg", explain: bool = True):
    return client.post(
        f"/api/v1/analyze?explain={str(explain).lower()}",
        files={"file": (name, data, "image/jpeg")},
    )


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["max_upload_mb"] == 2


def test_model_info(client: TestClient) -> None:
    body = client.get("/api/v1/model").json()
    assert body["loaded"] is True
    assert body["band_high"] == 0.8


def test_analyze_and_fetch_report(client: TestClient) -> None:
    res = upload(client, jpeg_bytes(noise_image()))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["verdict"] == "likely_ai_generated"
    assert body["heatmap_png"].startswith("data:image/png")
    again = client.get(f"/api/v1/analyses/{body['id']}")
    assert again.status_code == 200
    assert again.json()["file"]["sha256"] == body["file"]["sha256"]
    pdf = client.get(f"/api/v1/analyses/{body['id']}/report.pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    assert 'filename="a-report.pdf"' in pdf.headers["content-disposition"]


def test_invalid_image(client: TestClient) -> None:
    res = upload(client, b"definitely not an image")
    assert res.status_code == 400
    assert "decode" in res.json()["detail"]


def test_too_large(client: TestClient) -> None:
    res = upload(client, b"\x00" * (2 * 1024 * 1024 + 10))
    assert res.status_code == 413


def test_unknown_analysis(client: TestClient) -> None:
    assert client.get("/api/v1/analyses/nope").status_code == 404
    assert client.get("/api/v1/analyses/nope/report.pdf").status_code == 404


def test_web_app_is_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "MediaForensics" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert page.headers["x-content-type-options"] == "nosniff"


def test_openapi_schema(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/analyze" in paths


def test_app_survives_model_load_failure(settings: Settings) -> None:
    # No trained weights in the temp weights dir: the app falls back to file forensics.
    with TestClient(create_app(settings)) as c:
        health = c.get("/api/health").json()
        assert health["model_loaded"] is False
        assert health["model_error"]
        res = upload(c, jpeg_bytes(noise_image()))
        assert res.status_code == 200
        assert res.json()["model"] is None
