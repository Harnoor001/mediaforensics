"""One front door: files are routed to the image, video or audio analyzer by content."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mediaforensics.analyzer import Analyzer
from mediaforensics.api.app import create_app
from mediaforensics.cli import app as cli_app
from mediaforensics.config import Settings
from mediaforensics.errors import AnalysisError
from mediaforensics.routing import UnsupportedMediaError, analyze_any, detect_media_type

from .audio_helpers import speechlike, wav_bytes
from .helpers import noise_image, png_bytes
from .test_video_soundtrack import _mp4

runner = CliRunner()
PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"


@pytest.fixture(autouse=True)
def _offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MF_VIDEO_FACES", "0")
    for name in ("MF_LOAD_MODEL", "MF_VIDEO_LOAD_MODEL", "MF_AUDIO_LOAD_MODEL"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("MF_DATA_DIR", str(tmp_path / "data"))


def test_png_named_mp3_is_image() -> None:
    data = png_bytes(noise_image())
    assert detect_media_type(data, "photo.mp3") == "image"
    assert analyze_any(data, "photo.mp3", no_model=True).media_type == "image"


def test_mp4_named_jpg_is_video() -> None:
    data = _mp4(None)
    assert detect_media_type(data, "clip.jpg") == "video"
    assert analyze_any(data, "clip.jpg", no_model=True).media_type == "video"


def test_wav_without_extension_is_audio() -> None:
    data = wav_bytes(speechlike(1.0))
    assert detect_media_type(data, "recording") == "audio"
    assert analyze_any(data, "recording", no_model=True).media_type == "audio"


def test_pdf_is_unsupported(settings: Settings, analyzer: Analyzer) -> None:
    assert detect_media_type(PDF, "doc.pdf") is None
    with pytest.raises(UnsupportedMediaError) as info:
        analyze_any(PDF, "doc.pdf", no_model=True)
    assert isinstance(info.value, AnalysisError)
    assert info.value.status_code == 415
    with TestClient(create_app(settings, analyzer)) as c:
        resp = c.post("/api/v1/analyze", files={"file": ("doc.pdf", PDF, "application/pdf")})
    assert resp.status_code == 415


def test_cli_analyze_mixed_folder(tmp_path: Path) -> None:
    folder = tmp_path / "mixed"
    folder.mkdir()
    (folder / "a.png").write_bytes(png_bytes(noise_image()))
    (folder / "b.wav").write_bytes(wav_bytes(speechlike(1.0)))
    (folder / "c.mp4").write_bytes(_mp4(None))
    result = runner.invoke(cli_app, ["analyze", str(folder), "--no-model", "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    kinds = {r["file"]["filename"]: r["media_type"] for r in body}
    assert kinds == {"a.png": "image", "b.wav": "audio", "c.mp4": "video"}


def test_api_routes_video_and_audio(tmp_path: Path) -> None:
    settings = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "d", load_model=False)
    files = {
        "clip.bin": (_mp4(None), "video"),
        "voice.bin": (wav_bytes(speechlike(1.0)), "audio"),
    }
    with TestClient(create_app(settings, Analyzer(settings, detector=None))) as c:
        for name, (data, kind) in files.items():
            resp = c.post("/api/v1/analyze", files={"file": (name, data)})
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["media_type"] == kind
            assert c.get(f"/api/v1/{kind}/analyses/{body['id']}/report.pdf").status_code == 200


def test_no_model_builds_no_face_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    from mediaforensics.video import analyzer as video_analyzer

    monkeypatch.delenv("MF_VIDEO_FACES", raising=False)

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("a neural network must not be constructed with --no-model")

    monkeypatch.setattr(video_analyzer, "FaceDetector", boom)
    assert analyze_any(_mp4(None), "c.mp4", no_model=True).media_type == "video"


def _client(tmp_path: Path, **kw: int) -> TestClient:
    settings = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "d", load_model=False, **kw)
    return TestClient(create_app(settings, Analyzer(settings, detector=None)))


def test_upload_above_global_maximum_names_that_maximum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MF_VIDEO_MAX_UPLOAD_MB", "3")
    monkeypatch.setenv("MF_AUDIO_MAX_UPLOAD_MB", "1")
    with _client(tmp_path, max_upload_mb=2) as c:
        resp = c.post("/api/v1/analyze", files={"file": ("a.bin", b"\0" * (3 * 1024 * 1024 + 5))})
    assert resp.status_code == 413
    assert "3 MB" in resp.json()["detail"]


def test_image_above_image_limit_names_image_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MF_VIDEO_MAX_UPLOAD_MB", "5")
    big = png_bytes(noise_image(1200, 1000))
    assert 1024 * 1024 < len(big) < 5 * 1024 * 1024
    with _client(tmp_path, max_upload_mb=1) as c:
        resp = c.post("/api/v1/analyze", files={"file": ("a.png", big)})
    assert resp.status_code == 413
    assert "1 MB" in resp.json()["detail"]


def test_cli_missing_video_extra_reports_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the video extra, load_video's `import av` fails; simulate that.
    from mediaforensics.video import analyzer as video_analyzer

    def no_av(*_a: object, **_k: object) -> None:
        raise ImportError("No module named 'av'")

    monkeypatch.setattr(video_analyzer, "load_video", no_av)
    folder = tmp_path / "mixed"
    folder.mkdir()
    (folder / "a.png").write_bytes(png_bytes(noise_image()))
    (folder / "c.mp4").write_bytes(_mp4(None))
    result = runner.invoke(cli_app, ["analyze", str(folder), "--no-model"])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert result.exit_code == 0, result.output
    assert "c.mp4: video support is not installed" in " ".join(result.output.split())
    assert "a.png" in result.output


def test_cli_same_stem_reports_do_not_overwrite(tmp_path: Path) -> None:
    folder = tmp_path / "same"
    folder.mkdir()
    (folder / "clip.mp4").write_bytes(_mp4(None))
    (folder / "clip.wav").write_bytes(wav_bytes(speechlike(1.0)))
    reports = tmp_path / "reports"
    result = runner.invoke(
        cli_app, ["analyze", str(folder), "--no-model", "--report", str(reports)]
    )
    assert result.exit_code == 0, result.output
    pdfs = sorted(p.name for p in reports.iterdir())
    assert pdfs == ["clip.mp4-report.pdf", "clip.wav-report.pdf"]
    assert all((reports / n).read_bytes().startswith(b"%PDF") for n in pdfs)


def test_ogg_with_video_stream_is_video() -> None:
    import av

    buf = io.BytesIO()
    with av.open(buf, "w", format="ogg") as out:
        stream = out.add_stream("libvpx", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 40, np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    assert detect_media_type(buf.getvalue(), "clip.ogv") == "video"


def test_cli_missing_package_names_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mediaforensics.video import analyzer as video_analyzer

    def no_av(*_a: object, **_k: object) -> None:
        raise ImportError("No module named 'av'", name="av")

    monkeypatch.setattr(video_analyzer, "load_video", no_av)
    (tmp_path / "c.mp4").write_bytes(_mp4(None))
    result = runner.invoke(cli_app, ["analyze", str(tmp_path / "c.mp4"), "--no-model"])
    assert "missing package 'av'" in " ".join(result.output.split())


def _without(monkeypatch: pytest.MonkeyPatch, *packages: str) -> None:
    for name in packages:
        monkeypatch.setitem(sys.modules, name, None)


@pytest.mark.parametrize("route", ["/api/v1/analyze", "/api/v1/audio/analyze"])
def test_audio_upload_without_the_extra_says_what_to_install(
    route: str, settings: Settings, analyzer: Analyzer, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = wav_bytes(speechlike(1.0))
    _without(monkeypatch, "soundfile", "av")
    with TestClient(create_app(settings, analyzer), raise_server_exceptions=False) as client:
        res = client.post(route, files={"file": ("a.wav", data)})
        # Refused before the speech model is loaded (or downloaded).
        assert client.get("/api/health").json()["media"]["audio"]["loaded"] is False
    assert res.status_code == 501
    assert "audio support is not installed" in res.json()["detail"].lower()
    assert "'audio' extra" in res.json()["detail"]


@pytest.mark.parametrize("route", ["/api/v1/analyze", "/api/v1/video/analyze"])
def test_video_upload_without_the_extra_says_what_to_install(
    route: str, settings: Settings, analyzer: Analyzer, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _mp4(None)
    _without(monkeypatch, "av")
    with TestClient(create_app(settings, analyzer), raise_server_exceptions=False) as client:
        res = client.post(route, files={"file": ("clip.mp4", data)})
    assert res.status_code == 501
    assert "'video' extra" in res.json()["detail"]


def test_wav_upload_works_with_only_the_video_extra(
    settings: Settings, analyzer: Analyzer, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = wav_bytes(speechlike(1.0))
    _without(monkeypatch, "soundfile")  # PyAV reads it instead
    with TestClient(create_app(settings, analyzer)) as client:
        res = client.post("/api/v1/analyze", files={"file": ("a.wav", data)})
    assert res.status_code == 200


def test_audio_upload_with_part_of_the_extra_names_the_missing_package(
    settings: Settings, analyzer: Analyzer, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"ID3" + bytes(7) + b"\xff\xfb\x90\x00" * 500
    _without(monkeypatch, "av")  # soundfile is there, but MP3 needs PyAV
    with TestClient(create_app(settings, analyzer), raise_server_exceptions=False) as client:
        res = client.post("/api/v1/analyze", files={"file": ("a.mp3", data)})
    assert res.status_code == 501
    assert "missing package 'av'" in res.json()["detail"]


def test_image_upload_works_without_the_extras(
    settings: Settings, analyzer: Analyzer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _without(monkeypatch, "soundfile", "av")
    with TestClient(create_app(settings, analyzer)) as client:
        res = client.post("/api/v1/analyze", files={"file": ("p.png", png_bytes(noise_image()))})
    assert res.status_code == 200


def test_cli_without_the_video_extra_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "clip.mp4"
    path.write_bytes(_mp4(None))
    _without(monkeypatch, "av")
    out = runner.invoke(cli_app, ["analyze", str(path), "--no-model"])
    assert out.exit_code == 1
    assert "'video' extra" in " ".join(out.output.split())
