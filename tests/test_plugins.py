"""Extension points for video and audio packages."""

from __future__ import annotations

import sys
import types
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
import typer
from fastapi import APIRouter
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mediaforensics import plugins
from mediaforensics.analyzer import Analyzer
from mediaforensics.api.app import ApiContext, create_app
from mediaforensics.config import Settings
from mediaforensics.schemas import VERDICT_LABELS, BaseAnalysis, MediaFile, Verdict

FAKE = "fakemedia"


class FakeResult(BaseAnalysis):
    media_type: str = "video"  # type: ignore[assignment]
    frames_scored: int


def _fake_result() -> FakeResult:
    return FakeResult(
        id=uuid.uuid4().hex,
        created_utc=datetime.now(timezone.utc),
        tool_version="test",
        file=MediaFile(
            filename="a.mp4", size_bytes=3, sha256="0" * 64, format="MP4", mime_type="video/mp4"
        ),
        verdict=Verdict.INCONCLUSIVE,
        verdict_label=VERDICT_LABELS[Verdict.INCONCLUSIVE],
        score=0.5,
        summary="test",
        evidence=[],
        frames_scored=8,
    )


@pytest.fixture
def fake_media(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Register ``mediaforensics.fakemedia.{api,cli}`` as an installed media package."""
    pkg = types.ModuleType(f"mediaforensics.{FAKE}")
    pkg.__path__ = []  # mark as a package
    api = types.ModuleType(f"mediaforensics.{FAKE}.api")
    cli = types.ModuleType(f"mediaforensics.{FAKE}.cli")

    def create_router(ctx: ApiContext) -> APIRouter:
        router = APIRouter()
        ctx.status[FAKE] = {"loaded": False}

        @router.post("/analyze")
        def analyze() -> dict[str, object]:
            result = _fake_result()
            ctx.store.put(result, attachment="poster-frame")
            return result.model_dump(mode="json")

        return router

    api.create_router = create_router  # type: ignore[attr-defined]
    cli_app = typer.Typer()

    @cli_app.command()
    def hello() -> None:
        typer.echo("hello from fakemedia")

    @cli_app.command()
    def other() -> None:  # a second command keeps Typer from collapsing the group
        pass

    cli.app = cli_app  # type: ignore[attr-defined]
    for name, module in ((pkg.__name__, pkg), (api.__name__, api), (cli.__name__, cli)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(plugins, "MEDIA_PACKAGES", (FAKE,))
    yield


def test_missing_media_package_is_skipped() -> None:
    assert plugins.load_media_module("no_such_media", "api") is None


def test_broken_media_package_is_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = types.ModuleType("mediaforensics.brokenmedia")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    broken = types.ModuleType("mediaforensics.brokenmedia.api")

    def _raise(name: str, *args: object, **kwargs: object) -> types.ModuleType:
        if name == broken.__name__:
            raise ModuleNotFoundError("No module named 'av'", name="av")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    real_import = plugins.importlib.import_module
    monkeypatch.setattr(plugins.importlib, "import_module", _raise)
    with pytest.raises(ModuleNotFoundError):
        plugins.load_media_module("brokenmedia", "api")


def test_media_router_is_mounted_and_shares_the_store(
    fake_media: None, settings: Settings, analyzer: Analyzer
) -> None:
    with TestClient(create_app(settings, analyzer)) as client:
        body = client.post(f"/api/v1/{FAKE}/analyze").json()
        assert body["frames_scored"] == 8
        health = client.get("/api/health").json()
        assert health["media"] == {"image": True, FAKE: {"loaded": False}}
        # Image endpoints do not serve other media types' results.
        assert client.get(f"/api/v1/analyses/{body['id']}").status_code == 404
        assert client.get(f"/api/v1/analyses/{body['id']}/report.pdf").status_code == 404


def test_media_cli_is_added(fake_media: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from mediaforensics import cli

    try:
        reloaded = importlib.reload(cli)
        result = CliRunner().invoke(reloaded.app, [FAKE, "hello"])
        assert result.exit_code == 0, result.output
        assert "hello from fakemedia" in result.output
    finally:
        monkeypatch.undo()  # drop the fake package, then rebuild the real CLI
        importlib.reload(cli)


def test_heavy_job_lock_serialises(tmp_path: Path) -> None:
    lock = plugins.heavy_job_lock(tmp_path)
    other = plugins.heavy_job_lock(tmp_path, timeout=0)
    with lock:
        assert (tmp_path / "locks" / "heavy-job.lock").exists()
        from filelock import Timeout

        with pytest.raises(Timeout), other:
            pass
    with other:  # free again once released
        pass
