"""The Streamlit page end to end, with stub models."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from mediaforensics.schemas import Verdict

from .audio_helpers import speechlike, wav_bytes
from .helpers import jpeg_bytes, noise_image
from .test_portal_pool import Counter
from .test_video_soundtrack import RATE, _mp4

APP = Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    yield from _app(tmp_path, monkeypatch, "full")


@pytest.fixture
def simple_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    yield from _app(tmp_path, monkeypatch, "simple")


def _app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> Iterator[Any]:
    import streamlit as st

    monkeypatch.setenv("MF_PORTAL_VIEW", mode)
    counter = Counter(tmp_path)
    monkeypatch.setattr(
        "mediaforensics.portal.pool.default_loaders", lambda _limits: counter.loaders()
    )
    st.cache_resource.clear()
    at = AppTest.from_file(str(APP), default_timeout=60)
    yield at.run()
    st.cache_resource.clear()


def _html(at: Any) -> str:
    return " ".join(str(h.proto) for h in at.get("html"))


def _content_html(at: Any) -> str:
    """The page's HTML blocks without its stylesheet, which names every class."""
    return " ".join(h.proto.body for h in at.get("html") if "<style" not in h.proto.body)


def test_first_page_states_the_limits(app: Any) -> None:
    assert not app.exception
    assert app.title[0].value == "Was this made by AI?"
    assert "50 MB" in app.file_uploader[0].label
    assert not app.caption
    assert not app.divider


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_each_media_type_gets_a_verdict_and_downloads(app: Any, kind: str) -> None:
    upload = {
        "image": ("a.jpg", jpeg_bytes(noise_image()), "image/jpeg"),
        "video": ("a.mp4", _mp4(speechlike(2.0, RATE)), "video/mp4"),
        "audio": ("a.wav", wav_bytes(speechlike(2.0)), "audio/wav"),
    }[kind]
    app.file_uploader[0].set_value(upload).run()
    assert not app.exception
    assert not app.error
    assert "mf-verdict" in _html(app)
    labels = [b.proto.label for b in app.get("download_button")]
    assert labels == ["Download PDF report", "Download JSON"]


def test_a_bad_file_gets_a_plain_message(app: Any) -> None:
    app.file_uploader[0].set_value(("a.jpg", b"not an image", "image/jpeg")).run()
    assert not app.exception
    assert len(app.error) == 1
    assert "Traceback" not in app.error[0].value


def test_a_server_problem_does_not_leak_details(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("secret /mount/path")

    monkeypatch.setattr("mediaforensics.portal.pool.ModelPool.analyze", boom)
    app.file_uploader[0].set_value(("a.jpg", jpeg_bytes(noise_image()), "image/jpeg")).run()
    assert not app.exception
    assert "problem on the server" in app.error[0].value
    assert "secret" not in app.error[0].value


UPLOADS = {
    "image": lambda: ("a.jpg", jpeg_bytes(noise_image()), "image/jpeg"),
    "video": lambda: ("a.mp4", _mp4(speechlike(2.0, RATE)), "video/mp4"),
    "audio": lambda: ("a.wav", wav_bytes(speechlike(2.0)), "audio/wav"),
}


def test_simple_page_has_no_heatmap_switch(simple_app: Any) -> None:
    assert not simple_app.exception
    assert simple_app.title[0].value == "Was this made by AI?"
    assert not simple_app.toggle
    assert "detector" not in simple_app.markdown[0].value


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_simple_page_shows_only_verdict_percent_and_two_lines(simple_app: Any, kind: str) -> None:
    simple_app.file_uploader[0].set_value(UPLOADS[kind]()).run()
    assert not simple_app.exception
    assert not simple_app.error
    html = _content_html(simple_app)
    assert "mf-verdict" in html
    assert "%" in html
    for technical in ("mf-det", "mf-evidence", "mf-facts", "mf-scale"):
        assert technical not in html
    assert not simple_app.get("download_button")
    assert not simple_app.subheader
    assert not simple_app.expander
    assert not simple_app.tabs
    verdict = simple_app.session_state["analysis"].result.verdict
    assert html.count("mf-plain") == (0 if verdict == Verdict.NO_AI_INDICATORS else 2)


def test_simple_page_with_no_signs_of_ai_shows_only_the_result(
    simple_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mediaforensics.portal import view

    monkeypatch.setattr(view, "plain_summary", lambda *_a: view.PlainSummary("No signs of AI", ()))
    simple_app.file_uploader[0].set_value(UPLOADS["image"]()).run()
    assert not simple_app.exception
    html = _content_html(simple_app)
    assert "No signs of AI" in html
    assert "mf-plain" not in html
