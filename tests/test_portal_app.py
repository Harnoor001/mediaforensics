"""The Streamlit page end to end, with stub models."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from .audio_helpers import speechlike, wav_bytes
from .helpers import jpeg_bytes, noise_image
from .test_portal_pool import Counter
from .test_video_soundtrack import RATE, _mp4

APP = Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    import streamlit as st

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


def test_first_page_states_the_limits_and_the_terms(app: Any) -> None:
    assert not app.exception
    assert app.title[0].value == "Was this made by AI?"
    text = " ".join(c.value for c in app.caption)
    assert "non-commercial" in text
    assert "does not save it" in text
    assert "50 MB" in app.file_uploader[0].label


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
