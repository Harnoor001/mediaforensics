"""Verdict-gate settings: the face-swap and soundtrack scores feed the verdict only when on.

Either way the score stays visible in the evidence; off it is ``info``, on it is ``moderate``
and enters the max-of-scores fusion. The defaults come from docs/evaluation/merge/gate.md.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mediaforensics.analyzer import Analyzer
from mediaforensics.audio.analyzer import WaveformScore
from mediaforensics.audio.detector import ClipScore
from mediaforensics.config import Settings
from mediaforensics.schemas import Verdict
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.detector import VideoDetector
from mediaforensics.video.faces import FaceBox
from mediaforensics.video.transforms import synthetic_clip
from tests.helpers import StubDetector, jpeg_bytes, noise_image
from tests.test_video import D, StubBackbone, stub_probe, video_probe
from tests.test_video_soundtrack import _audio_score, _mp4, _tone

FLAGGED = {
    Verdict.AI_GENERATED,
    Verdict.AI_EDITED,
    Verdict.LIKELY_AI_GENERATED,
    Verdict.LIKELY_AI_EDITED,
}


def _box(frame: int = 0, time_s: float = 0.0) -> FaceBox:
    x, y, w, h = 100.0, 60.0, 90.0, 100.0
    cx, cy = x + w / 2, y + h / 2
    lms = np.array(
        [[cx - 18, cy - 16], [cx + 18, cy - 16], [cx, cy], [cx - 15, cy + 20], [cx + 15, cy + 20]],
        np.float32,
    )
    return FaceBox(frame, time_s, (x, y, w, h), lms, 0.9)


class OneFace:
    """A face detector that finds the same face in every frame."""

    def detect(self, img: Image.Image, frame: int = 0, time_s: float = 0.0) -> list[FaceBox]:
        return [_box(frame, time_s)]


class SwapStub:
    """A face-swap scorer that rates every face ``p`` likely swapped."""

    name = "stub-faceswap"
    threshold = 0.5
    max_faces = 8

    def __init__(self, p: float) -> None:
        self.p = p

    def crop(self, img: Image.Image, box: FaceBox) -> Image.Image:
        return img.resize((32, 32))

    def crop_array(self, rgb: np.ndarray, box: FaceBox) -> Image.Image:
        return Image.fromarray(rgb).resize((32, 32))

    def score(self, crops: list[Image.Image]) -> np.ndarray:
        return np.full(len(crops), self.p, np.float32)


def _video_settings(tmp_path: Path, swap: bool = False, sound: bool = False) -> VideoSettings:
    base = Settings(
        weights_dir=tmp_path / "w",
        data_dir=tmp_path / "d",
        load_model=False,
        faceswap_in_verdict=swap,
    )
    return VideoSettings(base=base, video_weights_dir=tmp_path / "vw", soundtrack_in_verdict=sound)


def _video(settings: VideoSettings, p_swap: float | None) -> VideoAnalyzer:
    """Stub video probe that finds nothing (bias -3), and optionally a face-swap scorer."""
    detector = VideoDetector(video_probe(bias=-3.0), StubBackbone(), stub_probe(D))  # type: ignore[arg-type]
    swap = SwapStub(p_swap) if p_swap is not None else None
    return VideoAnalyzer(settings, detector, OneFace(), None, swap)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def clip() -> bytes:
    return synthetic_clip(seconds=2.0, fps=24, size=(320, 240))


def _swap_items(result: Any) -> list[Any]:
    return [e for e in result.evidence if e.code == "model.face_swap"]


def test_flag_off_keeps_info(tmp_path: Path, clip: bytes) -> None:
    settings = _video_settings(tmp_path, swap=False)
    without = _video(settings, None).analyze(clip, "a.mp4").result
    with_swap = _video(settings, 0.99).analyze(clip, "a.mp4").result
    assert without.verdict not in FLAGGED
    assert with_swap.faces and with_swap.faces[0].probability_face_swap == pytest.approx(0.99)
    assert (with_swap.verdict, with_swap.score, with_swap.summary) == (
        without.verdict,
        without.score,
        without.summary,
    )
    items = _swap_items(with_swap)
    assert len(items) == 1 and items[0].strength == "info"
    assert "information only" in items[0].detail


def test_flag_on_raises_score(tmp_path: Path, clip: bytes) -> None:
    settings = _video_settings(tmp_path, swap=True)
    without = _video(settings, None).analyze(clip, "a.mp4").result
    result = _video(settings, 0.99).analyze(clip, "a.mp4").result
    assert result.score >= 0.99 - 1e-9 > without.score
    assert result.verdict is Verdict.LIKELY_AI_EDITED
    assert "face-swap detector" in result.summary
    items = _swap_items(result)
    assert len(items) == 1 and items[0].strength == "moderate"
    assert "part of the verdict" in items[0].detail
    from mediaforensics.video.report import _gate_note, build_video_pdf

    assert _gate_note(result, "model.face_swap") == "part of the verdict"
    assert _gate_note(without, "model.face_swap") == "information only"
    assert build_video_pdf(result).startswith(b"%PDF")
    # A low face-swap score with the flag on does not flag the clip; the score is still the max.
    low = _video(settings, 0.05).analyze(clip, "a.mp4").result
    assert low.verdict is without.verdict
    assert low.score == pytest.approx(max(without.score, 0.05))


def _fake_sound(p: float) -> Any:
    def fake(samples: np.ndarray, rate: int, analyzer: Any = None) -> WaveformScore:
        return WaveformScore(p, ClipScore(model=_audio_score(p), timeline=[]))

    return fake


def test_soundtrack_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fake_sound(0.99))
    data = _mp4(_tone())
    off_settings = replace(_video_settings(tmp_path), faces=False)
    on_settings = replace(off_settings, soundtrack_in_verdict=True)
    off = _video(off_settings, None).analyze(data, "a.mp4").result
    on = _video(on_settings, None).analyze(data, "a.mp4").result
    assert off.soundtrack is not None and on.soundtrack is not None
    assert off.verdict not in FLAGGED and off.score < 0.5
    assert [e.strength for e in off.evidence if e.source == "audio"] == ["info"]
    assert on.score >= 0.99 - 1e-9
    assert on.verdict is Verdict.LIKELY_AI_EDITED and "soundtrack" in on.summary
    assert [e.strength for e in on.evidence if e.source == "audio"] == ["moderate"]


def test_photo_face_swap_flag(settings: Settings) -> None:
    data = jpeg_bytes(noise_image(320, 240))
    plain = Analyzer(settings, StubDetector(0.1)).analyze(data, "a.jpg")

    def analyze(on: bool) -> Any:
        s = replace(settings, faceswap_in_verdict=on)
        swap = SwapStub(0.99)
        return Analyzer(s, StubDetector(0.1), face_detector=OneFace(), face_swap=swap).analyze(  # type: ignore[arg-type]
            data, "a.jpg"
        )

    off, on = analyze(False), analyze(True)
    assert plain.verdict not in FLAGGED
    assert (off.verdict, off.score, off.summary) == (plain.verdict, plain.score, plain.summary)
    assert [e.strength for e in off.evidence if e.code == "model.face_swap"] == ["info"]
    assert on.verdict is Verdict.LIKELY_AI_EDITED and on.score >= 0.99 - 1e-9
    assert [e.strength for e in on.evidence if e.code == "model.face_swap"] == ["moderate"]
    assert on.faces and on.faces[0].probability_face_swap == pytest.approx(0.99)
    from mediaforensics.report.pdf import build_pdf

    assert build_pdf(on).startswith(b"%PDF") and build_pdf(off).startswith(b"%PDF")


def test_flags_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MF_FACESWAP_IN_VERDICT", "MF_SOUNDTRACK_IN_VERDICT"):
        monkeypatch.delenv(name, raising=False)
    default = VideoSettings.from_env()
    assert default.base.faceswap_in_verdict is Settings().faceswap_in_verdict
    assert default.soundtrack_in_verdict is VideoSettings().soundtrack_in_verdict
    monkeypatch.setenv("MF_FACESWAP_IN_VERDICT", "1")
    monkeypatch.setenv("MF_SOUNDTRACK_IN_VERDICT", "true")
    on = VideoSettings.from_env()
    assert on.base.faceswap_in_verdict and on.soundtrack_in_verdict
    monkeypatch.setenv("MF_FACESWAP_IN_VERDICT", "0")
    monkeypatch.setenv("MF_SOUNDTRACK_IN_VERDICT", "off")
    off = VideoSettings.from_env()
    assert not off.base.faceswap_in_verdict and not off.soundtrack_in_verdict
