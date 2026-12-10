"""The video analyzer scores the soundtrack as information only."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from mediaforensics.audio import analyzer as audio_analyzer
from mediaforensics.audio.analyzer import WaveformScore
from mediaforensics.audio.detector import ClipScore
from mediaforensics.audio.schemas import AudioModelScore
from mediaforensics.config import Settings
from mediaforensics.errors import ModelUnavailableError
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings

RATE = 16000


def _mp4(audio: np.ndarray | None, seconds: float = 2.0) -> bytes:
    buf = io.BytesIO()
    out = av.open(buf, "w", format="mp4")
    vs: Any = out.add_stream("libx264", rate=12)
    vs.width, vs.height, vs.pix_fmt = 160, 120, "yuv420p"
    as_: Any = out.add_stream("aac", rate=RATE) if audio is not None else None
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    for i in range(int(seconds * 12)):
        frame = av.VideoFrame.from_ndarray(np.roll(base, i * 3, axis=1), format="rgb24")
        for p in vs.encode(frame):
            out.mux(p)
    for p in vs.encode():
        out.mux(p)
    if as_ is not None and audio is not None:
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
        for start in range(0, pcm.shape[1], 1024):
            chunk = np.ascontiguousarray(pcm[:, start : start + 1024])
            af = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
            af.sample_rate = RATE
            af.pts = start
            for p in as_.encode(af):
                out.mux(p)
        for p in as_.encode():
            out.mux(p)
    out.close()
    return buf.getvalue()


def _analyzer(tmp_path: Path) -> VideoAnalyzer:
    base = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "d", load_model=False)
    settings = VideoSettings(base=base, video_weights_dir=tmp_path / "vw", faces=False)
    return VideoAnalyzer(settings, None)


def _fail_if_loaded(*_a: object, **_k: object) -> None:
    raise AssertionError("the audio model must not be loaded")


def test_video_without_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_analyzer, "shared_analyzer", _fail_if_loaded)
    result = _analyzer(tmp_path).analyze(_mp4(None), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "no audio track"


def test_video_silent_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def too_quiet(samples: np.ndarray, rate: int, analyzer: Any = None) -> WaveformScore:
        raise ValueError("less than 0.5 s of sound")

    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", too_quiet)
    result = _analyzer(tmp_path).analyze(_mp4(np.zeros(2 * RATE)), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "too little sound"


def _audio_score(p: float) -> AudioModelScore:
    return AudioModelScore(
        name="stub",
        version="1",
        backbone="stub",
        runtime="stub",
        probability_ai=p,
        logit=2.0,
        threshold=0.5,
        band_low=0.2,
        band_high=0.8,
        windows=1,
        windows_used=1,
        max_window_probability=p,
        analysed_s=2.0,
        trimmed_lead_s=0.0,
        trimmed_trail_s=0.0,
    )


def test_video_with_tone_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(samples: np.ndarray, rate: int, analyzer: Any = None) -> WaveformScore:
        seen["rate"], seen["n"] = rate, len(samples)
        clip = ClipScore(model=_audio_score(0.9), timeline=[])
        return WaveformScore(0.9, clip)

    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", fake)
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)
    result = _analyzer(tmp_path).analyze(_mp4(tone), "a.mp4").result
    assert result.soundtrack is not None
    assert result.soundtrack.probability_ai == 0.9
    assert result.soundtrack_note is None
    assert seen["rate"] == RATE and seen["n"] > RATE
    items = [e for e in result.evidence if e.source == "audio"]
    assert len(items) == 1 and items[0].strength == "info"


def test_soundtrack_missing_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_weights(samples: np.ndarray, rate: int, analyzer: Any = None) -> WaveformScore:
        raise ModelUnavailableError("no weights")

    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", no_weights)
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)
    result = _analyzer(tmp_path).analyze(_mp4(tone), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "missing weights"
