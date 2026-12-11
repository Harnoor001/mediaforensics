"""The video analyzer scores the soundtrack as information only."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from mediaforensics.audio import analyzer as audio_analyzer
from mediaforensics.audio.analyzer import AudioAnalyzer, WaveformScore
from mediaforensics.audio.config import AudioSettings
from mediaforensics.audio.decode import InvalidAudioError
from mediaforensics.audio.detector import ClipScore
from mediaforensics.audio.schemas import AudioModelScore
from mediaforensics.config import Settings
from mediaforensics.errors import ModelUnavailableError
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.detector import VideoDetector
from tests.audio_helpers import stub_detector
from tests.test_video import D, StubBackbone, stub_probe, video_probe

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


def _settings(tmp_path: Path, **kw: Any) -> VideoSettings:
    base = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "d", load_model=False)
    return VideoSettings(base=base, video_weights_dir=tmp_path / "vw", faces=False, **kw)


def _analyzer(tmp_path: Path, **kw: Any) -> VideoAnalyzer:
    """A video analyzer with stub video models (the soundtrack path needs a loaded model)."""
    detector = VideoDetector(video_probe(bias=3.0), StubBackbone(), stub_probe(D))  # type: ignore[arg-type]
    return VideoAnalyzer(_settings(tmp_path, **kw), detector)


def _fail_if_loaded(*_a: object, **_k: object) -> None:
    raise AssertionError("the audio model must not be loaded")


def _tone(seconds: float = 2.0) -> np.ndarray:
    return 0.3 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * RATE)) / RATE)


def test_video_without_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_analyzer, "shared_analyzer", _fail_if_loaded)
    result = _analyzer(tmp_path).analyze(_mp4(None), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "no audio track"


def test_video_digital_silence_never_reaches_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fail_if_loaded)
    result = _analyzer(tmp_path).analyze(_mp4(np.zeros(2 * RATE)), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "too little sound"


def test_value_error_outside_scoring_is_not_too_little_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fail_if_loaded)
    monkeypatch.setattr(
        "mediaforensics.video.analyzer._decode_av", _raiser_decode(ValueError("odd"))
    )
    result = _analyzer(tmp_path).analyze(_mp4(_tone()), "a.mp4").result
    assert result.soundtrack_note == "soundtrack check failed"


def test_video_silent_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The real score_waveform and silence trimming run; only the model is a stub.
    shared = AudioAnalyzer(AudioSettings(weights_dir=tmp_path / "aw"), stub_detector())
    monkeypatch.setattr(audio_analyzer, "_shared", shared)
    burst = np.zeros(2 * RATE)  # silence with a 0.2 s blip: under 0.5 s of sound
    burst[14000:17200] = 0.3 * np.sin(np.arange(3200) * 0.1)
    result = _analyzer(tmp_path).analyze(_mp4(burst), "a.mp4").result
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


def _fake_scorer(p: float, seen: dict[str, Any] | None = None) -> Any:
    def fake(samples: np.ndarray, rate: int, analyzer: Any = None) -> WaveformScore:
        if seen is not None:
            seen["rate"], seen["n"] = rate, len(samples)
        return WaveformScore(p, ClipScore(model=_audio_score(p), timeline=[]))

    return fake


def _raiser(exc: Exception) -> Any:
    def boom(samples: np.ndarray, rate: int, analyzer: Any = None) -> WaveformScore:
        raise exc

    return boom


def test_video_with_tone_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fake_scorer(0.9, seen))
    result = _analyzer(tmp_path).analyze(_mp4(_tone()), "a.mp4").result
    assert result.soundtrack is not None
    assert result.soundtrack.probability_ai == 0.9
    assert result.soundtrack_note is None
    assert seen["rate"] == RATE and seen["n"] > RATE
    items = [e for e in result.evidence if e.source == "audio"]
    assert len(items) == 1 and items[0].strength == "info"


def test_soundtrack_missing_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mediaforensics.video.analyzer.score_waveform", _raiser(ModelUnavailableError("none"))
    )
    result = _analyzer(tmp_path).analyze(_mp4(_tone()), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "missing weights"


def test_soundtrack_does_not_change_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _mp4(_tone())
    analyzer = _analyzer(tmp_path)
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fake_scorer(0.99))
    with_sound = analyzer.analyze(data, "a.mp4").result
    monkeypatch.setattr(
        "mediaforensics.video.analyzer.score_waveform", _raiser(ModelUnavailableError("none"))
    )
    without = analyzer.analyze(data, "a.mp4").result
    assert with_sound.soundtrack is not None and without.soundtrack is None
    assert (with_sound.verdict, with_sound.score, with_sound.summary) == (
        without.verdict,
        without.score,
        without.summary,
    )


def test_soundtrack_decode_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fail_if_loaded)
    monkeypatch.setattr(
        "mediaforensics.video.analyzer._decode_av", _raiser_decode(InvalidAudioError("bad"))
    )
    result = _analyzer(tmp_path).analyze(_mp4(_tone()), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "audio could not be decoded"


def _raiser_decode(exc: Exception) -> Any:
    def boom(*_a: object, **_k: object) -> None:
        raise exc

    return boom


def test_audio_longer_than_cap_does_not_fail_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fail_if_loaded)
    # 2 s of video with 5 s of audio, and a 3 s limit: the decode cap trips.
    result = _analyzer(tmp_path, max_duration_s=3.0).analyze(_mp4(_tone(5.0)), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "audio longer than the limit"
    assert result.verdict is not None


def test_unexpected_soundtrack_error_is_contained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "mediaforensics.video.analyzer.score_waveform", _raiser(RuntimeError("torch exploded"))
    )
    result = _analyzer(tmp_path).analyze(_mp4(_tone()), "a.mp4").result
    assert result.soundtrack is None
    assert result.soundtrack_note == "soundtrack check failed"
    assert result.model is not None


def test_no_model_skips_soundtrack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_analyzer, "shared_analyzer", _fail_if_loaded)
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fail_if_loaded)
    analyzer = VideoAnalyzer.from_settings(_settings(tmp_path), load_model=False)
    result = analyzer.analyze(_mp4(_tone()), "a.mp4").result
    assert result.file.has_audio
    assert result.soundtrack is None
    assert result.soundtrack_note == "model not loaded"


def _avi(audio: np.ndarray, seconds: float = 2.0) -> bytes:
    """An AVI (MPEG-4 video, PCM audio): sniffed as RIFF...AVI, not as an audio format."""
    buf = io.BytesIO()
    out = av.open(buf, "w", format="avi")
    vs: Any = out.add_stream("mpeg4", rate=12)
    vs.width, vs.height, vs.pix_fmt = 160, 120, "yuv420p"
    as_: Any = out.add_stream("pcm_s16le", rate=RATE)
    as_.layout = "mono"
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    for i in range(int(seconds * 12)):
        frame = av.VideoFrame.from_ndarray(np.roll(base, i * 3, axis=1), format="rgb24")
        for p in vs.encode(frame):
            out.mux(p)
    for p in vs.encode():
        out.mux(p)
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


def test_avi_soundtrack_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fake_scorer(0.9, seen))
    data = _avi(_tone())
    assert data[:4] == b"RIFF" and data[8:12] == b"AVI "
    result = _analyzer(tmp_path).analyze(data, "a.avi").result
    assert result.soundtrack_note is None
    assert result.soundtrack is not None and result.soundtrack.probability_ai == 0.9
    assert seen["rate"] == RATE and seen["n"] > RATE


def test_mov_without_leading_ftyp_soundtrack_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A QuickTime file whose first box is not ftyp (older encoders): turn the
    # ftyp box into a same-size free box, so every chunk offset stays valid.
    data = bytearray(_mp4(_tone()))
    assert data[4:8] == b"ftyp"
    data[4:8] = b"free"
    seen: dict[str, Any] = {}
    monkeypatch.setattr("mediaforensics.video.analyzer.score_waveform", _fake_scorer(0.9, seen))
    result = _analyzer(tmp_path).analyze(bytes(data), "a.mov").result
    assert result.soundtrack_note is None
    assert result.soundtrack is not None and result.soundtrack.probability_ai == 0.9
    assert seen["rate"] == RATE and seen["n"] > RATE
