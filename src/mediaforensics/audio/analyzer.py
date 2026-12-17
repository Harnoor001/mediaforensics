"""Audio analysis pipeline: decode, file forensics, speech detector, fusion.

:func:`score_waveform` is the entry point for other media types: the video
phase passes a decoded soundtrack (any sample rate, mono or multi-channel) and
gets the same detector score and timeline.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mediaforensics import __version__
from mediaforensics.audio import SAMPLE_RATE
from mediaforensics.audio.config import AudioSettings
from mediaforensics.audio.decode import FORMAT_NAMES, decode_audio, resample
from mediaforensics.audio.detector import ClipScore, SpeechDetector
from mediaforensics.audio.forensics import inspect_audio_file, mime_type
from mediaforensics.audio.fusion import fuse, model_evidence, timeline_evidence
from mediaforensics.audio.schemas import AudioAnalysisResult, AudioFileInfo
from mediaforensics.errors import ModelUnavailableError

logger = logging.getLogger(__name__)

LIMITATIONS = [
    "Results are probabilistic. A high score is strong statistical evidence, not proof; a low "
    "score does not prove a recording is authentic.",
    "Trained on English speech (ASVspoof 2019/5, MLAAD, LibriSpeech, People's Speech) and also "
    "tested on German. Other languages, singing, children's voices and overlapping speakers "
    "were not evaluated.",
    "Real speech compressed with a neural codec (such as EnCodec) is often flagged, and voice "
    "conversion that re-synthesises a real recording is often missed.",
    "Voice-cloning systems released after the training data, or tuned to evade detectors, may "
    "be missed. Real recordings with heavy noise, music, reverberation or low-bit-rate "
    "compression can score higher than clean ones.",
    "A clip score averages 4 s windows. A short synthetic phrase spliced into real speech can "
    "be diluted; check the timeline.",
    "Synthetic speech played through a loudspeaker and re-recorded (replay) was not tested.",
]


@dataclass
class WaveformScore:
    """Detector output for raw samples, for callers other than the file API."""

    probability_ai: float
    clip: ClipScore


class AudioAnalyzer:
    def __init__(self, settings: AudioSettings, detector: SpeechDetector | None) -> None:
        self.settings = settings
        self.detector = detector

    @classmethod
    def from_settings(
        cls, settings: AudioSettings | None = None, load_model: bool = True
    ) -> AudioAnalyzer:
        settings = settings or AudioSettings.from_env()
        detector = None
        if load_model:
            weights = settings.weights_dir
            if not (weights / "probe.safetensors").is_file():
                raise ModelUnavailableError(f"No trained audio probe in {weights}.")
            detector = SpeechDetector.load(
                weights,
                device=settings.device,
                runtime=settings.runtime,
                num_threads=settings.num_threads,
                cache_dir=settings.data_dir / "openvino",
                batch_size=settings.batch_size,
            )
        return cls(settings, detector)

    def score_samples(self, samples: np.ndarray, sample_rate: int) -> ClipScore:
        """Detector score for raw samples: ``(n,)`` or ``(n, channels)``, any sample rate."""
        if self.detector is None:
            raise ModelUnavailableError("The audio detector is not loaded.")
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if x.ndim != 1:
            raise ValueError("samples must be 1-D or (n, channels)")
        x = np.nan_to_num(x)
        if sample_rate != SAMPLE_RATE:
            x = resample(x, sample_rate)
        max_samples = int(self.settings.max_duration_s * SAMPLE_RATE)
        return self.detector.score(x[:max_samples], max_windows=self.settings.max_windows)

    def analyze(self, data: bytes, filename: str, run_model: bool = True) -> AudioAnalysisResult:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        decoded = decode_audio(
            data,
            max_bytes=self.settings.max_upload_bytes,
            max_duration_s=self.settings.max_duration_s,
            max_channels=self.settings.max_channels,
        )
        info = decoded.info
        timings["decode"] = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        forensic = inspect_audio_file(data, info)
        timings["forensics"] = (time.perf_counter() - t1) * 1000
        evidence = list(forensic.evidence)
        limitations = list(LIMITATIONS)
        clip: ClipScore | None = None
        if run_model and self.detector is not None:
            t2 = time.perf_counter()
            try:
                clip = self.detector.score(decoded.samples, max_windows=self.settings.max_windows)
            except ValueError as exc:
                limitations.insert(0, f"The speech detector was not run: {exc}.")
            timings["detector"] = (time.perf_counter() - t2) * 1000
        elif run_model:
            limitations.insert(0, "The speech detector is not loaded; only file forensics ran.")
        if clip is not None:
            evidence.insert(0, model_evidence(clip.model))
            evidence += timeline_evidence(clip.model, clip.timeline)
        fused = fuse(clip.model if clip else None, evidence)
        timings["total"] = (time.perf_counter() - t0) * 1000
        file_info = AudioFileInfo(
            filename=Path(filename).name or "upload",
            size_bytes=decoded.size_bytes,
            sha256=decoded.sha256,
            format=FORMAT_NAMES.get(info.container, info.container),
            mime_type=mime_type(info.container),
            duration_s=round(info.duration_s, 3),
            sample_rate=info.sample_rate,
            channels=info.channels,
            codec=info.codec,
            container=info.container,
            bit_depth=info.bit_depth,
            bitrate=info.bitrate,
            lossless=info.lossless,
        )
        return AudioAnalysisResult(
            id=uuid.uuid4().hex,
            created_utc=datetime.now(timezone.utc),
            tool_version=__version__,
            file=file_info,
            verdict=fused.verdict,
            verdict_label=fused.verdict_label,
            score=fused.score,
            summary=fused.summary,
            evidence=evidence,
            model=clip.model if clip else None,
            timeline=clip.timeline if clip else [],
            metadata=forensic.metadata,
            timings_ms={k: round(v, 1) for k, v in timings.items()},
            limitations=limitations,
        )


_shared: AudioAnalyzer | None = None
_shared_lock = threading.Lock()


def shared_analyzer(settings: AudioSettings | None = None) -> AudioAnalyzer:
    """Process-wide analyzer with the model loaded on first use."""
    global _shared  # noqa: PLW0603 - one lazily loaded model per process
    with _shared_lock:
        if _shared is None:
            _shared = AudioAnalyzer.from_settings(settings, load_model=True)
        return _shared


def score_waveform(
    samples: np.ndarray, sample_rate: int, analyzer: AudioAnalyzer | None = None
) -> WaveformScore:
    """Score a soundtrack given as raw samples (for the video phase).

    ``samples`` is ``(n,)`` or ``(n, channels)`` float audio at ``sample_rate``.
    Raises :class:`ValueError` when there is less than 0.5 s of sound after
    trimming silence, and :class:`ModelUnavailableError` without weights.
    """
    clip = (analyzer or shared_analyzer()).score_samples(samples, sample_rate)
    return WaveformScore(clip.model.probability_ai, clip)
