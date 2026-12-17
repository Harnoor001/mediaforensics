"""Synthetic-speech detector: frozen speech encoder + calibrated linear probe.

A clip is trimmed of leading and trailing silence and cut into 4 s windows
(2 s hop). Each window gets a raw probe logit; the clip logit is the mean over
windows that contain speech, and Platt scaling (fitted on clip-level
validation scores) turns it into a probability. Window probabilities on the
timeline use the same mapping, so they are comparable with the clip score but
noisier.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mediaforensics.audio import SAMPLE_RATE
from mediaforensics.audio.preprocess import (
    HOP_SAMPLES,
    WINDOW_SAMPLES,
    Window,
    clip_weights,
    make_windows,
    trim_silence,
)
from mediaforensics.audio.schemas import AudioModelScore, WindowScore
from mediaforensics.detectors.probe import LinearProbe

if TYPE_CHECKING:
    from mediaforensics.audio.backbone import SpeechBackbone

logger = logging.getLogger(__name__)

SPEC_FILE = "audio.json"
POOLINGS = ("mean+std", "mean", "std")


@dataclass
class FeatureSpec:
    """How audio becomes probe features; saved next to the probe as ``audio.json``."""

    backbone: str
    layers: list[int]
    pooling: str = "mean+std"
    window_s: float = WINDOW_SAMPLES / SAMPLE_RATE
    hop_s: float = HOP_SAMPLES / SAMPLE_RATE
    sample_rate: int = SAMPLE_RATE
    trim_silence: bool = True
    notes: dict[str, Any] = field(default_factory=dict)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / SPEC_FILE).write_text(json.dumps(asdict(self), indent=2) + "\n", "utf-8")

    @classmethod
    def load(cls, directory: Path) -> FeatureSpec:
        raw = json.loads((directory / SPEC_FILE).read_text(encoding="utf-8"))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in known})


def flatten(pooled: np.ndarray, pooling: str) -> np.ndarray:
    """``(N, L, 2, D)`` pooled statistics -> ``(N, features)`` in [layer][stat][dim] order."""
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}")
    x = np.asarray(pooled, dtype=np.float32)
    if pooling == "mean":
        x = x[:, :, :1]
    elif pooling == "std":
        x = x[:, :, 1:]
    return x.reshape(len(x), -1)


@dataclass
class ClipScore:
    model: AudioModelScore
    timeline: list[WindowScore]


class SpeechDetector:
    name = "speech-probe"

    def __init__(self, backbone: SpeechBackbone, probe: LinearProbe, spec: FeatureSpec) -> None:
        if list(backbone.layers) != list(spec.layers):
            raise ValueError("backbone layers do not match the feature spec")
        self.backbone = backbone
        self.probe = probe
        self.spec = spec

    @property
    def runtime(self) -> str:
        return self.backbone.runtime

    @classmethod
    def load(
        cls,
        weights_dir: Path,
        device: str = "auto",
        runtime: str = "auto",
        num_threads: int = 0,
        cache_dir: Path | None = None,
        batch_size: int = 8,
    ) -> SpeechDetector:
        from mediaforensics.audio.backbone import SpeechBackbone

        probe = LinearProbe.load(weights_dir)
        spec = FeatureSpec.load(weights_dir)
        backbone = SpeechBackbone(
            spec.backbone,
            layers=spec.layers,
            device=device,
            runtime=runtime,
            num_threads=num_threads,
            cache_dir=cache_dir,
            batch_size=batch_size,
        )
        return cls(backbone, probe, spec)

    def window_logits(self, windows: list[np.ndarray]) -> np.ndarray:
        """Raw (uncalibrated) probe logits, one per window."""
        if not windows:
            return np.zeros(0)
        pooled = self.backbone.features(windows)
        if not np.isfinite(pooled).all():
            logger.warning("non-finite encoder features; replacing them with zeros")
            pooled = np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
        return self.probe.decision(flatten(pooled, self.spec.pooling))

    def score(self, samples: np.ndarray, max_windows: int = 150) -> ClipScore:
        """Score 16 kHz mono samples. Raises ValueError if there is too little audio."""
        x = np.asarray(samples, dtype=np.float32)
        total = len(x) / SAMPLE_RATE
        if self.spec.trim_silence:
            x, trim = trim_silence(x)
            lead, trail, thr = trim.lead_s, trim.trail_s, trim.threshold_db
        else:  # pragma: no cover - every shipped spec trims
            lead = trail = 0.0
            from mediaforensics.audio.preprocess import activity_threshold, frame_db

            thr = activity_threshold(frame_db(x))
        hop = int(self.spec.hop_s * SAMPLE_RATE)
        windows: list[Window] = make_windows(x, thr, lead, hop=hop, max_windows=max_windows)
        if not windows:
            raise ValueError("too little audio to analyse (under 0.5 s after trimming silence)")
        raw = self.window_logits([w.samples for w in windows])
        weights = clip_weights(windows)
        clip_raw = float(np.average(raw, weights=weights))
        cfg = self.probe.config
        cal = [self.probe.calibrated_logit(float(z)) for z in raw]
        probs = [float(p) for p in self.probe.calibrate(raw)]
        p_clip = float(self.probe.calibrate(clip_raw))
        timeline = [
            WindowScore(
                start_s=round(w.start_s, 3),
                end_s=round(min(w.end_s, total), 3),
                probability_ai=p,
                logit=round(z, 4),
                speech_ratio=round(w.speech_ratio, 3),
                used=bool(u),
            )
            for w, p, z, u in zip(windows, probs, cal, weights, strict=True)
        ]
        model = AudioModelScore(
            name=self.name,
            version=cfg.version,
            backbone=cfg.backbone,
            runtime=self.runtime,
            probability_ai=p_clip,
            logit=self.probe.calibrated_logit(clip_raw),
            threshold=cfg.threshold,
            band_low=cfg.band_low,
            band_high=cfg.band_high,
            windows=len(windows),
            windows_used=int(weights.sum()),
            max_window_probability=max(probs),
            analysed_s=round(len(x) / SAMPLE_RATE, 3),
            trimmed_lead_s=round(lead, 3),
            trimmed_trail_s=round(trail, 3),
        )
        return ClipScore(model, timeline)
