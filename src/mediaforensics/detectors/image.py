"""AI-generated image detector: frozen CLIP features plus a calibrated linear probe."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from mediaforensics.config import Settings
from mediaforensics.detectors.backbone import ClipBackbone
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.imaging import INPUT_SIZE, crop_views, normalize_batch


@dataclass
class Detection:
    probability: float  # calibrated P(AI-generated)
    logit: float  # raw probe logit, averaged over crops
    calibrated_logit: float
    crops: int
    heatmap: np.ndarray | None  # relevance over the resized frame, values in [0, 1]
    elapsed_ms: float


class Detector(Protocol):
    """Anything that scores an RGB image. The analyzer depends only on this."""

    name: str
    version: str
    backbone_id: str
    runtime: str
    probe: LinearProbe

    def predict(self, rgb: Image.Image, explain: bool = False) -> Detection: ...


def stitch_maps(
    maps: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    size: tuple[int, int],
) -> np.ndarray:
    """Place per-crop patch maps onto the resized frame and normalise to [0, 1]."""
    width, height = size
    canvas = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)
    for cam, (left, top, right, bottom) in zip(maps, boxes, strict=True):
        up = Image.fromarray(cam.astype(np.float32), mode="F").resize(
            (right - left, bottom - top), Image.Resampling.BILINEAR
        )
        canvas[top:bottom, left:right] += np.asarray(up, dtype=np.float32)
        counts[top:bottom, left:right] += 1.0
    canvas /= np.maximum(counts, 1.0)
    hi = float(np.percentile(canvas, 99.5))
    if hi <= 0:
        return np.zeros_like(canvas)
    return np.asarray(np.clip(canvas / hi, 0.0, 1.0), dtype=np.float32)


class ClipProbeDetector:
    name = "clip-probe"

    def __init__(self, probe: LinearProbe, backbone: ClipBackbone, max_crops: int = 3) -> None:
        if backbone.feature_dim != probe.config.feature_dim:
            raise ValueError(
                f"backbone gives {backbone.feature_dim} features, probe expects "
                f"{probe.config.feature_dim}"
            )
        self.probe = probe
        self.backbone = backbone
        self.max_crops = max_crops
        self.version = probe.config.version
        self.backbone_id = probe.config.backbone
        self.runtime = backbone.runtime
        self._score_fn = probe.torch_logit()

    @classmethod
    def from_settings(cls, settings: Settings) -> ClipProbeDetector:
        probe = LinearProbe.load(settings.weights_dir)
        backbone = ClipBackbone(
            model_id=probe.config.backbone,
            layers=probe.config.layers,
            device=settings.device,
            num_threads=settings.num_threads,
            runtime=settings.runtime,
        )
        return cls(probe, backbone, max_crops=settings.max_crops)

    def predict(self, rgb: Image.Image, explain: bool = False) -> Detection:
        start = time.perf_counter()
        resized, boxes, crops = crop_views(rgb, max_crops=self.max_crops, size=INPUT_SIZE)
        batch = normalize_batch(crops)
        # Averaging logits over crops equals scoring the averaged features,
        # because the probe is linear; training-time evaluation does the same.
        logits = self.probe.decision(self.backbone.features(batch))
        logit = float(np.mean(logits))
        heatmap = None
        if explain:
            maps, _ = self.backbone.relevance_maps(batch, self._score_fn)
            heatmap = stitch_maps(maps, boxes, resized.size)
        return Detection(
            probability=float(self.probe.calibrate(logit)),
            logit=logit,
            calibrated_logit=self.probe.calibrated_logit(logit),
            crops=len(crops),
            heatmap=heatmap,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
