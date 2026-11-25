"""Pixel-level detector for AI edits and re-renders of real photos.

The content detector (:mod:`mediaforensics.detectors.image`) shrinks the whole
image to 224 px. That keeps what the scene looks like and catches images whose
content was invented by a generator, but it averages away pixel-level texture.
Photo editors such as Gemini ("Nano Banana") or ChatGPT take a real photo and
re-render every pixel while keeping the scene, so the content still looks
real and the content detector misses them.

This detector cuts 224 px patches at the image's own resolution (the long side
is only capped, at 1536 px by default), encodes each with the same frozen CLIP
backbone, and scores it with a linear probe trained on real photos paired with
AI edits of the same photos. The image score is the calibrated mean patch logit;
the per-patch scores give a coarse map of which regions look AI-rendered.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from mediaforensics.detectors.backbone import ClipBackbone
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.imaging import INPUT_SIZE, normalize_batch, patch_views

DEFAULT_MAX_SIDE = 1536
DEFAULT_MAX_PER_SIDE = 3


@dataclass
class EditDetection:
    probability: float  # calibrated P(AI-rendered pixels)
    logit: float  # mean raw patch logit
    patches: int
    patch_probabilities: list[float]
    boxes: list[tuple[int, int, int, int]]
    frame_size: tuple[int, int]  # size of the (capped) image the boxes refer to
    heatmap: np.ndarray | None  # per-region patch score in [0, 1]
    elapsed_ms: float


def patch_map(
    probabilities: list[float] | np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    frame_size: tuple[int, int],
    cell: int = 8,
) -> np.ndarray:
    """Spread patch scores over the frame with Gaussian weights around patch centres.

    Patches do not tile the whole frame, so each region takes a distance-weighted
    average of nearby patch scores. The values stay probabilities (no rescaling),
    so a uniformly low map means "nothing found anywhere".
    """
    width, height = frame_size
    gw, gh = max(1, math.ceil(width / cell)), max(1, math.ceil(height / cell))
    ys, xs = np.mgrid[0:gh, 0:gw].astype(np.float32)
    centres = np.array(
        [
            ((left + right) / 2 / cell, (top + bottom) / 2 / cell)
            for left, top, right, bottom in boxes
        ],
        dtype=np.float32,
    )
    if len(centres) > 1:
        d = np.sqrt(((centres[:, None, :] - centres[None, :, :]) ** 2).sum(-1))
        spacing = float(np.min(d[d > 0])) if np.any(d > 0) else INPUT_SIZE / cell
    else:
        spacing = INPUT_SIZE / cell
    sigma = max(INPUT_SIZE / cell / 2, spacing / 2)
    probs = np.asarray(probabilities, dtype=np.float32)
    num = np.zeros((gh, gw), dtype=np.float32)
    den = np.zeros((gh, gw), dtype=np.float32)
    for (cx, cy), p in zip(centres, probs, strict=True):
        w = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2))
        num += w * p
        den += w
    return np.asarray(np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0), dtype=np.float32)


class PatchProbeDetector:
    name = "clip-patch-probe"

    def __init__(self, probe: LinearProbe, backbone: ClipBackbone) -> None:
        cfg = probe.config
        if cfg.input != "native-patches":
            raise ValueError(f"probe input is {cfg.input!r}, expected 'native-patches'")
        if backbone.feature_dim != cfg.feature_dim:
            raise ValueError(
                f"backbone gives {backbone.feature_dim} features, probe expects {cfg.feature_dim}"
            )
        self.probe = probe
        self.backbone = backbone
        self.max_side = cfg.max_side or DEFAULT_MAX_SIDE
        self.max_per_side = cfg.max_per_side or DEFAULT_MAX_PER_SIDE
        self.version = cfg.version
        self.backbone_id = cfg.backbone
        self.runtime = backbone.runtime

    def predict(self, rgb: Image.Image, explain: bool = False) -> EditDetection:
        start = time.perf_counter()
        frame, boxes, crops = patch_views(
            rgb, max_side=self.max_side, max_per_side=self.max_per_side
        )
        logits = self.probe.decision(self.backbone.features(normalize_batch(crops)))
        logit = float(np.mean(logits))
        patch_probs = [float(p) for p in self.probe.calibrate(logits)]
        heatmap = patch_map(patch_probs, boxes, frame.size) if explain else None
        return EditDetection(
            probability=float(self.probe.calibrate(logit)),
            logit=logit,
            patches=len(crops),
            patch_probabilities=patch_probs,
            boxes=boxes,
            frame_size=frame.size,
            heatmap=heatmap,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
