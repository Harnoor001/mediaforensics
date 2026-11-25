"""Turn sampled video frames into backbone inputs, identically in training and inference.

Every frame of a clip is cropped the same way: black bars common to all
sampled frames are trimmed, the short side is resized to 224 px and one
centred 224 px square is cut. A centred crop also leaves out the corners,
where generator watermarks usually sit, so the detector cannot key on them.

Training applies the image detector's augmentation (random downscale, blur,
JPEG re-encode, random crop position) with the *same* random draw for every
frame of a clip, the way a re-encode or a reframing affects a whole video.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from mediaforensics.augment import random_degrade
from mediaforensics.imaging import INPUT_SIZE, normalize_batch, resize_short_side
from mediaforensics.video.ingest import letterbox_box

N_MODEL_FRAMES = 16


def center_crop(img: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    resized = resize_short_side(img, size)
    w, h = resized.size
    left, top = (w - size) // 2, (h - size) // 2
    return resized.crop((left, top, left + size, top + size))


def offset_crop(img: Image.Image, fx: float, fy: float, size: int = INPUT_SIZE) -> Image.Image:
    """Crop at a relative position (0 = left/top, 1 = right/bottom) of the resized frame."""
    resized = resize_short_side(img, size)
    w, h = resized.size
    left, top = round(fx * (w - size)), round(fy * (h - size))
    return resized.crop((left, top, left + size, top + size))


def trim_letterbox(frames: Sequence[Image.Image]) -> list[Image.Image]:
    if not frames:
        return []
    box = letterbox_box(list(frames))
    if box == (0, 0, *frames[0].size):
        return list(frames)
    return [f.crop(box) for f in frames]


def model_crops(frames: Sequence[Image.Image]) -> list[Image.Image]:
    """Inference preprocessing: trim bars, then one centred 224 px crop per frame."""
    return [center_crop(f) for f in trim_letterbox(frames)]


def augmented_crops(frames: Sequence[Image.Image], seed: int) -> list[Image.Image]:
    """Training preprocessing: one random degradation and crop position per clip."""
    trimmed = trim_letterbox(frames)
    rng = np.random.default_rng(seed)
    fx, fy = float(rng.random()), float(rng.random())
    degrade_seed = int(rng.integers(0, 2**31))
    out = []
    for frame in trimmed:
        # Re-seeding per frame gives every frame the same scale, blur and quality.
        degraded = random_degrade(frame, np.random.default_rng(degrade_seed))
        out.append(offset_crop(degraded, fx, fy))
    return out


def to_batch(crops: Sequence[Image.Image]) -> np.ndarray:
    return normalize_batch(crops)


def model_indices(n_total: int, n_model: int = N_MODEL_FRAMES) -> list[int]:
    """Indices of ``n_model`` evenly spread frames among ``n_total`` sampled ones."""
    if n_total <= n_model:
        return list(range(n_total))
    return [min(n_total - 1, int((i + 0.5) * n_total / n_model)) for i in range(n_model)]
