"""Image degradations for training augmentation and robustness evaluation.

Real photos in web datasets are almost always small JPEGs, while generator
outputs are often large PNGs. Without countermeasures a detector can learn
"lossless and large means fake". Training therefore re-encodes and rescales
both classes at random, and evaluation reports scores after the kind of
recompression social platforms apply.
"""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def limit_long_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def random_degrade(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Training augmentation applied identically to real and generated images."""
    short = min(img.size)
    if short > 256 and rng.random() < 0.7:
        target = rng.uniform(256, min(short, 1024))
        scale = target / short
        method = (Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BILINEAR)[
            int(rng.integers(0, 3))
        ]
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))), method
        )
    if rng.random() < 0.1:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 1.0))))
    if rng.random() < 0.9:
        img = jpeg(img, int(rng.integers(65, 101)))
    return img


_RESAMPLERS = (Image.Resampling.BICUBIC, Image.Resampling.BILINEAR, Image.Resampling.LANCZOS)


def random_patch_degrade(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Edit-detector augmentation, identical for real and AI images.

    Caps the long side at a random 1024-2048 px, then (p=0.6) rescales by
    0.5-1.0 with a random filter and (p=0.7) re-encodes as JPEG q60-100. The
    remaining 30% stay lossless, like screenshots.
    """
    w, h = img.size
    cap = int(rng.integers(1024, 2049))
    if max(w, h) > cap:
        s = cap / max(w, h)
        img = img.resize(
            (max(1, round(w * s)), max(1, round(h * s))), _RESAMPLERS[int(rng.integers(0, 3))]
        )
    if rng.random() < 0.6:
        f = float(rng.uniform(0.5, 1.0))
        img = img.resize(
            (max(1, round(img.width * f)), max(1, round(img.height * f))),
            _RESAMPLERS[int(rng.integers(0, 3))],
        )
    if rng.random() < 0.7:
        img = jpeg(img, int(rng.integers(60, 101)))
    return img


def screenshot(img: Image.Image, factor: float = 0.62) -> Image.Image:
    """A screen capture of a scaled-down view: bilinear resample, trimmed edges, lossless."""
    w, h = img.size
    r = img.resize(
        (max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.BILINEAR
    )
    m = round(min(r.size) * 0.02)
    return r.crop((m, m, r.width - m, r.height - m)).convert("RGB")


def social_media(img: Image.Image) -> Image.Image:
    """Roughly what a messaging or social app does: cap at 1080 px, JPEG q80."""
    return jpeg(limit_long_side(img, 1080), 80)


def heavy(img: Image.Image) -> Image.Image:
    """Aggressive recompression: cap at 512 px, JPEG q60."""
    return jpeg(limit_long_side(img, 512), 60)


ROBUSTNESS_VIEWS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "social": social_media,
    "heavy": heavy,
}

EDIT_ROBUSTNESS_VIEWS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "screenshot": screenshot,
    "social": social_media,
}
