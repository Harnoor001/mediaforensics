"""Render relevance heatmaps as image overlays."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

# Control points of a perceptually ordered dark-blue -> teal -> yellow -> red ramp.
_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
_COLORS = np.array(
    [[13, 8, 135], [0, 122, 153], [86, 190, 110], [250, 205, 60], [220, 40, 30]],
    dtype=np.float32,
)


def colorize(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB uint8."""
    v = np.clip(values, 0.0, 1.0)
    channels = [np.interp(v, _STOPS, _COLORS[:, c]) for c in range(3)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def overlay(image: Image.Image, heatmap: np.ndarray, max_side: int = 768) -> Image.Image:
    """Blend the heatmap over the image; stronger relevance is more opaque."""
    img = image.convert("RGB")
    scale = min(1.0, max_side / max(img.size))
    if scale < 1.0:
        img = img.resize(
            (round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS
        )
    heat = Image.fromarray(heatmap.astype(np.float32), mode="F").resize(
        img.size, Image.Resampling.BILINEAR
    )
    h = np.clip(np.asarray(heat, dtype=np.float32), 0.0, 1.0)
    base = np.asarray(img, dtype=np.float32)
    color = colorize(h).astype(np.float32)
    alpha = (0.15 + 0.6 * h)[..., None]
    dimmed = base * 0.75
    out = dimmed * (1 - alpha) + color * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def to_data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, optimize=True)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def from_data_uri(uri: str) -> Image.Image:
    _, b64 = uri.split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    img.load()
    return img
