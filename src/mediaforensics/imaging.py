"""Image decoding and the preprocessing shared by training and inference.

Training and inference must see pixels prepared the same way, so every code
path that feeds the backbone goes through :func:`to_rgb` and :func:`crop_views`.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageOps

INPUT_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
# Aspect ratios up to this value are covered well enough by one centre crop.
SINGLE_CROP_MAX_ASPECT = 1.15


def decode(data: bytes) -> Image.Image:
    """Decode bytes into a PIL image (first frame for animations)."""
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def _high_bit_depth_to_l(img: Image.Image) -> Image.Image:
    """Map 16-bit, 32-bit integer and float greyscale to 8-bit.

    PIL's ``convert("RGB")`` clips these modes at 255, which turns a normal 16-bit
    photo almost entirely white.
    """
    arr = np.asarray(img, dtype=np.float64)
    if img.mode == "F" and arr.size and float(np.nanmax(arr)) <= 1.0:
        arr = arr * 255.0
    elif img.mode.startswith("I;16") or (arr.size and float(np.nanmax(arr)) > 255.0):
        arr = arr / 257.0
    return Image.fromarray(np.clip(np.nan_to_num(arr), 0, 255).astype(np.uint8), mode="L")


def to_rgb(img: Image.Image, *, apply_orientation: bool = True) -> Image.Image:
    """Return an RGB copy, compositing any transparency onto white."""
    if apply_orientation:
        img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I") or img.mode == "F":
        img = _high_bit_depth_to_l(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img.copy()


def resize_short_side(img: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    """Resize so the shorter side equals ``size`` (bicubic, like CLIP)."""
    w, h = img.size
    scale = size / min(w, h)
    new_w = max(size, round(w * scale))
    new_h = max(size, round(h * scale))
    if (new_w, new_h) == (w, h):
        return img
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def crop_offsets(length: int, size: int, n: int) -> list[int]:
    """Evenly spaced crop starts that cover ``length`` with ``n`` crops."""
    if n <= 1 or length <= size:
        return [max(0, (length - size) // 2)]
    span = length - size
    return [round(i * span / (n - 1)) for i in range(n)]


def num_crops(width: int, height: int, max_crops: int) -> int:
    aspect = max(width, height) / min(width, height)
    if aspect <= SINGLE_CROP_MAX_ASPECT:
        return 1
    return int(min(max_crops, max(2, math.ceil(aspect))))


def crop_boxes(width: int, height: int, size: int, n: int) -> list[tuple[int, int, int, int]]:
    """Crop boxes (left, top, right, bottom) along the long side of a resized image."""
    if width >= height:
        return [(x, 0, x + size, size) for x in crop_offsets(width, size, n)]
    return [(0, y, size, y + size) for y in crop_offsets(height, size, n)]


def crop_views(
    img: Image.Image, *, max_crops: int = 3, size: int = INPUT_SIZE
) -> tuple[Image.Image, list[tuple[int, int, int, int]], list[Image.Image]]:
    """Resize ``img`` and cut square crops that together cover the whole frame.

    Returns the resized image, the crop boxes in its coordinates, and the crops.
    """
    resized = resize_short_side(img, size)
    n = num_crops(*resized.size, max_crops=max_crops)
    boxes = crop_boxes(*resized.size, size=size, n=n)
    return resized, boxes, [resized.crop(b) for b in boxes]


def random_crop_view(
    img: Image.Image, rng: np.random.Generator, size: int = INPUT_SIZE
) -> Image.Image:
    """One crop at a random position along the long side (training augmentation)."""
    resized = resize_short_side(img, size)
    w, h = resized.size
    x = int(rng.integers(0, w - size + 1)) if w > size else 0
    y = int(rng.integers(0, h - size + 1)) if h > size else 0
    return resized.crop((x, y, x + size, y + size))


def cap_long_side(
    img: Image.Image,
    max_side: int,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Image.Image:
    """Downscale so the longer side is at most ``max_side``; never upscale."""
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample)


def ensure_min_side(img: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    """Upscale tiny images so at least one full patch fits."""
    if min(img.size) >= size:
        return img
    w, h = img.size
    scale = size / min(w, h)
    return img.resize(
        (max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.BICUBIC
    )


def patch_grid(width: int, height: int, max_per_side: int, spacing: int = 512) -> tuple[int, int]:
    """Rows and columns of native-resolution patches: about one per ``spacing`` px."""
    cols = int(min(max_per_side, max(2, math.ceil(width / spacing))))
    rows = int(min(max_per_side, max(2, math.ceil(height / spacing))))
    return rows, cols


def patch_boxes(
    width: int, height: int, rows: int, cols: int, size: int = INPUT_SIZE
) -> list[tuple[int, int, int, int]]:
    """Evenly spaced ``size`` x ``size`` boxes from edge to edge, row by row."""
    xs = crop_offsets(width, size, cols)
    ys = crop_offsets(height, size, rows)
    return [(x, y, x + size, y + size) for y in ys for x in xs]


def patch_views(
    img: Image.Image, *, max_side: int, max_per_side: int, size: int = INPUT_SIZE
) -> tuple[Image.Image, list[tuple[int, int, int, int]], list[Image.Image]]:
    """Native-resolution patches for the edit detector.

    Unlike :func:`crop_views` the image is not resized to 224 px (only capped
    at ``max_side``), so pixel-level traces of AI rendering survive.
    """
    base = ensure_min_side(cap_long_side(img, max_side), size)
    rows, cols = patch_grid(base.width, base.height, max_per_side)
    boxes = patch_boxes(base.width, base.height, rows, cols, size)
    # dict.fromkeys drops duplicate boxes on images only slightly larger than a patch
    boxes = list(dict.fromkeys(boxes))
    return base, boxes, [base.crop(b) for b in boxes]


def normalize_batch(crops: Sequence[Image.Image]) -> np.ndarray:
    """Stack crops into an NCHW float32 array with CLIP normalisation."""
    arr = np.stack([np.asarray(c, dtype=np.float32) for c in crops]) / 255.0
    arr = (arr - CLIP_MEAN) / CLIP_STD
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
