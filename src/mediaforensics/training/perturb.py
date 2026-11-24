"""Image degradations for robustness testing.

Real-world files are recompressed and resized by every platform they pass through, and a
detector that only works on pristine files is not useful. Specs are comma-separated and
applied in order, e.g. ``resize:0.5,jpeg:75``.

* ``none``
* ``jpeg:<quality>``: re-encode as JPEG
* ``resize:<factor>``: scale both sides (bicubic)
* ``blur:<radius>``: Gaussian blur
* ``social``: shrink the longest side to 1080 px, then JPEG 75 (a rough stand-in for
  messaging and social apps; their exact pipelines differ and change)
"""

from __future__ import annotations

import io
from collections.abc import Callable

from PIL import Image, ImageFilter

Perturbation = Callable[[Image.Image], Image.Image]


def _jpeg(quality: int) -> Perturbation:
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be 1-100")

    def apply(img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf)
        out.load()
        return out

    return apply


def _resize(factor: float) -> Perturbation:
    if not 0 < factor <= 4:
        raise ValueError("resize factor must be in (0, 4]")

    def apply(img: Image.Image) -> Image.Image:
        size = (max(1, round(img.width * factor)), max(1, round(img.height * factor)))
        return img.resize(size, Image.Resampling.BICUBIC)

    return apply


def _blur(radius: float) -> Perturbation:
    def apply(img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(radius))

    return apply


def _social(img: Image.Image) -> Image.Image:
    longest = max(img.size)
    if longest > 1080:
        img = _resize(1080 / longest)(img)
    return _jpeg(75)(img)


def parse_perturbation(spec: str | None) -> Perturbation | None:
    if not spec or spec.strip().lower() == "none":
        return None
    steps: list[Perturbation] = []
    for part in spec.split(","):
        name, _, arg = part.strip().partition(":")
        name = name.lower()
        if name == "jpeg":
            steps.append(_jpeg(int(arg)))
        elif name == "resize":
            steps.append(_resize(float(arg)))
        elif name == "blur":
            steps.append(_blur(float(arg)))
        elif name == "social":
            steps.append(_social)
        else:
            raise ValueError(f"unknown perturbation '{part}'")

    def apply(img: Image.Image) -> Image.Image:
        for step in steps:
            img = step(img)
        return img

    return apply
