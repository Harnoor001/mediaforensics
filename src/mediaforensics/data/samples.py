"""Download a handful of OpenFake test images to try the app with."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from PIL import Image

from mediaforensics.data.openfake import hub_filesystem, iter_row_groups, plan_split

EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif"}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")[:40] or "unknown"


def download_samples(
    out_dir: Path, per_class: int = 6, split: str = "test", seed: int = 0, fs: Any = None
) -> list[Path]:
    """Save ``per_class`` real and AI-generated images, preferring distinct sources."""
    fs = fs or hub_filesystem()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = plan_split(split, per_class * 25, seed=seed, fs=fs)
    saved: list[Path] = []
    counts = {0: 0, 1: 0}
    used_sources: set[str] = set()
    for _, samples in iter_row_groups(refs, fs=fs, workers=2):
        for sample in samples:
            if counts[sample.label] >= per_class:
                continue
            if sample.generator in used_sources and sample.label == 1:
                continue
            try:
                img = Image.open(io.BytesIO(sample.image))
                fmt = img.format or "PNG"
            except Exception:
                continue
            kind = "ai" if sample.label == 1 else "real"
            name = f"{kind}-{_slug(sample.generator)}-{counts[sample.label] + 1:02d}"
            path = out_dir / f"{name}.{EXTENSIONS.get(fmt, 'img')}"
            path.write_bytes(sample.image)
            saved.append(path)
            counts[sample.label] += 1
            used_sources.add(sample.generator)
        if all(c >= per_class for c in counts.values()):
            break
    return saved


def download_raw(
    out_dir: Path,
    per_class: int,
    split: str = "train",
    seed: int = 21,
    min_side: int = 256,
    fs: Any = None,
) -> dict[str, int]:
    """Save raw OpenFake images (``real-*`` / ``ai-*``) until each class has ``per_class``.

    The edit detector cuts native-resolution patches, so it needs the original
    files rather than cached features. Re-running tops the folder up.
    """
    fs = fs or hub_filesystem()
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        0: sum(1 for p in out_dir.glob("real-*")),
        1: sum(1 for p in out_dir.glob("ai-*")),
    }
    if all(c >= per_class for c in counts.values()):
        return {"real": counts[0], "ai": counts[1]}
    refs = plan_split(split, per_class * 3, seed=seed, fs=fs)
    for _, samples in iter_row_groups(refs, fs=fs, workers=4):
        for sample in samples:
            if counts[sample.label] >= per_class:
                continue
            try:
                with Image.open(io.BytesIO(sample.image)) as img:
                    fmt = img.format or "PNG"
                    if min(img.size) < min_side:
                        continue
            except Exception:
                continue
            kind = "ai" if sample.label == 1 else "real"
            name = f"{kind}-{_slug(sample.generator)}-{_slug(sample.row_id)}"
            path = out_dir / f"{name}.{EXTENSIONS.get(fmt, 'img')}"
            if path.exists():
                continue
            path.write_bytes(sample.image)
            counts[sample.label] += 1
        if all(c >= per_class for c in counts.values()):
            break
    return {"real": counts[0], "ai": counts[1]}
