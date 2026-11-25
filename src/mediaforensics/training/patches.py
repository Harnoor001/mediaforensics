"""Native-resolution patch features for the edit detector.

Sources (all under ``$MF_DATA_DIR``):

* ``edits/picobanana``  real Open Images photos and their Nano-Banana edits
  (``mediaforensics data edits``). Pairs are split by pair id: 20% test,
  10% validation, 70% train, so a photo and its edit never straddle splits.
* ``raw/openfake-train``  original OpenFake train files (LAION and Pexels
  photos, 70 generators), split 85% train / 15% validation.
* ``raw/openfake-test``  OpenFake test files (ImageNet and DOCCI photos, newer
  generators), used only for evaluation ("outside" data).

Training images get one augmented copy (:func:`random_patch_degrade`, the same
for both classes) and three random patches. Evaluation images get the
production patch grid, and 30% of them also a screenshot and a social-media
version. Features are written in resumable parts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from mediaforensics.augment import EDIT_ROBUSTNESS_VIEWS, random_patch_degrade
from mediaforensics.data.picobanana import is_human, load_manifest
from mediaforensics.detectors.backbone import ClipBackbone
from mediaforensics.imaging import INPUT_SIZE, ensure_min_side, normalize_batch, patch_views, to_rgb

logger = logging.getLogger(__name__)

EDITS_DIR = Path("edits") / "picobanana"
RAW_TRAIN_DIR = Path("raw") / "openfake-train"
RAW_TEST_DIR = Path("raw") / "openfake-test"
TRAIN_PATCHES = 3
ROBUST_FRACTION = 0.3
ROW_FIELDS = ("key", "view", "label", "split", "source", "group", "kind", "human")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def unit(text: str) -> float:
    """Stable pseudo-random number in [0, 1) derived from ``text``."""
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) / 2**32


@dataclass(frozen=True)
class PatchItem:
    path: Path
    label: int  # 1 = AI-edited or AI-generated, 0 = real photo
    split: str  # train / val / test / outside
    source: str  # edits / openfake-train / openfake-test
    group: str  # pair id for edits, file stem otherwise
    kind: str  # edit type or generator
    human: bool

    @property
    def key(self) -> str:
        return f"{self.source}/{self.path.name}"


def _generator_from_name(name: str) -> str:
    parts = name.split("-")
    return "-".join(parts[1:-1]) or parts[0]


def collect_items(data_dir: Path) -> list[PatchItem]:
    items: list[PatchItem] = []
    edits = data_dir / EDITS_DIR
    for rec in load_manifest(edits):
        u = unit("pair:" + rec["id"])
        split = "test" if u < 0.2 else "val" if u < 0.3 else "train"
        human = bool(rec.get("human", is_human(rec["edit_type"])))
        for suffix, label in (("_src.jpg", 0), ("_edit.png", 1)):
            path = edits / f"{rec['id']}{suffix}"
            if path.is_file():
                kind = rec["edit_type"] if label else "open-images-photo"
                items.append(PatchItem(path, label, split, "edits", rec["id"], kind, human))
    for folder, source in ((RAW_TRAIN_DIR, "openfake-train"), (RAW_TEST_DIR, "openfake-test")):
        root = data_dir / folder
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = 1 if path.name.startswith("ai-") else 0
            if source == "openfake-test":
                split = "outside"
            else:
                split = "val" if unit("raw:" + path.name) < 0.15 else "train"
            kind = _generator_from_name(path.stem)
            items.append(PatchItem(path, label, split, source, path.stem, kind, False))
    return items


def item_views(
    img: Image.Image, item: PatchItem, max_side: int, max_per_side: int
) -> list[tuple[str, list[Image.Image]]]:
    if item.split == "train":
        rng = np.random.default_rng(int(unit("aug:" + item.key) * 2**32))
        view = ensure_min_side(random_patch_degrade(img, rng))
        crops = []
        for _ in range(TRAIN_PATCHES):
            x = int(rng.integers(0, view.width - INPUT_SIZE + 1))
            y = int(rng.integers(0, view.height - INPUT_SIZE + 1))
            crops.append(view.crop((x, y, x + INPUT_SIZE, y + INPUT_SIZE)))
        return [("train", crops)]
    views = [("clean", patch_views(img, max_side=max_side, max_per_side=max_per_side)[2])]
    if unit("robust:" + item.key) < ROBUST_FRACTION:
        for name, fn in EDIT_ROBUSTNESS_VIEWS.items():
            views.append(
                (name, patch_views(fn(img), max_side=max_side, max_per_side=max_per_side)[2])
            )
    return views


def _prepare(
    item: PatchItem, max_side: int, max_per_side: int
) -> tuple[PatchItem, list[tuple[str, list[Image.Image]]]] | None:
    try:
        with Image.open(item.path) as raw:
            img = to_rgb(raw)
    except Exception as exc:
        logger.warning("skipping %s: %s", item.path.name, exc)
        return None
    return item, item_views(img, item, max_side, max_per_side)


def _done_keys(out_dir: Path) -> set[str]:
    done: set[str] = set()
    for part in sorted(out_dir.glob("part-*.npz")):
        with np.load(part) as z:
            done.update(str(k) for k in z["key"])
    return done


def extract_patch_features(
    data_dir: Path,
    out_dir: Path,
    backbone: ClipBackbone,
    max_side: int = 1536,
    max_per_side: int = 3,
    workers: int = 6,
    part_size: int = 200,
    batch_size: int = 16,
) -> Path:
    """Extract features for every item not yet in ``out_dir`` (resumable)."""
    Image.MAX_IMAGE_PIXELS = 150_000_000  # trusted dataset files, some 50 MP photos
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runtime.json").write_text(
        json.dumps(
            {
                "backbone": backbone.model_id,
                "layers": list(backbone.layers),
                "runtime": backbone.runtime,
                "max_side": max_side,
                "max_per_side": max_per_side,
            }
        ),
        encoding="utf-8",
    )
    items = collect_items(data_dir)
    done = _done_keys(out_dir)
    todo = [it for it in items if it.key not in done]
    logger.info("%d items, %d already extracted, %d to do", len(items), len(done), len(todo))
    next_part = len(list(out_dir.glob("part-*.npz")))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(todo), part_size):
            chunk = todo[start : start + part_size]
            rows: dict[str, list[object]] = {k: [] for k in ROW_FIELDS}
            crops: list[Image.Image] = []
            for prepared in pool.map(lambda it: _prepare(it, max_side, max_per_side), chunk):
                if prepared is None:
                    continue
                item, views = prepared
                for view, view_crops in views:
                    for crop in view_crops:
                        crops.append(crop)
                        for name, value in zip(
                            ROW_FIELDS,
                            (item.key, view, item.label, item.split, item.source, item.group,
                             item.kind, item.human),
                            strict=True,
                        ):  # fmt: skip
                            rows[name].append(value)
            feats = np.concatenate(
                [
                    backbone.features(normalize_batch(crops[i : i + 128]), batch_size=batch_size)
                    for i in range(0, len(crops), 128)
                ]
            ).astype(np.float16)
            part = out_dir / f"part-{next_part:05d}.npz"
            tmp = part.with_suffix(".tmp.npz")
            arrays = {"features": feats, **{k: np.array(v) for k, v in rows.items()}}
            np.savez(tmp, **arrays)  # type: ignore[arg-type]
            tmp.replace(part)
            next_part += 1
            n_done = min(start + part_size, len(todo))
            rate = n_done / max(time.time() - t0, 1e-6)
            logger.info(
                "%d/%d images (%.1f/s, about %.0f min left)",
                n_done, len(todo), rate, (len(todo) - n_done) / max(rate, 1e-6) / 60,
            )  # fmt: skip
    return out_dir


@dataclass
class PatchFeatures:
    features: np.ndarray  # (N, D) float16, one row per patch
    key: np.ndarray
    view: np.ndarray
    label: np.ndarray
    split: np.ndarray
    source: np.ndarray
    group: np.ndarray
    kind: np.ndarray
    human: np.ndarray

    def __len__(self) -> int:
        return len(self.key)


def load_patch_features(out_dir: Path) -> PatchFeatures:
    parts = sorted(out_dir.glob("part-*.npz"))
    if not parts:
        raise FileNotFoundError(
            f"no patch features in {out_dir}; run 'mediaforensics data edit-features'"
        )
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("features", *ROW_FIELDS)}
    for part in parts:
        with np.load(part) as z:
            for k, values in cols.items():
                values.append(z[k])
    return PatchFeatures(**{k: np.concatenate(v) for k, v in cols.items()})


@dataclass
class ImageScores:
    key: np.ndarray
    score: np.ndarray  # mean patch logit (raw) or probability, per image
    label: np.ndarray
    source: np.ndarray
    kind: np.ndarray
    human: np.ndarray
    group: np.ndarray


def image_scores(pf: PatchFeatures, patch_logits: np.ndarray, mask: np.ndarray) -> ImageScores:
    """Average patch logits per image within ``mask``."""
    idx = np.flatnonzero(mask)
    keys, inverse = np.unique(pf.key[idx], return_inverse=True)
    sums = np.bincount(inverse, weights=patch_logits[idx], minlength=len(keys))
    counts = np.bincount(inverse, minlength=len(keys))
    first = np.zeros(len(keys), dtype=np.int64)
    first[inverse[::-1]] = idx[::-1]
    return ImageScores(
        key=keys,
        score=sums / np.maximum(counts, 1),
        label=pf.label[first],
        source=pf.source[first],
        kind=pf.kind[first],
        human=pf.human[first],
        group=pf.group[first],
    )
