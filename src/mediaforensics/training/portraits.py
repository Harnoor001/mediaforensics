"""Content-detector features for real close-up photos of people.

Photos come from ``portraits/openimages`` under ``$MF_DATA_DIR``
(``mediaforensics data portraits``) and are split by image id: 20% test,
10% validation, 70% train. Each photo gives two views:

* the whole photo, as the detector sees any upload;
* a head-and-shoulders crop around the largest face, framed the way selfies
  and profile pictures are.

Training photos get one augmented copy of each view, with the same
:func:`random_degrade` as the OpenFake training images. Validation and test
photos get the production crops, stored as the ``clean`` and ``face`` views.
Parts use the layout of the OpenFake feature cache, so
:func:`mediaforensics.training.features.load_view` reads them.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mediaforensics.augment import random_degrade
from mediaforensics.data.portraits import load_manifest
from mediaforensics.detectors.backbone import ClipBackbone
from mediaforensics.imaging import crop_views, random_crop_view, to_rgb
from mediaforensics.training.extract import CropBuffer
from mediaforensics.training.patches import unit

logger = logging.getLogger(__name__)

PORTRAITS_DIR = Path("portraits") / "openimages"
FEATURES_SUBDIR = "portraits"
SOURCE = "openimages-portrait"
TRAIN_EXPAND = (1.6, 3.2)
EVAL_EXPAND = 2.2
MIN_CROP = 160

Views = list[tuple[str, int, list[Image.Image]]]


def portrait_split(image_id: str) -> str:
    u = unit(f"portrait:{image_id}")
    return "test" if u < 0.2 else "validation" if u < 0.3 else "train"


def face_crop(img: Image.Image, box: Sequence[float], expand: float) -> Image.Image | None:
    """Head-and-shoulders crop around a face box given in [0, 1] coordinates.

    The crop is ``expand`` times the face's larger side wide and 1.2 times
    that tall, shifted down a quarter face so it takes in the shoulders, and
    moved (never shrunk below the frame) to stay inside the photo. Returns
    None when the result would be smaller than ``MIN_CROP`` pixels.
    """
    w, h = img.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    fw, fh = x1 - x0, y1 - y0
    side = expand * max(fw, fh)
    cw, ch = min(side, w), min(side * 1.2, h)
    if min(cw, ch) < MIN_CROP:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.25 * fh
    left = min(max(cx - cw / 2, 0.0), w - cw)
    top = min(max(cy - ch / 2, 0.0), h - ch)
    return img.crop((round(left), round(top), round(left + cw), round(top + ch)))


def prepare_record(
    record: dict[str, Any], root: Path, split: str, seed: int, max_crops: int
) -> tuple[dict[str, Any], Views] | None:
    """Decode one photo and build the crops of every view (thread-safe)."""
    try:
        with Image.open(root / record["file"]) as raw:
            fmt = raw.format or "JPEG"
            img = to_rgb(raw)
    except Exception as exc:
        logger.debug("skipping %s: %s", record["file"], exc)
        return None
    meta = {
        "label": 0,
        "generator": SOURCE,
        "kind": "portrait",
        "row_id": record["image_id"],
        "format": fmt,
        "width": img.width,
        "height": img.height,
    }
    box = record["box"]
    views: Views = []
    if split == "train":
        rng = np.random.default_rng(int(unit(f"{seed}:{record['image_id']}") * 2**32))
        views.append(("train", 0, [random_crop_view(random_degrade(img, rng), rng)]))
        face = face_crop(img, box, float(rng.uniform(*TRAIN_EXPAND)))
        if face is not None:
            views.append(("train", 1, [random_crop_view(random_degrade(face, rng), rng)]))
    else:
        views.append(("clean", 0, crop_views(img, max_crops=max_crops)[2]))
        face = face_crop(img, box, EVAL_EXPAND)
        if face is not None:
            views.append(("face", 0, crop_views(face, max_crops=max_crops)[2]))
    return meta, views


def _process(
    records: list[dict[str, Any]],
    root: Path,
    split: str,
    backbone: ClipBackbone,
    seed: int,
    max_crops: int,
    batch_size: int,
    prep_workers: int,
) -> dict[str, np.ndarray]:
    buffer = CropBuffer(backbone, batch_size)
    meta: dict[str, list[Any]] = defaultdict(list)
    kept = 0
    prepare = partial(prepare_record, root=root, split=split, seed=seed, max_crops=max_crops)
    with ThreadPoolExecutor(max_workers=prep_workers) as pool:
        for prepared in pool.map(prepare, records):
            if prepared is None:
                continue
            row, views = prepared
            for key, value in row.items():
                meta[key].append(value)
            for view, copy, crops in views:
                buffer.add(view, kept, copy, crops)
            kept += 1
    buffer.flush()
    out: dict[str, np.ndarray] = {
        "label": np.array(meta["label"], dtype=np.int8),
        "generator": np.array(meta["generator"], dtype=str),
        "kind": np.array(meta["kind"], dtype=str),
        "row_id": np.array(meta["row_id"], dtype=str),
        "format": np.array(meta["format"], dtype=str),
        "width": np.array(meta["width"], dtype=np.int32),
        "height": np.array(meta["height"], dtype=np.int32),
    }
    for view in ["train"] if split == "train" else ["clean", "face"]:
        feats, idx = buffer.view_arrays(view)
        out[f"feat_{view}"] = feats
        out[f"idx_{view}"] = idx
    return out


def extract_portrait_features(
    data_dir: Path,
    out_dir: Path,
    backbone: ClipBackbone,
    seed: int = 0,
    max_crops: int = 3,
    batch_size: int = 16,
    prep_workers: int = 6,
    part_size: int = 400,
) -> dict[str, int]:
    """Write features to ``out_dir/portraits/<split>/parts`` (resumable).

    Returns the number of photos per split.
    """
    root = data_dir / PORTRAITS_DIR
    records = load_manifest(root)
    if not records:
        raise FileNotFoundError(f"no portraits in {root}; run `mediaforensics data portraits`")
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_split[portrait_split(record["image_id"])].append(record)
    for split, recs in sorted(by_split.items()):
        parts_dir = out_dir / FEATURES_SUBDIR / split / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        # The manifest only grows, so a part named by its record range always holds
        # the same photos. Parts from an older plan (fewer photos, another part
        # size) are removed so no photo is counted twice.
        plan = {
            f"part-{start:05d}-{min(part_size, len(recs) - start):04d}.npz": start
            for start in range(0, len(recs), part_size)
        }
        for stale in parts_dir.glob("part-*.npz"):
            if stale.name not in plan:
                stale.unlink()
        for name, start in plan.items():
            path = parts_dir / name
            if path.is_file():
                continue
            chunk = recs[start : start + part_size]
            arrays = _process(
                chunk, root, split, backbone, seed, max_crops, batch_size, prep_workers
            )
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp, **arrays)  # type: ignore[arg-type]
            tmp.replace(path)
            logger.info("portraits %s: %d/%d photos", split, start + len(chunk), len(recs))
    return {split: len(recs) for split, recs in by_split.items()}
