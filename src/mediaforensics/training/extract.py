"""Stream OpenFake row groups through the frozen backbone and cache features.

Each row group becomes one ``.npz`` part file, written atomically, so an
interrupted run resumes where it stopped. Only features and labels are kept;
images are discarded after use.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from mediaforensics.augment import ROBUSTNESS_VIEWS, random_degrade
from mediaforensics.data.openfake import (
    RowGroupRef,
    Sample,
    hub_filesystem,
    iter_row_groups,
    plan_split,
)
from mediaforensics.detectors.backbone import ClipBackbone
from mediaforensics.imaging import (
    crop_views,
    decode,
    normalize_batch,
    random_crop_view,
    to_rgb,
)

logger = logging.getLogger(__name__)

Mode = Literal["train", "eval"]
MIN_SIDE = 64


@dataclass
class ExtractConfig:
    split: str
    target_rows: int
    out_dir: Path
    mode: Mode = "eval"
    seed: int = 0
    robust_fraction: float = 0.0
    augment_copies: int = 1
    max_crops: int = 3
    batch_size: int = 16
    workers: int = 4
    prep_workers: int = 6


def _stable_unit(text: str) -> float:
    """Deterministic value in [0, 1) derived from ``text``."""
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class CropBuffer:
    """Collects crops, runs them through the backbone in batches, averages per key."""

    def __init__(self, backbone: ClipBackbone, batch_size: int) -> None:
        self.backbone = backbone
        self.batch_size = batch_size
        self.crops: list[Image.Image] = []
        self.owners: list[tuple[str, int, int]] = []  # (view, sample index, copy)
        self.sums: dict[tuple[str, int, int], np.ndarray] = {}
        self.counts: dict[tuple[str, int, int], int] = defaultdict(int)

    def add(self, view: str, index: int, copy: int, crops: list[Image.Image]) -> None:
        for crop in crops:
            self.crops.append(crop)
            self.owners.append((view, index, copy))
        if len(self.crops) >= self.batch_size * 4:
            self.flush()

    def flush(self) -> None:
        if not self.crops:
            return
        feats = self.backbone.features(normalize_batch(self.crops), batch_size=self.batch_size)
        for owner, vec in zip(self.owners, feats, strict=True):
            if owner in self.sums:
                self.sums[owner] += vec
            else:
                self.sums[owner] = vec.astype(np.float64)
            self.counts[owner] += 1
        self.crops.clear()
        self.owners.clear()

    def view_arrays(self, view: str) -> tuple[np.ndarray, np.ndarray]:
        keys = sorted(k for k in self.sums if k[0] == view)
        if not keys:
            return np.zeros((0, self.backbone.feature_dim), np.float16), np.zeros(0, np.int32)
        feats = np.stack([self.sums[k] / self.counts[k] for k in keys]).astype(np.float16)
        return feats, np.array([k[1] for k in keys], dtype=np.int32)


PreparedViews = list[tuple[str, int, list[Image.Image]]]


def prepare_sample(
    sample: Sample, cfg: ExtractConfig
) -> tuple[dict[str, Any], PreparedViews] | None:
    """Decode one image and build its crops for every view (thread-safe)."""
    try:
        raw = decode(sample.image)
        fmt = raw.format or "unknown"
        img = to_rgb(raw)
    except Exception as exc:
        logger.debug("skipping undecodable %s: %s", sample.row_id, exc)
        return None
    if min(img.size) < MIN_SIDE:
        return None
    meta = {
        "label": sample.label,
        "generator": sample.generator,
        "kind": sample.kind,
        "row_id": sample.row_id,
        "format": fmt,
        "width": img.width,
        "height": img.height,
    }
    views: PreparedViews = []
    if cfg.mode == "train":
        rng = np.random.default_rng(int(_stable_unit(f"{cfg.seed}:{sample.row_id}") * 2**32))
        for copy in range(cfg.augment_copies):
            views.append(("train", copy, [random_crop_view(random_degrade(img, rng), rng)]))
    else:
        views.append(("clean", 0, crop_views(img, max_crops=cfg.max_crops)[2]))
        if _stable_unit(sample.row_id) < cfg.robust_fraction:
            for name, fn in ROBUSTNESS_VIEWS.items():
                views.append((name, 0, crop_views(fn(img), max_crops=cfg.max_crops)[2]))
    return meta, views


def process_samples(
    samples: list[Sample], cfg: ExtractConfig, backbone: ClipBackbone
) -> dict[str, np.ndarray]:
    buffer = CropBuffer(backbone, cfg.batch_size)
    meta: dict[str, list[Any]] = defaultdict(list)
    kept = 0
    # Decoding and resizing run in worker threads (Pillow releases the GIL) while
    # the main thread feeds finished crops to the backbone.
    with ThreadPoolExecutor(max_workers=cfg.prep_workers) as pool:
        for prepared in pool.map(partial(prepare_sample, cfg=cfg), samples):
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
    view_names = ["train"] if cfg.mode == "train" else ["clean", *ROBUSTNESS_VIEWS]
    for view in view_names:
        feats, idx = buffer.view_arrays(view)
        out[f"feat_{view}"] = feats
        out[f"idx_{view}"] = idx
    return out


def load_or_create_plan(cfg: ExtractConfig, fs: Any) -> list[RowGroupRef]:
    plan_path = cfg.out_dir / cfg.split / "plan.json"
    if plan_path.is_file():
        data = json.loads(plan_path.read_text(encoding="utf-8"))
        return [RowGroupRef(**r) for r in data["row_groups"]]
    logger.info("planning %d rows from split %s", cfg.target_rows, cfg.split)
    refs = plan_split(cfg.split, cfg.target_rows, seed=cfg.seed, fs=fs)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "ComplexDataLab/OpenFake",
        "split": cfg.split,
        "target_rows": cfg.target_rows,
        "seed": cfg.seed,
        "mode": cfg.mode,
        "row_groups": [r.to_dict() for r in refs],
    }
    plan_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return refs


def run_extraction(cfg: ExtractConfig, backbone: ClipBackbone) -> Path:
    fs = hub_filesystem()
    split_dir = cfg.out_dir / cfg.split
    parts_dir = split_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    refs = load_or_create_plan(cfg, fs)
    (cfg.out_dir / "runtime.json").write_text(
        json.dumps(
            {
                "runtime": backbone.runtime,
                "backbone": backbone.model_id,
                "layers": list(backbone.layers),
            }
        ),
        encoding="utf-8",
    )
    todo = [r for r in refs if not (parts_dir / f"{r.key}.npz").is_file()]
    total_rows = sum(r.num_rows for r in refs)
    done_rows = total_rows - sum(r.num_rows for r in todo)
    logger.info("%s: %d row groups (%d rows), %d left", cfg.split, len(refs), total_rows, len(todo))
    start = time.perf_counter()
    processed = 0
    for name in ("httpx", "httpx2", "httpcore", "huggingface_hub", "fsspec"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for ref, samples in iter_row_groups(todo, fs=fs, workers=cfg.workers):
        arrays = process_samples(samples, cfg, backbone)
        tmp = parts_dir / f"{ref.key}.tmp.npz"
        np.savez(tmp, **arrays)  # type: ignore[arg-type]
        tmp.replace(parts_dir / f"{ref.key}.npz")
        processed += ref.num_rows
        done_rows += ref.num_rows
        rate = processed / (time.perf_counter() - start)
        eta_min = (total_rows - done_rows) / max(rate, 1e-6) / 60
        logger.info(
            "%s %s: %d/%d rows (%.1f img/s, ETA %.0f min)",
            cfg.split,
            ref.key,
            done_rows,
            total_rows,
            rate,
            eta_min,
        )
    return split_dir
