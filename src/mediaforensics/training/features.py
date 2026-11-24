"""Extract backbone features once, then train and evaluate heads on the cached arrays.

Feature files are compressed ``.npz`` archives that load without pickle.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from mediaforensics.detectors.base import ImageEmbedder
from mediaforensics.training.manifest import ManifestRow
from mediaforensics.training.perturb import Perturbation

log = logging.getLogger(__name__)


@dataclass
class FeatureSet:
    X: np.ndarray  # (n, d) float32
    y: np.ndarray  # (n,) int8, 1 = AI-generated
    dataset: np.ndarray  # (n,) str
    generator: np.ndarray  # (n,) str, "" for real images
    path: np.ndarray  # (n,) str
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def subset(self, mask: np.ndarray) -> FeatureSet:
        return FeatureSet(
            self.X[mask], self.y[mask], self.dataset[mask], self.generator[mask],
            self.path[mask], dict(self.meta),
        )  # fmt: skip

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            X=self.X.astype(np.float32),
            y=self.y.astype(np.int8),
            dataset=self.dataset.astype(str),
            generator=self.generator.astype(str),
            path=self.path.astype(str),
            meta=np.array(json.dumps(self.meta, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: Path) -> FeatureSet:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                X=z["X"], y=z["y"], dataset=z["dataset"], generator=z["generator"],
                path=z["path"], meta=json.loads(str(z["meta"])),
            )  # fmt: skip


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        return ImageOps.exif_transpose(img).convert("RGB")


def extract_features(
    rows: Sequence[ManifestRow],
    embedder: ImageEmbedder,
    batch_size: int = 32,
    perturbation: Perturbation | None = None,
    perturbation_spec: str = "none",
) -> FeatureSet:
    feats: list[np.ndarray] = []
    kept: list[ManifestRow] = []
    skipped: list[str] = []

    def flush(batch_imgs: list[Image.Image], batch_rows: list[ManifestRow]) -> None:
        if batch_imgs:
            feats.append(embedder.embed(batch_imgs))
            kept.extend(batch_rows)

    batch_imgs: list[Image.Image] = []
    batch_rows: list[ManifestRow] = []
    for i, row in enumerate(rows, start=1):
        try:
            img = load_rgb(row.path)
            if perturbation is not None:
                img = perturbation(img).convert("RGB")
        except (OSError, ValueError) as exc:
            log.warning("skipping %s: %s", row.path, exc)
            skipped.append(str(row.path))
            continue
        batch_imgs.append(img)
        batch_rows.append(row)
        if len(batch_imgs) >= batch_size:
            flush(batch_imgs, batch_rows)
            batch_imgs, batch_rows = [], []
        if i % 500 == 0:
            log.info("embedded %d / %d images", i, len(rows))
    flush(batch_imgs, batch_rows)

    if not kept:
        raise ValueError("no images could be read")
    return FeatureSet(
        X=np.concatenate(feats).astype(np.float32),
        y=np.array([r.label for r in kept], dtype=np.int8),
        dataset=np.array([r.dataset for r in kept], dtype=str),
        generator=np.array([r.generator for r in kept], dtype=str),
        path=np.array([str(r.path) for r in kept], dtype=str),
        meta={
            "backbone": embedder.backbone,
            "crops": embedder.crops,
            "feature_dim": embedder.dim,
            "perturbation": perturbation_spec,
            "skipped": skipped,
        },
    )
