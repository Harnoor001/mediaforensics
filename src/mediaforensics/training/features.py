"""Load cached feature parts into arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FeatureSet:
    features: np.ndarray  # (N, D) float32
    labels: np.ndarray  # (N,) int, 1 = AI-generated
    generators: np.ndarray  # (N,) str
    kinds: np.ndarray
    row_ids: np.ndarray
    formats: np.ndarray
    widths: np.ndarray
    heights: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, mask: np.ndarray) -> FeatureSet:
        return FeatureSet(
            self.features[mask],
            self.labels[mask],
            self.generators[mask],
            self.kinds[mask],
            self.row_ids[mask],
            self.formats[mask],
            self.widths[mask],
            self.heights[mask],
        )


def load_view(split_dir: Path, view: str) -> FeatureSet:
    """Concatenate every part of ``split_dir`` for one view (train/clean/social/heavy)."""
    parts = sorted((split_dir / "parts").glob("*.npz"))
    parts = [p for p in parts if not p.name.endswith(".tmp.npz")]
    if not parts:
        raise FileNotFoundError(f"no feature parts in {split_dir}")
    cols: dict[str, list[np.ndarray]] = {k: [] for k in FeatureSet.__dataclass_fields__}
    for part in parts:
        with np.load(part) as z:
            if f"feat_{view}" not in z:
                continue
            idx = z[f"idx_{view}"]
            if len(idx) == 0:
                continue
            cols["features"].append(z[f"feat_{view}"].astype(np.float32))
            cols["labels"].append(z["label"][idx].astype(np.int64))
            cols["generators"].append(z["generator"][idx])
            cols["kinds"].append(z["kind"][idx])
            cols["row_ids"].append(z["row_id"][idx])
            cols["formats"].append(z["format"][idx])
            cols["widths"].append(z["width"][idx])
            cols["heights"].append(z["height"][idx])
    if not cols["features"]:
        raise FileNotFoundError(f"view {view!r} not found in {split_dir}")
    return FeatureSet(**{k: np.concatenate(v) for k, v in cols.items()})


def concat_sets(*sets: FeatureSet) -> FeatureSet:
    """Stack feature sets row-wise."""
    fields = FeatureSet.__dataclass_fields__
    return FeatureSet(**{k: np.concatenate([getattr(s, k) for s in sets]) for k in fields})
