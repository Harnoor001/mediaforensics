"""Calibrated logistic-regression head over frozen backbone features.

Stored as a plain ``.npz`` (loaded with ``allow_pickle=False``) plus a JSON sidecar with
metadata, so loading a model file can never execute code.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

FORMAT_VERSION = 1


def _npz_path(path: Path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_suffix(".npz")


def meta_path(path: Path) -> Path:
    return _npz_path(path).with_suffix(".json")


@dataclass
class LinearHead:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    temperature: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.coef.shape[0])

    def logits(self, features: np.ndarray) -> np.ndarray:
        """Uncalibrated log-odds that each row is AI-generated."""
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if x.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim}-d features, got {x.shape[1]}")
        out: np.ndarray = ((x - self.mean) / self.scale) @ self.coef + self.intercept
        return out

    def calibrated_logits(self, features: np.ndarray) -> np.ndarray:
        return self.logits(features) / self.temperature

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        out: np.ndarray = expit(self.calibrated_logits(features))
        return out

    @property
    def thresholds(self) -> dict[str, float]:
        raw = self.meta.get("thresholds") or {}
        return {k: float(v) for k, v in raw.items() if k in {"ai_threshold", "real_threshold"}}

    def save(self, path: Path) -> Path:
        path = _npz_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mean=self.mean.astype(np.float64),
            scale=self.scale.astype(np.float64),
            coef=self.coef.astype(np.float64),
            intercept=np.array([self.intercept], dtype=np.float64),
            temperature=np.array([self.temperature], dtype=np.float64),
        )
        meta = {**self.meta, "format_version": FORMAT_VERSION}
        meta_path(path).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> LinearHead:
        path = _npz_path(path)
        with np.load(path, allow_pickle=False) as z:
            head = cls(
                mean=z["mean"],
                scale=z["scale"],
                coef=z["coef"],
                intercept=float(z["intercept"][0]),
                temperature=float(z["temperature"][0]),
            )
        sidecar = meta_path(path)
        if sidecar.exists():
            head.meta = json.loads(sidecar.read_text(encoding="utf-8"))
        head.meta.setdefault("file_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
        return head

    @property
    def version(self) -> str:
        head_id = self.meta.get("head_id")
        digest = str(self.meta.get("file_sha256", ""))[:12]
        return f"{head_id}+{digest}" if head_id and digest else str(head_id or digest or "unknown")


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling: the T minimising validation log-loss of sigmoid(logit / T)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def nll(log_t: float) -> float:
        scaled = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))
