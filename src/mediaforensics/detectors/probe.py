"""Linear probe on frozen backbone features, with calibration and decision bands.

Weights are stored as safetensors plus a JSON config, so loading a model never
unpickles arbitrary code.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

WEIGHTS_FILE = "probe.safetensors"
CONFIG_FILE = "config.json"


@dataclass
class ProbeConfig:
    """Everything needed to reproduce and interpret the probe's output."""

    backbone: str
    layers: list[int]
    feature_dim: int
    version: str
    created_utc: str
    # Platt scaling fitted on the validation split: p = sigmoid(a * z + b).
    platt_a: float = 1.0
    platt_b: float = 0.0
    # Decision threshold on the calibrated probability (max balanced accuracy on val).
    threshold: float = 0.5
    # Below band_low -> "no AI indicators"; above band_high -> "likely AI".
    band_low: float = 0.3
    band_high: float = 0.7
    training: dict[str, Any] = field(default_factory=dict)
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    # How the image is turned into backbone inputs: "global" (short side resized to
    # 224, crops cover the frame) or "native-patches" (224 px patches cut without
    # resizing, after capping the long side at max_side).
    input: str = "global"
    max_side: int = 0
    max_per_side: int = 0


@dataclass
class LinearProbe:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    config: ProbeConfig

    def __post_init__(self) -> None:
        dim = self.config.feature_dim
        for name in ("mean", "scale", "coef"):
            arr = getattr(self, name)
            if arr.shape != (dim,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({dim},)")

    def decision(self, features: np.ndarray) -> np.ndarray:
        """Raw logit per row (before calibration)."""
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        return np.asarray(x @ self.coef + self.intercept, dtype=np.float64)

    def calibrate(self, logits: np.ndarray | float) -> np.ndarray:
        z = self.config.platt_a * np.asarray(logits, dtype=np.float64) + self.config.platt_b
        return np.asarray(1.0 / (1.0 + np.exp(-z)))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.calibrate(self.decision(features))

    def calibrated_logit(self, logit: float) -> float:
        return float(self.config.platt_a * logit + self.config.platt_b)

    def torch_logit(self) -> Any:
        """Return a function computing raw logits on torch tensors (for gradients)."""
        import torch

        mean = torch.from_numpy(self.mean.astype(np.float32))
        scale = torch.from_numpy(self.scale.astype(np.float32))
        coef = torch.from_numpy(self.coef.astype(np.float32))
        intercept = float(self.intercept)

        def fn(features: torch.Tensor) -> torch.Tensor:
            m, s, c = (t.to(features.device) for t in (mean, scale, coef))
            return ((features.float() - m) / s) @ c + intercept

        return fn

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "mean": self.mean.astype(np.float32),
                "scale": self.scale.astype(np.float32),
                "coef": self.coef.astype(np.float32),
                "intercept": np.array([self.intercept], dtype=np.float32),
            },
            str(directory / WEIGHTS_FILE),
        )
        (directory / CONFIG_FILE).write_text(
            json.dumps(asdict(self.config), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> LinearProbe:
        weights_path = directory / WEIGHTS_FILE
        config_path = directory / CONFIG_FILE
        if not weights_path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                f"No trained probe in {directory} (expected {WEIGHTS_FILE} and {CONFIG_FILE})"
            )
        tensors = load_file(str(weights_path))
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(ProbeConfig)}
        config = ProbeConfig(**{k: v for k, v in raw.items() if k in known})
        return cls(
            mean=tensors["mean"],
            scale=tensors["scale"],
            coef=tensors["coef"],
            intercept=float(tensors["intercept"][0]),
            config=config,
        )
