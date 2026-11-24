"""Synthetic feature sets for training tests."""

from __future__ import annotations

import numpy as np

from mediaforensics.training.features import FeatureSet

BACKBONE = "test/backbone"


def synthetic_features(
    n_per_class: int = 300,
    dim: int = 16,
    separation: float = 1.5,
    seed: int = 0,
    generators: tuple[str, ...] = ("sdxl_base_1_0", "flux1_schnell"),
    real_dataset: str = "open_images_v7",
    fake_dataset: str = "self_generated",
) -> FeatureSet:
    # The class direction is fixed so that sets drawn with different seeds share it.
    direction = np.random.default_rng(12345).normal(size=dim)
    direction /= np.linalg.norm(direction)
    rng = np.random.default_rng(seed)
    real = rng.normal(size=(n_per_class, dim))
    fake = rng.normal(size=(n_per_class, dim)) + separation * direction
    gens = np.array([generators[i % len(generators)] for i in range(n_per_class)])
    return FeatureSet(
        X=np.vstack([real, fake]).astype(np.float32),
        y=np.r_[np.zeros(n_per_class), np.ones(n_per_class)].astype(np.int8),
        dataset=np.array([real_dataset] * n_per_class + [fake_dataset] * n_per_class),
        generator=np.r_[np.array([""] * n_per_class), gens],
        path=np.array([f"img_{i}.png" for i in range(2 * n_per_class)]),
        meta={"backbone": BACKBONE, "crops": 1, "feature_dim": dim, "perturbation": "none"},
    )
