"""Fit the linear probe on cached features, then calibrate and set thresholds.

* Training data: the cached OpenFake train features. ``portraits=True`` adds
  real close-up photos of people (:mod:`mediaforensics.training.portraits`);
  that experiment is documented in the model card and is not used for the
  bundled probe.
* Logistic regression on standardised features; ``C`` is chosen by validation
  ROC-AUC.
* Platt scaling on the validation split turns logits into probabilities.
* The decision threshold maximises validation balanced accuracy. The "likely
  AI" band starts where at most 2% of validation real images score higher; the
  "no indicators" band ends where at most 2% of AI images score lower. Scores in
  between are "inconclusive".
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mediaforensics.detectors.backbone import DEFAULT_BACKBONE, DEFAULT_LAYERS
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig
from mediaforensics.training.features import FeatureSet, concat_sets, load_view
from mediaforensics.training.metrics import best_threshold, binary_metrics
from mediaforensics.training.portraits import FEATURES_SUBDIR as PORTRAIT_FEATURES

logger = logging.getLogger(__name__)

C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
# 2% tails: with 5% tails a strong probe has no inconclusive band at all, which
# would overstate confidence on generators unlike the validation data.
BAND_QUANTILE = 0.02


def _feature_source(features_dir: Path) -> dict[str, object]:
    """Backbone, layers and runtime recorded by the extraction run."""
    meta = features_dir / "runtime.json"
    info: dict[str, object] = {
        "backbone": DEFAULT_BACKBONE,
        "layers": list(DEFAULT_LAYERS),
        "runtime": None,
    }
    if meta.is_file():
        info.update(json.loads(meta.read_text(encoding="utf-8")))
    return info


def load_training_data(features_dir: Path, portraits: bool) -> tuple[FeatureSet, FeatureSet]:
    """Train and validation features, with the real portraits added when asked."""
    train = load_view(features_dir / "train", "train")
    val = load_view(features_dir / "validation", "clean")
    if portraits:
        pdir = features_dir / PORTRAIT_FEATURES
        if not (pdir / "train").is_dir():
            raise FileNotFoundError(
                f"no portrait features in {pdir}; run `mediaforensics data portrait-features`"
            )
        train = concat_sets(train, load_view(pdir / "train", "train"))
        val = concat_sets(
            val, load_view(pdir / "validation", "clean"), load_view(pdir / "validation", "face")
        )
    return train, val


def train_probe(
    features_dir: Path, out_dir: Path, version: str = "1.0.0", portraits: bool = False
) -> LinearProbe:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    train, val = load_training_data(features_dir, portraits)
    logger.info(
        "train %s (AI %d), val %s", train.features.shape, train.labels.sum(), val.features.shape
    )

    mean = train.features.mean(axis=0)
    scale = train.features.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    xtr = (train.features - mean) / scale
    xva = (val.features - mean) / scale

    best: tuple[float, float, LogisticRegression] | None = None
    auc_by_c: dict[str, float] = {}
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
        clf.fit(xtr, train.labels)
        auc = float(roc_auc_score(val.labels, clf.decision_function(xva)))
        auc_by_c[str(c)] = round(auc, 5)
        logger.info("C=%g val AUC=%.4f", c, auc)
        if best is None or auc > best[0] + 1e-4:
            best = (auc, c, clf)
    assert best is not None
    val_auc, c_best, clf = best

    z_val = clf.decision_function(xva)
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(z_val.reshape(-1, 1), val.labels)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p_val = 1.0 / (1.0 + np.exp(-(a * z_val + b)))

    threshold = best_threshold(val.labels, p_val)
    band_high = float(np.quantile(p_val[val.labels == 0], 1 - BAND_QUANTILE))
    band_low = float(np.quantile(p_val[val.labels == 1], BAND_QUANTILE))
    if band_low > band_high:
        band_low = band_high = threshold
    band_low = min(band_low, threshold)
    band_high = max(band_high, threshold)

    metrics = binary_metrics(val.labels, p_val, threshold, band_low, band_high)
    gens = Counter(train.generators[train.labels == 1].tolist())
    reals = Counter(train.generators[train.labels == 0].tolist())
    source = _feature_source(features_dir)
    config = ProbeConfig(
        backbone=str(source["backbone"]),
        layers=[int(i) for i in source["layers"]],  # type: ignore[attr-defined]
        feature_dim=int(train.features.shape[1]),
        version=version,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platt_a=a,
        platt_b=b,
        threshold=threshold,
        band_low=band_low,
        band_high=band_high,
        training={
            "dataset": "ComplexDataLab/OpenFake (CC BY-NC 4.0)",
            "train_split": "core/train (random row groups)",
            "calibration_split": "core/validation"
            + (" + portrait validation photos (whole and head-and-shoulders)" if portraits else ""),
            "extra_real": (
                "Open Images V7 validation/test photos whose largest real face covers >= 5% "
                "of the frame (CC BY 2.0): whole photo and a head-and-shoulders crop"
                if portraits
                else None
            ),
            "n_train": len(train),
            "n_train_ai": int(train.labels.sum()),
            "n_train_real": int((train.labels == 0).sum()),
            "n_generators": len(gens),
            "top_generators": dict(gens.most_common(25)),
            "real_sources": dict(reals),
            "augmentation": (
                "random downscale (short side 256-1024, p=0.7), Gaussian blur (p=0.1), "
                "JPEG re-encode q65-100 (p=0.9), random crop position"
            ),
            "classifier": f"logistic regression, C={c_best}, class_weight=balanced",
            "feature_runtime": source["runtime"],
            "val_auc_by_c": auc_by_c,
        },
        validation_metrics=metrics,
    )
    probe = LinearProbe(
        mean=mean.astype(np.float32),
        scale=scale.astype(np.float32),
        coef=clf.coef_[0].astype(np.float32),
        intercept=float(clf.intercept_[0]),
        config=config,
    )
    probe.save(out_dir)
    logger.info("saved probe to %s (val AUC %.4f)", out_dir, val_auc)
    return probe
