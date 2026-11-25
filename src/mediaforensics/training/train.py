"""Fit the linear probe on cached features, then calibrate and set thresholds.

* Training data: the cached OpenFake train features. ``portraits=True`` adds
  real close-up photos of people (:mod:`mediaforensics.training.portraits`);
  that experiment is documented in the model card and is not used for the
  bundled probe.
* Logistic regression on standardised features; ``C`` is chosen by validation
  ROC-AUC.
* Source balancing (default on): each generator or real-photo source is
  weighted by 1/sqrt(its image count), and each class carries half the total
  weight, so a few very common generators (SD 2.1, SD 3.5, Flux.1) do not
  dominate the long tail.
* Cross-fitting (default on): the validation images are also used for
  training. Each validation image is scored by a probe that did not see it
  (5 folds), and calibration, threshold and bands are fitted on those
  out-of-fold scores; the shipped probe is then fitted on train + validation.
  The reported validation metrics are the out-of-fold ones.
* Platt scaling on the (out-of-fold) validation scores turns logits into
  probabilities.
* The decision threshold maximises validation balanced accuracy. The "likely
  AI" band starts where at most 1% of validation real images score higher; the
  "no indicators" band ends where at most 2% of AI images score lower. Scores in
  between are "inconclusive".
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
# The "likely AI" edge is stricter: at most 1% of validation real images may
# score above it. Calling a real photo of a person AI-made does more harm than
# missing an AI image, so the two edges are not symmetric. (Chosen for v1.1,
# where the 2% edge landed on the decision threshold; see the model card.)
LIKELY_AI_QUANTILE = 0.01
CV_FOLDS = 5


def source_weights(labels: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Weight each source by 1/sqrt(count); each class sums to half the total weight."""
    weights = np.zeros(len(labels), dtype=np.float64)
    for cls in (0, 1):
        mask = labels == cls
        if not mask.any():
            continue
        _, inverse, counts = np.unique(sources[mask], return_inverse=True, return_counts=True)
        w = 1.0 / np.sqrt(counts[inverse].astype(np.float64))
        weights[mask] = w / w.sum() * (len(labels) / 2)
    return weights


def _standardiser(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    return mean, np.where(scale < 1e-6, 1.0, scale)


def _fit(x: np.ndarray, y: np.ndarray, c: float, weights: np.ndarray | None) -> Any:
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(
        C=c, max_iter=5000, class_weight="balanced" if weights is None else None
    )
    clf.fit(x, y, sample_weight=weights)
    return clf


def cross_fitted_scores(
    train: FeatureSet,
    val: FeatureSet,
    c: float,
    balance: bool,
    folds: int = CV_FOLDS,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold validation logits from probes trained on train + the other folds."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(val), dtype=np.int64)
    for cls in (0, 1):  # stratified by label
        idx = np.flatnonzero(val.labels == cls)
        fold_of[rng.permutation(idx)] = np.arange(len(idx)) % folds
    scores = np.zeros(len(val), dtype=np.float64)
    for k in range(folds):
        held = fold_of == k
        fit_set = concat_sets(train, val.subset(~held))
        mean, scale = _standardiser(fit_set.features)
        w = source_weights(fit_set.labels, fit_set.generators) if balance else None
        clf = _fit((fit_set.features - mean) / scale, fit_set.labels, c, w)
        scores[held] = clf.decision_function((val.features[held] - mean) / scale)
    return scores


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
    features_dir: Path,
    out_dir: Path,
    version: str = "1.1.0",
    portraits: bool = False,
    balance_sources: bool = True,
    pool_validation: bool = True,
) -> LinearProbe:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    train, val = load_training_data(features_dir, portraits)
    logger.info(
        "train %s (AI %d), val %s", train.features.shape, train.labels.sum(), val.features.shape
    )

    # C is chosen on the validation split by a probe trained on train only.
    mean, scale = _standardiser(train.features)
    xtr = (train.features - mean) / scale
    xva = (val.features - mean) / scale
    w_train = source_weights(train.labels, train.generators) if balance_sources else None

    best: tuple[float, float, Any] | None = None
    auc_by_c: dict[str, float] = {}
    for c in C_GRID:
        clf = _fit(xtr, train.labels, c, w_train)
        auc = float(roc_auc_score(val.labels, clf.decision_function(xva)))
        auc_by_c[str(c)] = round(auc, 5)
        logger.info("C=%g val AUC=%.4f", c, auc)
        if best is None or auc > best[0] + 1e-4:
            best = (auc, c, clf)
    assert best is not None
    val_auc, c_best, clf = best

    if pool_validation:
        # Calibrate on out-of-fold scores, then ship a probe fitted on everything.
        z_val = cross_fitted_scores(train, val, c_best, balance_sources)
        final = concat_sets(train, val)
        mean, scale = _standardiser(final.features)
        w_final = source_weights(final.labels, final.generators) if balance_sources else None
        clf = _fit((final.features - mean) / scale, final.labels, c_best, w_final)
    else:
        final = train
        z_val = clf.decision_function(xva)
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(z_val.reshape(-1, 1), val.labels)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p_val = 1.0 / (1.0 + np.exp(-(a * z_val + b)))

    threshold = best_threshold(val.labels, p_val)
    band_high = float(np.quantile(p_val[val.labels == 0], 1 - LIKELY_AI_QUANTILE))
    band_low = float(np.quantile(p_val[val.labels == 1], BAND_QUANTILE))
    if band_low > band_high:
        band_low = band_high = threshold
    band_low = min(band_low, threshold)
    band_high = max(band_high, threshold)

    metrics = binary_metrics(val.labels, p_val, threshold, band_low, band_high)
    gens = Counter(final.generators[final.labels == 1].tolist())
    reals = Counter(final.generators[final.labels == 0].tolist())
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
            "train_split": "core/train (random row groups)"
            + (" + core/validation (cross-fitted)" if pool_validation else ""),
            "calibration_split": (
                f"core/validation, {CV_FOLDS}-fold out-of-fold scores"
                if pool_validation
                else "core/validation"
            )
            + (" + portrait validation photos (whole and head-and-shoulders)" if portraits else ""),
            "sample_weighting": (
                "per source 1/sqrt(count), classes weighted equally"
                if balance_sources
                else "class_weight=balanced"
            ),
            "extra_real": (
                "Open Images V7 validation/test photos whose largest real face covers >= 5% "
                "of the frame (CC BY 2.0): whole photo and a head-and-shoulders crop"
                if portraits
                else None
            ),
            "n_train": len(final),
            "n_train_ai": int(final.labels.sum()),
            "n_train_real": int((final.labels == 0).sum()),
            "n_generators": len(gens),
            "top_generators": dict(gens.most_common(25)),
            "real_sources": dict(reals),
            "augmentation": (
                "random downscale (short side 256-1024, p=0.7), Gaussian blur (p=0.1), "
                "JPEG re-encode q65-100 (p=0.9), random crop position"
            ),
            "classifier": f"logistic regression, C={c_best}",
            # Machine-readable recipe, so evaluation can recompute out-of-fold scores.
            "c": c_best,
            "balanced_sources": balance_sources,
            "pooled_validation": pool_validation,
            "cv_folds": CV_FOLDS if pool_validation else None,
            "band_rule": {
                "likely_ai_edge_real_tail": LIKELY_AI_QUANTILE,
                "no_indicators_edge_ai_tail": BAND_QUANTILE,
            },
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
