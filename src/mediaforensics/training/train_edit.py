"""Fit the edit detector's patch probe, then calibrate it on whole images.

* Logistic regression on standardised patch features (one row per patch).
  ``C`` is chosen by image-level ROC-AUC on the validation split, where an
  image's score is the mean of its patch logits, exactly as at inference.
  Validation includes screenshot and social-media versions of 30% of the
  images, and among near-equal C values the strongest regularisation wins.
* Platt scaling and the threshold follow the content detector
  (:mod:`mediaforensics.training.train`); both bands sit at 2% validation tails
  (the content detector's "likely AI" edge uses a stricter 1% tail).
* The positive class is AI edits of real photos. Fully generated images are
  left out of training and calibration by default: they differ from real
  photos in content as well as pixels, and with them in the mix the probe
  learned that close-up portraits look AI-made (5% of outside real photos
  flagged instead of 0%). The content detector covers generated images.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mediaforensics.detectors.probe import LinearProbe, ProbeConfig
from mediaforensics.training.metrics import best_threshold, binary_metrics
from mediaforensics.training.patches import image_scores, load_patch_features
from mediaforensics.training.train import BAND_QUANTILE

logger = logging.getLogger(__name__)

C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
AUC_TOLERANCE = 0.0005
VAL_VIEWS = ("clean", "screenshot", "social")
# Calibrated-probability bands used when the 2% tails cross (perfect validation split).
FALLBACK_BANDS = (0.15, 0.85)


def train_edit_probe(
    features_dir: Path,
    out_dir: Path,
    version: str = "1.0.0",
    include_generated: bool = False,
) -> LinearProbe:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    pf = load_patch_features(features_dir)
    runtime = json.loads((features_dir / "runtime.json").read_text(encoding="utf-8"))
    # Real photos from every source; AI images only if they are edits of real photos.
    keep = (pf.label == 0) | (pf.source == "edits") | include_generated
    tr = (pf.split == "train") & (pf.view == "train") & keep
    # Validation covers original files plus screenshot / social-media versions of
    # a subset, so model selection and calibration reflect how images arrive.
    va = (pf.split == "val") & np.isin(pf.view, VAL_VIEWS) & keep
    x = pf.features[tr].astype(np.float32)
    y = pf.label[tr].astype(np.int64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    x = (x - mean) / scale
    xva_all = (pf.features[va].astype(np.float32) - mean) / scale
    logger.info("train patches %s (AI share %.2f), val patches %d", x.shape, y.mean(), va.sum())

    def val_scores(clf: LogisticRegression) -> tuple[np.ndarray, np.ndarray]:
        """Image-level scores, one per (image, view)."""
        logits = np.zeros(len(pf), dtype=np.float64)
        logits[va] = clf.decision_function(xva_all)
        per_view = [image_scores(pf, logits, va & (pf.view == v)) for v in VAL_VIEWS]
        per_view = [s for s in per_view if len(s.key)]
        return (
            np.concatenate([s.score for s in per_view]),
            np.concatenate([s.label for s in per_view]).astype(np.int64),
        )

    fits: list[tuple[float, float, LogisticRegression]] = []
    auc_by_c: dict[str, float] = {}
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        clf.fit(x, y)
        z, yv = val_scores(clf)
        auc = float(roc_auc_score(yv, z))
        auc_by_c[str(c)] = round(auc, 5)
        logger.info("C=%g image-level val AUC=%.4f", c, auc)
        fits.append((c, auc, clf))
    # Validation AUC is nearly flat across C; prefer the strongest regularisation
    # within AUC_TOLERANCE of the best, which generalises better to unseen sources.
    top = max(auc for _, auc, _ in fits)
    c_best, val_auc, clf = min((f for f in fits if f[1] >= top - AUC_TOLERANCE), key=lambda f: f[0])

    z_val, y_val = val_scores(clf)
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(z_val.reshape(-1, 1), y_val)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p_val = 1.0 / (1.0 + np.exp(-(a * z_val + b)))
    threshold = best_threshold(y_val, p_val)
    band_high = float(np.quantile(p_val[y_val == 0], 1 - BAND_QUANTILE))
    band_low = float(np.quantile(p_val[y_val == 1], BAND_QUANTILE))
    if band_low >= band_high:
        # The classes separate completely on validation data. Keep an explicit
        # inconclusive range anyway: images unlike the validation data (filters,
        # unusual cameras) should not get a confident answer near the threshold.
        band_low, band_high = FALLBACK_BANDS
    band_low = min(band_low, threshold)
    band_high = max(band_high, threshold)
    metrics = binary_metrics(y_val, p_val, threshold, band_low, band_high)

    train_images = image_scores(pf, np.zeros(len(pf)), tr)
    sources = Counter(
        f"{s}:{'ai' if lab else 'real'}"
        for s, lab in zip(train_images.source, train_images.label, strict=True)
    )
    edit_types = Counter(
        train_images.kind[(train_images.source == "edits") & (train_images.label == 1)].tolist()
    )
    config = ProbeConfig(
        backbone=str(runtime["backbone"]),
        layers=[int(i) for i in runtime["layers"]],
        feature_dim=int(pf.features.shape[1]),
        version=version,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platt_a=a,
        platt_b=b,
        threshold=threshold,
        band_low=band_low,
        band_high=band_high,
        input="native-patches",
        max_side=int(runtime["max_side"]),
        max_per_side=int(runtime["max_per_side"]),
        training={
            "datasets": [
                "Pico-Banana-400K (Apple, CC BY-NC-ND 4.0): Open Images photos + Nano-Banana edits",
                "ComplexDataLab/OpenFake core/train (CC BY-NC 4.0): LAION/Pexels photos"
                + (" + 70 generators" if include_generated else " (real photos only)"),
            ],
            "positive_class": "AI edits of real photos"
            + (" and fully generated images" if include_generated else ""),
            "n_train_images": len(train_images.key),
            "n_train_patches": int(tr.sum()),
            "train_images_by_source": dict(sources),
            "n_val_images": len(z_val),
            "top_edit_types": dict(edit_types.most_common(20)),
            "patches_per_train_image": 3,
            "augmentation": (
                "identical for both classes: long side capped at 1024-2048 px, rescale 0.5-1.0 "
                "(p=0.6, random filter), JPEG q60-100 (p=0.7), random patch positions"
            ),
            "classifier": f"logistic regression on patches, C={c_best}, class_weight=balanced",
            "image_score": (
                "mean of patch logits, Platt-calibrated on validation images (original files "
                "plus screenshot and social-media versions of a 30% subset)"
            ),
            "feature_runtime": runtime.get("runtime"),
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
    logger.info("saved edit probe to %s (image-level val AUC %.4f)", out_dir, val_auc)
    return probe
