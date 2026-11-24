"""Train the linear head on cached features, calibrate it and pick decision thresholds.

The validation split is used for three things: choosing the regularisation strength,
fitting the calibration temperature and choosing thresholds. Report final numbers on a
separate test split (``mediaforensics evaluate``), never on validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mediaforensics import __version__
from mediaforensics.detectors.linear_head import LinearHead, fit_temperature
from mediaforensics.licensing import check_usage, load_registry
from mediaforensics.settings import LicensePolicy
from mediaforensics.training.features import FeatureSet
from mediaforensics.training.metrics import binary_metrics, threshold_at_fnr, threshold_at_fpr

DEFAULT_CS = (0.01, 0.1, 1.0, 10.0)
TARGET_FPR = 0.01  # at most 1% of real validation images may be called "likely AI"
TARGET_FNR = 0.05  # at most 5% of AI validation images may be called "no AI indicators"


def _class_counts(fs: FeatureSet) -> dict[str, int]:
    return {"real": int(np.sum(fs.y == 0)), "ai": int(np.sum(fs.y == 1))}


def _require_both_classes(fs: FeatureSet, name: str) -> None:
    counts = _class_counts(fs)
    if counts["real"] == 0 or counts["ai"] == 0:
        raise ValueError(f"{name} features need both real and AI images, got {counts}")


def licence_check(
    feature_sets: Sequence[FeatureSet], registry_path: Path, policy: LicensePolicy
) -> list[str]:
    registry = load_registry(registry_path)
    pairs = {
        (str(d), str(g) or None)
        for fs in feature_sets
        for d, g in zip(fs.dataset, fs.generator, strict=True)
    }
    return check_usage(registry, sorted(pairs, key=lambda p: (p[0], p[1] or "")), policy)


def choose_thresholds(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    ai = max(threshold_at_fpr(y, probs, TARGET_FPR), 0.5)
    real = min(threshold_at_fnr(y, probs, TARGET_FNR), 0.5)
    return {
        "ai_threshold": ai,
        "real_threshold": min(real, ai),
        "target_fpr": TARGET_FPR,
        "target_fnr": TARGET_FNR,
    }


def train_head(
    train: FeatureSet,
    val: FeatureSet,
    *,
    policy: LicensePolicy,
    registry_path: Path,
    cs: Sequence[float] = DEFAULT_CS,
    seed: int = 0,
) -> LinearHead:
    _require_both_classes(train, "training")
    _require_both_classes(val, "validation")
    for key in ("backbone", "crops", "feature_dim"):
        if train.meta.get(key) != val.meta.get(key):
            raise ValueError(
                f"train and val features differ in {key}: "
                f"{train.meta.get(key)!r} vs {val.meta.get(key)!r}"
            )
    warnings = licence_check([train, val], registry_path, policy)

    x = train.X.astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z_train = (x - mean) / scale
    z_val = (val.X.astype(np.float64) - mean) / scale

    best: tuple[float, float, LogisticRegression] | None = None
    search: list[dict[str, float]] = []
    for c in sorted(cs):
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced", random_state=seed)
        clf.fit(z_train, train.y)
        auc = float(roc_auc_score(val.y, clf.decision_function(z_val)))
        search.append({"C": c, "val_auc": auc})
        if best is None or auc > best[0] + 1e-6:  # ties go to the smaller (simpler) C
            best = (auc, c, clf)
    if best is None:
        raise ValueError("no regularisation values to search")
    _, best_c, clf = best

    head = LinearHead(
        mean=mean, scale=scale, coef=clf.coef_[0].copy(), intercept=float(clf.intercept_[0])
    )
    head.temperature = fit_temperature(head.logits(val.X), val.y)
    val_probs = head.predict_proba(val.X)
    thresholds = choose_thresholds(val.y, val_probs)

    created = datetime.now(UTC)
    head.meta = {
        "head_id": f"clip-lp-{created:%Y%m%dT%H%M%SZ}",
        "created_at": created.isoformat(),
        "tool_version": __version__,
        "backbone": train.meta.get("backbone"),
        "crops": train.meta.get("crops"),
        "feature_dim": head.dim,
        "license_policy": policy,
        "licence_warnings": warnings,
        "datasets": sorted({str(d) for fs in (train, val) for d in fs.dataset}),
        "generators": sorted({str(g) for fs in (train, val) for g in fs.generator if g}),
        "n_train": _class_counts(train),
        "n_val": _class_counts(val),
        "train_perturbation": train.meta.get("perturbation"),
        "C": best_c,
        "c_search": search,
        "temperature": head.temperature,
        "thresholds": thresholds,
        "val_metrics": binary_metrics(val.y, val_probs, thresholds["ai_threshold"]),
    }
    return head


def summarise(head: LinearHead) -> dict[str, Any]:
    m = head.meta.get("val_metrics", {})
    return {
        "head_id": head.meta.get("head_id"),
        "C": head.meta.get("C"),
        "temperature": round(head.temperature, 4),
        "val_auc": m.get("auc"),
        "val_eer": m.get("eer"),
        "val_tpr_at_fpr_1pct": m.get("tpr_at_fpr_1pct"),
        "thresholds": head.meta.get("thresholds"),
        "licence_warnings": head.meta.get("licence_warnings"),
    }
