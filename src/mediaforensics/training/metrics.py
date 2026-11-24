"""Detection metrics. Label 1 = AI-generated (positive class), 0 = real."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _both_classes(y: np.ndarray) -> bool:
    return bool(np.any(y == 1) and np.any(y == 0))


def equal_error_rate(y: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if np.any(ok) else 0.0


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold t such that at most ``target_fpr`` of real images score >= t."""
    real = np.sort(scores[y == 0])[::-1]
    if real.size == 0:
        raise ValueError("no real images")
    k = int(np.floor(target_fpr * real.size))
    return float(np.nextafter(real[min(k, real.size - 1)], np.inf))


def threshold_at_fnr(y: np.ndarray, scores: np.ndarray, target_fnr: float) -> float:
    """Largest threshold t such that at most ``target_fnr`` of AI images score <= t."""
    fake = np.sort(scores[y == 1])
    if fake.size == 0:
        raise ValueError("no AI-generated images")
    k = int(np.floor(target_fnr * fake.size))
    return float(np.nextafter(fake[min(k, fake.size - 1)], -np.inf))


def expected_calibration_error(y: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if np.any(mask):
            ece += mask.mean() * abs(probs[mask].mean() - y[mask].mean())
    return float(ece)


def binary_metrics(y: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs >= threshold
    out: dict[str, Any] = {
        "n_real": int(np.sum(y == 0)),
        "n_ai": int(np.sum(y == 1)),
        "threshold": float(threshold),
        "accuracy": float(np.mean(pred == (y == 1))),
        "brier": float(np.mean((probs - y) ** 2)),
        "ece": expected_calibration_error(y, probs),
    }
    if np.any(y == 0):
        out["fpr"] = float(np.mean(pred[y == 0]))
    if np.any(y == 1):
        out["tpr"] = float(np.mean(pred[y == 1]))
    if _both_classes(y):
        out.update(
            auc=float(roc_auc_score(y, probs)),
            average_precision=float(average_precision_score(y, probs)),
            eer=equal_error_rate(y, probs),
            tpr_at_fpr_1pct=tpr_at_fpr(y, probs, 0.01),
            tpr_at_fpr_5pct=tpr_at_fpr(y, probs, 0.05),
            balanced_accuracy=float((out["tpr"] + 1.0 - out["fpr"]) / 2.0),
        )
    return out
