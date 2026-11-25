"""Classification metrics for a binary AI-vs-real detector."""

from __future__ import annotations

from typing import Any

import numpy as np


def tpr_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += abs(float(y[mask].mean()) - float(p[mask].mean())) * mask.mean()
    return float(ece)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximises balanced accuracy."""
    candidates = np.unique(np.round(p, 4))
    if len(candidates) > 2000:
        candidates = np.quantile(p, np.linspace(0, 1, 2001))
    best_t, best_score = 0.5, -1.0
    pos, neg = y == 1, y == 0
    for t in candidates:
        pred = p >= t
        score = 0.5 * (pred[pos].mean() + (~pred[neg]).mean())
        if score > best_score:
            best_t, best_score = float(t), float(score)
    return best_t


def binary_metrics(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    band_low: float,
    band_high: float,
) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    pos, neg = y == 1, y == 0
    pred = p >= threshold
    out: dict[str, Any] = {
        "n": len(y),
        "n_real": int(neg.sum()),
        "n_ai": int(pos.sum()),
    }
    both = pos.any() and neg.any()
    out["roc_auc"] = float(roc_auc_score(y, p)) if both else None
    out["average_precision"] = float(average_precision_score(y, p)) if both else None
    out["accuracy"] = float((pred == pos).mean())
    out["tpr"] = float(pred[pos].mean()) if pos.any() else None
    out["fpr"] = float(pred[neg].mean()) if neg.any() else None
    out["balanced_accuracy"] = 0.5 * (out["tpr"] + (1 - out["fpr"])) if both else None
    out["tpr_at_fpr_1pct"] = tpr_at_fpr(y, p, 0.01) if both else None
    out["tpr_at_fpr_5pct"] = tpr_at_fpr(y, p, 0.05) if both else None
    out["brier"] = float(brier_score_loss(y, p)) if both else None
    out["ece"] = expected_calibration_error(y, p)
    high, low = p >= band_high, p <= band_low
    out["share_likely_ai"] = float(high.mean())
    out["share_no_indicators"] = float(low.mean())
    out["share_inconclusive"] = float(1 - high.mean() - low.mean())
    out["precision_likely_ai"] = float(y[high].mean()) if high.any() else None
    out["precision_no_indicators"] = float(1 - y[low].mean()) if low.any() else None
    return out
