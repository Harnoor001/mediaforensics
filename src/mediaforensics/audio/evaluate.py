"""Evaluate the speech probe on held-out systems, In-the-Wild and real-only sets.

Writes ``metrics.json`` and Markdown tables under ``docs/evaluation/audio``.
Besides the standard metrics (:func:`mediaforensics.training.metrics.
binary_metrics`) it reports the equal error rate (EER), the usual figure in
speech anti-spoofing, and the detection rate of every attack system.

Shortcut checks: for each corpus, how well would a classifier do that only
sees leading/trailing silence, duration, loudness or native sample rate? A
high value means the corpus has a shortcut; the probe never sees these
quantities directly (silence is trimmed, windows are standardised, audio is
resampled to 16 kHz), and the checks show whether its scores still track them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.audio.train import AudioFeatureSet
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.training.metrics import binary_metrics

logger = logging.getLogger(__name__)

Mask = Callable[[AudioFeatureSet], np.ndarray]


def eer(y: np.ndarray, p: np.ndarray) -> float | None:
    """Equal error rate: where the false-positive and false-negative rates cross."""
    from sklearn.metrics import roc_curve

    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return None
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


@dataclass(frozen=True)
class EvalSet:
    key: str
    title: str
    split: str  # which cached split the clips live in
    mask: Mask
    note: str = ""


def _src(fs: AudioFeatureSet, *names: str) -> np.ndarray:
    return np.isin(fs.clips["source"], names)


def _sub(fs: AudioFeatureSet, *names: str) -> np.ndarray:
    return np.isin(fs.clips["subset"], names)


def _lang(fs: AudioFeatureSet, lang: str) -> np.ndarray:
    return np.asarray(fs.clips["language"] == lang)


EVAL_SETS: tuple[EvalSet, ...] = (
    EvalSet("val", "Validation (all sources)", "val", lambda f: np.ones(len(f), bool)),
    EvalSet(
        "val_valsys",
        "Validation: systems not used for training",
        "val",
        lambda f: _sub(f, "bonafide", "valsys") & ~_src(f, "librispeech"),
    ),
    EvalSet(
        "asv19_heldout",
        "ASVspoof 2019 LA: held-out systems A10, A17-A19",
        "test",
        lambda f: _src(f, "asv19") & _sub(f, "bonafide", "heldout"),
    ),
    EvalSet(
        "asv19_seen",
        "ASVspoof 2019 LA: training systems, unseen speakers",
        "test",
        lambda f: _src(f, "asv19") & _sub(f, "bonafide", "seen"),
    ),
    EvalSet(
        "asv5_heldout",
        "ASVspoof 5: held-out attacks A25-A32",
        "test",
        lambda f: _src(f, "asv5") & _sub(f, "bonafide", "heldout"),
    ),
    EvalSet(
        "mlaad_heldout",
        "MLAAD English: 15 held-out TTS systems",
        "test",
        lambda f: _src(f, "mlaad") & _lang(f, "en") & _sub(f, "bonafide", "heldout"),
    ),
    EvalSet(
        "mlaad_de",
        "MLAAD German: 15 systems (cross-language)",
        "test",
        lambda f: _src(f, "mlaad") & _lang(f, "de"),
    ),
    EvalSet("itw", "In-the-Wild (real-world deepfakes)", "test", lambda f: _src(f, "itw")),
    EvalSet(
        "librispeech",
        "LibriSpeech test-clean/other (real only)",
        "test",
        lambda f: _src(f, "librispeech"),
    ),
    EvalSet(
        "peoples",
        "People's Speech test (real only: lectures, meetings, radio)",
        "test",
        lambda f: _src(f, "peoples"),
    ),
)
BOOTSTRAP = 200


def clip_probabilities(probe: LinearProbe, fs: AudioFeatureSet) -> np.ndarray:
    return np.asarray(probe.calibrate(fs.clip_logits(probe.decision(fs.x))))


def set_metrics(probe: LinearProbe, fs: AudioFeatureSet) -> dict[str, Any]:
    cfg = probe.config
    p = clip_probabilities(probe, fs)
    y = fs.labels
    out = binary_metrics(y, p, cfg.threshold, cfg.band_low, cfg.band_high)
    out["eer"] = eer(y, p)
    out.update(bootstrap_ci(y, p))
    return out


def bootstrap_ci(y: np.ndarray, p: np.ndarray, rounds: int = BOOTSTRAP) -> dict[str, Any]:
    """95% percentile intervals for ROC-AUC and EER (clips resampled with replacement)."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return {}
    rng = np.random.default_rng(0)
    aucs: list[float] = []
    eers: list[float] = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        e = eer(y[idx], p[idx])
        if e is None:
            continue
        aucs.append(float(roc_auc_score(y[idx], p[idx])))
        eers.append(e)
    return {
        "roc_auc_ci": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "eer_ci": [float(np.percentile(eers, 2.5)), float(np.percentile(eers, 97.5))],
    }


def per_system(probe: LinearProbe, fs: AudioFeatureSet) -> dict[str, dict[str, Any]]:
    """Detection rate at the threshold and share in the 'likely' band, per spoof system."""
    cfg = probe.config
    p = clip_probabilities(probe, fs)
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(fs.clips["system"].tolist())):
        m = fs.clips["system"] == key
        pk = p[m]
        out[str(key)] = {
            "n": int(m.sum()),
            "detected": float((pk >= cfg.threshold).mean()),
            "likely_band": float((pk >= cfg.band_high).mean()),
            "no_indicator_band": float((pk <= cfg.band_low).mean()),
            "median_p": float(np.median(pk)),
            "native_sr": int(np.median(fs.clips["native_sr"][m].astype(np.float64))),
        }
    return out


SHORTCUT_FEATURES = ("lead_s", "trail_s", "duration_s", "speech_s", "level_db")
# Categorical properties: scored by target encoding (each value -> its spoof
# rate on the same clips), an optimistic upper bound on what they reveal.
CATEGORICAL_SHORTCUTS = ("native_sr", "codec")


def shortcut_aucs(fs: AudioFeatureSet, probe: LinearProbe | None = None) -> dict[str, Any]:
    """Single-feature ROC-AUC (max of either direction) per corpus, and the probe's for reference.

    ``level_db`` is measured after degradation (train view) or as decoded.
    """
    from sklearn.metrics import roc_auc_score

    out: dict[str, Any] = {}
    p = clip_probabilities(probe, fs) if probe is not None else None
    for source in sorted(set(fs.clips["source"].tolist())):
        m = fs.clips["source"] == source
        y = fs.labels[m]
        if y.min() == y.max():
            continue
        row: dict[str, Any] = {"n": int(m.sum())}
        for feat in SHORTCUT_FEATURES:
            v = fs.clips[feat][m].astype(np.float64)
            if np.ptp(v) == 0:
                row[feat] = 0.5
                continue
            auc = float(roc_auc_score(y, v))
            row[feat] = round(max(auc, 1 - auc), 3)
        for feat in CATEGORICAL_SHORTCUTS:
            values = fs.clips[feat][m].astype(str)
            rates = {v: float(y[values == v].mean()) for v in set(values.tolist())}
            encoded = np.array([rates[v] for v in values.tolist()])
            row[feat] = round(float(roc_auc_score(y, encoded)), 3) if len(rates) > 1 else 0.5
        if p is not None:
            row["probe"] = round(float(roc_auc_score(y, p[m])), 3)
            # Does the probe's score follow silence length among bona fide clips?
            bona = y == 0
            if bona.sum() > 10:
                lead = fs.clips["lead_s"][m][bona].astype(np.float64)
                if np.ptp(lead) > 0:
                    row["probe_vs_lead_corr_bonafide"] = round(
                        float(np.corrcoef(lead, p[m][bona])[0, 1]), 3
                    )
        out[source] = row
    return out


def evaluate(
    probe: LinearProbe,
    sets: dict[str, AudioFeatureSet],
    out_dir: Path | None = None,
    eval_sets: tuple[EvalSet, ...] = EVAL_SETS,
) -> dict[str, Any]:
    """Metrics for every evaluation set whose split is in ``sets`` (keys: split names)."""
    results: dict[str, Any] = {"sets": {}, "systems": {}, "codecs": {}}
    for es in eval_sets:
        fs = sets.get(es.split)
        if fs is None:
            continue
        mask = es.mask(fs)
        if not mask.any():
            continue
        sub = fs.subset(mask)
        metrics = set_metrics(probe, sub)
        metrics["title"] = es.title
        results["sets"][es.key] = metrics
        spoof = sub.subset(sub.labels == 1)
        if len(spoof):
            results["systems"][es.key] = per_system(probe, spoof)
        logger.info(
            "%-15s n=%5d AUC=%s EER=%s",
            es.key,
            metrics["n"],
            None if metrics["roc_auc"] is None else round(metrics["roc_auc"], 4),
            None if metrics["eer"] is None else round(metrics["eer"], 4),
        )
    test = sets.get("test")
    if test is not None:
        asv5 = test.subset(_src(test, "asv5"))
        if len(asv5):
            cfg = probe.config
            p = clip_probabilities(probe, asv5)
            for codec in sorted(set(asv5.clips["codec"].tolist())):
                m = asv5.clips["codec"] == codec
                y = asv5.labels[m]
                results["codecs"][str(codec)] = {
                    "n": int(m.sum()),
                    "eer": eer(y, p[m]),
                    "fpr": float((p[m][y == 0] >= cfg.threshold).mean())
                    if (y == 0).any()
                    else None,
                    "tpr": float((p[m][y == 1] >= cfg.threshold).mean())
                    if (y == 1).any()
                    else None,
                }
        results["shortcuts_test"] = shortcut_aucs(test, probe)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    return results
