"""Fit the speech probe on cached window features, calibrate it, set its bands.

Follows :mod:`mediaforensics.training.train` (the image probe):

* standardised features, L2 logistic regression with balanced class weights,
  ``C`` chosen by validation ROC-AUC;
* the probe is fitted on *windows*, but the product scores *clips* (mean
  window logit), so model selection, Platt calibration, the decision threshold
  and the bands all use clip-level validation scores;
* bands at 2% validation tails: "likely synthetic" starts where at most 2% of
  validation bona fide clips score higher, "no indicators" ends where at most
  2% of validation spoofed clips score lower.

Validation contains held-out speakers of the training systems *and* systems
never used for training (see :func:`mediaforensics.audio.datasets.assign`).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.audio.detector import FeatureSpec, flatten
from mediaforensics.audio.preprocess import MIN_SPEECH_RATIO
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig
from mediaforensics.training.metrics import best_threshold, binary_metrics

logger = logging.getLogger(__name__)

C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
BAND_QUANTILE = 0.02
CLIP_COLUMNS = (
    "clip_id",
    "label",
    "source",
    "system",
    "subset",
    "speaker",
    "language",
    "duration_s",
    "speech_s",
    "lead_s",
    "trail_s",
    "native_sr",
    "codec",
    "level_db",
)


@dataclass
class AudioFeatureSet:
    x: np.ndarray  # (windows, features) float32
    win_clip: np.ndarray  # (windows,) index into the clip columns
    win_speech: np.ndarray  # (windows,)
    aug: np.ndarray  # (clips,) degradation applied
    clips: dict[str, np.ndarray]

    @property
    def labels(self) -> np.ndarray:
        return self.clips["label"].astype(np.int64)

    @property
    def window_labels(self) -> np.ndarray:
        return np.asarray(self.labels[self.win_clip])

    def __len__(self) -> int:
        return len(self.clips["label"])

    def subset(self, mask: np.ndarray) -> AudioFeatureSet:
        """Keep the clips where ``mask`` is true (and their windows)."""
        keep = np.flatnonzero(mask)
        remap = -np.ones(len(self), dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        wmask = mask[self.win_clip]
        return AudioFeatureSet(
            self.x[wmask],
            remap[self.win_clip[wmask]],
            self.win_speech[wmask],
            self.aug[keep],
            {k: v[keep] for k, v in self.clips.items()},
        )

    def clip_logits(self, window_logits: np.ndarray) -> np.ndarray:
        """Mean window logit per clip, over windows with speech (all if none)."""
        n = len(self)
        used = (self.win_speech >= MIN_SPEECH_RATIO).astype(np.float64)
        sums = np.bincount(self.win_clip, weights=window_logits * used, minlength=n)
        counts = np.bincount(self.win_clip, weights=used, minlength=n)
        all_sums = np.bincount(self.win_clip, weights=window_logits, minlength=n)
        all_counts = np.maximum(np.bincount(self.win_clip, minlength=n), 1)
        return np.asarray(
            np.where(counts > 0, sums / np.maximum(counts, 1e-9), all_sums / all_counts)
        )


def part_layers(split_dir: Path) -> list[int]:
    meta = json.loads((split_dir / "backbone.json").read_text(encoding="utf-8"))
    return [int(i) for i in meta["layers"]]


def load_features(
    split_dir: Path,
    layers: list[int],
    pooling: str = "mean+std",
    sources: tuple[str, ...] | None = None,
) -> AudioFeatureSet:
    """Load cached parts, keeping the requested encoder layers and pooling."""
    stored = part_layers(split_dir)
    try:
        pos = [stored.index(i) for i in layers]
    except ValueError as exc:
        raise ValueError(f"layers {layers} not all in the cached features {stored}") from exc
    parts = sorted(p for p in (split_dir / "parts").glob("*.npz") if ".tmp" not in p.name)
    if sources is not None:
        parts = [p for p in parts if p.name.split("--", 1)[0] in sources]
    xs, win_clip, win_speech, augs = [], [], [], []
    cols: dict[str, list[np.ndarray]] = {c: [] for c in CLIP_COLUMNS}
    offset = 0
    for part in parts:
        with np.load(part) as z:
            if "label" not in z.files or len(z["label"]) == 0:
                continue  # a raw part with no clips in this split
            xs.append(flatten(z["feats"][:, pos], pooling))
            win_clip.append(z["win_clip"].astype(np.int64) + offset)
            win_speech.append(z["win_speech"].astype(np.float32))
            augs.append(z["aug"])
            for c in CLIP_COLUMNS:
                cols[c].append(z[c])
            offset += len(z["label"])
    if not xs:
        raise FileNotFoundError(f"no feature parts in {split_dir}")
    return AudioFeatureSet(
        np.concatenate(xs),
        np.concatenate(win_clip),
        np.concatenate(win_speech),
        np.concatenate(augs),
        {c: np.concatenate(v) for c, v in cols.items()},
    )


def concat_sets(*sets: AudioFeatureSet) -> AudioFeatureSet:
    offsets = np.cumsum([0] + [len(s) for s in sets[:-1]])
    return AudioFeatureSet(
        np.concatenate([s.x for s in sets]),
        np.concatenate([s.win_clip + o for s, o in zip(sets, offsets, strict=True)]),
        np.concatenate([s.win_speech for s in sets]),
        np.concatenate([s.aug for s in sets]),
        {c: np.concatenate([s.clips[c] for s in sets]) for c in sets[0].clips},
    )


@dataclass
class FitResult:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    c: float
    val_auc: float
    auc_by_c: dict[str, float]


def fit_probe(
    train: AudioFeatureSet,
    val: AudioFeatureSet,
    c_grid: tuple[float, ...] = C_GRID,
    inplace: bool = False,
) -> FitResult:
    """Standardise, then pick ``C`` by clip-level validation ROC-AUC.

    ``inplace=True`` standardises ``train.x`` in place to save memory; the
    training set must not be used afterwards.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    mean = train.x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train.x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    if inplace:
        xtr = train.x
        xtr -= mean
        xtr /= scale
    else:
        xtr = ((train.x - mean) / scale).astype(np.float32)
    xva = ((val.x - mean) / scale).astype(np.float32)
    ytr = train.window_labels
    best: tuple[float, float, Any] | None = None
    auc_by_c: dict[str, float] = {}
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        clf.fit(xtr, ytr)
        z = val.clip_logits(clf.decision_function(xva))
        auc = float(roc_auc_score(val.labels, z))
        auc_by_c[str(c)] = round(auc, 5)
        logger.info("C=%g val clip AUC=%.4f", c, auc)
        if best is None or auc > best[0] + 1e-4:
            best = (auc, c, clf)
    assert best is not None
    auc, c, clf = best
    return FitResult(
        mean.astype(np.float32),
        scale,
        clf.coef_[0].astype(np.float32),
        float(clf.intercept_[0]),
        float(c),
        auc,
        auc_by_c,
    )


def calibrate(
    z_val: np.ndarray, y_val: np.ndarray
) -> tuple[float, float, float, float, float, np.ndarray]:
    """Platt scaling plus threshold and 2%-tail bands; returns (a, b, t, low, high, p)."""
    from sklearn.linear_model import LogisticRegression

    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(z_val.reshape(-1, 1), y_val)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p = 1.0 / (1.0 + np.exp(-(a * z_val + b)))
    threshold = best_threshold(y_val, p)
    band_high = float(np.quantile(p[y_val == 0], 1 - BAND_QUANTILE))
    band_low = float(np.quantile(p[y_val == 1], BAND_QUANTILE))
    if band_low > band_high:
        band_low = band_high = threshold
    return a, b, threshold, min(band_low, threshold), max(band_high, threshold), p


def train_probe(
    train: AudioFeatureSet,
    val: AudioFeatureSet,
    spec: FeatureSpec,
    out_dir: Path,
    version: str = "1.0.0",
    runtime: str | None = None,
    c_grid: tuple[float, ...] = C_GRID,
) -> LinearProbe:
    fit = fit_probe(train, val, c_grid)
    probe = LinearProbe(
        fit.mean,
        fit.scale,
        fit.coef,
        fit.intercept,
        ProbeConfig(
            backbone=spec.backbone,
            layers=list(spec.layers),
            feature_dim=int(train.x.shape[1]),
            version=version,
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
    z_val = val.clip_logits(probe.decision(val.x))
    a, b, t, low, high, p_val = calibrate(z_val, val.labels)
    cfg = probe.config
    cfg.platt_a, cfg.platt_b, cfg.threshold, cfg.band_low, cfg.band_high = a, b, t, low, high
    cfg.input = f"audio-windows-{spec.window_s:g}s-{spec.pooling}"
    cfg.validation_metrics = binary_metrics(val.labels, p_val, t, low, high)
    train_labels = train.labels
    systems = Counter(train.clips["system"][train_labels == 1].tolist())
    sources = Counter(
        f"{s}:{'spoof' if y else 'bonafide'}"
        for s, y in zip(train.clips["source"].tolist(), train_labels.tolist(), strict=True)
    )
    cfg.training = {
        "datasets": {
            "asv19": "ASVspoof 2019 LA eval partition (ODC-By 1.0)",
            "asv5": "ASVspoof 5 eval partition (ODC-By 1.0)",
            "mlaad": "MLAAD-tiny (spoof CC BY-NC 4.0; bona fide M-AILABS licence)",
            "librispeech": "LibriSpeech (CC BY 4.0)",
        },
        "n_train_clips": len(train),
        "n_train_windows": len(train.x),
        "n_train_spoof": int(train_labels.sum()),
        "n_train_bonafide": int((train_labels == 0).sum()),
        "n_val_clips": len(val),
        "train_systems": dict(systems.most_common()),
        "train_sources": dict(sources),
        "augmentation": (
            "same for both classes: band limiting via 8-44.1 kHz (p=0.15), white/pink noise "
            "15-40 dB SNR (p=0.25), gain -20..+6 dB with clipping (p=0.2), MP3/AAC/Opus "
            "re-encode 12-192 kbit/s (p=0.5); leading/trailing silence trimmed"
        ),
        "classifier": f"logistic regression, C={fit.c}, class_weight=balanced",
        "feature_runtime": runtime,
        "val_auc_by_c": fit.auc_by_c,
        "selection": "C by clip-level validation ROC-AUC",
    }
    probe.save(out_dir)
    spec.save(out_dir)
    logger.info("saved probe to %s (val clip AUC %.4f)", out_dir, fit.val_auc)
    return probe
