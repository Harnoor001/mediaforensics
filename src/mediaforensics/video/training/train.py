"""Fit the video probe on cached clip features, calibrate it and set decision bands.

* Training data: the ``train`` view (augmented) of AIGVDBench clips from the
  seen generator families plus real clips; validation data: the ``clean``
  view of the validation split (seen families only). Held-out families are
  never touched here.
* Logistic regression on standardised aggregated features. The feature blocks
  (mean / std / max / temporal) and ``C`` are chosen by validation ROC-AUC.
* AI clips are weighted by 1/sqrt(clips in their family), so a family with
  four variants (CogVideoX) does not dominate; both classes then carry equal
  total weight.
* Platt scaling on validation; the threshold maximises validation balanced
  accuracy; the "likely AI" band starts where at most 2% of validation real
  clips score higher and the "no indicators" band ends where at most 2% of
  validation AI clips score lower (as for the image probe).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.detectors.backbone import DEFAULT_BACKBONE, DEFAULT_LAYERS
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig
from mediaforensics.training.metrics import best_threshold, binary_metrics
from mediaforensics.video.aggregate import aggregate_many
from mediaforensics.video.data.sources import AIGVDBENCH_LICENSE, HELD_OUT_FAMILIES
from mediaforensics.video.training.extract import ClipFeatures, load_clip_features

logger = logging.getLogger(__name__)

C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
BAND_QUANTILE = 0.02
BLOCK_VARIANTS: tuple[tuple[str, ...], ...] = (
    ("mean",),
    ("mean", "std"),
    ("mean", "std", "max"),
    ("mean", "std", "temporal"),
    ("mean", "std", "max", "temporal"),
)


@dataclass
class Fit:
    blocks: tuple[str, ...]
    c: float
    val_auc: float
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    auc_by_c: dict[str, float]


def family_weights(labels: np.ndarray, families: np.ndarray) -> np.ndarray:
    """1/sqrt(family size) for AI rows; classes rescaled to equal total weight."""
    w = np.ones(len(labels), dtype=np.float64)
    ai = labels == 1
    counts = Counter(families[ai].tolist())
    w[ai] = [1.0 / np.sqrt(counts[f]) for f in families[ai]]
    for cls in (0, 1):
        mask = labels == cls
        if mask.any():
            w[mask] *= (len(labels) / 2) / w[mask].sum()
    return w


def training_sets(
    features_dir: Path, extra_real_views: Sequence[str] = ()
) -> tuple[ClipFeatures, ClipFeatures]:
    """Training and validation clips; optionally extra real clips from other views.

    ``extra_real_views`` (e.g. ``("matched",)``) adds those views' real clips of
    the train split to training and of the val split to validation, so that
    model selection and the decision bands also see real footage at
    generator-like resolutions, not only 1080p originals.
    """
    train = load_clip_features(features_dir, "train")
    train = train.subset(
        (train.splits == "train") & ~np.isin(train.families, list(HELD_OUT_FAMILIES))
    )
    clean = load_clip_features(features_dir, "clean")
    val = clean.subset((clean.splits == "val") & ~np.isin(clean.families, list(HELD_OUT_FAMILIES)))
    for view in extra_real_views:
        extra = load_clip_features(features_dir, view)
        real = extra.labels == 0
        train = train.concat(extra.subset(real & (extra.splits == "train")))
        val = val.concat(extra.subset(real & (extra.splits == "val")))
    return train, val


def fit_blocks(
    train: ClipFeatures, val: ClipFeatures, blocks: Sequence[str], c_grid: Sequence[float] = C_GRID
) -> Fit:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    xtr = aggregate_many(train.feats, blocks)
    xva = aggregate_many(val.feats, blocks)
    mean = xtr.mean(axis=0)
    scale = xtr.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    ztr, zva = (xtr - mean) / scale, (xva - mean) / scale
    weights = family_weights(train.labels, train.families)
    best: tuple[float, float, Any] | None = None
    auc_by_c: dict[str, float] = {}
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=5000)
        clf.fit(ztr, train.labels, sample_weight=weights)
        auc = float(roc_auc_score(val.labels, clf.decision_function(zva)))
        auc_by_c[str(c)] = round(auc, 5)
        logger.info("blocks=%s C=%g val AUC=%.4f", "+".join(blocks), c, auc)
        if best is None or auc > best[0] + 1e-4:
            best = (auc, c, clf)
    assert best is not None
    auc, c, clf = best
    return Fit(
        tuple(blocks),
        c,
        auc,
        mean.astype(np.float32),
        scale.astype(np.float32),
        clf.coef_[0].astype(np.float32),
        float(clf.intercept_[0]),
        auc_by_c,
    )


def calibrate(
    fit: Fit, val: ClipFeatures
) -> tuple[float, float, float, float, float, dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression

    z = ((aggregate_many(val.feats, fit.blocks) - fit.mean) / fit.scale) @ fit.coef + fit.intercept
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(z.reshape(-1, 1), val.labels)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p = 1.0 / (1.0 + np.exp(-(a * z + b)))
    threshold = best_threshold(val.labels, p)
    band_high = float(np.quantile(p[val.labels == 0], 1 - BAND_QUANTILE))
    band_low = float(np.quantile(p[val.labels == 1], BAND_QUANTILE))
    if band_low > band_high:
        band_low = band_high = threshold
    band_low, band_high = min(band_low, threshold), max(band_high, threshold)
    return (
        a,
        b,
        threshold,
        band_low,
        band_high,
        binary_metrics(val.labels, p, threshold, band_low, band_high),
    )


def runtime_info(features_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "backbone": DEFAULT_BACKBONE,
        "layers": list(DEFAULT_LAYERS),
        "runtime": None,
        "n_frames": 16,
    }
    meta = features_dir / "runtime.json"
    if meta.is_file():
        info.update(json.loads(meta.read_text(encoding="utf-8")))
    return info


def train_video_probe(
    features_dir: Path,
    out_dir: Path,
    version: str = "1.0.0",
    variants: Sequence[tuple[str, ...]] = BLOCK_VARIANTS,
    ablation_path: Path | None = None,
    extra_real_views: Sequence[str] = (),
) -> LinearProbe:
    train, val = training_sets(features_dir, extra_real_views)
    logger.info(
        "train %d clips (AI %d), val %d (AI %d)",
        len(train),
        int(train.labels.sum()),
        len(val),
        int(val.labels.sum()),
    )
    fits = [fit_blocks(train, val, blocks) for blocks in variants]
    ablation = {"+".join(f.blocks): {"val_auc": round(f.val_auc, 5), "C": f.c} for f in fits}
    if ablation_path is not None:
        ablation_path.parent.mkdir(parents=True, exist_ok=True)
        ablation_path.write_text(json.dumps(ablation, indent=2) + "\n", encoding="utf-8")
    # Prefer fewer blocks unless more blocks clearly help on validation.
    chosen = fits[0]
    for f in fits[1:]:
        if f.val_auc > chosen.val_auc + 0.002:
            chosen = f
    a, b, threshold, band_low, band_high, metrics = calibrate(chosen, val)
    info = runtime_info(features_dir)
    gens = Counter(train.generators[train.labels == 1].tolist())
    config = ProbeConfig(
        backbone=str(info["backbone"]),
        layers=[int(i) for i in info["layers"]],
        feature_dim=int(chosen.coef.shape[0]),
        version=version,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platt_a=a,
        platt_b=b,
        threshold=threshold,
        band_low=band_low,
        band_high=band_high,
        input="video-aggregate",
        training={
            "blocks": list(chosen.blocks),
            "n_frames": int(info["n_frames"]),
            "frame_feature_dim": int(train.feats.shape[2]),
            "dataset": AIGVDBENCH_LICENSE,
            "n_train": len(train),
            "n_train_ai": int(train.labels.sum()),
            "n_train_real": int((train.labels == 0).sum()),
            "train_generators": dict(sorted(gens.items())),
            "train_families": sorted(set(train.families[train.labels == 1].tolist())),
            "held_out_families": sorted(HELD_OUT_FAMILIES),
            "n_val": len(val),
            "n_val_real": int((val.labels == 0).sum()),
            "extra_real_views": list(extra_real_views),
            "augmentation": (
                "per clip, both classes: H.264 re-encode at a random 240-720 px short side, "
                "CRF 18-32 (p=0.8); then, the same for every frame: random downscale (short "
                "side 256-1024, p=0.7), Gaussian blur (p=0.1), JPEG q65-100 (p=0.9), random "
                "crop position"
            ),
            "frame_preprocessing": "letterbox trim, short side 224, centred 224 px crop",
            "classifier": f"logistic regression, C={chosen.c}, family-balanced sample weights",
            "C": chosen.c,
            "feature_runtime": info["runtime"],
            "val_auc_by_c": chosen.auc_by_c,
            "block_ablation_val_auc": ablation,
        },
        validation_metrics=metrics,
    )
    probe = LinearProbe(chosen.mean, chosen.scale, chosen.coef, chosen.intercept, config)
    probe.save(out_dir)
    logger.info(
        "saved video probe (%s, val AUC %.4f) to %s",
        "+".join(chosen.blocks),
        chosen.val_auc,
        out_dir,
    )
    return probe
