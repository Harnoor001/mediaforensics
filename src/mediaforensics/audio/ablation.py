"""Layer and pooling ablation for the speech probe.

Every configuration is fitted on the training features with ``C`` chosen on
validation, exactly as the shipped probe. The configuration to ship is the one
with the best ROC-AUC on *validation-only systems* (systems never used for
training), so the choice rewards generalisation without looking at any test
set. Test-set AUCs are reported for information only.
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

from mediaforensics.audio.evaluate import EVAL_SETS, clip_probabilities
from mediaforensics.audio.train import AudioFeatureSet, fit_probe, load_features, part_layers
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig

logger = logging.getLogger(__name__)

# Layer subsets of a 24-layer encoder (XLS-R 300M); index 0 is the CNN output.
CONFIGS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("last layer", (24,), "mean+std"),
    ("layer 3", (3,), "mean+std"),
    ("layer 4", (4,), "mean+std"),
    ("layer 6", (6,), "mean+std"),
    ("layer 8", (8,), "mean+std"),
    ("layer 9", (9,), "mean+std"),
    ("layer 12", (12,), "mean+std"),
    ("layer 18", (18,), "mean+std"),
    ("layers 3-9 (every 3)", (3, 6, 9), "mean+std"),
    ("layers 4, 6, 8", (4, 6, 8), "mean+std"),
    ("layers 2-8 (every 2)", (2, 4, 6, 8), "mean+std"),
    ("layers 3-9 (every 3, mean only)", (3, 6, 9), "mean"),
    ("layers 6, 12, 18, 24", (6, 12, 18, 24), "mean+std"),
    ("layers 4-12 (every 2)", (4, 6, 8, 10, 12), "mean+std"),
    ("layers 6, 12, 18, 24 (mean only)", (6, 12, 18, 24), "mean"),
    ("layers 6, 12, 18, 24 (std only)", (6, 12, 18, 24), "std"),
)
C_GRID = (0.0003, 0.001, 0.003, 0.01)
REPORTED = ("val", "val_valsys", "asv19_heldout", "asv5_heldout", "mlaad_heldout", "itw")


def _auc(probe: LinearProbe, fs: AudioFeatureSet) -> float:
    from sklearn.metrics import roc_auc_score

    if len(set(fs.labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(fs.labels, clip_probabilities(probe, fs)))


def _slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def _fit_or_load(features_root: Path, name: str, layers: list[int], pooling: str) -> LinearProbe:
    """Fit one configuration (cached under ``features_root/ablation``)."""
    cache = features_root / "ablation" / _slug(name)
    if (cache / "probe.safetensors").is_file():
        return LinearProbe.load(cache)
    train = load_features(features_root / "train-train", layers, pooling)
    val = load_features(features_root / "val-clean", layers, pooling)
    dim = int(train.x.shape[1])
    fit = fit_probe(train, val, C_GRID, inplace=True)
    del train
    gc.collect()
    probe = LinearProbe(
        fit.mean,
        fit.scale,
        fit.coef,
        fit.intercept,
        ProbeConfig(
            backbone="ablation",
            layers=layers,
            feature_dim=dim,
            version="ablation",
            created_utc="",
            training={"c": fit.c, "val_auc_by_c": fit.auc_by_c, "pooling": pooling},
        ),
    )
    by_key = {es.key: es for es in EVAL_SETS}
    probe.config.validation_metrics = {
        key: _auc(probe, val.subset(by_key[key].mask(val))) for key in ("val", "val_valsys")
    }
    probe.save(cache)
    return probe


def run_ablation(
    features_root: Path,
    out_dir: Path,
    configs: tuple[tuple[str, tuple[int, ...], str], ...] = CONFIGS,
    with_test: bool = True,
) -> list[dict[str, Any]]:
    stored = part_layers(features_root / "train-train")
    rows: list[dict[str, Any]] = []
    by_key = {es.key: es for es in EVAL_SETS}
    for name, layers, pooling in configs:
        if not set(layers) <= set(stored):
            logger.info("skipping %s: layers not cached", name)
            continue
        lay = list(layers)
        probe = _fit_or_load(features_root, name, lay, pooling)
        row: dict[str, Any] = {
            "name": name,
            "layers": ",".join(map(str, layers)),
            "pooling": pooling,
            "features": probe.config.feature_dim,
            "c": probe.config.training["c"],
            **probe.config.validation_metrics,
        }
        if with_test:
            test = load_features(features_root / "test-clean", lay, pooling)
            for key in REPORTED[2:]:
                row[key] = _auc(probe, test.subset(by_key[key].mask(test)))
            del test
            gc.collect()
        rows.append(row)
        logger.info("%s: %s", name, {k: round(v, 4) for k, v in row.items() if k in REPORTED})
    best = max(rows, key=lambda r: r["val_valsys"]) if rows else None
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation.json").write_text(
        json.dumps({"rows": rows, "selected": best["name"] if best else None}, indent=2) + "\n",
        "utf-8",
    )
    lines = [
        "# Speech probe: layer and pooling ablation",
        "",
        "ROC-AUC of clip scores. Each row is a probe fitted on the same training windows with "
        "`C` chosen on validation. **Selection uses the 'validation-only systems' column** "
        "(systems never used for training); test columns are shown for information and were "
        "not used to choose.",
        "",
        "| Features | Dim | Validation | Val-only systems | ASVspoof 2019 held-out | "
        "ASVspoof 5 held-out | MLAAD held-out | In-the-Wild |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = "**" if best is not None and r is best else ""
        cells = " | ".join(f"{r[k]:.3f}" if k in r else "-" for k in REPORTED)
        lines.append(f"| {mark}{r['name']}{mark} | {r['features']:,} | {cells} |")
    (out_dir / "ablation.md").write_text("\n".join(lines) + "\n", "utf-8")
    return rows


def summarise(rows: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{r['name']:<36} val {r['val']:.4f}  val-only {r['val_valsys']:.4f}  itw {r['itw']:.4f}"
        for r in rows
    )
