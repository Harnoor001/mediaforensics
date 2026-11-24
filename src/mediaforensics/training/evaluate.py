"""Evaluate a trained head on a held-out feature set.

Reports overall metrics, metrics per generator (each generator's fakes against all real
images) and per dataset. Per-generator numbers are what reveal whether the detector
generalises: a high overall AUC can hide a generator it misses entirely.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.detectors.linear_head import LinearHead
from mediaforensics.training.features import FeatureSet
from mediaforensics.training.metrics import binary_metrics


def evaluate(head: LinearHead, fs: FeatureSet) -> dict[str, Any]:
    if fs.meta.get("backbone") and head.meta.get("backbone") not in (None, fs.meta["backbone"]):
        raise ValueError(
            f"features use backbone {fs.meta['backbone']!r}, head expects "
            f"{head.meta.get('backbone')!r}"
        )
    threshold = head.thresholds.get("ai_threshold", 0.5)
    probs = head.predict_proba(fs.X)
    trained_on = set(head.meta.get("generators", []))

    per_generator: dict[str, Any] = {}
    real_mask = fs.y == 0
    for gen in sorted({str(g) for g in fs.generator if g}):
        mask = real_mask | (fs.generator == gen)
        metrics = binary_metrics(fs.y[mask], probs[mask], threshold)
        metrics["seen_in_training"] = gen in trained_on
        per_generator[gen] = metrics

    per_dataset: dict[str, Any] = {}
    for ds in sorted({str(d) for d in fs.dataset}):
        mask = fs.dataset == ds
        per_dataset[ds] = binary_metrics(fs.y[mask], probs[mask], threshold)

    unseen = [g for g, m in per_generator.items() if not m["seen_in_training"]]
    unseen_mask = real_mask | np.isin(fs.generator, unseen)
    return {
        "head": {
            "head_id": head.meta.get("head_id"),
            "version": head.version,
            "license_policy": head.meta.get("license_policy"),
        },
        "features": {
            "perturbation": fs.meta.get("perturbation"),
            "backbone": fs.meta.get("backbone"),
            "n": len(fs),
        },
        "overall": binary_metrics(fs.y, probs, threshold),
        "unseen_generators": (
            {
                "generators": unseen,
                **binary_metrics(fs.y[unseen_mask], probs[unseen_mask], threshold),
            }
            if unseen
            else None
        ),
        "per_generator": per_generator,
        "per_dataset": per_dataset,
    }


def _fmt(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, float) else ("-" if value is None else str(value))


def to_markdown(result: dict[str, Any], title: str) -> str:
    cols = ["n_real", "n_ai", "auc", "eer", "tpr_at_fpr_1pct", "fpr", "tpr", "ece"]
    lines = [
        f"# {title}",
        "",
        f"Head `{result['head']['version']}`, perturbation `{result['features']['perturbation']}`.",
        "",
        "| slice | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]

    def row(name: str, m: dict[str, Any]) -> None:
        lines.append(f"| {name} | " + " | ".join(_fmt(m.get(c)) for c in cols) + " |")

    row("**overall**", result["overall"])
    if result.get("unseen_generators"):
        row("**unseen generators**", result["unseen_generators"])
    for gen, m in result["per_generator"].items():
        row(f"gen: {gen}" + ("" if m["seen_in_training"] else " (unseen)"), m)
    for ds, m in result["per_dataset"].items():
        row(f"dataset: {ds}", m)
    return "\n".join(lines) + "\n"


def write_report(result: dict[str, Any], out_dir: Path, name: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    md_path = out_dir / f"{name}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(result, f"Evaluation: {name}"), encoding="utf-8")
    return json_path, md_path
