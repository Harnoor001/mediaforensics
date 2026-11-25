"""Ablation: which CLIP features does the probe need?

Trains the same logistic-regression probe on different slices of the cached
features and reports ROC-AUC on every evaluation split. Writes a Markdown
table to docs/evaluation/ablation.md.

    python scripts/ablation.py [--features ~/.cache/mediaforensics/features]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mediaforensics.training.features import load_view

HIDDEN = 1024  # CLIP ViT-L/14 width
LAYERS = (12, 16, 20, 24)


def block(layer: int) -> slice:
    i = LAYERS.index(layer)
    return slice(i * HIDDEN, (i + 1) * HIDDEN)


PROJ = slice(len(LAYERS) * HIDDEN, len(LAYERS) * HIDDEN + 768)

VARIANTS: dict[str, list[slice]] = {
    "Final projected embedding only (UnivFD-style)": [PROJ],
    "Layer 24 CLS only": [block(24)],
    "Layer 16 CLS only": [block(16)],
    "Layer 12 CLS only": [block(12)],
    "Layers 12+16+20+24 CLS + embedding (this project)": [
        *(block(lyr) for lyr in LAYERS),
        PROJ,
    ],
}
EVAL = [
    ("validation", "clean", "Validation"),
    ("test", "clean", "Test (unseen generators)"),
    ("test", "heavy", "Test, heavy recompression*"),
    ("reddit", "clean", "Reddit"),
]


def take(x: np.ndarray, parts: list[slice]) -> np.ndarray:
    return np.concatenate([x[:, p] for p in parts], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, default=Path.home() / ".cache" / "mediaforensics" / "features"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/evaluation/ablation.md"))
    args = parser.parse_args()

    train = load_view(args.features / "train", "train")
    val = load_view(args.features / "validation", "clean")
    evals = {label: load_view(args.features / split, view) for split, view, label in EVAL}

    header = "| Features | Dim | " + " | ".join(label for *_, label in EVAL) + " |"
    lines = [
        "# Feature ablation",
        "",
        f"Same probe (standardised logistic regression, C chosen on validation) trained on "
        f"{len(train):,} augmented OpenFake images; ROC-AUC per evaluation set.",
        "",
        header,
        "|" + "---|" * (2 + len(EVAL)),
    ]
    for name, parts in VARIANTS.items():
        xtr = take(train.features, parts)
        mean, std = xtr.mean(0), xtr.std(0) + 1e-6
        best = None
        for c in (0.001, 0.003, 0.01, 0.03, 0.1):
            clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
            clf.fit((xtr - mean) / std, train.labels)
            auc = roc_auc_score(
                val.labels, clf.decision_function((take(val.features, parts) - mean) / std)
            )
            if best is None or auc > best[0]:
                best = (auc, clf)
        assert best is not None
        clf = best[1]
        aucs = [
            roc_auc_score(fs.labels, clf.decision_function((take(fs.features, parts) - mean) / std))
            for fs in evals.values()
        ]
        lines.append(
            f"| {name} | {xtr.shape[1]:,} | " + " | ".join(f"{a:.3f}" for a in aucs) + " |"
        )
        print(name, [round(a, 4) for a in aucs], flush=True)
    lines += [
        "",
        "\\* The 35% subset of the test split that was also scored after recompression.",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
