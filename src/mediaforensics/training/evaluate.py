"""Evaluate the bundled probe on every cached split and write a report.

Outputs ``metrics.json``, ``README.md`` (tables) and PNG charts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.training.features import FeatureSet, load_view
from mediaforensics.training.metrics import binary_metrics

logger = logging.getLogger(__name__)

MIN_GROUP = 12

# Reference palette (light surface) from the project's chart conventions.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


@dataclass(frozen=True)
class EvalSet:
    key: str
    split: str
    view: str
    title: str
    # Restrict to the rows that also have this view (like-for-like robustness baseline).
    same_rows_as: str | None = None


EVAL_SETS = [
    EvalSet("validation", "validation", "clean", "OpenFake validation (same sources as training)"),
    EvalSet("test", "test", "clean", "OpenFake test (newer generators, new real sources)"),
    EvalSet(
        "test_subset",
        "test",
        "clean",
        "Test robustness subset, original files",
        same_rows_as="social",
    ),
    EvalSet(
        "test_social", "test", "social", "Test after social-media recompression (1080 px, JPEG q80)"
    ),
    EvalSet("test_heavy", "test", "heavy", "Test after heavy recompression (512 px, JPEG q60)"),
    EvalSet("reddit", "reddit", "clean", "OpenFake Reddit (in-the-wild images)"),
    EvalSet(
        "portraits",
        "portraits/test",
        "clean",
        "Real photos of people with large faces (Open Images, held out)",
    ),
    EvalSet(
        "portraits_face", "portraits/test", "face", "Same photos cropped to head and shoulders"
    ),
]


def group_table(fs: FeatureSet, p: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    """Detection rate per generator and false-positive rate per real source."""
    from sklearn.metrics import roc_auc_score

    rows = []
    real = fs.labels == 0
    # Group by source *and* label: some sources (e.g. Reddit) hold both classes.
    pairs = zip(fs.generators.tolist(), fs.labels.tolist(), strict=True)
    for name, label in sorted({(str(g), int(y)) for g, y in pairs}):
        mask = (fs.generators == name) & (fs.labels == label)
        n = int(mask.sum())
        if n < MIN_GROUP:
            continue
        is_ai = label == 1
        row: dict[str, Any] = {
            "group": str(name),
            "kind": "ai" if is_ai else "real",
            "n": n,
            "mean_score": float(p[mask].mean()),
        }
        if is_ai:
            row["detection_rate"] = float((p[mask] >= threshold).mean())
            if real.any():
                yy = np.concatenate([np.ones(n), np.zeros(int(real.sum()))])
                pp = np.concatenate([p[mask], p[real]])
                row["auc_vs_real"] = float(roc_auc_score(yy, pp))
        else:
            row["false_positive_rate"] = float((p[mask] >= threshold).mean())
        rows.append(row)
    rows.sort(key=lambda r: (r["kind"], -r.get("detection_rate", r.get("false_positive_rate", 0))))
    return rows


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_roc(
    results: dict[str, tuple[np.ndarray, np.ndarray]], titles: dict[str, str], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150, facecolor=SURFACE)
    _style_axes(ax)
    for color, (key, (y, p)) in zip(SERIES, results.items(), strict=False):
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{titles[key]}  (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("False positive rate (real images flagged)", color=INK_2)
    ax.set_ylabel("True positive rate (AI images caught)", color=INK_2)
    ax.set_title("ROC curves", color=INK, loc="left", fontsize=12)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_groups(rows: list[dict[str, Any]], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ai = [r for r in rows if r["kind"] == "ai"]
    real = [r for r in rows if r["kind"] == "real"]
    ai.sort(key=lambda r: r["detection_rate"])
    labels = [f"{r['group']} (n={r['n']})" for r in ai] + [
        f"{r['group']} - real (n={r['n']})" for r in real
    ]
    values = [r["detection_rate"] for r in ai] + [r["false_positive_rate"] for r in real]
    colors = [SERIES[0]] * len(ai) + [SERIES[1]] * len(real)
    height = max(3.0, 0.28 * len(values) + 1.2)
    fig, ax = plt.subplots(figsize=(7.2, height), dpi=150, facecolor=SURFACE)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(values))
    ax.barh(y, values, color=colors, height=0.72, edgecolor=SURFACE, linewidth=1)
    for yi, v in zip(y, values, strict=True):
        ax.text(min(v + 0.01, 0.93), float(yi), f"{v:.0%}", va="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=SERIES[0], label="AI generator: share detected"),
            Patch(color=SERIES[1], label="Real source: share wrongly flagged"),
        ],
        # Below the axis, so it never covers a bar.
        loc="upper left",
        bbox_to_anchor=(0.0, -0.12),
        ncol=2,
        fontsize=7.5,
        frameon=False,
        labelcolor=INK_2,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_scores(y: np.ndarray, p: np.ndarray, probe: LinearProbe, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = probe.config
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150, facecolor=SURFACE)
    _style_axes(ax)
    bins = np.linspace(0, 1, 41).tolist()
    ax.hist(p[y == 0], bins=bins, color=SERIES[0], alpha=0.85, label="Real", edgecolor=SURFACE)
    ax.hist(
        p[y == 1], bins=bins, color=SERIES[1], alpha=0.75, label="AI-generated", edgecolor=SURFACE
    )
    for x, name in ((cfg.band_low, "no-indication band"), (cfg.band_high, "likely-AI band")):
        ax.axvline(x, color=INK_2, linewidth=1, linestyle="--")
        ax.text(x, ax.get_ylim()[1] * 0.95, f" {name}", fontsize=7, color=INK_2, va="top")
    ax.set_yscale("log")
    ax.set_xlabel("Calibrated P(AI-generated)", color=INK_2)
    ax.set_ylabel("Images (log scale)", color=INK_2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK_2, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "-"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Evaluation results",
        "",
        "Generated by `mediaforensics evaluate`. Probabilities are calibrated on the",
        "validation split; the decision threshold and the 'likely AI' / 'no indicators'",
        "bands were also chosen there and never tuned on test data.",
        "",
        f"Model: `{summary['model']['backbone']}` layers {summary['model']['layers']}, probe "
        f"v{summary['model']['version']}; threshold {summary['model']['threshold']:.3f}, bands "
        f"[{summary['model']['band_low']:.3f}, {summary['model']['band_high']:.3f}].",
        "",
        "| Evaluation set | Images (AI / real) | ROC-AUC | AP | Balanced acc. | "
        "TPR @ 1% FPR | TPR @ 5% FPR | FPR at threshold | ECE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for block in summary["sets"].values():
        m = block["metrics"]
        lines.append(
            f"| {block['title']} | {m['n']} ({m['n_ai']} / {m['n_real']}) | {_fmt(m['roc_auc'])} | "
            f"{_fmt(m['average_precision'])} | {_fmt(m['balanced_accuracy'], True)} | "
            f"{_fmt(m['tpr_at_fpr_1pct'], True)} | {_fmt(m['tpr_at_fpr_5pct'], True)} | "
            f"{_fmt(m['fpr'], True)} | {_fmt(m['ece'])} |"
        )
    lines += [
        "",
        "## Decision bands",
        "",
        "| Evaluation set | Likely AI | Inconclusive | No indicators | "
        "Precision of 'likely AI' | Precision of 'no indicators' |",
        "|---|---|---|---|---|---|",
    ]
    for block in summary["sets"].values():
        m = block["metrics"]
        lines.append(
            f"| {block['title']} | {_fmt(m['share_likely_ai'], True)} | "
            f"{_fmt(m['share_inconclusive'], True)} | {_fmt(m['share_no_indicators'], True)} | "
            f"{_fmt(m['precision_likely_ai'], True)} | {_fmt(m['precision_no_indicators'], True)} |"
        )
    for key in ("test", "reddit"):
        block = summary["sets"].get(key)
        if not block or not block.get("groups"):
            continue
        lines += [
            "",
            f"## Per source: {block['title']}",
            "",
            "| Source | Type | Images | Detected / flagged at threshold | AUC vs all real |",
            "|---|---|---|---|---|",
        ]
        for r in block["groups"]:
            rate = r.get("detection_rate", r.get("false_positive_rate"))
            lines.append(
                f"| {r['group']} | {'AI' if r['kind'] == 'ai' else 'real'} | {r['n']} | "
                f"{_fmt(rate, True)} | {_fmt(r.get('auc_vs_real'))} |"
            )
    lines += [
        "",
        "## Charts",
        "",
        "![ROC curves](roc.png)",
        "",
        "![Score distribution on the test split](scores_test.png)",
        "",
        "![Per-generator detection on the test split](generators_test.png)",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


SHORT_TITLES = {
    "validation": "OpenFake validation (seen generators)",
    "test": "OpenFake test (unseen generators)",
    "test_subset": "&nbsp;&nbsp;Robustness subset, original files",
    "test_social": "&nbsp;&nbsp;Same images, social-media recompression",
    "test_heavy": "&nbsp;&nbsp;Same images, heavy recompression",
    "reddit": "Reddit (in the wild)",
    "portraits": "Real close-up photos of people (held out)",
    "portraits_face": "&nbsp;&nbsp;Same photos, cropped to head and shoulders",
}


def headline_markdown(summary: dict[str, Any], charts_prefix: str) -> str:
    """Compact results table for the README and model card."""
    model = summary["model"]
    lines = [
        "## Results",
        "",
        "| Evaluation set | Images | ROC-AUC | Balanced accuracy | AI caught at 5% FPR | "
        "Real images flagged |",
        "|---|---|---|---|---|---|",
    ]
    oof = summary["sets"].get("validation", {}).get("title", "").endswith(", out-of-fold")
    for key, block in summary["sets"].items():
        m = block["metrics"]
        name = SHORT_TITLES.get(key, block["title"])
        if key == "validation" and oof:
            name = "OpenFake validation (seen generators, out-of-fold)"
        lines.append(
            f"| {name} | {m['n']:,} | {_fmt(m['roc_auc'])} | "
            f"{_fmt(m['balanced_accuracy'], True)} | {_fmt(m['tpr_at_fpr_5pct'], True)} | "
            f"{_fmt(m['fpr'], True)} |"
        )
    lines += [
        "",
        f"Probe v{model['version']} on `{model['backbone']}`. The decision threshold "
        f"({model['threshold']:.2f}) and bands ({model['band_low']:.2f} / "
        f"{model['band_high']:.2f}) were set on the validation split only"
        + (
            ". The probe also trains on the validation images, so their row uses out-of-fold "
            "scores: each image is scored by a probe that did not see it, the same scores "
            "used for calibration. "
            if oof
            else ". "
        )
        + '"Unseen generators": none of the test split\'s 20 generators occurs in training. Some '
        "are newer versions of trained families (GPT-image 1 -> 1.5/2, Midjourney 6 -> 7, "
        "Wan 2.2 -> 2.5); others are entirely new (Z-Image, Illustrious, Flux.2 Klein, Veo 3, "
        "Sora 2, Recraft). Real photos also come from different sources (ImageNet and DOCCI "
        "instead of LAION and Pexels). "
        "The numbers measure the pixel detector alone: file forensics are switched off, "
        "since a C2PA or IPTC declaration settles a case outright whenever it is present. "
        '"Real images flagged" is the false-positive rate at the decision threshold. '
        + (
            "The two close-up rows hold only real photos (held-out Open Images photos whose "
            "largest face covers at least 5% of the frame, then the same photos cropped to head "
            "and shoulders), so they show how often real close-ups of people are flagged. "
            if "portraits" in summary["sets"]
            else ""
        )
        + f"Full tables: [{charts_prefix}README.md]({charts_prefix}README.md).",
        "",
        f'<img src="{charts_prefix}roc.png" width="48%" alt="ROC curves"> '
        f'<img src="{charts_prefix}scores_test.png" width="48%" alt="Score distribution">',
        "",
        f"<details><summary>Detection rate per generator (test split)</summary>\n\n"
        f"![Per-generator detection]({charts_prefix}generators_test.png)\n\n</details>",
    ]
    return "\n".join(lines)


def inject_between_markers(path: Path, marker: str, content: str) -> bool:
    """Replace the text between ``<!-- MARKER:START -->`` and ``<!-- MARKER:END -->``."""
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    if start not in text or end not in text:
        return False
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{start}\n{content}\n{end}{tail}", encoding="utf-8", newline="\n")
    return True


def _trained_on_validation(training: dict[str, Any]) -> bool:
    return bool(training.get("pooled_validation"))


def validation_out_of_fold(features_dir: Path, val: FeatureSet, probe: LinearProbe) -> np.ndarray:
    """Calibrated out-of-fold validation scores, exactly as used for calibration.

    Only valid for the default training data (OpenFake train + validation); a
    probe trained with extra data (e.g. portraits) raises instead of reporting
    in-sample numbers.
    """
    from mediaforensics.training.train import cross_fitted_scores

    training = probe.config.training
    if training.get("extra_real"):
        raise ValueError("out-of-fold validation scores need the default training data")
    train = load_view(features_dir / "train", "train")
    z = cross_fitted_scores(
        train,
        val,
        float(training["c"]),
        bool(training.get("balanced_sources")),
        folds=int(training.get("cv_folds") or 5),
    )
    return np.asarray(probe.calibrate(z), dtype=np.float64)


def evaluate_all(features_dir: Path, weights_dir: Path, out_dir: Path) -> dict[str, Any]:
    probe = LinearProbe.load(weights_dir)
    cfg = probe.config
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "model": {
            "backbone": cfg.backbone,
            "layers": cfg.layers,
            "version": cfg.version,
            "threshold": cfg.threshold,
            "band_low": cfg.band_low,
            "band_high": cfg.band_high,
        },
        "sets": {},
    }
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    titles: dict[str, str] = {}
    for es in EVAL_SETS:
        try:
            fs = load_view(features_dir / es.split, es.view)
            if es.same_rows_as:
                keep = load_view(features_dir / es.split, es.same_rows_as).row_ids
                fs = fs.subset(np.isin(fs.row_ids, keep))
        except FileNotFoundError:
            logger.warning("skipping %s: no features", es.key)
            continue
        title = es.title
        if es.key == "validation" and _trained_on_validation(cfg.training):
            # The shipped probe saw these images; score each one with a probe that did not.
            p = validation_out_of_fold(features_dir, fs, probe)
            title += ", out-of-fold"
        else:
            p = probe.predict_proba(fs.features)
        metrics = binary_metrics(fs.labels, p, cfg.threshold, cfg.band_low, cfg.band_high)
        block: dict[str, Any] = {"title": title, "metrics": metrics}
        if es.view == "clean" and es.split in ("test", "reddit"):
            block["groups"] = group_table(fs, p, cfg.threshold)
        if es.split == "reddit":
            block["by_kind"] = {
                str(k): binary_metrics(
                    fs.labels[fs.kinds == k],
                    p[fs.kinds == k],
                    cfg.threshold,
                    cfg.band_low,
                    cfg.band_high,
                )
                for k in np.unique(fs.kinds)
                if (fs.kinds == k).sum() >= MIN_GROUP
            }
        summary["sets"][es.key] = block
        if metrics["roc_auc"] is not None:
            curves[es.key] = (fs.labels, p)
            titles[es.key] = title.split(" (")[0]
        if es.key == "test":
            plot_scores(
                fs.labels,
                p,
                probe,
                "Score distribution - OpenFake test",
                out_dir / "scores_test.png",
            )
            plot_groups(
                block["groups"], "Test split: detection by source", out_dir / "generators_test.png"
            )
        if es.key == "reddit" and block.get("groups"):
            plot_groups(
                block["groups"],
                "Reddit split: detection by source",
                out_dir / "generators_reddit.png",
            )
        logger.info("%s: AUC %s", es.key, metrics["roc_auc"])
    if curves:
        plot_roc(curves, titles, out_dir / "roc.png")
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    write_markdown(summary, out_dir / "README.md")
    return {k: v["metrics"]["roc_auc"] for k, v in summary["sets"].items()}
