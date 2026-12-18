"""Evaluate the edit detector, alone and together with the content detector.

Writes ``metrics.json``, ``README.md`` and a chart to the output folder. The
verdict simulation mirrors :func:`mediaforensics.fusion.fuse` without file
evidence: "likely AI" when either detector is above its upper band,
"no AI indicators" when both are below their lower bands, otherwise
"inconclusive".
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.training.evaluate import INK, INK_2, SERIES, SURFACE, _style_axes
from mediaforensics.training.patches import (
    EDITS_DIR,
    RAW_TEST_DIR,
    RAW_TRAIN_DIR,
    ImageScores,
    PatchFeatures,
    image_scores,
    load_patch_features,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EditEvalSet:
    key: str
    title: str
    source: str
    split: str
    people_only: bool = False


EVAL_SETS = [
    EditEvalSet("edits", "Gemini edits of real photos (held-out pairs)", "edits", "test"),
    EditEvalSet("edits_people", "  edits of people only", "edits", "test", people_only=True),
    EditEvalSet(
        "openfake_val",
        "OpenFake validation: LAION/Pexels photos vs fully generated images",
        "openfake-train",
        "val",
    ),
    EditEvalSet(
        "outside",
        "Outside: ImageNet/DOCCI photos vs 20 newer generators",
        "openfake-test",
        "outside",
    ),
]
VIEWS = {
    "clean": "original files",
    "screenshot": "screenshot",
    "social": "social-media recompression",
}
SOURCE_DIRS = {"edits": EDITS_DIR, "openfake-train": RAW_TRAIN_DIR, "openfake-test": RAW_TEST_DIR}


def _pct(x: float | None) -> str:
    return "-" if x is None or np.isnan(x) else f"{x:.1%}"


def _rate(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")


def _patch_logits(probe: LinearProbe, pf: PatchFeatures, chunk: int = 20000) -> np.ndarray:
    out = np.empty(len(pf), dtype=np.float64)
    for i in range(0, len(pf), chunk):
        out[i : i + chunk] = probe.decision(pf.features[i : i + chunk].astype(np.float32))
    return out


def _select(s: ImageScores, es: EditEvalSet, keys: set[str] | None = None) -> np.ndarray:
    m = np.asarray(s.source == es.source, dtype=bool)
    if es.people_only:
        m &= s.human.astype(bool)
    if keys is not None:
        m &= np.isin(s.key, list(keys))
    return m


def content_probabilities(
    data_dir: Path, keys: list[str], runtime: str = "auto"
) -> dict[str, float]:
    """Run the bundled content detector on the original files behind ``keys``."""
    from PIL import Image

    from mediaforensics.config import Settings
    from mediaforensics.detectors.backbone import ClipBackbone
    from mediaforensics.detectors.image import load_image_detector
    from mediaforensics.imaging import to_rgb

    settings = Settings.from_env()
    probe = LinearProbe.load(settings.weights_dir)
    backbone = ClipBackbone(probe.config.backbone, probe.config.layers, runtime=runtime)
    detector = load_image_detector(
        settings.weights_dir, probe, backbone, max_crops=settings.max_crops
    )
    out: dict[str, float] = {}
    for i, key in enumerate(keys):
        source, name = key.split("/", 1)
        with Image.open(data_dir / SOURCE_DIRS[source] / name) as raw:
            out[key] = detector.predict(to_rgb(raw)).probability
        if (i + 1) % 200 == 0:
            logger.info("content detector: %d/%d images", i + 1, len(keys))
    return out


def evaluate_edit_detector(
    features_dir: Path,
    weights_dir: Path,
    out_dir: Path,
    data_dir: Path | None = None,
    with_content: bool = True,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    probe = LinearProbe.load(weights_dir)
    cfg = probe.config
    pf = load_patch_features(features_dir)
    logits = _patch_logits(probe, pf)
    eval_rows = pf.split != "train"
    by_view = {v: image_scores(pf, logits, eval_rows & (pf.view == v)) for v in VIEWS}
    for s in by_view.values():
        s.score = probe.calibrate(s.score)

    content: dict[str, float] = {}
    content_cfg = None
    if with_content and data_dir is not None:
        from mediaforensics.config import Settings

        content_cfg = LinearProbe.load(Settings.from_env().weights_dir).config
        wanted = [str(k) for k in by_view["clean"].key]
        # Cached next to the features, per content-probe version, so re-running the
        # evaluation is fast and a retrained content probe is never scored with old numbers.
        stamp = f"{content_cfg.version}-{content_cfg.created_utc}".replace(":", "")
        cache = features_dir / f"content_scores-{stamp}.json"
        if cache.is_file():
            content = json.loads(cache.read_text(encoding="utf-8"))
        missing = [k for k in wanted if k not in content]
        if missing:
            content.update(content_probabilities(data_dir, missing))
            cache.write_text(json.dumps(content), encoding="utf-8")

    summary: dict[str, Any] = {
        "model": {
            "version": cfg.version,
            "backbone": cfg.backbone,
            "max_side": cfg.max_side,
            "max_per_side": cfg.max_per_side,
            "threshold": cfg.threshold,
            "band_low": cfg.band_low,
            "band_high": cfg.band_high,
        },
        "sets": {},
        "edit_types": [],
    }
    for es in EVAL_SETS:
        block: dict[str, Any] = {"title": es.title, "views": {}}
        robust_keys = set(by_view["screenshot"].key)
        for view in VIEWS:
            s = by_view[view]
            m = _select(s, es)
            if not m.any():
                continue
            y, p = s.label[m].astype(int), s.score[m]
            entry: dict[str, Any] = {"n_ai": int(y.sum()), "n_real": int((y == 0).sum())}
            if 0 < y.sum() < len(y):
                entry["roc_auc"] = float(roc_auc_score(y, p))
            entry["ai_flagged"] = _rate(p[y == 1] >= cfg.threshold)
            entry["ai_likely"] = _rate(p[y == 1] >= cfg.band_high)
            entry["real_flagged"] = _rate(p[y == 0] >= cfg.threshold)
            entry["real_likely"] = _rate(p[y == 0] >= cfg.band_high)
            if view != "clean":
                base = _select(by_view["clean"], es, robust_keys)
                yb, pb = by_view["clean"].label[base].astype(int), by_view["clean"].score[base]
                entry["same_images_clean_ai_flagged"] = _rate(pb[yb == 1] >= cfg.threshold)
                entry["same_images_clean_real_flagged"] = _rate(pb[yb == 0] >= cfg.threshold)
            if view == "clean" and content_cfg is not None:
                keys = s.key[m]
                if all(k in content for k in keys):
                    pc = np.array([content[k] for k in keys])
                    likely_c = pc >= content_cfg.band_high
                    likely = likely_c | (p >= cfg.band_high)
                    none = (pc <= content_cfg.band_low) & (p <= cfg.band_low)
                    entry["verdicts"] = {
                        "content_only_ai_likely": _rate(likely_c[y == 1]),
                        "combined_ai_likely": _rate(likely[y == 1]),
                        "content_only_real_likely": _rate(likely_c[y == 0]),
                        "combined_real_likely": _rate(likely[y == 0]),
                        "combined_real_inconclusive": _rate((~likely & ~none)[y == 0]),
                        "combined_real_no_indicators": _rate(none[y == 0]),
                    }
            block["views"][view] = entry
        summary["sets"][es.key] = block

    s = by_view["clean"]
    m = (s.source == "edits") & (s.label == 1)
    for kind in np.unique(s.kind[m]):
        mk = m & (s.kind == kind)
        summary["edit_types"].append(
            {
                "edit_type": str(kind),
                "n": int(mk.sum()),
                "flagged": _rate(s.score[mk] >= cfg.threshold),
            }
        )
    summary["edit_types"].sort(key=lambda r: (-r["flagged"], -r["n"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8", newline="\n"
    )
    write_markdown(summary, out_dir / "README.md")
    plot_rates(summary, out_dir / "edit_detection.png")
    return summary


def results_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| Evaluation set | View | Images (AI / real) | ROC-AUC | AI flagged | "
        "Real photos flagged |",
        "|---|---|---|---|---|---|",
    ]
    for block in summary["sets"].values():
        for view, e in block["views"].items():
            auc = e.get("roc_auc")
            lines.append(
                f"| {block['title'].strip()} | {VIEWS[view]} | {e['n_ai']} / {e['n_real']} | "
                f"{'-' if auc is None else f'{auc:.3f}'} | {_pct(e['ai_flagged'])} | "
                f"{_pct(e['real_flagged'])} |"
            )
    return lines


def verdict_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| Evaluation set | 'Likely AI', content detector only | 'Likely AI', both detectors | "
        "Real photos wrongly 'likely AI' (content only / both) | Real photos 'inconclusive' |",
        "|---|---|---|---|---|",
    ]
    for block in summary["sets"].values():
        v = block["views"].get("clean", {}).get("verdicts")
        if v:
            lines.append(
                f"| {block['title'].strip()} | {_pct(v['content_only_ai_likely'])} | "
                f"{_pct(v['combined_ai_likely'])} | {_pct(v['content_only_real_likely'])} / "
                f"{_pct(v['combined_real_likely'])} | {_pct(v['combined_real_inconclusive'])} |"
            )
    return lines


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    m = summary["model"]
    lines = [
        "# Edit detector evaluation",
        "",
        "Generated by `mediaforensics evaluate-edit`. Calibration, threshold and bands",
        "were set on validation images only.",
        "",
        f"Edit probe v{m['version']} on `{m['backbone']}`: native-resolution 224 px patches, "
        f"long side capped at {m['max_side']} px, up to {m['max_per_side']}x{m['max_per_side']} "
        f"patches. Threshold {m['threshold']:.3f}, bands [{m['band_low']:.3f}, "
        f"{m['band_high']:.3f}].",
        "",
        "## Edit detector alone (at its decision threshold)",
        "",
        *results_table(summary),
        "",
        "## Verdicts with both detectors (no file metadata)",
        "",
        *verdict_table(summary),
        "",
        "## Detection by edit type (held-out Gemini edits, original files)",
        "",
        "| Edit type | Images | Flagged |",
        "|---|---|---|",
        *[f"| {r['edit_type']} | {r['n']} | {_pct(r['flagged'])} |" for r in summary["edit_types"]],
        "",
        "![Edit detection](edit_detection.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def headline_markdown(summary: dict[str, Any], prefix: str) -> str:
    sets = summary["sets"]
    edits = sets.get("edits", {}).get("views", {})
    lines = [
        "### AI-edited photos",
        "",
        "AI photo editors such as Gemini re-render a real photo, so its content still looks",
        "real and the content detector alone misses most edits. The pixel-level edit detector",
        "scores 224 px patches at full resolution. Share of images that get a 'likely AI'",
        "verdict, without any help from file metadata:",
        "",
        *verdict_table(summary),
        "",
        "For the edit rows, the real photos are the unedited originals of the same pictures.",
        "",
    ]
    if "screenshot" in edits and "social" in edits:
        lines.append(
            "Held-out Gemini edits flagged by the edit detector: "
            f"{_pct(edits['clean']['ai_flagged'])} of original files, "
            f"{_pct(edits['screenshot']['ai_flagged'])} after a screenshot, "
            f"{_pct(edits['social']['ai_flagged'])} after social-media recompression. "
            f"Full tables: [{prefix}README.md]({prefix}README.md)."
        )
    return "\n".join(lines)


def plot_rates(summary: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups, ai_vals, real_vals = [], [], []
    for block in summary["sets"].values():
        for view in ("clean", "screenshot", "social"):
            e = block["views"].get(view)
            if e is None:
                continue
            groups.append(f"{block['title'].strip()}\n{VIEWS[view]}")
            ai_vals.append(e["ai_flagged"])
            real_vals.append(e["real_flagged"])
    if not groups:
        return
    y = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(groups) + 1.4), dpi=150, facecolor=SURFACE)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    h = 0.38
    for offset, vals, color, label in (
        (-h / 2, ai_vals, SERIES[0], "AI / edited images flagged"),
        (h / 2, real_vals, SERIES[1], "Real photos flagged"),
    ):
        ax.barh(
            y + offset,
            np.nan_to_num(vals),
            height=h,
            color=color,
            label=label,
            edgecolor=SURFACE,
            linewidth=1,
        )
    for yi, (a, r) in enumerate(zip(ai_vals, real_vals, strict=True)):
        if not np.isnan(a):
            ax.text(
                min(a + 0.01, 0.95), yi - h / 2, f"{a:.0%}", va="center", fontsize=7, color=INK_2
            )
        if not np.isnan(r):
            ax.text(
                min(r + 0.01, 0.95), yi + h / 2, f"{r:.0%}", va="center", fontsize=7, color=INK_2
            )
    ax.set_yticks(y, groups, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Share flagged at the decision threshold", color=INK_2, fontsize=8)
    ax.set_title("Edit detector", color=INK, fontsize=10, loc="left")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
