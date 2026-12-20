"""Evaluate the video probe on held-out generator families and external sets.

Reports, all with decision bands taken from validation:

* **held-out test**: AIGVDBench clips from families never used in training
  (Sora, Kling, Wan, HunyuanVideo, Vidu, Luma) against AIGVDBench's real test
  split;
* **external**: newer generators (Sora 2, Veo 3) and synthetic portraits (NFI)
  against the same real test clips;
* **social**: the held-out test after a social-media style re-encode;
* **baseline**: the bundled still-image probe averaged over the same frames;
* **ablation**: each feature-block variant, refitted on the training data;
* **shortcuts**: how well file properties alone (resolution, fps, duration,
  bitrate, audio) separate the classes, and the probe's AUC inside
  resolution buckets.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.training.metrics import binary_metrics
from mediaforensics.video.aggregate import aggregate_many
from mediaforensics.video.detector import probe_blocks
from mediaforensics.video.training.extract import ClipFeatures, load_clip_features
from mediaforensics.video.training.train import BLOCK_VARIANTS, fit_blocks, training_sets

logger = logging.getLogger(__name__)


def video_probs(probe: LinearProbe, clips: ClipFeatures) -> np.ndarray:
    return np.asarray(probe.predict_proba(aggregate_many(clips.feats, probe_blocks(probe))))


def baseline_probs(image_probe: LinearProbe, clips: ClipFeatures) -> np.ndarray:
    n, t, d = clips.feats.shape
    logits = image_probe.decision(clips.feats.reshape(n * t, d)).reshape(n, t).mean(axis=1)
    return np.asarray(image_probe.calibrate(logits))


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    if len(set(y.tolist())) < 2:
        return None
    return float(roc_auc_score(y, p))


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def _metrics(y: np.ndarray, p: np.ndarray, probe: LinearProbe) -> dict[str, Any]:
    c = probe.config
    return binary_metrics(y, p, c.threshold, c.band_low, c.band_high)


def per_group(
    clips: ClipFeatures, p: np.ndarray, real_p: np.ndarray, probe: LinearProbe, key: str
) -> dict[str, Any]:
    """For each generator (or family): share flagged, AUC against the real clips."""
    out: dict[str, Any] = {}
    groups = getattr(clips, key)
    for g in sorted(set(groups[clips.labels == 1].tolist())):
        mask = (groups == g) & (clips.labels == 1)
        pg = p[mask]
        y = np.r_[np.ones(len(pg)), np.zeros(len(real_p))]
        out[g] = {
            "n": int(mask.sum()),
            "auc_vs_real": _auc(y, np.r_[pg, real_p]),
            "share_likely_ai": float((pg >= probe.config.band_high).mean()),
            "share_no_indicators": float((pg <= probe.config.band_low).mean()),
            "tpr_at_threshold": float((pg >= probe.config.threshold).mean()),
            "median_score": float(np.median(pg)),
        }
    return out


def shortcut_table(clips: ClipFeatures) -> dict[str, float | None]:
    """AUC of single file properties (max of AUC and 1 - AUC: direction-free)."""
    pixels = clips.widths * clips.heights
    frames = np.maximum(clips.fps * clips.durations, 1.0)
    bpp = clips.bit_rates / np.maximum(pixels * np.maximum(clips.fps, 1.0), 1.0)
    props = {
        "width": clips.widths,
        "height": clips.heights,
        "pixels": pixels,
        "fps": clips.fps,
        "duration_s": clips.durations,
        "frames": frames,
        "bits_per_pixel": bpp,
        "file_size": clips.sizes,
        "has_audio": clips.has_audio.astype(float),
    }
    out: dict[str, float | None] = {}
    for name, values in props.items():
        auc = _auc(clips.labels, np.asarray(values, dtype=np.float64))
        out[name] = None if auc is None else max(auc, 1 - auc)
    return out


def resolution_strata(clips: ClipFeatures, p: np.ndarray) -> dict[str, Any]:
    """Probe AUC within short-side buckets, where resolution cannot be the cue."""
    short = np.minimum(clips.widths, clips.heights)
    out: dict[str, Any] = {}
    for lo, hi in ((0, 400), (400, 600), (600, 800), (800, 5000)):
        mask = (short >= lo) & (short < hi)
        y = clips.labels[mask]
        out[f"{lo}-{hi}px"] = {
            "n_ai": int(y.sum()),
            "n_real": int((y == 0).sum()),
            "auc": _auc(y, p[mask]) if mask.sum() > 10 else None,
        }
    return out


def leave_one_family_out(
    train: ClipFeatures, val: ClipFeatures, blocks: tuple[str, ...], c: float
) -> dict[str, Any]:
    """For each seen family: train without it, score its validation clips against real ones.

    Gives an unseen-generator estimate for every training family, not only the
    six held out by design. Real clips are the same in every fold.
    """
    out: dict[str, Any] = {}
    families = sorted(set(train.families[train.labels == 1].tolist()))
    for fam in families:
        tr = train.subset(train.families != fam)
        va_mask = (val.labels == 0) | (val.families == fam)
        va = val.subset(va_mask)
        if va.labels.sum() == 0:
            continue
        # Model selection uses the other families' validation clips only.
        sel = val.subset((val.labels == 0) | ((val.labels == 1) & (val.families != fam)))
        fit = fit_blocks(tr, sel, blocks, c_grid=(c,))
        z = ((aggregate_many(va.feats, blocks) - fit.mean) / fit.scale) @ fit.coef
        out[fam] = {"n_ai": int(va.labels.sum()), "auc_vs_real": _auc(va.labels, z)}
    aucs = [v["auc_vs_real"] for v in out.values() if v["auc_vs_real"] is not None]
    out["_mean"] = {
        "n_ai": sum(v["n_ai"] for v in out.values()),
        "auc_vs_real": float(np.mean(aucs)),
    }
    return out


def _rates(p: np.ndarray, probe: LinearProbe) -> dict[str, Any]:
    c = probe.config
    return {
        "n": len(p),
        "share_above_threshold": float((p >= c.threshold).mean()) if len(p) else None,
        "share_likely_ai": float((p >= c.band_high).mean()) if len(p) else None,
        "share_no_indicators": float((p <= c.band_low).mean()) if len(p) else None,
        "median": float(np.median(p)) if len(p) else None,
    }


def resolution_controls(
    features_dir: Path,
    probe: LinearProbe,
    image_probe: LinearProbe | None,
    p_test: np.ndarray,
    test: ClipFeatures,
) -> dict[str, Any]:
    """Checks that low resolution alone does not look "AI" to the probe.

    * ``matched``: the same real test clips re-encoded at generator-like
      resolutions (320-720 px short side). Their false-positive rate should
      stay close to the 1080p originals'.
    * ``facesets``: real CelebV-HQ clips (512 px face crops, a different
      source) and TalkingHeadBench talking-head fakes, through the video probe.
    """
    out: dict[str, Any] = {}
    real_clean = p_test[test.labels == 0]
    out["real_test_clean_1080p"] = _rates(real_clean, probe)
    try:
        matched = load_clip_features(features_dir, "matched")
    except FileNotFoundError:
        matched = None
    if matched is not None:
        m = matched.subset((matched.splits == "test") & (matched.labels == 0))
        p_m = video_probs(probe, m)
        row = _rates(p_m, probe)
        ai = p_test[test.labels == 1]
        row["auc_held_out_ai_vs_matched_real"] = _auc(
            np.r_[np.ones(len(ai)), np.zeros(len(p_m))], np.r_[ai, p_m]
        )
        short = np.minimum(m.widths, m.heights)
        row["by_short_side"] = {
            str(int(s)): _rates(p_m[short == s], probe) for s in sorted(set(short.tolist()))
        }
        if image_probe is not None:
            row["baseline"] = _rates(baseline_probs(image_probe, m), image_probe)
        out["real_test_matched_resolution"] = row
    facesets = features_dir.parent / "features_facesets"
    try:
        faces = load_clip_features(facesets, "clean")
    except FileNotFoundError:
        faces = None
    if faces is not None:
        p_f = video_probs(probe, faces)
        real = (faces.labels == 0) & (faces.splits == "test")
        fake = (faces.labels == 1) & (faces.splits == "test")
        out["celebv_real_test"] = _rates(p_f[real], probe)
        out["talkinghead_fakes_test"] = _rates(p_f[fake], probe)
        out["talkinghead_auc"] = _auc(faces.labels[real | fake], p_f[real | fake])
    return out


def evaluate_video(
    features_dir: Path, weights_dir: Path, image_weights_dir: Path | None, out_dir: Path
) -> dict[str, Any]:
    probe = LinearProbe.load(weights_dir)
    image_probe = None
    if image_weights_dir is not None and (image_weights_dir / "config.json").is_file():
        image_probe = LinearProbe.load(image_weights_dir)
    clean = load_clip_features(features_dir, "clean")
    test = clean.subset(clean.splits == "test")
    real_test = test.subset(test.labels == 0)
    summary: dict[str, Any] = {
        "probe": {"version": probe.config.version, "blocks": list(probe_blocks(probe))},
        "bands": {
            "threshold": probe.config.threshold,
            "band_low": probe.config.band_low,
            "band_high": probe.config.band_high,
        },
        "validation": probe.config.validation_metrics,
    }
    p_test = video_probs(probe, test)
    p_real = p_test[test.labels == 0]
    summary["held_out_test"] = _metrics(test.labels, p_test, probe)
    summary["held_out_by_generator"] = per_group(test, p_test, p_real, probe, "generators")
    summary["held_out_by_family"] = per_group(test, p_test, p_real, probe, "families")
    summary["shortcuts_test"] = shortcut_table(test)
    summary["resolution_strata_test"] = resolution_strata(test, p_test)
    if image_probe is not None:
        b_test = baseline_probs(image_probe, test)
        summary["baseline_held_out_test"] = _metrics(test.labels, b_test, image_probe)
        summary["baseline_held_out_by_family"] = per_group(
            test, b_test, b_test[test.labels == 0], image_probe, "families"
        )

    ext = clean.subset((clean.splits == "external") & (clean.labels == 1))
    if len(ext):
        p_ext = video_probs(probe, ext)
        y = np.r_[np.ones(len(ext)), np.zeros(len(real_test))]
        summary["external"] = _metrics(y.astype(int), np.r_[p_ext, p_real], probe)
        summary["external_by_generator"] = per_group(ext, p_ext, p_real, probe, "generators")
        if image_probe is not None:
            b_ext = baseline_probs(image_probe, ext)
            b_real = baseline_probs(image_probe, real_test)
            summary["baseline_external_by_generator"] = per_group(
                ext, b_ext, b_real, image_probe, "generators"
            )

    summary.update(resolution_controls(features_dir, probe, image_probe, p_test, test))

    try:
        social = load_clip_features(features_dir, "social")
        s_test = social.subset(social.splits == "test")
        if len(s_test) and len(set(s_test.labels.tolist())) == 2:
            p_soc = video_probs(probe, s_test)
            summary["social_test"] = _metrics(s_test.labels, p_soc, probe)
            summary["social_by_family"] = per_group(
                s_test, p_soc, p_soc[s_test.labels == 0], probe, "families"
            )
            if image_probe is not None:
                summary["baseline_social_test"] = _metrics(
                    s_test.labels, baseline_probs(image_probe, s_test), image_probe
                )
    except FileNotFoundError:
        logger.info("no social view cached; skipping robustness test")

    # Ablation: refit every block variant on the same data; report val and test AUC.
    extra_views = [str(v) for v in probe.config.training.get("extra_real_views", [])]
    train, val = training_sets(features_dir, extra_views)
    summary["shortcuts_train"] = shortcut_table(train)
    ablation: dict[str, Any] = {}
    for blocks in BLOCK_VARIANTS:
        fit = fit_blocks(train, val, blocks)
        z = ((aggregate_many(test.feats, blocks) - fit.mean) / fit.scale) @ fit.coef
        row: dict[str, Any] = {"val_auc": fit.val_auc, "test_auc": _auc(test.labels, z)}
        if len(ext):
            ze = ((aggregate_many(ext.feats, blocks) - fit.mean) / fit.scale) @ fit.coef
            zr = z[test.labels == 0]
            row["external_auc"] = _auc(np.r_[np.ones(len(ze)), np.zeros(len(zr))], np.r_[ze, zr])
        ablation["+".join(blocks)] = row
    if image_probe is not None:
        b_val = baseline_probs(image_probe, val)
        row = {"val_auc": _auc(val.labels, b_val), "test_auc": _auc(test.labels, b_test)}
        if len(ext):
            row["external_auc"] = _auc(
                np.r_[np.ones(len(ext)), np.zeros(len(real_test))], np.r_[b_ext, b_real]
            )
        ablation["image probe, frame average (baseline)"] = row
    summary["ablation"] = ablation
    summary["leave_one_family_out"] = leave_one_family_out(
        train, val, probe_blocks(probe), float(probe.config.training.get("C", 0.01))
    )

    summary.update(_round(summary))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(markdown_summary(summary), encoding="utf-8")
    scored = [test] + ([ext] if len(ext) else [])
    p_all = np.concatenate([video_probs(probe, c) for c in scored])
    b_all = (
        np.concatenate([baseline_probs(image_probe, c) for c in scored])
        if image_probe is not None
        else np.full(len(p_all), np.nan)
    )
    write_scores(out_dir / "scores.csv", scored, p_all, b_all)
    try:
        plot_figures(out_dir, scored, p_all, b_all, probe, image_probe)
    except ImportError:
        logger.info("matplotlib not installed; skipping figures")
    return summary


def write_scores(path: Path, sets: list[ClipFeatures], p: np.ndarray, b: np.ndarray) -> None:
    """Per-clip scores, so every number in the report can be recomputed."""
    rows = ["clip_id,split,label,family,generator,width,height,fps,duration_s,video_p,image_p"]
    i = 0
    for c in sets:
        for j in range(len(c)):
            rows.append(
                f"{c.clip_ids[j]},{c.splits[j]},{c.labels[j]},{c.families[j]},"
                f'"{c.generators[j]}",{c.widths[j]},{c.heights[j]},{c.fps[j]:.3f},'
                f"{c.durations[j]:.3f},{p[i]:.5f},{b[i]:.5f}"
            )
            i += 1
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def plot_figures(
    out_dir: Path,
    sets: list[ClipFeatures],
    p: np.ndarray,
    b: np.ndarray,
    probe: LinearProbe,
    image_probe: LinearProbe | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    labels = np.concatenate([c.labels for c in sets])
    splits = np.concatenate([c.splits for c in sets])
    gens = np.concatenate([c.generators for c in sets])
    real = (labels == 0) & (splits == "test")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    curves = (
        ("Held-out families", splits == "test", "-"),
        ("External (Sora 2, Veo 3, NFI)", real | (splits == "external"), "--"),
    )
    for name, mask, style in curves:
        y = labels[mask]
        if len(set(y.tolist())) < 2:
            continue
        for scores, label, color in (
            (p, "video probe", "#c9532c"),
            (b, "image probe avg", "#898781"),
        ):
            if np.isnan(scores).all():
                continue
            fpr, tpr, _ = roc_curve(y, scores[mask])
            ax.plot(fpr, tpr, style, color=color, label=f"{name}: {label}")
    ax.plot([0, 1], [0, 1], ":", color="#cccccc")
    ax.set_xlabel("False-positive rate (real clips)")
    ax.set_ylabel("True-positive rate (AI clips)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Video detector ROC")
    fig.tight_layout()
    fig.savefig(out_dir / "roc.png", dpi=140)
    plt.close(fig)

    ai_gens = sorted(set(gens[labels == 1].tolist()))
    high = probe.config.band_high
    rate_v = [float((p[(gens == g) & (labels == 1)] >= high).mean()) for g in ai_gens]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(ai_gens) + 1.2))
    yy = np.arange(len(ai_gens))
    ax.barh(yy + 0.2, rate_v, height=0.4, color="#c9532c", label="video probe")
    if image_probe is not None:
        hb = image_probe.config.band_high
        rate_b = [float((b[(gens == g) & (labels == 1)] >= hb).mean()) for g in ai_gens]
        ax.barh(yy - 0.2, rate_b, height=0.4, color="#898781", label="image probe, frame average")
    ax.set_yticks(yy, ai_gens, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Share of clips rated "likely AI" (validation bands)')
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "generators.png", dpi=140)
    plt.close(fig)


def _fmt(x: Any, pct: bool = False) -> str:
    if x is None:
        return "-"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def markdown_summary(s: dict[str, Any]) -> str:
    lines = [
        "| Set | n (AI / real) | ROC-AUC | TPR @ 5% FPR | TPR @ threshold | FPR @ threshold |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in (
        ("validation", "Validation (seen families)"),
        ("held_out_test", "Held-out families (test)"),
        ("social_test", "Held-out, social re-encode"),
        ("external", "External (Sora 2, Veo 3, NFI portraits)"),
        ("baseline_held_out_test", "Baseline: image probe on held-out"),
    ):
        m = s.get(key)
        if not m:
            continue
        lines.append(
            f"| {label} | {m['n_ai']} / {m['n_real']} | {_fmt(m['roc_auc'])} | "
            f"{_fmt(m['tpr_at_fpr_5pct'], True)} | {_fmt(m['tpr'], True)} | "
            f"{_fmt(m['fpr'], True)} |"
        )
    lines += [
        "",
        "| Generator (held-out / external) | n | AUC vs real | Likely AI | No indicators |",
        "|---|---|---|---|---|",
    ]
    for key in ("held_out_by_generator", "external_by_generator"):
        for g, m in (s.get(key) or {}).items():
            lines.append(
                f"| {g} | {m['n']} | {_fmt(m['auc_vs_real'])} | "
                f"{_fmt(m['share_likely_ai'], True)} | {_fmt(m['share_no_indicators'], True)} |"
            )
    lines += [
        "",
        "| Real clips (resolution controls) | n | Above threshold | Likely AI | No indicators |",
        "|---|---|---|---|---|",
    ]
    controls = (
        ("real_test_clean_1080p", "AIGVDBench real test, original 1080p"),
        ("real_test_matched_resolution", "Same clips re-encoded at 320-720 px"),
        ("celebv_real_test", "CelebV-HQ real (independent source)"),
    )
    for key, label in controls:
        r = s.get(key)
        if r:
            lines.append(
                f"| {label} | {r['n']} | {_fmt(r['share_above_threshold'], True)} | "
                f"{_fmt(r['share_likely_ai'], True)} | {_fmt(r['share_no_indicators'], True)} |"
            )
    lines += ["", "| Features | Val AUC | Held-out AUC | External AUC |", "|---|---|---|---|"]
    for name, row in (s.get("ablation") or {}).items():
        lines.append(
            f"| {name} | {_fmt(row.get('val_auc'))} | {_fmt(row.get('test_auc'))} | "
            f"{_fmt(row.get('external_auc'))} |"
        )
    logo = s.get("leave_one_family_out") or {}
    if logo:
        lines += [
            "",
            "| Seen family, left out of training | n AI (val) | AUC vs real |",
            "|---|---|---|",
        ]
        for fam, row in logo.items():
            lines.append(f"| {fam} | {row['n_ai']} | {_fmt(row['auc_vs_real'])} |")
    return "\n".join(lines) + "\n"
