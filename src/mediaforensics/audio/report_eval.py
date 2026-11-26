"""Markdown tables and charts for the audio evaluation (``docs/evaluation/audio``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mediaforensics.detectors.probe import LinearProbe

ORDER = (
    "val",
    "val_valsys",
    "asv19_seen",
    "asv19_heldout",
    "asv5_heldout",
    "mlaad_heldout",
    "mlaad_de",
    "itw",
    "librispeech",
    "peoples",
)
SYSTEM_CHARTS = (
    ("asv19_heldout", "ASVspoof 2019 LA held-out systems"),
    ("asv5_heldout", "ASVspoof 5 held-out attacks"),
    ("mlaad_heldout", "MLAAD English held-out systems"),
    ("mlaad_de", "MLAAD German systems"),
)


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.1%}"


def _num(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def results_table(results: dict[str, Any]) -> list[str]:
    lines = [
        "| Evaluation set | Clips | ROC-AUC (95% CI) | EER (95% CI) | Balanced accuracy | "
        "Spoof caught at 5% FPR "
        "| Real flagged | Spoof caught |",
        "|---|---|---|---|---|---|---|---|",
    ]
    sets = results["sets"]
    for key in ORDER:
        m = sets.get(key)
        if m is None:
            continue
        auc_ci, eer_ci = m.get("roc_auc_ci"), m.get("eer_ci")
        auc_txt = _num(m["roc_auc"]) + (f" ({auc_ci[0]:.3f}-{auc_ci[1]:.3f})" if auc_ci else "")
        eer_txt = _pct(m["eer"]) + (f" ({eer_ci[0]:.1%}-{eer_ci[1]:.1%})" if eer_ci else "")
        lines.append(
            f"| {m['title']} | {m['n']:,} | {auc_txt} | {eer_txt} | "
            f"{_pct(m['balanced_accuracy'])} | {_pct(m['tpr_at_fpr_5pct'])} | {_pct(m['fpr'])} | "
            f"{_pct(m['tpr'])} |"
        )
    return lines


def bands_table(results: dict[str, Any], probe: LinearProbe) -> list[str]:
    cfg = probe.config
    lines = [
        f"| Set | Likely synthetic (>= {cfg.band_high:.2f}): share, precision | Inconclusive | "
        f"No indicators (<= {cfg.band_low:.2f}): share, precision |",
        "|---|---|---|---|",
    ]
    for key in ORDER:
        m = results["sets"].get(key)
        if m is None:
            continue
        lines.append(
            f"| {m['title']} | {_pct(m['share_likely_ai'])}, {_pct(m['precision_likely_ai'])} "
            f"| {_pct(m['share_inconclusive'])} | {_pct(m['share_no_indicators'])}, "
            f"{_pct(m['precision_no_indicators'])} |"
        )
    return lines


def system_table(systems: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| System | Native rate | Clips | Caught at threshold | In 'likely' band | Median score |"
    ]
    lines.append("|---|---|---|---|---|---|")
    for name, s in sorted(systems.items(), key=lambda kv: -kv[1]["detected"]):
        rate = s.get("native_sr")
        lines.append(
            f"| {name} | {rate / 1000:g} kHz | {s['n']} | {_pct(s['detected'])} | "
            f"{_pct(s['likely_band'])} | {s['median_p']:.2f} |"
            if rate
            else f"| {name} | - | {s['n']} | {_pct(s['detected'])} | {_pct(s['likely_band'])} | "
            f"{s['median_p']:.2f} |"
        )
    return lines


def _system_chart(systems: dict[str, dict[str, Any]], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = sorted(systems.items(), key=lambda kv: kv[1]["detected"])
    fig, ax = plt.subplots(figsize=(6.4, max(2.0, 0.26 * len(items) + 0.8)))
    ax.barh([k for k, _ in items], [v["detected"] for _, v in items], color="#c9532c")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share detected at the decision threshold")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_reports(results: dict[str, Any], probe: LinearProbe, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = probe.config
    lines = [
        "# Audio evaluation: synthetic speech and voice-clone detection",
        "",
        f"Probe v{cfg.version} on `{cfg.backbone}` layers {cfg.layers} ({cfg.input}). "
        f"Decision threshold {cfg.threshold:.3f}; bands {cfg.band_low:.3f} / {cfg.band_high:.3f} "
        "(2% validation tails). All numbers are per clip; file forensics are off.",
        "",
        "## Results",
        "",
        *results_table(results),
        "",
        "## Decision bands",
        "",
        *bands_table(results, probe),
        "",
    ]
    if results.get("codec_view"):
        lines += [
            "## Same test clips after one random lossy re-encode",
            "",
            "MP3 32-192 kbit/s, AAC 48-160 kbit/s or Opus 12-64 kbit/s, drawn per clip.",
            "",
            *results_table({"sets": results["codec_view"]}),
            "",
        ]
    if results.get("codecs"):
        lines += [
            "## ASVspoof 5 by codec condition (test speakers, all attacks)",
            "",
            "| Codec condition | Clips | EER | Real flagged | Spoof caught |",
            "|---|---|---|---|---|",
        ]
        for codec, c in results["codecs"].items():
            lines.append(
                f"| {codec} | {c['n']} | {_pct(c['eer'])} | {_pct(c['fpr'])} | {_pct(c['tpr'])} |"
            )
        lines.append("")
    for key, title in SYSTEM_CHARTS:
        systems = results["systems"].get(key)
        if not systems:
            continue
        chart = f"systems_{key}.png"
        _system_chart(systems, title, out_dir / chart)
        lines += [f"## {title}", "", f"![{title}]({chart})", "", *system_table(systems), ""]
    for key, title in (("shortcuts_train", "training split"), ("shortcuts_test", "test split")):
        shortcuts = results.get(key)
        if not shortcuts:
            continue
        lines += [
            f"## Shortcut checks ({title})",
            "",
            "ROC-AUC of one clip property alone (max of either direction; 0.5 = no "
            "information). Native sample rate and codec are categorical and scored by target "
            "encoding on the same clips, an optimistic bound. The probe never sees these "
            "properties directly: silence is trimmed, windows are standardised and "
            "everything is resampled to 16 kHz. Leading/trailing silence is measured on the "
            "decoded file; level after any training degradation.",
            "",
            "| Corpus | Clips | Leading silence | Trailing silence | Duration | Speech length "
            "| Level | Native rate | Codec | Probe | Probe vs. silence (bona fide, r) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for source, r in shortcuts.items():
            probe_auc = r.get("probe")
            corr = r.get("probe_vs_lead_corr_bonafide")
            lines.append(
                f"| {source} | {r['n']} | {r['lead_s']:.2f} | {r['trail_s']:.2f} | "
                f"{r['duration_s']:.2f} | {r['speech_s']:.2f} | {r['level_db']:.2f} | "
                f"{r['native_sr']:.2f} | {r['codec']:.2f} | "
                f"{'-' if probe_auc is None else f'{probe_auc:.3f}'} | "
                f"{'-' if corr is None else f'{corr:.2f}'} |"
            )
        lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
