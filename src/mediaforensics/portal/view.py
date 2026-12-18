"""Turns analysis results into what the portal shows. No Streamlit here, so it is easy to test.

Everything that can come from an uploaded file (names, metadata, evidence
details) is HTML-escaped.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

from mediaforensics.portal.pool import PortalAnalysis
from mediaforensics.schemas import Evidence, Verdict

MIB = 1024 * 1024
REPORT_IMAGE_SIDE = 1024
DIRECTION_LABELS = {"ai": "Supports AI", "authentic": "Supports real", "neutral": "Context"}


@dataclass(frozen=True)
class DetectorRow:
    name: str
    detail: str
    probability: float
    low: float | None = None
    high: float | None = None
    info_only: bool = False  # shown, but not part of the verdict


def percent(p: float) -> str:
    return f"{round(p * 100)}%"


def clock(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


def file_size(n: int) -> str:
    return f"{n / MIB:.1f} MB" if n >= MIB else f"{max(1, round(n / 1024))} KB"


def tone(verdict: Verdict) -> str:
    if verdict == Verdict.INCONCLUSIVE:
        return "mid"
    return "real" if verdict == Verdict.NO_AI_INDICATORS else "ai"


def _info_only(result: Any, code: str) -> bool:
    return any(code in e.code and e.strength == "info" for e in result.evidence)


def content_detail(detector_name: str) -> str:
    """What the image content detector reads, by model."""
    detail = "Whole image, CLIP ViT-L/14"
    return f"{detail} + Community Forensics" if "commfor" in detector_name else detail


def detector_rows(result: Any) -> list[DetectorRow]:
    """One row per detector that ran, in the order the main web page uses."""
    rows: list[DetectorRow] = []

    def add(name: str, detail: str, score: Any, info_only: bool = False) -> None:
        if score is not None:
            rows.append(
                DetectorRow(
                    name, detail, score.probability_ai, score.band_low, score.band_high, info_only
                )
            )

    if result.media_type == "image":
        if result.model is not None:
            add("Content", content_detail(result.model.name), result.model)
        edit = result.edit_model
        add("Pixel-level edits", f"{edit.crops if edit else 0} full-resolution patches", edit)
    elif result.media_type == "video":
        add("AI-generated video", "Frames across the clip", result.model)
        add("Face manipulation", "Tracked faces", result.face_model)
        add(
            "Soundtrack speech",
            "Synthetic or cloned voice",
            result.soundtrack,
            _info_only(result, "soundtrack"),
        )
        add(
            "Still-image detector",
            "Average over the same frames, for comparison",
            result.frame_baseline,
            True,
        )
    else:
        add("Synthetic speech", "XLS-R speech encoder", result.model)
    return rows


def facts(result: Any) -> list[tuple[str, str]]:
    f = result.file
    out = [("Name", f.filename), ("Size", file_size(f.size_bytes))]
    if result.media_type == "image":
        out += [("Format", f.format), ("Dimensions", f"{f.width} × {f.height}")]
    elif result.media_type == "video":
        out += [
            ("Duration", clock(f.duration_s)),
            ("Resolution", f"{f.width} × {f.height}"),
            ("Frame rate", f"{f.fps:.2f} fps"),
            ("Codec", f.codec),
        ]
    else:
        out += [
            ("Duration", clock(f.duration_s)),
            ("Sample rate", f"{f.sample_rate} Hz"),
            ("Channels", str(f.channels)),
            ("Codec", f.codec),
        ]
    return [*out, ("SHA-256", f.sha256)]


# ------------------------------------------------------------------ markup


def scale_html(p: float, low: float | None, high: float | None) -> str:
    """The 0 to 100% bar with the inconclusive band and a marker at ``p``."""
    bands = ""
    if low is not None and high is not None:
        bands = (
            f'<i class="mf-band mf-band-mid" style="left:{low * 100:.1f}%;'
            f'width:{max(0.0, high - low) * 100:.1f}%"></i>'
            f'<i class="mf-band mf-band-ai" style="left:{high * 100:.1f}%;right:0"></i>'
        )
    left = min(1.0, max(0.0, p)) * 100
    return f'<div class="mf-scale">{bands}<b style="left:{left:.1f}%"></b></div>'


def verdict_html(
    verdict: Verdict, label: str, score: float, low: float | None, high: float | None
) -> str:
    return (
        f'<div class="mf-verdict mf-{tone(verdict)}"><div><small>Verdict</small>'
        f"<strong>{escape(label)}</strong></div>"
        f"<div><small>Score</small><strong>{percent(score)}</strong></div></div>"
        f"{scale_html(score, low, high)}"
        '<div class="mf-ends"><span>No indicators</span><span>Inconclusive</span>'
        "<span>Likely AI</span></div>"
    )


def detectors_html(rows: Sequence[DetectorRow]) -> str:
    if not rows:
        return "<p>No detector ran on this file; the verdict rests on file evidence.</p>"
    parts = []
    for r in rows:
        badge = "<em>information only</em>" if r.info_only else ""
        parts.append(
            f'<div class="mf-det"><div><span><b>{escape(r.name)}</b>{badge}'
            f"<small>{escape(r.detail)}</small></span><span>{percent(r.probability)}</span></div>"
            f"{scale_html(r.probability, r.low, r.high)}</div>"
        )
    return "".join(parts)


def evidence_html(items: Sequence[Evidence]) -> str:
    if not items:
        return "<p>No evidence items.</p>"
    rows = "".join(
        f'<li><span class="mf-tag mf-tag-{escape(e.direction)}">'
        f"{escape(DIRECTION_LABELS.get(e.direction, e.direction))}</span>"
        f"<div><b>{escape(e.title)}</b><p>{escape(e.detail)}</p>"
        f"<small>{escape(e.source)} · {escape(e.strength)}</small></div></li>"
        for e in items
    )
    return f'<ul class="mf-evidence">{rows}</ul>'


def facts_html(pairs: Sequence[tuple[str, str]]) -> str:
    rows = "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in pairs)
    return f'<dl class="mf-facts">{rows}</dl>'


# ------------------------------------------------------------------ downloads


def data_uri_bytes(uri: str) -> bytes:
    return base64.b64decode(uri.split(",", 1)[1])


def safe_stem(filename: str, fallback: str) -> str:
    """A file name's stem with only letters, digits, ``-`` and ``_``."""
    name = Path(filename.replace("\\", "/")).name
    stem = name.rsplit(".", 1)[0][:60]
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem) or fallback


def report_pdf(analysis: PortalAnalysis, data: bytes) -> bytes:
    """The same PDF report the REST API serves."""
    if analysis.media == "video":
        from mediaforensics.video.report import build_video_pdf

        return build_video_pdf(analysis.result, analysis.attachment)
    if analysis.media == "audio":
        from mediaforensics.audio.report import build_audio_pdf

        return build_audio_pdf(analysis.result)
    from mediaforensics.imaging import decode, to_rgb
    from mediaforensics.report.pdf import build_pdf

    image = to_rgb(decode(data))
    image.thumbnail((REPORT_IMAGE_SIDE, REPORT_IMAGE_SIDE))
    return build_pdf(analysis.result, image)
