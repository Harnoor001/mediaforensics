"""Forensic PDF report for an audio analysis, in the style of the image report."""

from __future__ import annotations

import io
from typing import Any

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from mediaforensics.audio.schemas import AudioAnalysisResult, WindowScore
from mediaforensics.report.pdf import (
    DIRECTION_TEXT,
    INK_2,
    MUTED,
    PANEL,
    RULE,
    VERDICT_COLORS,
    _kv_table,
    _safe,
    _styles,
)
from mediaforensics.schemas import Verdict

LOW = colors.HexColor("#1f7f47")
MID = colors.HexColor("#a86b00")
HIGH = colors.HexColor("#c9532c")
METHOD = (
    "1) The file is identified from its first bytes, decoded with libsndfile or FFmpeg under "
    "size and duration limits, hashed, mixed to mono and resampled to 16 kHz. 2) Container "
    "tags, RIFF text chunks, XMP and C2PA Content Credentials are checked for declarations of "
    "AI use or recorder metadata. 3) Leading and trailing silence is trimmed and the speech is "
    "cut into 4 s windows (2 s hop). A frozen self-supervised speech encoder embeds each "
    "window; the mean and standard deviation of several of its layers feed a logistic-"
    "regression probe. 4) The clip score is the mean window logit over windows with speech, "
    "turned into a probability by Platt scaling fitted on validation data. 5) File evidence "
    "shifts the log-odds by fixed, documented weights; signed or embedded declarations of AI "
    "generation decide the verdict on their own."
)


def _footer(canvas: Any, doc: Any, result: AudioAnalysisResult) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        18 * mm,
        10 * mm,
        f"MediaForensics v{result.tool_version} - report {result.id} - results are probabilistic, "
        "see Limitations.",
    )
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: Any,
    stroke: Any,
    stroke_width: float = 0.0,
    opacity: float = 1.0,
) -> Rect:
    rect = Rect(x, y, w, h)
    rect.fillColor = fill
    rect.strokeColor = stroke
    rect.strokeWidth = stroke_width
    rect.fillOpacity = opacity
    return rect


def timeline_drawing(
    timeline: list[WindowScore], band_low: float, band_high: float, width: float, height: float
) -> Drawing:
    """Bar per window (height = probability), with the two band edges as dashed lines."""
    d = Drawing(width, height)
    left, bottom, top = 24.0, 14.0, 6.0
    plot_w, plot_h = width - left - 4, height - bottom - top
    d.add(_rect(left, bottom, plot_w, plot_h, PANEL, RULE, stroke_width=0.4))
    end = max((w.end_s for w in timeline), default=1.0) or 1.0
    for w in timeline:
        x0 = left + plot_w * w.start_s / end
        x1 = left + plot_w * w.end_s / end
        p = w.probability_ai
        color = HIGH if p >= band_high else (LOW if p <= band_low else MID)
        bar = _rect(
            x0 + 0.3,
            bottom,
            max(0.6, (x1 - x0) - 0.6),
            plot_h * p,
            color if w.used else colors.HexColor("#c8c6bf"),
            None,
            opacity=0.55,
        )
        d.add(bar)
    for level in (band_low, band_high):
        y = bottom + plot_h * level
        d.add(
            Line(
                left,
                y,
                left + plot_w,
                y,
                strokeColor=INK_2,
                strokeWidth=0.5,
                strokeDashArray=[2, 2],
            )
        )
    for frac, label in ((0.0, "0%"), (0.5, "50%"), (1.0, "100%")):
        d.add(String(2, bottom + plot_h * frac - 2.5, label, fontName="Helvetica", fontSize=6))
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        d.add(
            String(
                left + plot_w * frac - 6,
                3,
                f"{end * frac:.0f} s",
                fontName="Helvetica",
                fontSize=6,
                fillColor=MUTED,
            )
        )
    return d


def build_audio_pdf(result: AudioAnalysisResult) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"Audio forensics report - {result.file.filename}",
        author="MediaForensics",
    )
    width = A4[0] - 36 * mm
    story: list[Any] = [
        Paragraph("Audio Forensics Report", st["title"]),
        Paragraph(
            _safe(
                f"Report {result.id} - generated {result.created_utc:%Y-%m-%d %H:%M:%S} UTC - "
                f"MediaForensics v{result.tool_version}"
            ),
            st["subtitle"],
        ),
        Spacer(1, 8),
    ]
    if result.verdict in (Verdict.AI_GENERATED, Verdict.AI_EDITED):
        score_line = f"Score set by the file's own declaration of AI use: {result.score:.1%}"
    else:
        score_line = f"Synthetic-speech score: {result.score:.1%}"
    panel = Table(
        [
            [Paragraph(_safe(result.verdict_label), st["verdict"])],
            [Paragraph(_safe(score_line), st["verdict_sub"])],
            [Paragraph(_safe(result.summary), st["verdict_sub"])],
        ],
        colWidths=[width],
    )
    panel.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), VERDICT_COLORS[result.verdict]),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 9),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
            ]
        )
    )
    story += [panel, Spacer(1, 6)]

    m = result.model
    if m is not None and result.timeline:
        story += [
            Paragraph("Timeline", st["h2"]),
            timeline_drawing(result.timeline, m.band_low, m.band_high, width, 42 * mm),
            Paragraph(
                _safe(
                    "One bar per 4 s window; height is the window's probability of synthetic "
                    f"speech. Dashed lines: {m.band_low:.0%} (no indication) and {m.band_high:.0%} "
                    "(likely synthetic). Grey bars are near-silent windows left out of the score."
                ),
                st["small"],
            ),
        ]

    f = result.file
    fmt = f"{f.format} ({f.mime_type}), codec {f.codec}, {f.sample_rate} Hz, {f.channels} ch"
    if f.bit_depth:
        fmt += f", {f.bit_depth}-bit"
    if f.bitrate:
        fmt += f", {f.bitrate // 1000} kbit/s"
    story += [
        Paragraph("File", st["h2"]),
        _kv_table(
            [
                ("File name", f.filename),
                ("SHA-256", f.sha256),
                ("Size", f"{f.size_bytes:,} bytes"),
                ("Format", fmt),
                ("Duration", f"{f.duration_s:.2f} s"),
            ],
            st,
            (32 * mm, width - 32 * mm),
        ),
        Paragraph(
            "The hash identifies the exact bytes analysed; any re-save of the file changes it.",
            st["small"],
        ),
    ]
    if m is not None:
        story += [
            Paragraph("Speech detector", st["h2"]),
            _kv_table(
                [
                    ("Score", f"{m.probability_ai:.1%} calibrated probability of synthetic speech"),
                    (
                        "Decision bands",
                        f"no indication <= {m.band_low:.1%} < inconclusive < {m.band_high:.1%} "
                        f"<= likely synthetic (threshold {m.threshold:.1%})",
                    ),
                    ("Model", f"{m.name} v{m.version}: linear probe on {m.backbone} features"),
                    (
                        "Coverage",
                        f"{m.windows_used} of {m.windows} window(s) used; {m.analysed_s:.1f} s "
                        f"analysed after trimming {m.trimmed_lead_s:.1f} s / "
                        f"{m.trimmed_trail_s:.1f} s of leading / trailing silence; "
                        f"runtime {m.runtime}",
                    ),
                    ("Highest window", f"{m.max_window_probability:.1%}"),
                ],
                st,
                (32 * mm, width - 32 * mm),
            ),
        ]

    story.append(Paragraph("Evidence", st["h2"]))
    rows = [[Paragraph(h, st["cellb"]) for h in ("Source", "Finding", "Weight")]]
    for e in result.evidence:
        rows.append(
            [
                Paragraph(_safe(e.source.upper()), st["cell"]),
                Paragraph(f"<b>{_safe(e.title)}</b><br/>{_safe(e.detail)}", st["cell"]),
                Paragraph(
                    f"{_safe(DIRECTION_TEXT[e.direction])}<br/>({_safe(e.strength)})", st["cell"]
                ),
            ]
        )
    table = Table(rows, colWidths=(22 * mm, width - 50 * mm, 28 * mm), repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PANEL),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(table)
    tags = (result.metadata or {}).get("tags") or {}
    if tags:
        story += [
            Paragraph("Metadata excerpt", st["h2"]),
            _kv_table(
                [(str(k), str(v)) for k, v in list(tags.items())[:25]],
                st,
                (40 * mm, width - 40 * mm),
            ),
        ]
    story.append(
        KeepTogether(
            [
                Paragraph("Method", st["h2"]),
                Paragraph(_safe(METHOD), st["body"]),
                Paragraph("Limitations", st["h2"]),
                *[Paragraph(_safe(f"- {line}"), st["body"]) for line in result.limitations],
            ]
        )
    )
    doc.build(
        story,
        onFirstPage=lambda c, d: _footer(c, d, result),
        onLaterPages=lambda c, d: _footer(c, d, result),
    )
    return buf.getvalue()
