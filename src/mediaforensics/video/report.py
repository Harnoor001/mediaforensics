"""Forensic PDF report for a video analysis (same look as the image report)."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from mediaforensics.explain import from_data_uri
from mediaforensics.report.pdf import (
    DIRECTION_TEXT,
    MUTED,
    PANEL,
    RULE,
    VERDICT_COLORS,
    _kv_table,
    _rl_image,
    _safe,
    _styles,
)
from mediaforensics.schemas import Verdict
from mediaforensics.video.schemas import VideoAnalysisResult, VideoModelScore

METHOD = (
    "1) The file is checked against size and duration limits, sniffed (only MP4/MOV, "
    "WebM/MKV and AVI are opened) and hashed. 2) Container tags, XMP and C2PA Content "
    "Credentials are checked for declarations of AI use or a recording device. 3) Sixteen "
    "frames, evenly spread over the clip, are decoded; black bars are trimmed and a centred "
    "224 px crop of each frame is embedded with a frozen CLIP ViT-L/14 encoder (CLS tokens of "
    "four layers plus the projection). 4) Video detector: a logistic-regression probe scores "
    "the average frame, how features vary over the clip and how consecutive frames change; "
    "Platt scaling turns its output into a probability. The timeline splits that score across "
    "frames exactly. 5) Face detector: faces are found with YuNet, tracked, aligned on five "
    "landmarks and embedded; a second probe scores each track. 6) Container evidence shifts the "
    "detectors' log-odds by fixed, documented weights; signed or embedded declarations of AI "
    "use decide the verdict on their own."
)


def timeline_chart(
    result: VideoAnalysisResult, width: int = 1200, height: int = 300
) -> Image.Image:
    """Line chart of the per-frame scores, with the decision bands shaded."""
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    left, right, top, bottom = 60, width - 20, 20, height - 40
    duration = max(result.file.duration_s, 1e-3)

    def xy(t: float, p: float) -> tuple[float, float]:
        return left + (right - left) * t / duration, bottom - (bottom - top) * p

    m = result.model
    if m is not None:
        draw.rectangle([xy(0, 1.0), xy(duration, m.band_high)], fill=(251, 233, 228))
        draw.rectangle([xy(0, m.band_low), xy(duration, 0.0)], fill=(228, 243, 233))
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = xy(0, p)[1]
        draw.line([(left, y), (right, y)], fill=(225, 224, 217))
        draw.text((10, y - 6), f"{p:.0%}", fill=(82, 81, 78))
    for i in range(6):
        t = duration * i / 5
        x = xy(t, 0)[0]
        draw.text((x - 12, bottom + 10), f"{t:.0f}s", fill=(82, 81, 78))
    pts = [xy(p.time_s, p.probability_ai) for p in result.timeline]
    if len(pts) > 1:
        draw.line(pts, fill=(201, 83, 44), width=3)
    img_pts = [
        xy(p.time_s, p.image_probability_ai)
        for p in result.timeline
        if p.image_probability_ai is not None
    ]
    if len(img_pts) > 1:
        draw.line(img_pts, fill=(137, 135, 129), width=1)
    for x, y in pts:
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(201, 83, 44))
    draw.rectangle([left, top, right, bottom], outline=(137, 135, 129))
    return img


def _gate_note(result: VideoAnalysisResult, code: str) -> str:
    """Whether a newer score (face swap, soundtrack) fed the verdict, from its evidence item."""
    fed = any(e.code == code and e.strength != "info" for e in result.evidence)
    return "part of the verdict" if fed else "information only"


def _score_rows(m: VideoModelScore, meaning: str) -> list[tuple[str, str]]:
    return [
        ("Score", f"{m.probability_ai:.1%} {meaning}"),
        (
            "Decision bands",
            f"no indication <= {m.band_low:.1%} < inconclusive < {m.band_high:.1%} <= likely "
            f"(threshold {m.threshold:.1%})",
        ),
        ("Model", f"{m.name} v{m.version} on {m.backbone}; {m.method}"),
        ("Coverage", f"{m.frames} frame(s) or crop(s); runtime {m.runtime}"),
    ]


def _footer(canvas: Any, doc: Any, result: VideoAnalysisResult) -> None:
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


def build_video_pdf(result: VideoAnalysisResult, poster: Image.Image | None = None) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"Video forensics report - {result.file.filename}",
        author="MediaForensics",
    )
    width = A4[0] - 36 * mm
    story: list[Any] = [
        Paragraph("Video Forensics Report", st["title"]),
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
        score_line = f"Highest detector score: {result.score:.1%}"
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

    if poster is None and result.poster_jpeg:
        poster = from_data_uri(result.poster_jpeg)
    thumbs: list[tuple[Image.Image, str]] = []
    if poster is not None:
        thumbs.append((poster, "Middle frame"))
    for fr in result.suspicious_frames:
        thumbs.append(
            (from_data_uri(fr.thumbnail_jpeg), f"{fr.time_s:.1f}s: {fr.probability_ai:.0%}")
        )
    if thumbs:
        col = width / max(2, len(thumbs))
        grid = Table(
            [
                [_rl_image(img, col - 6, 45 * mm) for img, _ in thumbs],
                [Paragraph(_safe(c), st["small"]) for _, c in thumbs],
            ],
            colWidths=[col] * len(thumbs),
        )
        grid.setStyle(
            TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])
        )
        story += [grid, Paragraph("Most suspicious frames by the video detector.", st["small"])]

    if result.timeline:
        story += [
            Paragraph("Timeline", st["h2"]),
            _rl_image(timeline_chart(result), width, 55 * mm),
            Paragraph(
                "Orange: video detector score per frame (its log-odds average to the clip "
                "score). Grey: still-image detector per frame, for comparison. Shaded: likely "
                "AI (top) and no-indication (bottom) bands.",
                st["small"],
            ),
        ]

    f = result.file
    story += [
        Paragraph("File", st["h2"]),
        _kv_table(
            [
                ("File name", f.filename),
                ("SHA-256", f.sha256),
                ("Size", f"{f.size_bytes:,} bytes"),
                ("Container", f"{f.format} ({f.mime_type})"),
                (
                    "Video",
                    f"{f.codec} {f.profile or ''}, {f.width} x {f.height}, {f.fps:g} fps, "
                    f"{f.duration_s:.1f} s, about {f.frame_count} frames"
                    + (f", rotated {f.rotation} deg" if f.rotation else ""),
                ),
                ("Audio", f.audio_codec or "none"),
            ],
            st,
            (32 * mm, width - 32 * mm),
        ),
    ]
    for title, m, meaning in (
        ("Video detector", result.model, "probability that the clip was generated by AI"),
        (
            "Face detector",
            result.face_model,
            "probability that the most suspicious face was animated or lip-synced",
        ),
        ("Still-image detector (comparison only)", result.frame_baseline, "averaged over frames"),
    ):
        if m is not None:
            story += [
                Paragraph(title, st["h2"]),
                _kv_table(_score_rows(m, meaning), st, (32 * mm, width - 32 * mm)),
            ]
    sound = (
        f"{result.soundtrack.probability_ai:.0%} likely synthetic ("
        + _gate_note(result, "audio.soundtrack_score")
        + ")"
        if result.soundtrack is not None
        else f"not scored: {result.soundtrack_note or 'unavailable'}"
    )
    story += [
        Paragraph("Soundtrack", st["h2"]),
        _kv_table([("Audio detector", sound)], st, (32 * mm, width - 32 * mm)),
    ]
    if result.faces:
        rows = [
            (
                f"Face {t.track_id + 1}",
                f"{t.first_s:.1f}-{t.last_s:.1f} s, {t.frames} frames, about {t.mean_size_px:.0f} "
                f"px"
                + (
                    f", {t.probability_manipulated:.0%} likely manipulated"
                    if t.probability_manipulated is not None
                    else ", not scored"
                )
                + (
                    f"; face-swap detector {t.probability_face_swap:.0%} "
                    f"({_gate_note(result, 'model.face_swap')})"
                    if t.probability_face_swap is not None
                    else ""
                ),
            )
            for t in result.faces
        ]
        story += [Paragraph("Faces", st["h2"]), _kv_table(rows, st, (32 * mm, width - 32 * mm))]

    story.append(Paragraph("Evidence", st["h2"]))
    rows_ev = [[Paragraph(h, st["cellb"]) for h in ("Source", "Finding", "Weight")]]
    for e in result.evidence:
        rows_ev.append(
            [
                Paragraph(_safe(e.source.upper()), st["cell"]),
                Paragraph(f"<b>{_safe(e.title)}</b><br/>{_safe(e.detail)}", st["cell"]),
                Paragraph(
                    f"{_safe(DIRECTION_TEXT[e.direction])}<br/>({_safe(e.strength)})", st["cell"]
                ),
            ]
        )
    ev_table = Table(rows_ev, colWidths=(20 * mm, width - 48 * mm, 28 * mm), repeatRows=1)
    ev_table.setStyle(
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
    story.append(ev_table)
    tags = (result.metadata.get("tags") or {}) if result.metadata else {}
    if tags:
        story += [
            Paragraph("Container tags", st["h2"]),
            _kv_table(list(tags.items())[:25], st, (45 * mm, width - 45 * mm)),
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
