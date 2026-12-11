"""Forensic PDF report built with ReportLab."""

from __future__ import annotations

import io
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from mediaforensics.explain import from_data_uri
from mediaforensics.schemas import AnalysisResult, Verdict

INK = colors.HexColor("#0b0b0b")
INK_2 = colors.HexColor("#52514e")
MUTED = colors.HexColor("#898781")
RULE = colors.HexColor("#e1e0d9")
PANEL = colors.HexColor("#f6f5f2")

VERDICT_COLORS = {
    Verdict.AI_GENERATED: colors.HexColor("#c43434"),
    Verdict.AI_EDITED: colors.HexColor("#a83a72"),
    Verdict.LIKELY_AI_GENERATED: colors.HexColor("#c9532c"),
    Verdict.LIKELY_AI_EDITED: colors.HexColor("#b0456b"),
    Verdict.INCONCLUSIVE: colors.HexColor("#a86b00"),
    Verdict.NO_AI_INDICATORS: colors.HexColor("#1f7f47"),
}
DIRECTION_TEXT = {"ai": "Supports AI", "authentic": "Supports real", "neutral": "Context"}


def _safe(text: Any) -> str:
    """Escape for ReportLab paragraphs and keep to Latin-1 for the core fonts."""
    s = str(text).replace("…", "...").replace("–", "-").replace("—", "-")
    s = s.encode("latin-1", "replace").decode("latin-1")
    return escape(s)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "body",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=INK,
    )
    bold = "Helvetica-Bold"
    white = colors.white

    def style(name: str, **kw: Any) -> ParagraphStyle:
        return ParagraphStyle(name, parent=body, **kw)

    return {
        "title": style("title", fontName=bold, fontSize=18, leading=22),
        "subtitle": style("subtitle", textColor=INK_2, fontSize=9),
        "h2": style(
            "h2",
            fontName=bold,
            fontSize=11.5,
            leading=15,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=1,
        ),
        "body": body,
        "small": style("small", fontSize=8, leading=10.5, textColor=INK_2),
        "cell": style("cell", fontSize=8.2, leading=10.5, alignment=TA_LEFT),
        "cellb": style("cellb", fontSize=8.2, leading=10.5, fontName=bold),
        "verdict": style("verdict", fontName=bold, fontSize=15, leading=19, textColor=white),
        "verdict_sub": style("verdict_sub", fontSize=9.5, leading=13, textColor=white),
    }


def _kv_table(
    rows: list[tuple[str, str]], st: dict[str, ParagraphStyle], widths: tuple[float, float]
) -> Table:
    data = [[Paragraph(_safe(k), st["cellb"]), Paragraph(_safe(v), st["cell"])] for k, v in rows]
    table = Table(data, colWidths=widths)
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _rl_image(img: Image.Image, max_w: float, max_h: float) -> RLImage:
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    scale = min(max_w / img.width, max_h / img.height)
    return RLImage(buf, width=img.width * scale, height=img.height * scale)


def _footer(canvas: Any, doc: Any, result: AnalysisResult) -> None:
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


def build_pdf(result: AnalysisResult, image: Image.Image | None = None) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"Image forensics report - {result.file.filename}",
        author="MediaForensics",
    )
    width = A4[0] - 36 * mm
    story: list[Any] = [
        Paragraph("Image Forensics Report", st["title"]),
        Paragraph(
            _safe(
                f"Report {result.id} - generated {result.created_utc:%Y-%m-%d %H:%M:%S} UTC - "
                f"MediaForensics v{result.tool_version}"
            ),
            st["subtitle"],
        ),
        Spacer(1, 8),
    ]

    verdict_color = VERDICT_COLORS[result.verdict]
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
                ("BACKGROUND", (0, 0), (-1, -1), verdict_color),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 9),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
            ]
        )
    )
    story += [panel, Spacer(1, 6)]

    panels: list[tuple[Image.Image, str]] = []
    if image is not None:
        panels.append((image, "Submitted image"))
    if result.heatmap_png:
        panels.append(
            (
                from_data_uri(result.heatmap_png),
                "Content detector heatmap (warmer = more influential)",
            )
        )
    if result.edit_heatmap_png:
        panels.append(
            (
                from_data_uri(result.edit_heatmap_png),
                "Pixel-level map (red = pixels look AI-rendered)",
            )
        )
    if panels:
        col = width / max(2, len(panels))
        grid = Table(
            [
                [_rl_image(img, col - 6, 70 * mm) for img, _ in panels],
                [Paragraph(_safe(caption), st["small"]) for _, caption in panels],
            ],
            colWidths=[col] * len(panels),
        )
        grid.setStyle(
            TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])
        )
        story += [Spacer(1, 4), grid]

    f = result.file
    story += [
        Paragraph("File", st["h2"]),
        _kv_table(
            [
                ("File name", f.filename),
                ("SHA-256", f.sha256),
                ("Size", f"{f.size_bytes:,} bytes"),
                (
                    "Format",
                    f"{f.format} ({f.mime_type}), {f.width} x {f.height} px, mode {f.mode}"
                    + (f", {f.frames} frames" if f.frames > 1 else ""),
                ),
            ],
            st,
            (32 * mm, width - 32 * mm),
        ),
        Paragraph(
            "The hash identifies the exact bytes analysed; any re-save of the file changes it.",
            st["small"],
        ),
    ]

    detector_blocks = [
        (
            "Content detector",
            result.model,
            "calibrated probability that the scene was generated by AI",
            "crop(s) covering the full frame at 224 px",
        ),
        (
            "Pixel-level edit detector",
            result.edit_model,
            "calibrated probability that the pixels were rendered by AI",
            "native-resolution 224 px patches across the image",
        ),
    ]
    for title, m, meaning, coverage in detector_blocks:
        if m is None:
            continue
        story += [
            Paragraph(title, st["h2"]),
            _kv_table(
                [
                    ("Score", f"{m.probability_ai:.1%} {meaning}"),
                    (
                        "Decision bands",
                        f"no indication <= {m.band_low:.1%} < inconclusive < "
                        f"{m.band_high:.1%} <= likely AI (threshold {m.threshold:.1%})",
                    ),
                    (
                        "Model",
                        f"{m.name} v{m.version}: linear probe on {m.backbone} multi-layer features",
                    ),
                    ("Coverage", f"{m.crops} {coverage}; runtime {m.runtime}"),
                ],
                st,
                (32 * mm, width - 32 * mm),
            ),
        ]

    if result.faces:
        story += _faces_section(result, st, width)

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
    ev_table = Table(rows, colWidths=(20 * mm, width - 48 * mm, 28 * mm), repeatRows=1)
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

    meta_rows = _metadata_rows(result.metadata)
    if meta_rows:
        story += [
            Paragraph("Metadata excerpt", st["h2"]),
            _kv_table(meta_rows, st, (40 * mm, width - 40 * mm)),
        ]

    story.append(
        KeepTogether(
            [
                Paragraph("Method", st["h2"]),
                Paragraph(
                    _safe(
                        "1) The file is decoded and hashed. 2) C2PA Content Credentials, IPTC/XMP "
                        "source type, EXIF and PNG text chunks are checked for declarations of "
                        "AI use or camera capture. 3) Content detector: a frozen CLIP ViT-L/14 "
                        "encoder embeds square crops covering the image resized to 224 px; a "
                        "logistic-regression probe on CLS tokens from four transformer layers "
                        "scores them, and Platt scaling turns the score into a probability. "
                        "4) Pixel-level edit detector: the same encoder embeds 224 px patches cut "
                        "at the image's own resolution; a second probe, trained on real photos "
                        "and AI edits of the same photos, scores each patch. 5) File evidence "
                        "shifts both detectors' log-odds by fixed, documented weights; signed or "
                        "embedded declarations of AI use decide the verdict on their own."
                    ),
                    st["body"],
                ),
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


def _faces_section(
    result: AnalysisResult, st: dict[str, ParagraphStyle], width: float
) -> list[Any]:
    """Faces found in the photo with the face-swap detector's score."""
    in_verdict = any(e.code == "model.face_swap" and e.strength != "info" for e in result.evidence)
    rows = [[Paragraph(h, st["cellb"]) for h in ("Face", "Position (x, y, w, h)", "Face swap")]]
    for i, face in enumerate(result.faces, start=1):
        thumb: Any = Paragraph(f"Face {i}", st["cell"])
        if face.thumbnail_jpeg:
            thumb = _rl_image(from_data_uri(face.thumbnail_jpeg), 18 * mm, 18 * mm)
        rows.append(
            [
                thumb,
                Paragraph(_safe(", ".join(str(v) for v in face.box) + " px"), st["cell"]),
                Paragraph(_safe(f"{face.probability_face_swap:.0%} likely swapped"), st["cell"]),
            ]
        )
    table = Table(rows, colWidths=(24 * mm, width - 74 * mm, 50 * mm), repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PANEL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return [
        Paragraph("Faces", st["h2"]),
        table,
        Paragraph(
            _safe(
                "Face-swap detector (ResNet trained on FaceForensics++), largest faces first. "
                + (
                    "Its score is part of the verdict"
                    if in_verdict
                    else "Shown for information only; it does not change the verdict"
                )
                + ". It is weak on face-swap tools it was not trained on."
            ),
            st["small"],
        ),
    ]


def _metadata_rows(meta: dict[str, Any]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for key, value in (meta.get("exif") or {}).items():
        shown = value[:117] + "..." if key == "UserComment" and len(value) > 120 else value
        rows.append((f"EXIF {key}", shown))
    for key, values in (meta.get("xmp") or {}).items():
        rows.append((f"XMP {key}", "; ".join(values)))
    c2pa = meta.get("c2pa") or {}
    if c2pa.get("present"):
        rows.append(("C2PA claim generator", str(c2pa.get("claim_generator") or "-")))
        rows.append(("C2PA signer", str(c2pa.get("issuer") or "-")))
        if c2pa.get("digital_source_types"):
            rows.append(("C2PA source types", ", ".join(c2pa["digital_source_types"])))
    gen = meta.get("generation_parameters")
    if gen:
        rows.append(("Generation parameters", ", ".join(f"{k}: {v}" for k, v in gen.items())))
    if meta.get("png_text_keys"):
        rows.append(("PNG text chunks", ", ".join(meta["png_text_keys"])))
    if meta.get("jpeg_quality"):
        rows.append(("JPEG quality (est.)", str(meta["jpeg_quality"])))
    return rows[:30]
