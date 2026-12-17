"""Shared layout of the PDF reports, designed to be read in seconds.

Page one answers the question for someone who has never heard of a classifier:
the verdict, one sentence, the media, one bar per check and one caution. Every
other fact is on the technical page that follows, for readers who need it.
Colour is used only to carry the result.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from mediaforensics.schemas import BaseAnalysis, Evidence, Verdict

Kind = Literal["image", "video", "audio"]

INK = colors.HexColor("#141414")
INK_2 = colors.HexColor("#4a4a46")
MUTED = colors.HexColor("#74746e")
RULE = colors.HexColor("#dcdcd6")
TRACK = colors.HexColor("#ecece8")
RED = colors.HexColor("#b42318")
AMBER = colors.HexColor("#a8650a")
GREEN = colors.HexColor("#0f7a43")

MARGIN = 22 * mm
WIDTH = A4[0] - 2 * MARGIN
NAME_CHARS = 60
LEVEL_COLORS = {"Low": GREEN, "Unclear": AMBER, "High": RED}
DIRECTION_TEXT = {"ai": "Supports AI", "authentic": "Supports real", "neutral": "Context"}
NOUN = {"image": "image", "video": "video", "audio": "recording"}


def safe(text: Any) -> str:
    """Escape for ReportLab paragraphs and keep to Latin-1 for the core fonts."""
    s = str(text).replace("…", "...").replace("–", "-").replace("—", "-")
    return escape(s.encode("latin-1", "replace").decode("latin-1"))


def short_name(name: str) -> str:
    """A long file name with its middle cut out, so the extension stays visible."""
    if len(name) <= NAME_CHARS:
        return name
    tail = 14
    return name[: NAME_CHARS - tail - 3] + "..." + name[-tail:]


def verdict_color(verdict: Verdict) -> Any:
    if verdict == Verdict.INCONCLUSIVE:
        return AMBER
    return GREEN if verdict == Verdict.NO_AI_INDICATORS else RED


def plain_sentence(verdict: Verdict, kind: Kind) -> str:
    """The verdict in a sentence or two, without statistics."""
    noun = NOUN[kind]
    return {
        Verdict.AI_GENERATED: "The file itself says it was made with AI.",
        Verdict.AI_EDITED: "The file itself says AI was used to edit it.",
        Verdict.LIKELY_AI_GENERATED: f"We found strong signs that AI made this {noun}.",
        Verdict.LIKELY_AI_EDITED: f"We found strong signs that AI changed this {noun}.",
        Verdict.INCONCLUSIVE: "The signs are mixed, so we cannot say either way.",
        Verdict.NO_AI_INDICATORS: (
            f"We found no clear signs of AI in this {noun}. That is not proof that it is real."
        ),
    }[verdict]


@dataclass(frozen=True)
class Check:
    """One detector's result as page one shows it."""

    label: str
    probability: float
    low: float  # at or below: no indication
    high: float  # at or above: likely AI
    counted: bool = True  # part of the verdict

    @property
    def level(self) -> str:
        if self.probability >= self.high:
            return "High"
        return "Low" if self.probability <= self.low else "Unclear"


BOLD = "Helvetica-Bold"


def _style(name: str, size: float, leading: float, **kw: Any) -> ParagraphStyle:
    base: dict[str, Any] = {"fontName": "Helvetica", "textColor": INK}
    return ParagraphStyle(name, fontSize=size, leading=leading, **(base | kw))


STYLES = {
    "meta": _style("meta", 9, 13, textColor=MUTED),
    "verdict": _style("verdict", 25, 30, fontName=BOLD),
    "lead": _style("lead", 12.5, 18, textColor=INK_2),
    "h1": _style("h1", 13, 17, fontName=BOLD, spaceBefore=16, spaceAfter=6, keepWithNext=1),
    "body": _style("body", 10.5, 15.5, textColor=INK_2),
    "title2": _style("title2", 16, 20, fontName=BOLD),
    "h2": _style("h2", 10.5, 14, fontName=BOLD, spaceBefore=10, spaceAfter=3, keepWithNext=1),
    "small": _style("small", 8.5, 11.5, textColor=INK_2),
    "bullet": _style("bullet", 8.5, 11.5, textColor=INK_2, leftIndent=9, bulletIndent=0),
    "key": _style("key", 8.5, 11.5, textColor=MUTED),
    "cell": _style("cell", 8.5, 11.5),
}


def rl_image(img: Image.Image, max_w: float, max_h: float) -> RLImage:
    buf = io.BytesIO()
    img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    scale = min(max_w / img.width, max_h / img.height)
    return RLImage(buf, width=img.width * scale, height=img.height * scale, hAlign="LEFT")


def _plain_table(data: list[list[Any]], widths: Sequence[float], pad: float) -> Table:
    table = Table(data, colWidths=list(widths), hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), pad),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
            ]
        )
    )
    return table


KEY_WIDTH = 34 * mm


def facts_table(rows: Sequence[tuple[str, Any]]) -> Table:
    """Label and value pairs: a quiet label column and no rules."""
    data = [
        [Paragraph(safe(k), STYLES["key"]), Paragraph(safe(v), STYLES["cell"])] for k, v in rows
    ]
    return _plain_table(data, (KEY_WIDTH, WIDTH - KEY_WIDTH), pad=1.5)


def picture_row(pictures: Sequence[tuple[Image.Image, str]], max_h: float) -> Table:
    """Captioned pictures side by side."""
    col = WIDTH / max(2, len(pictures))
    return _plain_table(
        [
            [rl_image(img, col - 8, max_h) for img, _ in pictures],
            [Paragraph(safe(caption), STYLES["small"]) for _, caption in pictures],
        ],
        [col] * len(pictures),
        pad=2.5,
    )


def _rect(x: float, y: float, w: float, h: float, fill: Any, radius: float = 0.0) -> Rect:
    rect = Rect(x, y, w, h, rx=radius, ry=radius)
    rect.fillColor, rect.strokeColor = fill, None
    return rect


def _text(x: float, y: float, text: str, size: float, color: Any, **kw: Any) -> String:
    label = String(x, y, text, fontSize=size, **kw)
    label.fillColor = color
    return label


def check_bar(check: Check) -> Drawing:
    """Name on the left, level and percentage on the right, one bar underneath."""
    color = LEVEL_COLORS[check.level] if check.counted else MUTED
    label = check.label if check.counted else f"{check.label} (not part of the verdict)"
    d = Drawing(WIDTH, 34)
    d.add(_text(0, 17, label, 10.5, INK))
    level = f"{check.level} - {check.probability:.0%}"
    d.add(_text(WIDTH, 17, level, 10.5, color, fontName=BOLD, textAnchor="end"))
    filled = max(5.0, WIDTH * min(1.0, max(0.0, check.probability)))
    d.add(_rect(0, 5, WIDTH, 5, TRACK, radius=2.5))
    d.add(_rect(0, 5, filled, 5, color, radius=2.5))
    return d


Span = tuple[float, float, float, bool]


def varies(spans: Sequence[Span], low: float, high: float) -> bool:
    """Whether the level changes along the file; if not, a timeline adds nothing."""
    return len({Check("", p, low, high).level for _, _, p, counted in spans if counted}) > 1


def over_time(
    spans: Sequence[Span],
    duration: float,
    low: float,
    high: float,
    height: float = 62,
) -> Drawing:
    """Columns of (start, end, probability, counted) in the colour of their level."""
    d = Drawing(WIDTH, height)
    base, top = 14.0, height - 2
    end = max(duration, 1e-3)
    d.add(_rect(0, base, WIDTH, top - base, colors.HexColor("#f7f7f4")))
    for start, stop, p, counted in spans:
        x0, x1 = WIDTH * start / end, WIDTH * min(stop, end) / end
        color = LEVEL_COLORS[Check("", p, low, high).level] if counted else RULE
        d.add(_rect(x0, base, max(0.8, x1 - x0 - 1), max(1.5, (top - base) * p), color))
    d.add(Line(0, base, WIDTH, base, strokeColor=RULE, strokeWidth=0.8))
    for x, text, anchor in ((0.0, "Start", "start"), (WIDTH, f"{duration:.0f} s", "end")):
        d.add(_text(x, 3, text, 8, MUTED, textAnchor=anchor))
    return d


def evidence_list(items: Sequence[Evidence]) -> Table | Paragraph:
    if not items:
        return Paragraph("None.", STYLES["small"])
    data = [
        [
            Paragraph(
                f"{safe(DIRECTION_TEXT[e.direction])}<br/>({safe(e.strength)})", STYLES["key"]
            ),
            # The Detectors table already has the facts behind a model's score.
            Paragraph(
                f"<b>{safe(e.title)}</b>"
                + ("" if e.source == "model" else f"<br/>{safe(e.detail)}"),
                STYLES["cell"],
            ),
        ]
        for e in items
    ]
    return _plain_table(data, (KEY_WIDTH, WIDTH - KEY_WIDTH), pad=3)


def detector_facts(score: Any, what: str, coverage: str) -> tuple[str, str]:
    """One row with everything a technical reader needs about a detector."""
    return (
        what,
        f"{score.probability_ai:.1%}. Low up to {score.band_low:.1%}, high from "
        f"{score.band_high:.1%}, threshold {score.threshold:.1%}. {score.name} v{score.version} "
        f"on {score.backbone}; {coverage}; runtime {score.runtime}.",
    )


def build_report(
    result: BaseAnalysis,
    *,
    kind: Kind,
    checks: Sequence[Check],
    media: Sequence[Any] = (),
    details: Sequence[Any] = (),
    file_rows: Sequence[tuple[str, Any]] = (),
    detector_rows: Sequence[tuple[str, Any]] = (),
    metadata_rows: Sequence[tuple[str, Any]] = (),
    method: str = "",
) -> bytes:
    """``media`` goes on page one under the verdict, ``details`` first on page two."""
    st = STYLES
    file, created = result.file, result.created_utc
    heading = ParagraphStyle("v", parent=st["verdict"], textColor=verdict_color(result.verdict))
    story: list[Any] = [
        Paragraph(
            f"{safe(short_name(file.filename))} &nbsp;|&nbsp; "
            f"checked {created.day} {created:%B %Y}",
            st["meta"],
        ),
        Spacer(1, 12),
        Paragraph(safe(result.verdict_label), heading),
        Spacer(1, 4),
        Paragraph(safe(plain_sentence(result.verdict, kind)), st["lead"]),
        Spacer(1, 12),
        *media,
        Paragraph("What we checked", st["h1"]),
    ]
    if checks:
        story += [
            Paragraph("How strongly each check points to AI:", st["body"]),
            Spacer(1, 4),
            *[check_bar(c) for c in checks],
        ]
    else:
        story.append(Paragraph("Only the file's own information was checked.", st["body"]))
    story += [
        Paragraph("Keep in mind", st["h1"]),
        Paragraph(
            "This is an estimate and it can be wrong, above all with new AI tools. Do not rely "
            "on it alone to judge a person.",
            st["body"],
        ),
        PageBreak(),
        Paragraph("Technical details", st["title2"]),
        Spacer(1, 4),
        Paragraph(safe(result.summary), st["small"]),
        *details,
        Paragraph("File", st["h2"]),
        facts_table(
            [
                ("Name", file.filename),
                ("SHA-256", file.sha256),
                ("Size", f"{file.size_bytes:,} bytes"),
                *file_rows,
                (
                    "Analysed",
                    f"{created:%Y-%m-%d %H:%M} UTC, MediaForensics v{result.tool_version}",
                ),
            ]
        ),
    ]
    if detector_rows:
        story += [Paragraph("Detectors", st["h2"]), facts_table(detector_rows)]
    story += [Paragraph("Evidence", st["h2"]), evidence_list(result.evidence)]
    if metadata_rows:
        story += [Paragraph("Metadata", st["h2"]), facts_table(metadata_rows)]
    if method:
        story += [Paragraph("Method", st["h2"]), Paragraph(safe(method), st["small"])]
    if result.limitations:
        story.append(Paragraph("Limitations", st["h2"]))
        story += [Paragraph(safe(t), st["bullet"], bulletText="-") for t in result.limitations]

    def footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        left = "MediaForensics" if doc.page == 1 else f"MediaForensics report {result.id}"
        canvas.drawString(MARGIN, 11 * mm, left)
        canvas.drawRightString(A4[0] - MARGIN, 11 * mm, str(doc.page))
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN - 6,  # ReportLab frames add 6 points of padding
        rightMargin=MARGIN - 6,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=f"{kind.capitalize()} report - {file.filename}",
        author="MediaForensics",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
