"""PDF report for a video (see :mod:`mediaforensics.report.layout`)."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from PIL import Image
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, Spacer

from mediaforensics.explain import from_data_uri
from mediaforensics.report.layout import (
    STYLES,
    WIDTH,
    Check,
    build_report,
    detector_facts,
    over_time,
    picture_row,
    rl_image,
    varies,
)
from mediaforensics.video.schemas import VideoAnalysisResult

METHOD = (
    "Container tags, XMP and C2PA Content Credentials are checked for declarations of AI use or "
    "a recording device. The video detector scores frames spread evenly over the clip with a "
    "logistic-regression probe on CLIP ViT-L/14 features and, in the default model, a "
    "fine-tuned Community Forensics network; the result is calibrated to a probability. Faces "
    "are found with YuNet, tracked, aligned and scored by a second probe. File evidence shifts "
    "the detectors' log-odds by fixed weights, and a signed or embedded declaration of AI use "
    "decides the verdict on its own."
)


def _gate_note(result: VideoAnalysisResult, code: str) -> str:
    """Whether a newer score (face swap, soundtrack) fed the verdict, from its evidence item."""
    fed = any(e.code == code and e.strength != "info" for e in result.evidence)
    return "part of the verdict" if fed else "information only"


def _frame_spans(result: VideoAnalysisResult) -> list[tuple[float, float, float, bool]]:
    """Each sampled frame stretched halfway to its neighbours, so the columns touch."""
    times = [p.time_s for p in result.timeline]
    edges = [0.0, *[(a + b) / 2 for a, b in pairwise(times)]]
    edges.append(result.file.duration_s)
    return [(edges[i], edges[i + 1], p.probability_ai, True) for i, p in enumerate(result.timeline)]


def _checks(result: VideoAnalysisResult) -> list[Check]:
    checks: list[Check] = []
    if (m := result.model) is not None:
        checks.append(Check("The picture", m.probability_ai, m.band_low, m.band_high))
    if (f := result.face_model) is not None:
        checks.append(Check("Faces", f.probability_ai, f.band_low, f.band_high))
    swaps = [t.probability_face_swap for t in result.faces if t.probability_face_swap is not None]
    if swaps and _gate_note(result, "model.face_swap") == "part of the verdict":
        checks.append(Check("Swapped faces", max(swaps), 0.5, 0.5))
    if (s := result.soundtrack) is not None:
        counted = _gate_note(result, "audio.soundtrack_score") == "part of the verdict"
        checks.append(Check("Sound", s.probability_ai, s.band_low, s.band_high, counted))
    return checks


def build_video_pdf(result: VideoAnalysisResult, poster: Image.Image | None = None) -> bytes:
    if poster is None and result.poster_jpeg:
        poster = from_data_uri(result.poster_jpeg)
    media: list[Any] = [rl_image(poster, WIDTH, 78 * mm)] if poster is not None else []
    details: list[Any] = []
    m = result.model
    if m is not None and len(result.timeline) > 1:
        spans = _frame_spans(result)
        timeline = [
            over_time(spans, result.file.duration_s, m.band_low, m.band_high),
            Paragraph(
                "The picture over time. Taller columns point more strongly to AI.",
                STYLES["small"],
            ),
        ]
        if varies(spans, m.band_low, m.band_high):
            media += [Spacer(1, 12), *timeline]
        else:
            details += [Paragraph("Timeline", STYLES["h2"]), *timeline]

    if result.suspicious_frames:
        frames = [
            (from_data_uri(fr.thumbnail_jpeg), f"{fr.time_s:.1f} s: {fr.probability_ai:.0%}")
            for fr in result.suspicious_frames
        ]
        details += [Paragraph("Highest-scoring frames", STYLES["h2"]), picture_row(frames, 30 * mm)]

    detectors: list[tuple[str, str]] = []
    for what, score in (
        ("Video", result.model),
        ("Face manipulation", result.face_model),
        ("Still image (comparison only)", result.frame_baseline),
    ):
        if score is not None:
            detectors.append(
                detector_facts(score, what, f"{score.frames} frame(s) or crop(s), {score.method}")
            )
    if result.soundtrack is not None:
        note = _gate_note(result, "audio.soundtrack_score")
        detectors.append(("Soundtrack", f"{result.soundtrack.probability_ai:.1%} ({note})"))
    else:
        detectors.append(("Soundtrack", f"Not scored: {result.soundtrack_note or 'unavailable'}"))
    for t in result.faces:
        p = t.probability_manipulated
        text = (
            f"{t.first_s:.1f}-{t.last_s:.1f} s, {t.frames} frames, about {t.mean_size_px:.0f} px, "
            + (f"{p:.0%} likely manipulated" if p is not None else "not scored")
        )
        if t.probability_face_swap is not None:
            text += (
                f"; face-swap detector {t.probability_face_swap:.0%} "
                f"({_gate_note(result, 'model.face_swap')})"
            )
        detectors.append((f"Face {t.track_id + 1}", text))

    f = result.file
    tags = (result.metadata.get("tags") or {}) if result.metadata else {}
    return build_report(
        result,
        kind="video",
        checks=_checks(result),
        media=media,
        details=details,
        file_rows=[
            ("Container", f"{f.format} ({f.mime_type})"),
            (
                "Video",
                f"{f.codec} {f.profile or ''}, {f.width} x {f.height}, {f.fps:g} fps, "
                f"{f.duration_s:.1f} s, about {f.frame_count} frames"
                + (f", rotated {f.rotation} deg" if f.rotation else ""),
            ),
            ("Audio", f.audio_codec or "none"),
        ],
        detector_rows=detectors,
        metadata_rows=[("Tags", "; ".join(f"{k}: {v}" for k, v in list(tags.items())[:25]))]
        if tags
        else [],
        method=METHOD,
    )
