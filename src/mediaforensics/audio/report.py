"""PDF report for an audio file (see :mod:`mediaforensics.report.layout`)."""

from __future__ import annotations

from typing import Any

from reportlab.platypus import Paragraph

from mediaforensics.audio.schemas import AudioAnalysisResult
from mediaforensics.report.layout import (
    STYLES,
    Check,
    build_report,
    detector_facts,
    over_time,
    varies,
)

METHOD = (
    "Container tags, RIFF text chunks, XMP and C2PA Content Credentials are checked for "
    "declarations of AI use or recorder metadata. The audio is mixed to mono at 16 kHz, silence "
    "at both ends is trimmed, and the rest is cut into 4 s windows (2 s hop). A frozen speech "
    "encoder and a logistic-regression probe score each window; the clip score is the mean over "
    "windows with speech, calibrated to a probability. File evidence shifts the log-odds by "
    "fixed weights, and a signed or embedded declaration of AI generation decides the verdict "
    "on its own."
)


def build_audio_pdf(result: AudioAnalysisResult) -> bytes:
    m = result.model
    checks: list[Check] = []
    media: list[Any] = []
    details: list[Any] = []
    detectors: list[tuple[str, str]] = []
    if m is not None:
        checks.append(Check("The voice", m.probability_ai, m.band_low, m.band_high))
        detectors = [
            detector_facts(
                m,
                "Speech",
                f"{m.windows_used} of {m.windows} window(s) used, {m.analysed_s:.1f} s analysed "
                f"after trimming {m.trimmed_lead_s:.1f} s / {m.trimmed_trail_s:.1f} s of silence",
            ),
            ("Highest window", f"{m.max_window_probability:.1%}"),
        ]
        if result.timeline:
            # Windows overlap by half: each column stops where the next one starts.
            starts = [w.start_s for w in result.timeline]
            ends = [*starts[1:], result.timeline[-1].end_s]
            spans = [
                (w.start_s, end, w.probability_ai, w.used)
                for w, end in zip(result.timeline, ends, strict=True)
            ]
            changes = varies(spans, m.band_low, m.band_high)
            height = 110 if changes else 62
            timeline = [
                over_time(spans, result.file.duration_s, m.band_low, m.band_high, height),
                Paragraph(
                    "The voice over time. Taller columns point more strongly to AI; pale grey "
                    "ones are mostly silence.",
                    STYLES["small"],
                ),
            ]
            if changes:
                media = timeline
            else:
                details = [Paragraph("Timeline", STYLES["h2"]), *timeline]

    f = result.file
    fmt = f"{f.format} ({f.mime_type}), codec {f.codec}, {f.sample_rate} Hz, {f.channels} ch"
    if f.bit_depth:
        fmt += f", {f.bit_depth}-bit"
    if f.bitrate:
        fmt += f", {f.bitrate // 1000} kbit/s"
    tags = (result.metadata or {}).get("tags") or {}
    return build_report(
        result,
        kind="audio",
        checks=checks,
        media=media,
        details=details,
        file_rows=[("Format", fmt), ("Duration", f"{f.duration_s:.2f} s")],
        detector_rows=detectors,
        metadata_rows=[(str(k), str(v)) for k, v in list(tags.items())[:25]],
        method=METHOD,
    )
