"""PDF report for an image (see :mod:`mediaforensics.report.layout`)."""

from __future__ import annotations

from typing import Any

from PIL import Image
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph

from mediaforensics.explain import from_data_uri
from mediaforensics.report.layout import (
    STYLES,
    WIDTH,
    Check,
    build_report,
    detector_facts,
    picture_row,
    rl_image,
    safe,
)
from mediaforensics.schemas import AnalysisResult

METHOD = (
    "The file is checked for Content Credentials (C2PA), IPTC/XMP source type, EXIF and PNG "
    "text that declare AI use or a camera. The content detector is a logistic-regression probe "
    "on CLIP ViT-L/14 features of the whole image at 224 px, combined in the default model with "
    "a fine-tuned Community Forensics network that reads the central 384 px at native "
    "resolution; the pixel-level detector is another probe on 224 px patches at the image's own "
    "resolution. Both are calibrated to "
    "probabilities. File evidence shifts their log-odds by fixed weights, and a signed or "
    "embedded declaration of AI use decides the verdict on its own."
)


def _faces_in_verdict(result: AnalysisResult) -> bool:
    return any(e.code == "model.face_swap" and e.strength != "info" for e in result.evidence)


def build_pdf(result: AnalysisResult, image: Image.Image | None = None) -> bytes:
    checks: list[Check] = []
    detectors: list[tuple[str, str]] = []
    if (m := result.model) is not None:
        checks.append(Check("The scene as a whole", m.probability_ai, m.band_low, m.band_high))
        detectors.append(detector_facts(m, "Content", f"{m.crops} crop(s) of the full frame"))
    if (e := result.edit_model) is not None:
        checks.append(Check("The fine detail", e.probability_ai, e.band_low, e.band_high))
        detectors.append(
            detector_facts(e, "Pixel-level edits", f"{e.crops} full-resolution patches")
        )
    if result.faces and _faces_in_verdict(result):
        worst = max(f.probability_face_swap for f in result.faces)
        checks.append(Check("Swapped faces", worst, 0.5, 0.5))

    maps: list[tuple[Image.Image, str]] = []
    if result.heatmap_png:
        maps.append(
            (from_data_uri(result.heatmap_png), "Content: warmer areas influenced the score more.")
        )
    if result.edit_heatmap_png:
        maps.append((from_data_uri(result.edit_heatmap_png), "Pixels: red areas look AI-rendered."))
    details: list[Any] = []
    if maps:
        details += [Paragraph("Heatmaps", STYLES["h2"]), picture_row(maps, 45 * mm)]
    if result.faces:
        details += _faces_section(result)

    f = result.file
    return build_report(
        result,
        kind="image",
        checks=checks,
        media=[rl_image(image, WIDTH, 95 * mm)] if image is not None else [],
        details=details,
        file_rows=[
            (
                "Format",
                f"{f.format} ({f.mime_type}), {f.width} x {f.height} px, mode {f.mode}"
                + (f", {f.frames} frames" if f.frames > 1 else ""),
            )
        ],
        detector_rows=detectors,
        metadata_rows=_metadata_rows(result.metadata),
        method=METHOD,
    )


def _faces_section(result: AnalysisResult) -> list[Any]:
    """Faces found in the photo with the face-swap detector's score."""
    rows: list[Any] = []
    faces = [
        (from_data_uri(face.thumbnail_jpeg), f"Face {i}: {face.probability_face_swap:.0%}")
        for i, face in enumerate(result.faces, start=1)
        if face.thumbnail_jpeg
    ]
    rows += [picture_row(faces[i : i + 6], 18 * mm) for i in range(0, len(faces), 6)]
    note = (
        "Face-swap detector (trained on FaceForensics++), largest faces first. "
        + (
            "Its score is part of the verdict"
            if _faces_in_verdict(result)
            else "Shown for information only; it does not change the verdict"
        )
        + ". It is weak on face-swap tools it was not trained on."
    )
    return [Paragraph("Faces", STYLES["h2"]), *rows, Paragraph(safe(note), STYLES["small"])]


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
