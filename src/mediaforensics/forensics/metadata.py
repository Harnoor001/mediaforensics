"""Image metadata, provenance markers and encoding traces.

No machine learning here. Each check adds ``Evidence`` with a stable ``code`` so the
fusion step and API clients can rely on it. Two rules guide the strengths:

* A file *declaring* itself AI-generated (C2PA, IPTC DigitalSourceType, generator
  metadata) is strong evidence: people rarely add such labels falsely.
* Anything suggesting a genuine capture (camera EXIF, a "digitalCapture" claim) is weak,
  because it is trivial to copy or forge. Missing metadata is never evidence by itself.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

from PIL import ExifTags, Image

from mediaforensics.forensics import c2pa_check
from mediaforensics.schemas import C2PAStatus, Evidence, MetadataReport, Signal, Strength

_EXIF_FIELDS = frozenset(
    {
        "Make",
        "Model",
        "Software",
        "ProcessingSoftware",
        "HostComputer",
        "DateTime",
        "DateTimeOriginal",
        "DateTimeDigitized",
        "Artist",
        "Copyright",
        "ImageDescription",
        "LensModel",
    }
)
# Fields that name the program that wrote the file: a generator name here is a declaration.
_EXIF_SOFTWARE_FIELDS = ("Software", "ProcessingSoftware", "HostComputer")
_TEXT_SOFTWARE_KEYS = frozenset({"software", "generator", "creator", "creatortool"})
_TEXT_FREEFORM_KEYS = frozenset({"comment", "source", "description", "title", "author"})
_XMP_TEXT_KEY = "XML:com.adobe.xmp"
_MAX_REPORTED_CHARS = 512

_GENERATORS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in [
        ("Midjourney", r"\bmidjourney\b"),
        ("DALL-E", r"\bdall[\s\-·]?e\b"),
        ("Stable Diffusion", r"\bstable[\s\-]?diffusion\b"),
        ("Adobe Firefly", r"\bfirefly\b"),
        ("Google Imagen", r"\bimagen\b"),
        ("Google Gemini", r"\bgemini\b"),
        ("FLUX", r"\bflux(\.1)?\b"),
        ("NovelAI", r"\bnovel\s?ai\b"),
        ("Leonardo.Ai", r"\bleonardo\.?ai\b"),
        ("Ideogram", r"\bideogram\b"),
        ("ComfyUI", r"\bcomfyui\b"),
        ("InvokeAI", r"\binvoke\s?ai\b"),
        ("AUTOMATIC1111", r"\bautomatic1111\b"),
        ("OpenAI image model", r"\b(chatgpt|gpt-4o|gpt-image-\d)\b"),
        ("Bing Image Creator", r"\bbing image creator\b"),
        ("Microsoft Designer", r"\bmicrosoft designer\b"),
        ("Playground AI", r"\bplayground\s?(ai|v\d)\b"),
        ("Runway", r"\brunwayml\b"),
    ]
]
_EDITORS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in [
        ("Adobe Photoshop", r"\bphotoshop\b"),
        ("Adobe Lightroom", r"\blightroom\b"),
        ("GIMP", r"\bgimp\b"),
        ("Affinity Photo", r"\baffinity\b"),
        ("Pixelmator", r"\bpixelmator\b"),
        ("Snapseed", r"\bsnapseed\b"),
        ("Canva", r"\bcanva\b"),
        ("PicsArt", r"\bpicsart\b"),
        ("Facetune", r"\bfacetune\b"),
        ("Capture One", r"\bcapture one\b"),
        ("Luminar", r"\bluminar\b"),
        ("darktable", r"\bdarktable\b"),
        ("RawTherapee", r"\brawtherapee\b"),
        ("Paint.NET", r"\bpaint\.net\b"),
    ]
]

# IPTC NewsCodes "digitalsourcetype" vocabulary: http://cv.iptc.org/newscodes/digitalsourcetype/
_IPTC_SOURCE_TYPES: dict[str, tuple[Signal, Strength, str]] = {
    "trainedAlgorithmicMedia": (
        Signal.AI,
        "strong",
        "Declared as created with generative AI (IPTC trainedAlgorithmicMedia).",
    ),
    "compositeWithTrainedAlgorithmicMedia": (
        Signal.AI,
        "strong",
        "Declared as a composite that includes generative-AI content.",
    ),
    "algorithmicMedia": (
        Signal.AI,
        "moderate",
        "Declared as computer-generated without a trained model (IPTC algorithmicMedia).",
    ),
    "compositeSynthetic": (
        Signal.EDITED,
        "moderate",
        "Declared as a composite that includes synthetic elements.",
    ),
    "algorithmicallyEnhanced": (Signal.EDITED, "weak", "Declared as algorithmically enhanced."),
    "compositeCapture": (Signal.EDITED, "weak", "Declared as a composite of camera captures."),
    "minorHumanEdits": (Signal.EDITED, "weak", "Declared as a capture with minor human edits."),
    "digitalCreation": (
        Signal.INFO,
        "info",
        "Declared as made by a person with digital tools, not captured by a camera.",
    ),
    "screenCapture": (Signal.INFO, "info", "Declared as a screen capture."),
    "digitalCapture": (Signal.CAPTURE, "weak", "Declared as a camera capture."),
}

# Output sizes common to popular generators (SD 1.x/2.x/XL, Midjourney, DALL-E, GPT image).
_GENERATOR_SIZES = frozenset(
    {(s, s) for s in (512, 768, 1024, 1536, 2048)}
    | {
        pair
        for w, h in [
            (1024, 1792),
            (832, 1216),
            (896, 1152),
            (768, 1344),
            (640, 1536),
            (1024, 1536),
            (816, 1456),
            (928, 1232),
        ]
        for pair in ((w, h), (h, w))
    }
)

# libjpeg (IJG) base quantisation tables, Annex K of the JPEG standard.
_IJG_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip
_IJG_CHROMA = (
    [17, 18, 24, 47] + [99] * 4
    + [18, 21, 26, 66] + [99] * 4
    + [24, 26, 56] + [99] * 5
    + [47, 66] + [99] * 6
    + [99] * 32
)  # fmt: skip

_XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.DOTALL)
_SOURCE_TYPE_BYTES_RE = re.compile(rb"digitalsourcetype/([A-Za-z]+)")
_SOURCE_TYPE_RE = re.compile(r"digitalsourcetype/([A-Za-z]+)")
_CREATOR_TOOL_RE = re.compile(r'CreatorTool(?:\s*=\s*"([^"]*)"|\s*>([^<]*)<)')


def _to_text(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value).replace("\x00", "").strip()


def _clip(text: str) -> str:
    return text if len(text) <= _MAX_REPORTED_CHARS else text[:_MAX_REPORTED_CHARS] + "..."


def _match(patterns: list[tuple[str, re.Pattern[str]]], text: str) -> str | None:
    for name, pattern in patterns:
        if pattern.search(text):
            return name
    return None


# --------------------------------------------------------------------------- readers


def _read_exif(img: Image.Image) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        exif = img.getexif()
    except Exception:
        return out
    items = list(exif.items())
    with contextlib.suppress(Exception):
        items += list(exif.get_ifd(ExifTags.IFD.Exif).items())
    for tag_id, value in items:
        name = ExifTags.TAGS.get(tag_id)
        if name in _EXIF_FIELDS and name not in out:
            text = _to_text(value)
            if text:
                out[name] = _clip(text)
    return out


def _read_text_chunks(img: Image.Image) -> dict[str, str]:
    """PNG tEXt/zTXt/iTXt chunks, JPEG comments and other textual ``info`` entries."""
    out: dict[str, str] = {}
    sources: list[dict[Any, Any]] = []
    with contextlib.suppress(Exception):
        text_attr = getattr(img, "text", None)
        if isinstance(text_attr, dict):
            sources.append(text_attr)
    sources.append(img.info)
    for source in sources:
        for key, value in source.items():
            if not isinstance(key, str) or key in {"exif", "icc_profile", "xmp"}:
                continue
            if isinstance(value, str) or (key == "comment" and isinstance(value, bytes)):
                out.setdefault(key, _to_text(value))
    return out


def _find_xmp(data: bytes, text: dict[str, str], img: Image.Image) -> list[str]:
    packets = [m.group(0).decode("utf-8", errors="replace") for m in _XMP_RE.finditer(data)]
    candidates: list[object] = [*text.values(), img.info.get("xmp")]
    for value in candidates:
        if value is None:
            continue
        decoded = _to_text(value)
        if "<x:xmpmeta" in decoded and decoded not in packets:
            packets.append(decoded)
    return packets


def _c2pa_marker_present(data: bytes, image_format: str | None) -> bool:
    # JPEG and most ISO-BMFF formats carry the manifest store in JUMBF boxes labelled
    # "c2pa"; PNG uses a dedicated "caBX" chunk.
    if b"jumb" in data and b"c2pa" in data:
        return True
    return image_format == "PNG" and b"caBX" in data


def _flatten(table: object) -> list[int]:
    return [int(v) for v in table]  # type: ignore[attr-defined]


def _scaled_table(base: list[int], quality: int) -> list[int]:
    scale = 5000 // quality if quality < 50 else 200 - quality * 2
    return [min(max((b * scale + 50) // 100, 1), 255) for b in base]


def estimate_jpeg_quality(img: Image.Image) -> tuple[int | None, bool | None]:
    """Return (estimated IJG quality, whether the tables exactly match scaled IJG tables).

    Compares sorted table values, so the result does not depend on whether the decoder
    reports tables in zig-zag or natural order.
    """
    tables = getattr(img, "quantization", None)
    if not tables:
        return None, None
    luma = sorted(_flatten(tables[min(tables)]))
    chroma = sorted(_flatten(tables[max(tables)])) if len(tables) > 1 else None
    if len(luma) != 64:
        return None, None

    best_q, best_err = 50, float("inf")
    for q in range(1, 101):
        err = sum(
            abs(a - b) for a, b in zip(luma, sorted(_scaled_table(_IJG_LUMA, q)), strict=True)
        )
        if err == 0:
            chroma_ok = chroma is None or chroma == sorted(_scaled_table(_IJG_CHROMA, q))
            if chroma_ok:
                return q, True
        if err < best_err:
            best_q, best_err = q, err
    return best_q, False


# --------------------------------------------------------------------------- checks


def _generator_text_evidence(text: dict[str, str]) -> list[Evidence]:
    evidence: list[Evidence] = []
    keys = {k.lower(): k for k in text}

    params = text.get("parameters", "")
    if "Steps:" in params and any(t in params for t in ("Sampler:", "CFG scale:", "Seed:")):
        evidence.append(
            Evidence(
                layer="metadata",
                code="text.sd_webui_parameters",
                signal=Signal.AI,
                strength="strong",
                message="Contains Stable Diffusion WebUI generation parameters "
                "(AUTOMATIC1111, Forge or SD.Next).",
                details={"excerpt": _clip(params)},
            )
        )

    for key in ("prompt", "workflow"):
        raw = text.get(key)
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            continue
        blob = json.dumps(parsed)
        if '"class_type"' in blob or '"nodes"' in blob:
            evidence.append(
                Evidence(
                    layer="metadata",
                    code="text.comfyui_workflow",
                    signal=Signal.AI,
                    strength="strong",
                    message="Contains a ComfyUI generation workflow.",
                    details={"key": key},
                )
            )
            break

    invoke_keys = {"invokeai_metadata", "invokeai_graph", "sd-metadata", "dream"}
    found_invoke = sorted(keys[k] for k in invoke_keys if k in keys)
    if found_invoke:
        evidence.append(
            Evidence(
                layer="metadata",
                code="text.invokeai_metadata",
                signal=Signal.AI,
                strength="strong",
                message="Contains InvokeAI generation metadata.",
                details={"keys": found_invoke},
            )
        )

    if "fooocus_scheme" in keys:
        evidence.append(
            Evidence(
                layer="metadata",
                code="text.fooocus_metadata",
                signal=Signal.AI,
                strength="strong",
                message="Contains Fooocus generation metadata.",
            )
        )
    return evidence


def _named_tool_evidence(fields: list[tuple[str, str, bool]]) -> list[Evidence]:
    """``fields`` are (field name, value, is_software_field)."""
    evidence: list[Evidence] = []
    seen: set[str] = set()
    for field, value, is_software in fields:
        generator = _match(_GENERATORS, value)
        if generator and generator not in seen:
            seen.add(generator)
            evidence.append(
                Evidence(
                    layer="metadata",
                    code="metadata.generator_named",
                    signal=Signal.AI,
                    strength="strong" if is_software else "moderate",
                    message=f"Metadata field '{field}' names the AI generator {generator}.",
                    details={"field": field, "value": _clip(value), "generator": generator},
                )
            )
            continue
        editor = _match(_EDITORS, value) if is_software else None
        if editor and editor not in seen:
            seen.add(editor)
            evidence.append(
                Evidence(
                    layer="metadata",
                    code="metadata.editor_named",
                    signal=Signal.EDITED,
                    strength="weak",
                    message=f"Processed with {editor}. Editing is common and not evidence of AI.",
                    details={"field": field, "value": _clip(value), "editor": editor},
                )
            )
    return evidence


def _iptc_evidence(found: dict[str, str], c2pa_status: C2PAStatus) -> list[Evidence]:
    evidence: list[Evidence] = []
    for value, where in sorted(found.items()):
        signal, strength, message = _IPTC_SOURCE_TYPES.get(
            value, (Signal.INFO, "info", f"Declares IPTC digital source type '{value}'.")
        )
        # A capture claim only means something if it sits in a valid signed manifest.
        if signal is Signal.CAPTURE and where == "c2pa" and c2pa_status.verified:
            strength = "moderate"
            message = "A valid signed C2PA manifest declares this a camera capture."
        evidence.append(
            Evidence(
                layer="provenance",
                code="provenance.iptc_digital_source_type",
                signal=signal,
                strength=strength,
                message=message,
                details={"value": value, "found_in": where},
            )
        )
    return evidence


def _c2pa_evidence(status: C2PAStatus) -> list[Evidence]:
    if not status.present:
        return []
    details: dict[str, Any] = {
        "claim_generator": status.claim_generator,
        "validation_errors": status.validation_errors,
    }
    if status.verified is True:
        signer = f" (claim generator: {status.claim_generator})" if status.claim_generator else ""
        return [
            Evidence(
                layer="provenance",
                code="provenance.c2pa_valid",
                signal=Signal.INFO,
                strength="info",
                message=f"Content Credentials (C2PA) are present and valid{signer}.",
                details=details,
            )
        ]
    if status.verified is False:
        return [
            Evidence(
                layer="provenance",
                code="provenance.c2pa_invalid",
                signal=Signal.EDITED,
                strength="moderate",
                message="Content Credentials (C2PA) are present but failed validation; "
                "the file may have been changed after it was signed.",
                details=details,
            )
        ]
    hint = "" if c2pa_check.library_available() else " Install the 'c2pa' extra to verify it."
    return [
        Evidence(
            layer="provenance",
            code="provenance.c2pa_unverified",
            signal=Signal.INFO,
            strength="info",
            message=f"Content Credentials (C2PA) are present but were not verified.{hint}",
            details=details,
        )
    ]


def analyze_metadata(data: bytes, img: Image.Image) -> MetadataReport:
    """Inspect the raw bytes and decoded header of one image."""
    image_format = img.format
    exif = _read_exif(img)
    text = _read_text_chunks(img)
    xmp_packets = _find_xmp(data, text, img)

    c2pa_present = _c2pa_marker_present(data, image_format)
    c2pa_status = c2pa_check.read(data, image_format) if c2pa_present else C2PAStatus()

    xmp_types = {t for packet in xmp_packets for t in _SOURCE_TYPE_RE.findall(packet)}
    file_types = {m.decode("ascii") for m in _SOURCE_TYPE_BYTES_RE.findall(data)}
    found_types: dict[str, str] = {}
    for value in xmp_types | file_types | set(c2pa_status.digital_source_types):
        if value in xmp_types:
            found_types[value] = "xmp"
        elif c2pa_present:
            found_types[value] = "c2pa"
        else:
            found_types[value] = "file"

    evidence: list[Evidence] = []
    evidence += _c2pa_evidence(c2pa_status)
    evidence += _iptc_evidence(found_types, c2pa_status)
    evidence += _generator_text_evidence(text)

    named_fields: list[tuple[str, str, bool]] = [
        (f"EXIF {name}", exif[name], True) for name in _EXIF_SOFTWARE_FIELDS if name in exif
    ]
    for packet in xmp_packets:
        for groups in _CREATOR_TOOL_RE.findall(packet):
            tool = next((g for g in groups if g), "")
            if tool:
                named_fields.append(("XMP CreatorTool", tool, True))
    for key, value in text.items():
        if key == _XMP_TEXT_KEY:
            continue
        lowered = key.lower()
        if lowered in _TEXT_SOFTWARE_KEYS:
            named_fields.append((key, value, True))
        elif lowered in _TEXT_FREEFORM_KEYS:
            named_fields.append((key, value, False))
    evidence += _named_tool_evidence(named_fields)

    if "Make" in exif or "Model" in exif:
        make, model = exif.get("Make", ""), exif.get("Model", "")
        # Many cameras repeat the make inside the model string ("Canon" / "Canon EOS R6").
        camera = model if make and model.lower().startswith(make.lower()) else f"{make} {model}"
        camera = camera.strip()
        evidence.append(
            Evidence(
                layer="metadata",
                code="metadata.camera_exif",
                signal=Signal.CAPTURE,
                strength="weak",
                message=f"Camera metadata recorded ({camera}). EXIF is easy to copy or forge.",
                details={k: exif[k] for k in ("Make", "Model", "DateTimeOriginal") if k in exif},
            )
        )
    elif (img.width, img.height) in _GENERATOR_SIZES:
        evidence.append(
            Evidence(
                layer="metadata",
                code="metadata.generator_dimensions",
                signal=Signal.AI,
                strength="weak",
                message=f"Dimensions {img.width}x{img.height} match a common AI generator output "
                "size and there is no camera metadata.",
            )
        )

    quality, standard_tables = (None, None)
    if image_format == "JPEG":
        quality, standard_tables = estimate_jpeg_quality(img)
        if quality is not None:
            message = (
                f"Encoded with standard libjpeg tables at quality ~{quality}, typical of "
                "software re-encoding (editors, social platforms) rather than in-camera encoding."
                if standard_tables
                else f"Encoded with custom quantisation tables (quality ~{quality}), as camera "
                "firmware and some encoders use."
            )
            evidence.append(
                Evidence(
                    layer="metadata",
                    code="jpeg.quantization",
                    signal=Signal.INFO,
                    strength="info",
                    message=message,
                    details={"quality_estimate": quality, "standard_tables": standard_tables},
                )
            )

    if not exif and not text and not xmp_packets and not c2pa_present:
        evidence.append(
            Evidence(
                layer="metadata",
                code="metadata.none",
                signal=Signal.INFO,
                strength="info",
                message="No metadata. This is common after upload to social or messaging apps "
                "and is not evidence either way.",
            )
        )

    return MetadataReport(
        format=image_format,
        width=img.width,
        height=img.height,
        mode=img.mode,
        exif=exif,
        text_chunk_keys=sorted(text),
        xmp_present=bool(xmp_packets),
        iptc_digital_source_types=sorted(found_types),
        c2pa=c2pa_status,
        jpeg_quality_estimate=quality,
        jpeg_standard_tables=standard_tables,
        evidence=evidence,
    )
