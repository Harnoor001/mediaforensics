"""Metadata forensics: EXIF, XMP/IPTC, PNG text chunks and JPEG encoding.

Generators and editing tools often leave fingerprints in metadata: Stable
Diffusion front-ends embed their generation parameters, Midjourney and Google
write the IPTC ``DigitalSourceType`` field, and many tools name themselves in
``Software`` or ``CreatorTool``. Metadata is trivially stripped, so its absence
proves nothing; its presence is strong evidence that someone declared how the
image was made.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any

from PIL import ExifTags, Image

from mediaforensics.forensics.c2pa_check import (
    AI_EDITED_TYPES,
    AI_GENERATED_TYPES,
    CAPTURE_TYPES,
    SYNTHETIC_TYPES,
    short_source_type,
)
from mediaforensics.schemas import Evidence

MAX_TEXT = 240

# (display name, pattern). Matched case-insensitively against tool-identifying fields.
AI_TOOL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in [
        ("Midjourney", r"\bmidjourney\b"),
        ("DALL-E", r"\bdall[\s·\-_.]?e\b"),
        ("OpenAI", r"\bopenai\b|\bchatgpt\b|\bgpt[-\s]?image\b|\bgpt-4o\b"),
        ("Stable Diffusion", r"\bstable[\s\-_]?diffusion\b|\bsdxl\b|\bdreamstudio\b"),
        ("ComfyUI", r"\bcomfy\s?ui\b"),
        ("AUTOMATIC1111", r"\bautomatic1111\b|\bstable-diffusion-webui\b"),
        ("InvokeAI", r"\binvoke\s?ai\b"),
        ("NovelAI", r"\bnovel\s?ai\b"),
        ("Adobe Firefly", r"\bfirefly\b"),
        ("Leonardo.Ai", r"\bleonardo\.?ai\b"),
        ("Ideogram", r"\bideogram\b"),
        (
            "Google Imagen / Gemini",
            r"\bimagen\s?\d|\bgoogle imagen\b|\bgemini\b|made with google ai",
        ),
        ("Microsoft Image Creator", r"\bbing image creator\b|\bmicrosoft designer\b"),
        ("FLUX", r"\bflux(?:\.1|\.2|[\s\-_](?:dev|schnell|pro|kontext))\b|\bblack forest labs\b"),
        ("Runway", r"\brunwayml\b|\brunway gen-?\d\b"),
        ("Krea", r"\bkrea(?:\.ai| ai)\b"),
        ("Playground", r"\bplayground\s?(?:ai|v\d)\b"),
        ("NightCafe", r"\bnightcafe\b"),
        ("Craiyon", r"\bcraiyon\b"),
        ("Meta AI", r"\bmeta ai\b|\bimagine with meta\b"),
        ("Grok", r"\bgrok\b"),
        ("Recraft", r"\brecraft\b"),
        ("Seedream / Dreamina", r"\bseedream\b|\bdreamina\b|\bjimeng\b"),
        ("Qwen-Image", r"\bqwen[-\s]?image\b"),
        ("Generic AI label", r"\bai[-\s]generated\b|\bgenerated (?:by|with) ai\b"),
    ]
]

# A credit line is free text (a photographer, an agency), so a tool name in it is only a
# declaration when the line says so, as in Google's "Made with Google AI".
CREDIT_DECLARES_AI = re.compile(
    r"\b(?:made|created|edited|generated) (?:with|by|using)\b.*\bai\b", re.IGNORECASE
)
# Tool names that are also ordinary words. In a caption they count only next to an AI word.
AMBIGUOUS_TOOLS = {"Google Imagen / Gemini", "Adobe Firefly", "Grok", "Ideogram"}
AI_CONTEXT = re.compile(
    r"\bai\b|\bgenerat(?:ed|ive|or)\b|\bprompt\b"
    r"|\b(?:made|created|edited|rendered) (?:with|by|in|using)\b",
    re.IGNORECASE,
)
# "Not AI-generated", "no Midjourney", "made without DALL-E".
NEGATION = re.compile(
    r"\b(?:not|no|non|never|without|isn't|wasn't)\b[\s\-\w]{0,20}$", re.IGNORECASE
)

EDITOR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in [
        ("Adobe Photoshop", r"photoshop"),
        ("Adobe Lightroom", r"lightroom"),
        ("GIMP", r"\bgimp\b"),
        ("Affinity Photo", r"affinity"),
        ("Snapseed", r"snapseed"),
        ("Pixelmator", r"pixelmator"),
        ("Canva", r"\bcanva\b"),
        ("Picsart", r"picsart"),
    ]
]

# Default output sizes of popular generators (SD/SDXL buckets, DALL-E 3,
# GPT-image, Midjourney). Shared by many real images too, so only informative.
GENERATOR_SIZES = {
    (512, 512), (512, 768), (768, 512), (768, 768), (1024, 1024),
    (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344),
    (1536, 640), (640, 1536), (1024, 1792), (1792, 1024), (1024, 1536), (1536, 1024),
    (1456, 816), (816, 1456), (1232, 928), (928, 1232), (1344, 896), (896, 1344),
    (2048, 2048), (2048, 1152), (1152, 2048),
}  # fmt: skip

# Annex K luminance quantisation table (libjpeg quality 50).
_STD_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip


@dataclass
class MetadataFindings:
    evidence: list[Evidence] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)


def _clip(text: str, limit: int = MAX_TEXT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _to_text(value: Any) -> str:
    if isinstance(value, bytes):
        return _decode_user_comment(value)
    if isinstance(value, tuple):
        return ", ".join(_to_text(v) for v in value)
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            return f"{float(value):g}"
        except ZeroDivisionError:
            return "0"
    return str(value).strip("\x00 ").strip()


def _decode_user_comment(value: bytes) -> str:
    """EXIF UserComment: 8-byte charset header, then the text."""
    header, body = value[:8], value[8:]
    if header.startswith(b"UNICODE"):
        for enc in ("utf-16-be", "utf-16-le"):
            try:
                text = body.decode(enc)
            except UnicodeDecodeError:
                continue
            if text.isprintable() or "\n" in text:
                return text.strip("\x00 ")
    has_header = header.startswith(b"ASCII") or header == b"\x00" * 8
    body = value[8:] if has_header else value
    return body.decode("utf-8", errors="replace").strip("\x00 ")


# --------------------------------------------------------------------------- EXIF


def _format_exposure(value: str) -> str:
    """'0.004' -> '1/250 s'; '2' -> '2 s'."""
    try:
        seconds = float(value)
    except ValueError:
        return f"{value} s"
    if 0 < seconds < 1:
        return f"1/{round(1 / seconds)} s"
    return f"{seconds:g} s"


def read_exif(img: Image.Image) -> tuple[dict[str, str], bool]:
    """Selected EXIF fields as text, and whether GPS data is present."""
    try:
        exif = img.getexif()
    except Exception:
        return {}, False
    tags: dict[str, Any] = {}
    for key, value in exif.items():
        tags[ExifTags.TAGS.get(key, str(key))] = value
    try:
        for key, value in exif.get_ifd(ExifTags.IFD.Exif).items():
            tags[ExifTags.TAGS.get(key, str(key))] = value
    except Exception:
        pass
    try:
        has_gps = bool(exif.get_ifd(ExifTags.IFD.GPSInfo))
    except Exception:
        has_gps = False
    wanted = [
        "Make", "Model", "Software", "DateTime", "DateTimeOriginal", "LensModel",
        "ExposureTime", "FNumber", "ISOSpeedRatings", "PhotographicSensitivity",
        "FocalLength", "ImageDescription", "Artist", "Copyright", "UserComment",
        "HostComputer",
    ]  # fmt: skip
    out = {}
    for name in wanted:
        if name in tags:
            text = _to_text(tags[name])
            if text:
                out[name] = text
    return out, has_gps


# ---------------------------------------------------------------------------- XMP


def find_xmp(raw: bytes, img: Image.Image) -> str | None:
    for key in ("xmp", "XML:com.adobe.xmp"):
        value = img.info.get(key)
        if value:
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)
    start = raw.find(b"<x:xmpmeta")
    if start < 0:
        return None
    end = raw.find(b"</x:xmpmeta>", start)
    if end < 0:
        return None
    return raw[start : end + len(b"</x:xmpmeta>")].decode("utf-8", "replace")


def xmp_values(xmp: str, name: str) -> list[str]:
    """Values of an XMP property in attribute, element or rdf:li form."""
    esc = re.escape(name)
    values = re.findall(rf'{esc}\s*=\s*"([^"]*)"', xmp)
    for body in re.findall(rf"<{esc}(?:\s[^>]*)?>(.*?)</{esc}>", xmp, flags=re.DOTALL):
        items = re.findall(r"<rdf:li(?:\s[^>]*)?>(.*?)</rdf:li>", body, flags=re.DOTALL)
        values.extend(items or [body])
    cleaned = [html.unescape(re.sub(r"<[^>]+>", "", v)).strip() for v in values]
    return [v for v in cleaned if v]


def read_xmp_fields(xmp: str) -> dict[str, list[str]]:
    props = {
        "digital_source_type": "Iptc4xmpExt:DigitalSourceType",
        "creator_tool": "xmp:CreatorTool",
        "software_agent": "stEvt:softwareAgent",
        "credit": "photoshop:Credit",
        "description": "dc:description",
        "make": "tiff:Make",
        "model": "tiff:Model",
    }
    fields = {key: xmp_values(xmp, prop) for key, prop in props.items()}
    if not fields["digital_source_type"]:
        # Some writers omit the namespace prefix or use the plus: schema.
        fields["digital_source_type"] = re.findall(
            r"digitalsourcetype/([A-Za-z]+)", xmp, flags=re.IGNORECASE
        )
    return {k: v for k, v in fields.items() if v}


# -------------------------------------------------------------- generation params


def parse_a1111_parameters(text: str) -> dict[str, str] | None:
    """Parse the 'parameters' block written by AUTOMATIC1111, Forge and SD.Next."""
    if "Steps:" not in text or ("Sampler:" not in text and "CFG scale:" not in text):
        return None
    last = text.strip().splitlines()[-1]
    params = dict(re.findall(r"([A-Za-z][A-Za-z0-9 ]*?):\s*([^,]+)", last))
    out = {
        k: params[k].strip()
        for k in ("Steps", "Sampler", "CFG scale", "Seed", "Size", "Model", "Model hash")
        if k in params
    }
    lines = text.strip().splitlines()
    if "Negative prompt:" in text:
        prompt = text.split("Negative prompt:", maxsplit=1)[0]
    else:
        prompt = "\n".join(lines[:-1])
    if prompt.strip():
        out["prompt"] = _clip(prompt, 160)
    return out


def parse_comfyui(text: str) -> dict[str, str] | None:
    try:
        graph = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    nodes = graph.get("nodes") if isinstance(graph, dict) and "nodes" in graph else graph
    if isinstance(nodes, dict):
        nodes = list(nodes.values())
    if not isinstance(nodes, list):
        return None
    info: dict[str, str] = {}
    found = False
    for node in nodes:
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type") or node.get("type") or "")
        if not ctype:
            continue
        found = True
        raw_inputs = node.get("inputs")
        inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
        if "Checkpoint" in ctype or "UNETLoader" in ctype:
            name = inputs.get("ckpt_name") or inputs.get("unet_name")
            if name:
                info["Model"] = str(name)
        if ctype.startswith("KSampler"):
            for key in ("steps", "cfg", "sampler_name", "seed"):
                if key in inputs and not isinstance(inputs[key], list):
                    info[key] = str(inputs[key])
    return info if found else None


def _tool_matches(texts: list[str]) -> list[str]:
    hits: list[str] = []
    for text in texts:
        for name, pattern in AI_TOOL_PATTERNS:
            if pattern.search(text) and name not in hits:
                hits.append(name)
    return hits


def _caption_matches(texts: list[str]) -> list[str]:
    """Like :func:`_tool_matches` for human-written captions, which can deny AI use or use
    a tool's name as an ordinary word."""
    hits: list[str] = []
    for text in texts:
        for name, pattern in AI_TOOL_PATTERNS:
            if name in hits or (name in AMBIGUOUS_TOOLS and not AI_CONTEXT.search(text)):
                continue
            if any(not NEGATION.search(text[: m.start()]) for m in pattern.finditer(text)):
                hits.append(name)
    return hits


def _editor_matches(texts: list[str]) -> list[str]:
    return sorted({name for t in texts for name, p in EDITOR_PATTERNS if p.search(t)})


# ------------------------------------------------------------------------- JPEG


def estimate_jpeg_quality(img: Image.Image) -> tuple[int, bool] | None:
    """Estimated libjpeg quality and whether the tables look standard."""
    tables = getattr(img, "quantization", None)
    if not tables or 0 not in tables:
        return None
    luma = list(tables[0])
    if len(luma) != 64:
        return None
    target = sum(luma)
    best_q, best_err, best_table = 0, float("inf"), list(_STD_LUMA)
    for q in range(1, 101):
        scale = 5000 / q if q < 50 else 200 - 2 * q
        table = [int(min(255, max(1, (v * scale + 50) // 100))) for v in _STD_LUMA]
        err = abs(sum(table) - target)
        if err < best_err:
            best_q, best_err, best_table = q, err, table
    standard = sorted(best_table) == sorted(luma)
    return best_q, standard


# ----------------------------------------------------------------------- driver


def inspect_metadata(raw: bytes, img: Image.Image) -> MetadataFindings:
    """Collect metadata evidence from an opened (not yet transposed) image."""
    findings = MetadataFindings()
    ev = findings.evidence
    exif, has_gps = read_exif(img)
    xmp = find_xmp(raw, img)
    xmp_fields = read_xmp_fields(xmp) if xmp else {}
    png_text: dict[str, str] = {}
    if img.format == "PNG":
        for key, value in getattr(img, "text", {}).items():
            if key.lower() in {"xml:com.adobe.xmp"}:
                continue
            png_text[key] = value if isinstance(value, str) else str(value)
    comment = img.info.get("comment")
    jpeg_comment = _to_text(comment) if comment else ""

    findings.fields = {
        "exif": exif,
        "gps_present": has_gps,
        "xmp": {k: [_clip(v) for v in vals] for k, vals in xmp_fields.items()},
        "png_text_keys": sorted(png_text),
        "jpeg_comment": _clip(jpeg_comment) if jpeg_comment else None,
    }

    # 1. Generation parameters embedded by Stable Diffusion front-ends.
    sources: list[tuple[str, str, str]] = []  # (where, key, text)
    for key, text in png_text.items():
        sources.append(("png", key, text))
    if "UserComment" in exif:
        sources.append(("exif", "UserComment", exif["UserComment"]))
    if jpeg_comment:
        sources.append(("jpeg", "comment", jpeg_comment))
    gen_found = False
    for where, key, text in sources:
        params = (
            parse_a1111_parameters(text)
            if key.lower() in {"parameters", "usercomment", "comment"}
            else None
        )
        if params:
            gen_found = True
            settings = ", ".join(
                f"{k.lower()} {v}" for k, v in params.items() if k not in {"prompt", "Model hash"}
            )
            findings.fields["generation_parameters"] = params
            ev.append(
                Evidence(
                    source=where,
                    code=f"{where}.sd_parameters",
                    title="Stable Diffusion generation parameters embedded",
                    detail=f"AUTOMATIC1111/Forge-style parameters in '{key}': {settings}.",
                    direction="ai",
                    strength="strong",
                )
            )
            break
    for key in ("prompt", "workflow"):
        if not gen_found and key in png_text:
            info = parse_comfyui(png_text[key])
            if info:
                gen_found = True
                findings.fields["generation_parameters"] = info
                desc = ", ".join(f"{k} {v}" for k, v in info.items()) or "node graph"
                ev.append(
                    Evidence(
                        source="png",
                        code="png.comfyui_workflow",
                        title="ComfyUI workflow embedded",
                        detail=f"PNG chunk '{key}' holds a ComfyUI graph ({_clip(desc, 160)}).",
                        direction="ai",
                        strength="strong",
                    )
                )
    for key in ("invokeai_metadata", "invokeai_graph", "sd-metadata", "Dream", "fooocus_scheme"):
        if not gen_found and key in png_text:
            gen_found = True
            ev.append(
                Evidence(
                    source="png",
                    code="png.generator_metadata",
                    title="AI generator metadata embedded",
                    detail=f"PNG chunk '{key}' is written by an image-generation tool.",
                    direction="ai",
                    strength="strong",
                )
            )
    if not gen_found and png_text.get("Software", "").lower().startswith("novelai"):
        gen_found = True
        ev.append(
            Evidence(
                source="png",
                code="png.generator_metadata",
                title="NovelAI metadata embedded",
                detail="PNG 'Software' chunk identifies NovelAI.",
                direction="ai",
                strength="strong",
            )
        )

    # 2. IPTC digital source type (XMP). Unsigned, so weaker than C2PA.
    dst = {short_source_type(v) for v in xmp_fields.get("digital_source_type", [])}
    if dst & AI_GENERATED_TYPES:
        ev.append(
            Evidence(
                source="xmp",
                code="xmp.ai_generated",
                title="IPTC metadata declares AI generation",
                detail="XMP DigitalSourceType is 'trainedAlgorithmicMedia' (fully AI-generated).",
                direction="ai",
                strength="strong",
            )
        )
    elif dst & AI_EDITED_TYPES:
        ev.append(
            Evidence(
                source="xmp",
                code="xmp.ai_edited",
                title="IPTC metadata declares AI editing",
                detail="XMP DigitalSourceType is 'compositeWithTrainedAlgorithmicMedia'.",
                direction="ai",
                strength="strong",
            )
        )
    elif dst & SYNTHETIC_TYPES:
        ev.append(
            Evidence(
                source="xmp",
                code="xmp.synthetic",
                title="IPTC metadata declares synthetic media",
                detail=f"XMP DigitalSourceType: {', '.join(sorted(dst & SYNTHETIC_TYPES))}.",
                direction="ai",
                strength="moderate",
            )
        )
    elif dst & CAPTURE_TYPES:
        ev.append(
            Evidence(
                source="xmp",
                code="xmp.capture",
                title="IPTC metadata declares a camera capture",
                detail=(
                    f"XMP DigitalSourceType: {', '.join(sorted(dst & CAPTURE_TYPES))}. "
                    "XMP is unsigned and easy to edit."
                ),
                direction="authentic",
                strength="weak",
            )
        )

    # 3. Tools that name themselves.
    credits = xmp_fields.get("credit", [])
    tool_fields = [
        exif.get("Software", ""),
        exif.get("Make", ""),
        exif.get("Model", ""),
        exif.get("HostComputer", ""),
        *xmp_fields.get("creator_tool", []),
        *xmp_fields.get("software_agent", []),
        *[c for c in credits if CREDIT_DECLARES_AI.search(c)],
        png_text.get("Software", ""),
        png_text.get("Source", ""),
    ]
    tool_fields = [t for t in tool_fields if t]
    tools = _tool_matches(tool_fields)
    if tools and not gen_found:
        ev.append(
            Evidence(
                source="exif" if exif.get("Software") else "xmp",
                code="meta.ai_tool",
                title="Metadata names an AI image tool",
                detail=f"Software/creator fields mention: {', '.join(tools)}.",
                direction="ai",
                strength="strong",
            )
        )
    description_fields = [
        exif.get("ImageDescription", ""),
        exif.get("UserComment", "") if not gen_found else "",
        *xmp_fields.get("description", []),
        *[c for c in credits if not CREDIT_DECLARES_AI.search(c)],
        png_text.get("Description", ""),
        png_text.get("Comment", ""),
        png_text.get("Title", ""),
        jpeg_comment,
    ]
    captions = [d for d in description_fields if d]
    mentions = [t for t in _caption_matches(captions) if t not in tools]
    if mentions and not gen_found:
        ev.append(
            Evidence(
                source="exif",
                code="meta.ai_mention",
                title="Description mentions an AI tool",
                detail=f"Free-text fields mention: {', '.join(mentions)}.",
                direction="ai",
                strength="moderate",
            )
        )
    editors = _editor_matches(tool_fields)
    if editors:
        ev.append(
            Evidence(
                source="exif",
                code="meta.editor",
                title="Edited or exported with image software",
                detail=f"{', '.join(editors)}. Editing alone is not evidence of AI generation.",
                direction="neutral",
                strength="info",
            )
        )

    # 4. Camera evidence (weak: easy to strip or forge).
    make, model = exif.get("Make"), exif.get("Model")
    exposure = [
        exif.get("FNumber") and f"f/{exif['FNumber']}",
        exif.get("ExposureTime") and _format_exposure(exif["ExposureTime"]),
        (exif.get("ISOSpeedRatings") or exif.get("PhotographicSensitivity"))
        and f"ISO {exif.get('ISOSpeedRatings') or exif.get('PhotographicSensitivity')}",
        exif.get("FocalLength") and f"{exif['FocalLength']} mm",
    ]
    exposure_text = ", ".join(e for e in exposure if e)
    if make and model and exposure_text and not tools:
        ev.append(
            Evidence(
                source="exif",
                code="exif.camera",
                title="Camera capture metadata present",
                detail=f"{make} {model} ({exposure_text}). EXIF can be copied or forged.",
                direction="authentic",
                strength="weak",
            )
        )
    elif make or model:
        ev.append(
            Evidence(
                source="exif",
                code="exif.device",
                title="Device named in EXIF",
                detail=f"{make or ''} {model or ''}".strip() + " (no exposure settings recorded).",
                direction="neutral",
                strength="info",
            )
        )
    if has_gps:
        ev.append(
            Evidence(
                source="exif",
                code="exif.gps",
                title="GPS location recorded",
                detail="The file contains GPS coordinates (not shown in this report).",
                direction="neutral",
                strength="info",
            )
        )

    # 5. Encoding facts that help interpret the score.
    if img.format == "JPEG":
        q = estimate_jpeg_quality(img)
        if q:
            quality, standard = q
            findings.fields["jpeg_quality"] = quality
            findings.fields["jpeg_standard_tables"] = standard
            ev.append(
                Evidence(
                    source="jpeg",
                    code="jpeg.quality",
                    title=f"JPEG quality about {quality}",
                    detail=(
                        "Standard libjpeg quantisation tables."
                        if standard
                        else "Custom quantisation tables (typical of cameras and some editors)."
                    ),
                    direction="neutral",
                    strength="info",
                )
            )
    if (img.width, img.height) in GENERATOR_SIZES:
        ev.append(
            Evidence(
                source="file",
                code="file.generator_size",
                title="Dimensions match a common generator output",
                detail=(
                    f"{img.width}x{img.height} is a default size for popular generators. Many real "
                    "images share it, so it does not change the score."
                ),
                direction="neutral",
                strength="info",
            )
        )
    if not exif and not xmp and not png_text and not jpeg_comment:
        ev.append(
            Evidence(
                source="file",
                code="file.no_metadata",
                title="No descriptive metadata",
                detail=(
                    "No EXIF, XMP or text chunks. Typical of screenshots, social-media uploads "
                    "and generator downloads alike, so it is not evidence either way."
                ),
                direction="neutral",
                strength="info",
            )
        )
    return findings
