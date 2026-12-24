"""Container forensics: provenance and metadata evidence read from the video file.

* **C2PA.** OpenAI (Sora), Google (Veo), Adobe and others sign videos with
  Content Credentials. ``c2pa-python`` reads them from MP4/MOV; the image
  module's interpretation is reused unchanged.
* **XMP.** Some editors embed an XMP packet with an IPTC digital source type.
* **Tags.** Encoder, handler, comment and software tags sometimes name the tool
  that produced the file. Phones write make/model tags. Most uploads have been
  re-encoded (for example by FFmpeg), which removes all of this, so absence
  is never evidence either way.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass, field
from typing import Any

from mediaforensics.forensics.c2pa_check import inspect_c2pa
from mediaforensics.forensics.metadata import (
    AI_TOOL_PATTERNS,
    AMBIGUOUS_TOOLS,
    CREDIT_DECLARES_AI,
    NEGATION,
    read_xmp_fields,
)
from mediaforensics.schemas import Evidence
from mediaforensics.video.ingest import VideoProbe

VIDEO_TOOL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in [
        ("OpenAI Sora", r"\bsora\b"),
        ("Google Veo", r"\bveo\s?\d?\b|\bgoogle\s+(?:deepmind|flow)\b|\bsynthid\b"),
        ("Runway", r"\brunway(?:ml)?\b|\bgen-?[234]\b"),
        ("Pika", r"\bpika(?:\s?labs|\.art)?\b"),
        ("Kling", r"\bkling\b|\bkuaishou\b|\bkwai\b"),
        ("Luma Dream Machine", r"\bluma\s?(?:ai|labs|dream)|\bdream\s?machine\b|\bray2\b"),
        ("Hailuo / MiniMax", r"\bhailuo\b|\bminimax\b"),
        ("Vidu", r"\bvidu\b|\bshengshu\b"),
        ("PixVerse", r"\bpixverse\b"),
        ("Seedance / Dreamina", r"\bseedance\b|\bdreamina\b|\bjimeng\b"),
        ("Haiper", r"\bhaiper\b"),
        ("Genmo Mochi", r"\bgenmo\b|\bmochi[-\s]?1\b"),
        ("HunyuanVideo", r"\bhunyuan\s?video\b|\bhunyuan\b"),
        ("Wan", r"\bwan\s?2\.\d\b|\bwanx\b|\btongyi\s?wanxiang\b"),
        ("CogVideoX", r"\bcogvideox?\b"),
        ("LTX-Video", r"\bltx[-\s]?video\b|\blightricks\b"),
        ("Stable Video Diffusion", r"\bstable[\s-]?video\b|\bsvd[-_]xt\b"),
        ("AnimateDiff", r"\banimatediff\b"),
        ("Deforum", r"\bdeforum\b"),
        ("Synthesia", r"\bsynthesia\b"),
        ("HeyGen", r"\bheygen\b"),
        ("D-ID", r"\bd-id\b"),
        ("Hedra", r"\bhedra\b"),
        ("Meta Movie Gen", r"\bmovie\s?gen\b|\bmeta\s+vibes\b"),
        ("Grok Imagine", r"\bgrok\s+imagine\b"),
        ("Midjourney video", r"\bmidjourney\b"),
    ]
]

# Tool names that are also people's names or ordinary words. In a credit or a description
# they count only next to an AI word: "Sora Tanaka" is a person, "Made with Sora" is not.
AMBIGUOUS_WORDS = {"sora", "veo", "pika", "kling", "kwai", "runway", "vidu"}
# No "by" here: "Edited by Sora Tanaka" names a person.
AI_CONTEXT = re.compile(
    r"\bai\b|\bgenerat(?:ed|ive|or)\b|\bprompt\b"
    r"|\b(?:made|created|edited|rendered) (?:with|in|using)\b",
    re.IGNORECASE,
)
# What a credit may hold besides the tool's name and still name nothing but the tool.
CREDIT_FILLER = re.compile(r"\bcopyright\b|\(c\)|\bai\b|[\W\d_]", re.IGNORECASE)

# Tags whose value is the producing tool, versus credits (a person, a studio or a tool)
# and free-text description tags.
TOOL_TAGS = (
    "encoder",
    "software",
    "encoded_by",
    "com.apple.quicktime.software",
    "handler_name",
    "vendor_id",
    "creation_tool",
    "tool",
)
CREDIT_TAGS = ("artist", "author", "copyright", "publisher")
TEXT_TAGS = ("comment", "description", "title", "synopsis", "keywords", "album", "genre")
CAMERA_MAKE_TAGS = ("com.apple.quicktime.make", "make", "com.android.manufacturer")
CAMERA_MODEL_TAGS = ("com.apple.quicktime.model", "model", "com.android.model")
REENCODERS = (
    ("FFmpeg", re.compile(r"^lav[fc]\d|ffmpeg", re.IGNORECASE)),
    ("HandBrake", re.compile(r"handbrake", re.IGNORECASE)),
    ("Adobe Premiere / Media Encoder", re.compile(r"premiere|media encoder", re.IGNORECASE)),
    ("DaVinci Resolve", re.compile(r"resolve", re.IGNORECASE)),
    ("CapCut", re.compile(r"capcut", re.IGNORECASE)),
)
MAX_FIELD = 160


@dataclass
class ContainerFindings:
    evidence: list[Evidence] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)


def _all_tags(probe: VideoProbe) -> dict[str, str]:
    tags: dict[str, str] = {}
    for prefix, group in (
        ("", probe.format_tags),
        ("video.", probe.video_tags),
        ("audio.", probe.audio_tags),
    ):
        for key, value in group.items():
            tags[prefix + key.lower()] = value
    return tags


def _values(tags: dict[str, str], names: tuple[str, ...]) -> list[str]:
    out = []
    for key, value in tags.items():
        bare = key.split(".", 1)[1] if key.startswith(("video.", "audio.")) else key
        if bare in names and value.strip():
            out.append(value.strip())
    return out


def tool_matches(texts: list[str]) -> list[str]:
    found: list[str] = []
    for text in texts:
        for name, pattern in (*VIDEO_TOOL_PATTERNS, *AI_TOOL_PATTERNS):
            # Skip the image list's broader name ("OpenAI") once "OpenAI Sora" matched.
            if pattern.search(text) and not any(name in f for f in found):
                found.append(name)
    return found


def _text_matches(text: str) -> list[str]:
    """Like :func:`tool_matches` for text written by people, which can deny AI use or hold
    a person's name that is also a tool's."""
    found: list[str] = []
    context = AI_CONTEXT.search(text) is not None
    for name, pattern in (*VIDEO_TOOL_PATTERNS, *AI_TOOL_PATTERNS):
        if any(name in f for f in found):
            continue
        for m in pattern.finditer(text):
            ambiguous = name in AMBIGUOUS_TOOLS or m.group().lower() in AMBIGUOUS_WORDS
            if (context or not ambiguous) and not NEGATION.search(text[: m.start()]):
                found.append(name)
                break
    return found


def _credits_a_tool(text: str) -> bool:
    """Whether a credit says AI was used, or names an AI tool and nothing else."""
    if CREDIT_DECLARES_AI.search(text):
        return True
    for _, pattern in (*VIDEO_TOOL_PATTERNS, *AI_TOOL_PATTERNS):
        text = pattern.sub(" ", text)
    return not CREDIT_FILLER.sub("", text)


_BASE64 = re.compile(r"^[A-Za-z0-9+/=]{16,}$")
_PRINTABLE = re.compile(rb"[ -~]{6,}")


def encoded_markers(tags: dict[str, str]) -> list[str]:
    """Readable strings inside base64-encoded tag values.

    Some services write their own binary metadata into generic tags; Kling, for
    example, stores a protobuf whose first field is ``security.kling.meta_encrypt``.
    Only the readable fragments are kept; nothing is decrypted.
    """
    found: list[str] = []
    for value in tags.values():
        text = value.strip()
        if not _BASE64.match(text):
            continue
        try:
            blob = base64.b64decode(text + "=" * (-len(text) % 4), validate=False)
        except (ValueError, binascii.Error):
            continue
        for frag in _PRINTABLE.findall(blob[:256]):
            word = frag.decode("ascii")
            if tool_matches([word.replace(".", " ").replace("_", " ")]) and word not in found:
                found.append(word)
    return found


def find_xmp(raw: bytes) -> str | None:
    """The first XMP packet in the file (MP4 ``uuid``/``XMP_`` boxes hold it verbatim)."""
    start = raw.find(b"<x:xmpmeta")
    if start < 0:
        return None
    end = raw.find(b"</x:xmpmeta>", start)
    if end < 0 or end - start > 1_000_000:
        return None
    return raw[start : end + len(b"</x:xmpmeta>")].decode("utf-8", "replace")


def _short(text: str) -> str:
    return text if len(text) <= MAX_FIELD else text[: MAX_FIELD - 1] + "…"


def inspect_container(raw: bytes, probe: VideoProbe) -> ContainerFindings:
    """Run C2PA, XMP and tag checks on the exact bytes received."""
    ev: list[Evidence] = []
    tags = _all_tags(probe)
    fields: dict[str, Any] = {"tags": {k: _short(v) for k, v in sorted(tags.items())}}

    c2pa = inspect_c2pa(raw, probe.container.mime_type)
    fields["c2pa"] = c2pa.summary()
    ev.extend(c2pa.evidence)

    xmp = find_xmp(raw)
    xmp_fields = read_xmp_fields(xmp) if xmp else {}
    if xmp_fields:
        fields["xmp"] = {k: [_short(v) for v in vals] for k, vals in xmp_fields.items()}
    source_types = {s.rsplit("/", 1)[-1] for s in xmp_fields.get("digital_source_type", [])}
    if "trainedAlgorithmicMedia" in source_types and not c2pa.source_types:
        ev.append(
            Evidence(
                source="xmp",
                code="xmp.ai_generated",
                title="XMP metadata declares AI generation",
                detail="The embedded XMP packet records the IPTC source type "
                "'trainedAlgorithmicMedia'.",
                direction="ai",
                strength="strong",
            )
        )
    elif "compositeWithTrainedAlgorithmicMedia" in source_types and not c2pa.source_types:
        ev.append(
            Evidence(
                source="xmp",
                code="xmp.ai_edited",
                title="XMP metadata declares AI editing",
                detail="The embedded XMP packet records 'compositeWithTrainedAlgorithmicMedia'.",
                direction="ai",
                strength="strong",
            )
        )

    tool_values = _values(tags, TOOL_TAGS) + xmp_fields.get("creator_tool", [])
    tools = tool_matches(tool_values)
    credits = _values(tags, CREDIT_TAGS)
    for credit in credits:
        if _credits_a_tool(credit):
            tools += [t for t in _text_matches(credit) if t not in tools]
    encoded = encoded_markers(tags)
    if encoded:
        fields["encoded_markers"] = encoded
        tools += [t for t in tool_matches(encoded) if t not in tools]
    if tools:
        ev.append(
            Evidence(
                source="container",
                code="container.ai_tool",
                title="Container metadata names an AI video tool",
                detail=f"Software or credit tags name: {', '.join(tools)}."
                + (f" Encoded tags decode to: {', '.join(encoded)}." if encoded else ""),
                direction="ai",
                strength="strong",
            )
        )
    mentions: list[str] = []
    for text in [*credits, *_values(tags, TEXT_TAGS)]:
        mentions += [t for t in _text_matches(text) if t not in (*tools, *mentions)]
    if mentions:
        ev.append(
            Evidence(
                source="container",
                code="container.ai_mention",
                title="Description tags mention an AI tool",
                detail=f"Free-text tags mention: {', '.join(mentions)}.",
                direction="ai",
                strength="moderate",
            )
        )

    make = next(iter(_values(tags, CAMERA_MAKE_TAGS)), None)
    model = next(iter(_values(tags, CAMERA_MODEL_TAGS)), None)
    location = next(
        (v for k, v in tags.items() if k == "location" or ("location" in k and "iso6709" in k)),
        None,
    )
    if make or model:
        fields["camera"] = {"make": make, "model": model, "location": bool(location)}
        ev.append(
            Evidence(
                source="container",
                code="container.camera",
                title="Recorded on a camera or phone",
                detail=(
                    f"Container tags name the device: {' '.join(x for x in (make, model) if x)}"
                    + (", with a GPS location" if location else "")
                    + ". Tags like these are easy to strip or forge, so they count for little."
                ),
                direction="authentic",
                strength="weak",
            )
        )

    encoders = [v for v in _values(tags, ("encoder", "encoded_by", "software")) if v]
    reencoders = [name for name, pattern in REENCODERS if any(pattern.search(v) for v in encoders)]
    if reencoders and not (make or model):
        ev.append(
            Evidence(
                source="container",
                code="container.reencoded",
                title=f"Written by {reencoders[0]}",
                detail=(
                    "The file was last written by video software, not straight from a camera "
                    "or a generator's download button. Re-encoding usually drops provenance "
                    "data, so missing metadata here says nothing about how it was made."
                ),
                direction="neutral",
                strength="info",
            )
        )
    meaningful = [
        k
        for k in tags
        if not k.endswith(("language", "major_brand", "minor_version", "compatible_brands"))
        and not k.endswith("handler_name")
    ]
    if not meaningful and not c2pa.present and not xmp_fields:
        ev.append(
            Evidence(
                source="container",
                code="container.no_metadata",
                title="No descriptive metadata",
                detail=(
                    "The file carries no encoder, device or provenance tags. Most platforms "
                    "strip these on upload, so this is common for real and AI videos alike."
                ),
                direction="neutral",
                strength="info",
            )
        )
    fields["stream"] = {
        "codec": probe.codec,
        "profile": probe.profile,
        "pix_fmt": probe.pix_fmt,
        "bit_rate": probe.bit_rate,
        "audio": probe.audio_codec,
        "rotation": probe.rotation,
    }
    return ContainerFindings(evidence=ev, fields=fields)
