"""File-level evidence for audio: container facts, tags, XMP and C2PA.

Text metadata is easy to add and remove, so it is weighed like the image
phase weighs EXIF: a tag naming a speech-synthesis or voice-cloning product is
strong only when it sits in a field that records the producing software;
generic words ("TTS", "AI voice") are moderate; recorder and phone tags are a
weak sign of a real recording. Signed C2PA manifests (WAV, MP3, M4A, FLAC) are
read with ``c2pa-python`` and decide the verdict on their own, as for images.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import Any

from mediaforensics.audio.decode import FORMAT_NAMES, MIME_TYPES, AudioInfo
from mediaforensics.schemas import Evidence

# Product names that only appear in files made with speech synthesis or voice
# conversion tools. Word boundaries keep "audio" from matching "udio", etc.
TOOL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ElevenLabs", r"eleven\s*labs"),
    ("PlayHT", r"\bplay\.?ht\b"),
    ("Resemble AI", r"\bresemble(\.ai| ai)\b"),
    ("Murf AI", r"\bmurf(\.ai)?\b"),
    ("WellSaid Labs", r"\bwellsaid\b"),
    ("Speechify", r"\bspeechify\b"),
    ("Descript Overdub", r"\boverdub\b"),
    ("LOVO / Genny", r"\blovo(\.ai)?\b|\bgenny\b"),
    ("Voicemod", r"\bvoicemod\b"),
    ("RVC voice conversion", r"\brvc\b|retrieval[- ]based voice conversion"),
    ("so-vits-svc", r"so-?vits"),
    ("Coqui TTS / XTTS", r"\bcoqui\b|\bxtts\b"),
    ("Tortoise TTS", r"tortoise[- ]?tts"),
    ("Suno / Bark", r"\bsuno\b|\bbark\b"),
    ("Udio", r"\budio\b"),
    ("OpenAI TTS", r"\bopenai\b"),
    ("Microsoft neural TTS", r"azure (tts|speech)|edge-?tts|\bvibevoice\b"),
    ("Amazon Polly", r"amazon polly|\bpolly\b"),
    ("Google TTS", r"google (cloud )?text-to-speech|\bgtts\b|\bwavenet\b"),
    ("Piper TTS", r"piper-?tts|\brhasspy\b"),
    ("Fish Audio", r"fish[- ]?(audio|speech)"),
    ("Cartesia", r"\bcartesia\b"),
    ("Kokoro TTS", r"\bkokoro\b"),
    ("StyleTTS", r"\bstyletts"),
    ("F5-TTS", r"\bf5-?tts\b"),
    ("Chatterbox", r"\bchatterbox\b"),
    ("VALL-E", r"\bvall-?e\b"),
    ("MiniMax speech", r"\bminimax\b"),
)
GENERIC_PATTERNS: tuple[str, ...] = (
    r"text[- ]to[- ]speech",
    r"\btts\b",
    r"voice[- ]?clon",
    r"speech synthes",
    r"synthe(tic|sized) (voice|speech)",
    r"\bai[- ](generated|voice)\b",
    r"\bdeepfake\b",
)
RECORDER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Apple Voice Memos", r"voice ?memos|com\.apple\.voicememos"),
    ("iPhone", r"\biphone\b"),
    ("Zoom field recorder", r"\bzoom h\d"),
    ("TASCAM recorder", r"\btascam\b"),
    ("Sony IC Recorder", r"ic recorder"),
    ("Olympus recorder", r"\bolympus\b"),
    ("Samsung Voice Recorder", r"samsung.*recorder|voice recorder"),
)
# Tags that name the program that wrote the file.
SOFTWARE_KEYS = {
    "encoder",
    "encoded_by",
    "software",
    "isft",
    "tsse",
    "tenc",
    "tool",
    "originator",
    "coding_history",
    "creator_tool",
    "creatortool",
}
# Free-text content fields: a song called "Bark" is not evidence of anything.
CONTENT_KEYS = {
    "title",
    "album",
    "album_artist",
    "track",
    "genre",
    "date",
    "language",
    "lyrics",
    "handler_name",
    "major_brand",
    "minor_version",
    "compatible_brands",
    "vendor_id",
    "creation_time",
    "inam",
    "iprd",
    "ignr",
    "icrd",
    "itrk",
}
FFMPEG_ENCODER = re.compile(r"^lavf|^lavc|libsndfile|lame|ffmpeg", re.IGNORECASE)


@dataclass
class AudioForensics:
    evidence: list[Evidence] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def riff_text_chunks(data: bytes, max_chunks: int = 256) -> dict[str, str]:
    """Text found in a WAV file's LIST/INFO, bext, iXML and _PMX (XMP) chunks."""
    out: dict[str, str] = {}
    if data[:4] not in (b"RIFF", b"RF64", b"BW64") or data[8:12] != b"WAVE":
        return out
    pos, n = 12, len(data)
    for _ in range(max_chunks):
        if pos + 8 > n:
            break
        cid = data[pos : pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4 : pos + 8])
        body = data[pos + 8 : pos + 8 + min(size, 1 << 20)]
        if cid == b"LIST" and body[:4] == b"INFO":
            sub = 4
            while sub + 8 <= len(body):
                key = body[sub : sub + 4].decode("latin-1").lower()
                (ln,) = struct.unpack("<I", body[sub + 4 : sub + 8])
                out[key] = body[sub + 8 : sub + 8 + ln].split(b"\0")[0].decode("latin-1")[:500]
                sub += 8 + ln + (ln & 1)
        elif cid == b"bext":
            out["description"] = body[:256].split(b"\0")[0].decode("latin-1")
            out["originator"] = body[256:288].split(b"\0")[0].decode("latin-1")
            out["coding_history"] = body[602:].split(b"\0")[0].decode("latin-1")[:500]
        elif cid in (b"iXML", b"_PMX"):
            out[cid.decode().lower()] = body.decode("utf-8", "replace")[:4000]
        elif cid == b"data":
            pass
        if size == 0xFFFFFFFF:  # RF64 placeholder; stop rather than guess
            break
        pos += 8 + size + (size & 1)
    return {k: v for k, v in out.items() if v.strip()}


def _xmp_packet(data: bytes) -> str | None:
    start = data.find(b"<x:xmpmeta")
    if start < 0:
        return None
    end = data.find(b"</x:xmpmeta>", start)
    if end < 0 or end - start > 1 << 20:
        return None
    return data[start : end + 12].decode("utf-8", "replace")


def _ev(source: str, code: str, title: str, detail: str, direction: str, strength: str) -> Evidence:
    return Evidence(
        source=source,
        code=code,
        title=title,
        detail=detail,
        direction=direction,
        strength=strength,
    )


def _c2pa_evidence(data: bytes, container: str) -> tuple[list[Evidence], dict[str, Any]]:
    from mediaforensics.forensics.c2pa_check import inspect_c2pa

    mime = {"wav": "audio/wav", "mp3": "audio/mpeg", "mp4": "audio/mp4", "flac": "audio/flac"}
    if container not in mime:
        return [], {}
    findings = inspect_c2pa(data, mime[container])
    out = []
    for e in findings.evidence:
        detail = e.detail.replace("The image or", "The audio or").replace("image ", "audio ")
        title = e.title.replace("a camera capture", "a capture")
        out.append(e.model_copy(update={"detail": detail, "title": title}))
    return out, (findings.summary() if findings.present else {})


def inspect_audio_file(data: bytes, info: AudioInfo) -> AudioForensics:
    """Evidence from the container, its tags, XMP and C2PA."""
    result = AudioForensics()
    tags = dict(info.tags)
    tags.update({f"riff.{k}": v for k, v in riff_text_chunks(data).items()})
    xmp = _xmp_packet(data)
    fmt = FORMAT_NAMES.get(info.container, info.container)
    result.metadata = {
        "container": fmt,
        "codec": info.codec,
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "bit_depth": info.bit_depth,
        "bitrate": info.bitrate,
        "lossless": info.lossless,
        "decoder": info.decoder,
        "tags": {k: v[:200] for k, v in tags.items() if k not in ("riff._pmx",)},
    }
    ev = result.evidence

    # Declared AI generation in XMP (IPTC digital source type).
    if xmp and "trainedAlgorithmicMedia" in xmp:
        ev.append(
            _ev(
                "xmp",
                "xmp.ai_generated",
                "XMP declares AI generation",
                "The file's XMP packet records the IPTC digital source type "
                "'trainedAlgorithmicMedia' (content created by a trained model).",
                "ai",
                "strong",
            )
        )
        result.metadata["xmp_source_type"] = "trainedAlgorithmicMedia"

    c2pa_ev, c2pa_meta = _c2pa_evidence(data, info.container)
    ev += c2pa_ev
    if c2pa_meta:
        result.metadata["c2pa"] = c2pa_meta

    # Tool names in tags.
    hits: dict[str, tuple[str, str]] = {}
    generic: list[tuple[str, str]] = []
    recorders: dict[str, str] = {}
    for key, value in tags.items():
        text = str(value).lower()
        if not text.strip():
            continue
        bare = key.rsplit(".", 1)[-1]
        if bare in CONTENT_KEYS:
            continue
        for tool, pattern in TOOL_PATTERNS:
            if tool not in hits and re.search(pattern, text):
                hits[tool] = (key, value)
        for pattern in GENERIC_PATTERNS:
            if re.search(pattern, text):
                generic.append((key, value))
                break
        for name, pattern in RECORDER_PATTERNS:
            if re.search(pattern, text):
                recorders.setdefault(name, key)
        if bare in SOFTWARE_KEYS and FFMPEG_ENCODER.search(text):
            result.metadata["written_by"] = value
    for tool, (key, value) in hits.items():
        in_software_field = key.rsplit(".", 1)[-1] in SOFTWARE_KEYS
        ev.append(
            _ev(
                "container",
                "meta.ai_tool" if in_software_field else "container.ai_tool_mention",
                f"Metadata names a speech-synthesis tool: {tool}",
                f"Tag '{key}' = '{str(value)[:120]}'. Tags are easy to add or strip, so they "
                "count only as a declaration by whoever wrote the file.",
                "ai",
                "strong" if in_software_field else "moderate",
            )
        )
    if generic and not hits:
        key, value = generic[0]
        ev.append(
            _ev(
                "container",
                "container.ai_keyword",
                "Metadata mentions speech synthesis",
                f"Tag '{key}' = '{str(value)[:120]}'.",
                "ai",
                "moderate",
            )
        )
    if recorders and not hits:
        name, key = next(iter(recorders.items()))
        ev.append(
            _ev(
                "container",
                "container.recorder",
                f"Metadata names a recording device or app ({name})",
                f"Found in tag '{key}'. Weak support for a real recording: such tags are easy "
                "to copy, and a recorder can capture synthetic speech played back aloud.",
                "authentic",
                "weak",
            )
        )

    # Context only: codec and channel facts that do not move the score.
    detail = f"{fmt}, codec {info.codec}, {info.sample_rate} Hz, {info.channels} channel(s)"
    if info.bitrate:
        detail += f", {info.bitrate // 1000} kbit/s"
    written_by = result.metadata.get("written_by")
    if written_by:
        detail += (
            f"; written by {written_by} (FFmpeg/libsndfile, common to real and synthetic files)"
        )
    ev.append(
        _ev(
            "container",
            "container.format",
            "Lossless audio" if info.lossless else "Lossy-compressed audio",
            detail
            + (
                ". Lossy compression removes some of the fine detail the detector uses, so "
                "scores on compressed files are less certain."
                if not info.lossless
                else "."
            ),
            "neutral",
            "info",
        )
    )
    return result


def mime_type(container: str) -> str:
    return MIME_TYPES.get(container, "application/octet-stream")
