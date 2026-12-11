"""Safe audio decoding to 16 kHz mono float32.

* The container is identified from its first bytes, never from the file name,
  and only known audio containers are passed to a decoder.
* WAV, FLAC, OGG (Vorbis/Opus) and AIFF go through ``soundfile``
  (libsndfile); MP3, AAC, M4A, WebM/Opus, AMR and WMA go through PyAV
  (FFmpeg). If libsndfile rejects a file, PyAV gets a second try.
* Limits are enforced while decoding, not only from headers, so a small file
  that declares (or expands to) hours of audio is rejected without allocating
  it: at most ``max_duration_s`` of audio and ``max_channels`` channels.
* Channels are averaged to mono and resampled to 16 kHz with a polyphase
  filter (``scipy.signal.resample_poly``) or FFmpeg's resampler.

Licences: soundfile is BSD-3-Clause and bundles libsndfile (LGPL-2.1);
PyAV is BSD-3-Clause and its wheels bundle an LGPL build of FFmpeg.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass, field
from math import gcd
from typing import Any

import numpy as np

from mediaforensics.audio import SAMPLE_RATE
from mediaforensics.errors import AnalysisError, FileTooLargeError, UnsupportedFormatError

logger = logging.getLogger(__name__)


class InvalidAudioError(AnalysisError):
    status_code = 400


class AudioTooLongError(AnalysisError):
    status_code = 413


MIME_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "aiff": "audio/aiff",
    "mp3": "audio/mpeg",
    "aac": "audio/aac",
    "mp4": "audio/mp4",
    "webm": "audio/webm",
    "amr": "audio/amr",
    "asf": "audio/x-ms-wma",
}
FORMAT_NAMES: dict[str, str] = {
    "wav": "WAV",
    "flac": "FLAC",
    "ogg": "Ogg",
    "aiff": "AIFF",
    "mp3": "MP3",
    "aac": "AAC (ADTS)",
    "mp4": "MP4/M4A",
    "webm": "WebM/Matroska",
    "amr": "AMR",
    "asf": "ASF/WMA",
    "avi": "AVI",
}
SOUNDFILE_FORMATS = {"wav", "flac", "ogg", "aiff"}
# FFmpeg demuxer names for each container, so FFmpeg never has to guess.
AV_DEMUXERS: dict[str, str] = {
    "wav": "wav",
    "flac": "flac",
    "ogg": "ogg",
    "aiff": "aiff",
    "mp3": "mp3",
    "aac": "aac",
    "mp4": "mov,mp4,m4a,3gp,3g2,mj2",
    "webm": "matroska,webm",
    "amr": "amr",
    "asf": "asf",
    "avi": "avi",  # soundtracks of AVI videos only; audio uploads never sniff as AVI
}
LOSSLESS_CODECS = {"pcm", "flac", "alac", "wavpack", "ape", "tta", "mlp", "truehd"}


def sniff_format(data: bytes) -> str | None:
    """Container name from magic bytes, or None if it is not a known audio format."""
    head = data[:64]
    if len(head) < 12:
        return None
    if head[:4] in (b"RIFF", b"RF64", b"BW64") and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    if head[4:8] == b"ftyp":
        return "mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if head[:5] == b"#!AMR":
        return "amr"
    if head[:16] == b"0&\xb2u\x8ef\xcf\x11\xa6\xd9\x00\xaa\x00b\xce\x6c":
        return "asf"
    if head[:3] == b"ID3":
        # An ID3v2 tag can precede MP3 frames, and (rarely) FLAC or AAC.
        size = (head[6] << 21) | (head[7] << 14) | (head[8] << 7) | head[9]
        rest = data[10 + size : 10 + size + 64]
        inner = sniff_format(rest) if len(rest) >= 12 else None
        return inner if inner in ("flac", "aac") else "mp3"
    if head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        # Frame sync: layer bits 00 are AAC in ADTS, anything else MPEG audio.
        return "aac" if (head[1] & 0x06) == 0 else "mp3"
    return None


@dataclass
class AudioInfo:
    """What the container and decoder report about a file."""

    container: str
    codec: str
    sample_rate: int
    channels: int
    duration_s: float
    decoder: str
    bit_depth: int | None = None
    bitrate: int | None = None
    lossless: bool = False
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class DecodedAudio:
    samples: np.ndarray  # float32, mono, 16 kHz
    info: AudioInfo
    sha256: str
    size_bytes: int


def resample(samples: np.ndarray, rate: int, target: int = SAMPLE_RATE) -> np.ndarray:
    """Polyphase resampling of a 1-D float signal."""
    if rate == target:
        return np.asarray(samples, dtype=np.float32)
    from scipy.signal import resample_poly

    g = gcd(int(rate), int(target))
    out = resample_poly(np.asarray(samples, dtype=np.float32), target // g, int(rate) // g)
    return np.asarray(out, dtype=np.float32)


def _bit_depth(subtype: str) -> int | None:
    for bits in (8, 16, 24, 32, 64):
        if subtype.endswith(f"_{bits}") or subtype == f"PCM_{bits}":
            return bits
    if subtype == "FLOAT":
        return 32
    if subtype == "DOUBLE":
        return 64
    return None


def _decode_soundfile(
    data: bytes, container: str, max_s: float, max_channels: int
) -> tuple[np.ndarray, AudioInfo]:
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(data)) as f:
        rate, channels = int(f.samplerate), int(f.channels)
        if not 1000 <= rate <= 384_000:
            raise InvalidAudioError(f"Unsupported sample rate {rate} Hz.")
        if channels < 1 or channels > max_channels:
            raise InvalidAudioError(f"{channels} channels; at most {max_channels} are supported.")
        limit = int(max_s * rate)
        declared = int(f.frames) if f.frames and f.frames > 0 else None
        if declared is not None and declared > limit:
            raise AudioTooLongError(
                f"Audio is {declared / rate:.0f} s long; the limit is {max_s:.0f} s."
            )
        # Read at most one sample past the limit, whatever the header says.
        raw = f.read(frames=limit + 1, dtype="float32", always_2d=True)
        subtype = str(f.subtype)
    if len(raw) > limit:
        raise AudioTooLongError(f"Audio exceeds the {max_s:.0f} s limit.")
    mono = raw.mean(axis=1) if channels > 1 else raw[:, 0]
    codec = {"VORBIS": "vorbis", "OPUS": "opus"}.get(subtype, subtype.lower())
    if container == "flac":
        codec = "flac"
    info = AudioInfo(
        container=container,
        codec=codec,
        sample_rate=rate,
        channels=channels,
        duration_s=len(raw) / rate,
        decoder="soundfile",
        bit_depth=_bit_depth(subtype),
        lossless=codec.startswith("pcm") or codec in ("flac", "float", "double"),
    )
    return resample(mono, rate), info


def _channels_of(ctx: Any) -> int:
    layout = getattr(ctx, "layout", None)
    n = getattr(layout, "nb_channels", None) if layout is not None else None
    return int(n or getattr(ctx, "channels", 0) or 0)


def _decode_av(
    data: bytes, container: str, max_s: float, max_channels: int
) -> tuple[np.ndarray, AudioInfo]:
    import av

    try:
        box: Any = av.open(
            io.BytesIO(data), format=AV_DEMUXERS.get(container), metadata_errors="ignore"
        )
    except av.FFmpegError as exc:
        raise InvalidAudioError(f"Could not open the {FORMAT_NAMES[container]} file.") from exc
    with box:
        streams = [s for s in box.streams if s.type == "audio"]
        if not streams:
            raise InvalidAudioError("The file contains no audio stream.")
        stream: Any = streams[0]
        ctx: Any = stream.codec_context
        rate = int(ctx.sample_rate or 0)
        channels = _channels_of(ctx)
        if not 1000 <= rate <= 384_000:
            raise InvalidAudioError(f"Unsupported sample rate {rate} Hz.")
        if channels > max_channels:
            raise InvalidAudioError(f"{channels} channels; at most {max_channels} are supported.")
        if stream.duration is not None and stream.time_base is not None:
            declared = float(stream.duration * stream.time_base)
            if declared > max_s * 1.01:
                raise AudioTooLongError(
                    f"Audio is {declared:.0f} s long; the limit is {max_s:.0f} s."
                )
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        limit_out = int(max_s * SAMPLE_RATE) + 1
        chunks: list[np.ndarray] = []
        total_in = total_out = 0
        try:
            for frame in box.decode(stream):
                total_in += int(frame.samples)
                for out in resampler.resample(frame):
                    arr = out.to_ndarray().reshape(-1)
                    total_out += len(arr)
                    chunks.append(arr)
                if total_out > limit_out or total_in > max_s * rate + rate:
                    raise AudioTooLongError(f"Audio exceeds the {max_s:.0f} s limit.")
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        except av.FFmpegError as exc:
            if not chunks:
                raise InvalidAudioError("The audio stream could not be decoded.") from exc
            logger.info("decoding stopped early: %s", exc)
        codec = str(ctx.name or "unknown")
        bitrate = int(stream.bit_rate or box.bit_rate or 0) or None
        bits = None
        fmt_bits = getattr(getattr(ctx, "format", None), "bits", None)
        if fmt_bits and (codec.startswith("pcm") or codec in ("flac", "alac")):
            bits = int(fmt_bits)
    samples = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    info = AudioInfo(
        container=container,
        codec=codec,
        sample_rate=rate,
        channels=channels or 1,
        duration_s=total_in / rate if rate else 0.0,
        decoder="pyav",
        bit_depth=bits,
        bitrate=bitrate,
        lossless=any(codec.startswith(c) for c in LOSSLESS_CODECS),
    )
    return samples, info


def read_tags(data: bytes, container: str) -> dict[str, str]:
    """Container and stream metadata as reported by FFmpeg (lower-cased keys)."""
    try:
        import av
    except ImportError:  # pragma: no cover - av is part of the audio extra
        return {}
    tags: dict[str, str] = {}
    try:
        with av.open(
            io.BytesIO(data), format=AV_DEMUXERS.get(container), metadata_errors="ignore"
        ) as box:
            for key, value in (box.metadata or {}).items():
                tags[str(key).lower()] = str(value)[:500]
            for stream in box.streams:
                if stream.type == "audio":
                    for key, value in (stream.metadata or {}).items():
                        tags.setdefault(str(key).lower(), str(value)[:500])
                    break
    except Exception as exc:
        logger.info("could not read tags: %s", exc)
    return tags


def decode_audio(
    data: bytes,
    max_bytes: int = 50 * 1024 * 1024,
    max_duration_s: float = 600.0,
    max_channels: int = 8,
) -> DecodedAudio:
    """Decode an audio file to 16 kHz mono, enforcing size and duration limits."""
    if len(data) > max_bytes:
        raise FileTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    if not data:
        raise InvalidAudioError("The file is empty.")
    container = sniff_format(data)
    if container is None:
        raise UnsupportedFormatError(
            "Not a supported audio file (WAV, FLAC, OGG, AIFF, MP3, AAC, M4A, WebM, AMR, WMA)."
        )
    samples: np.ndarray | None = None
    info: AudioInfo | None = None
    if container in SOUNDFILE_FORMATS:
        try:
            samples, info = _decode_soundfile(data, container, max_duration_s, max_channels)
        except AnalysisError:
            raise
        except Exception as exc:
            logger.info("libsndfile could not decode the file (%s); trying FFmpeg", exc)
    if samples is None or info is None:
        samples, info = _decode_av(data, container, max_duration_s, max_channels)
    if not np.isfinite(samples).all():
        samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    info.tags = read_tags(data, container)
    return DecodedAudio(
        samples=np.clip(samples, -1.0, 1.0).astype(np.float32),
        info=info,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )
