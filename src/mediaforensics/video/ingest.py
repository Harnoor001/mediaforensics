"""Safe video decoding: container sniffing, limits, metadata and frame sampling.

Decoding uses PyAV (BSD-3-Clause), which bundles FFmpeg. FFmpeg can read
hundreds of formats, several of which (playlists, concat lists, image
sequences) can make it open other files. Uploads are therefore sniffed first
and only the matching demuxer for MP4/MOV, Matroska/WebM or AVI is allowed.
Size, duration, resolution and the number of decoded frames are capped before
and during decoding.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from mediaforensics.errors import AnalysisError, FileTooLargeError, UnsupportedFormatError

logger = logging.getLogger(__name__)

ISO_BOX_TYPES = {b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip", b"pnot"}
MOV_DEMUXER = "mov,mp4,m4a,3gp,3g2,mj2"


class InvalidVideoError(AnalysisError):
    status_code = 400


class VideoTooLongError(AnalysisError):
    status_code = 413


@dataclass(frozen=True)
class VideoLimits:
    max_bytes: int = 200 * 1024 * 1024
    max_duration_s: float = 180.0
    max_pixels: int = 8192 * 4320
    # Upper bound on frames decoded for one analysis (seeking normally keeps
    # this far lower); stops pathological files with tiny frame durations.
    max_decoded_frames: int = 6000


@dataclass(frozen=True)
class ContainerFormat:
    demuxer: str
    label: str  # mp4, mov, 3gp, webm, mkv, avi
    mime_type: str


def sniff_container(head: bytes) -> ContainerFormat | None:
    """Identify an allowed container from the first bytes, or None."""
    if len(head) >= 12 and head[4:8] in ISO_BOX_TYPES:
        brand = head[8:12] if head[4:8] == b"ftyp" else b""
        if brand == b"qt  ":
            return ContainerFormat(MOV_DEMUXER, "mov", "video/quicktime")
        if brand.startswith(b"3g"):
            return ContainerFormat(MOV_DEMUXER, "3gp", "video/3gpp")
        return ContainerFormat(MOV_DEMUXER, "mp4", "video/mp4")
    if head[:4] == b"\x1a\x45\xdf\xa3":
        if b"webm" in head[:64]:
            return ContainerFormat("matroska,webm", "webm", "video/webm")
        return ContainerFormat("matroska,webm", "mkv", "video/x-matroska")
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return ContainerFormat("avi", "avi", "video/x-msvideo")
    return None


@dataclass
class VideoProbe:
    """Container and stream facts read without decoding pixels."""

    container: ContainerFormat
    duration_s: float
    fps: float
    frame_count: int  # declared or estimated
    width: int  # as displayed (after rotation)
    height: int
    coded_width: int
    coded_height: int
    rotation: int
    codec: str
    codec_long: str
    profile: str | None
    pix_fmt: str | None
    bit_rate: int | None
    has_audio: bool
    audio_codec: str | None
    format_tags: dict[str, str] = field(default_factory=dict)
    video_tags: dict[str, str] = field(default_factory=dict)
    audio_tags: dict[str, str] = field(default_factory=dict)


@dataclass
class SampledFrame:
    index: int  # position among the sampled frames
    time_s: float
    image: Image.Image  # RGB, display orientation, long side capped


@dataclass
class LoadedVideo:
    raw: bytes
    filename: str
    sha256: str
    probe: VideoProbe


def _tags(meta: Any) -> dict[str, str]:
    try:
        return {str(k): str(v)[:500] for k, v in dict(meta).items()}
    except Exception:  # pragma: no cover - defensive
        return {}


def _rate(stream: Any) -> float:
    for attr in ("average_rate", "guessed_rate", "base_rate"):
        value = getattr(stream, attr, None)
        if value:
            try:
                rate = float(value)
            except (TypeError, ZeroDivisionError):
                continue
            if 0 < rate < 1000:
                return rate
    return 0.0


def _first_frame_rotation(container: Any, stream: Any) -> int:
    """Display rotation in degrees counter-clockwise.

    PyAV exposes the display matrix on decoded frames, so the first frame is
    decoded once. Old files that only carry a ``rotate`` tag are handled too.
    """
    try:
        for frame in container.decode(stream):
            rotation = round(float(frame.rotation or 0))
            if rotation:
                return rotation % 360
            break
    except Exception:
        pass
    tag = _tags(stream.metadata).get("rotate")
    if tag:
        try:
            return -int(tag) % 360
        except ValueError:
            return 0
    return 0


def open_container(data: bytes, fmt: ContainerFormat) -> Any:
    import av

    return av.open(
        io.BytesIO(data),
        mode="r",
        format=fmt.demuxer,
        metadata_errors="replace",
        options={"probesize": str(20 * 1024 * 1024), "analyzeduration": str(20_000_000)},
    )


def probe_container(container: Any, fmt: ContainerFormat) -> VideoProbe:
    if not container.streams.video:
        raise InvalidVideoError("The file contains no video stream.")
    stream = container.streams.video[0]
    ctx = stream.codec_context
    fps = _rate(stream)
    duration = 0.0
    if stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
    if duration <= 0 and container.duration:
        duration = container.duration / 1_000_000
    frames = int(stream.frames or 0)
    if duration <= 0 and frames and fps:
        duration = frames / fps
    if not frames and duration and fps:
        frames = round(duration * fps)
    rotation = _first_frame_rotation(container, stream)
    width, height = int(ctx.width or stream.width or 0), int(ctx.height or stream.height or 0)
    disp_w, disp_h = (height, width) if abs(rotation) % 180 == 90 else (width, height)
    audio = container.streams.audio[0] if container.streams.audio else None
    return VideoProbe(
        container=fmt,
        duration_s=round(duration, 3),
        fps=round(fps, 3),
        frame_count=frames,
        width=disp_w,
        height=disp_h,
        coded_width=width,
        coded_height=height,
        rotation=rotation,
        codec=str(ctx.name),
        codec_long=str(getattr(ctx.codec, "long_name", ctx.name)),
        profile=str(ctx.profile) if ctx.profile else None,
        pix_fmt=str(ctx.pix_fmt) if ctx.pix_fmt else None,
        bit_rate=int(stream.bit_rate or container.bit_rate or 0) or None,
        has_audio=audio is not None,
        audio_codec=str(audio.codec_context.name) if audio is not None else None,
        format_tags=_tags(container.metadata),
        video_tags=_tags(stream.metadata),
        audio_tags=_tags(audio.metadata) if audio is not None else {},
    )


def load_video(data: bytes, filename: str, limits: VideoLimits | None = None) -> LoadedVideo:
    """Validate an upload and read its container facts (no pixels decoded yet)."""
    limits = limits or VideoLimits()
    if len(data) > limits.max_bytes:
        raise FileTooLargeError(f"File exceeds the {limits.max_bytes // (1024 * 1024)} MB limit.")
    if not data:
        raise InvalidVideoError("The file is empty.")
    fmt = sniff_container(data[:64])
    if fmt is None:
        raise UnsupportedFormatError("Unsupported video format. Upload MP4, MOV, WebM, MKV or AVI.")
    try:
        with open_container(data, fmt) as container:
            probe = probe_container(container, fmt)
    except AnalysisError:
        raise
    except Exception as exc:
        raise InvalidVideoError(f"Could not read the video container: {exc}") from exc
    if probe.width <= 0 or probe.height <= 0:
        raise InvalidVideoError("The video stream has no frame size.")
    if probe.width * probe.height > limits.max_pixels:
        raise FileTooLargeError(
            f"Frames of {probe.width}x{probe.height} exceed the {limits.max_pixels:,} pixel limit."
        )
    if probe.duration_s > limits.max_duration_s:
        raise VideoTooLongError(
            f"The video is {probe.duration_s:.0f} s long; the limit is "
            f"{limits.max_duration_s:.0f} s. Trim it and upload the part to check."
        )
    return LoadedVideo(
        raw=data, filename=filename, sha256=hashlib.sha256(data).hexdigest(), probe=probe
    )


def sample_times(duration_s: float, n: int) -> list[float]:
    """Centres of ``n`` equal segments, so the first and last frames (often fades) are skipped."""
    if n <= 0:
        return []
    if duration_s <= 0:
        return [0.0] * n
    return [(i + 0.5) * duration_s / n for i in range(n)]


def _to_image(frame: Any, fallback_rotation: int, max_side: int) -> Image.Image:
    w, h = int(frame.width), int(frame.height)
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        rgb = frame.reformat(
            width=max(2, round(w * scale)), height=max(2, round(h * scale)), format="rgb24"
        )
    else:
        rgb = frame.reformat(format="rgb24")
    img: Image.Image = rgb.to_image()
    try:
        rotation = round(float(frame.rotation or 0)) or fallback_rotation
    except Exception:
        rotation = fallback_rotation
    if rotation % 360:
        img = img.rotate(rotation, expand=True)
    return img


def decode_frames(
    loaded: LoadedVideo,
    times: list[float],
    max_side: int = 1024,
    limits: VideoLimits | None = None,
) -> list[SampledFrame]:
    """Decode the frames nearest to ``times`` (seconds), in order.

    Seeks to the keyframe before each target unless the target is close
    enough to keep decoding forward. Falls back to sequential decoding when a
    stream cannot seek. Missing frames at the end (short or damaged files) are
    filled with the last decoded frame so callers always get ``len(times)``
    frames, or an error if none decoded.
    """
    limits = limits or VideoLimits()
    probe = loaded.probe
    targets = sorted(times)
    frame_period = 1.0 / probe.fps if probe.fps else 0.04
    seek_gap = 2.0
    out: list[SampledFrame] = []
    decoded = 0
    try:
        with open_container(loaded.raw, probe.container) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            time_base = float(stream.time_base) if stream.time_base else 1e-6
            start = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
            current: float | None = None
            frames_iter: Any = None
            last_frame: Any = None
            for idx, target in enumerate(targets):
                absolute = start + target
                if frames_iter is None or current is None or absolute - current > seek_gap:
                    try:
                        container.seek(
                            int(max(0.0, absolute - 0.05) / time_base),
                            stream=stream,
                            backward=True,
                            any_frame=False,
                        )
                    except Exception:  # unseekable: decode from where we are
                        if frames_iter is None:
                            container.seek(0)
                    frames_iter = container.decode(stream)
                    current = None
                chosen = None
                for frame in frames_iter:
                    decoded += 1
                    if decoded > limits.max_decoded_frames:
                        raise InvalidVideoError("The video needs too many frames decoded.")
                    t = float(frame.time) if frame.time is not None else (current or 0.0)
                    current = t
                    last_frame = frame
                    if t + frame_period / 2 >= absolute:
                        chosen = frame
                        break
                if chosen is None:
                    if last_frame is None:
                        break
                    chosen = last_frame
                    frames_iter = iter(())  # stream exhausted
                out.append(
                    SampledFrame(
                        index=idx,
                        time_s=round(max(0.0, (current or absolute) - start), 3),
                        image=_to_image(chosen, probe.rotation, max_side),
                    )
                )
    except AnalysisError:
        raise
    except Exception as exc:
        if not out:
            raise InvalidVideoError(f"Could not decode the video: {exc}") from exc
        logger.info("decoding stopped early for %s: %s", loaded.filename, exc)
    if not out:
        raise InvalidVideoError("No frames could be decoded.")
    while len(out) < len(targets):
        last = out[-1]
        out.append(SampledFrame(index=len(out), time_s=last.time_s, image=last.image))
    return out


def letterbox_box(frames: list[Image.Image], threshold: float = 18.0) -> tuple[int, int, int, int]:
    """Crop box that removes black bars common to all sampled frames.

    Letterboxing (a 4:3 film inside a 16:9 frame, a vertical phone clip padded
    to landscape) says nothing about AI generation but differs between
    datasets, so it is removed before the frames reach the detector.
    """
    if not frames:
        return (0, 0, 0, 0)
    w, h = frames[0].size
    small = [np.asarray(f.convert("L").resize((max(1, w // 4), max(1, h // 4)))) for f in frames]
    stack = np.max(np.stack([s.astype(np.float32) for s in small]), axis=0)
    rows = np.where(stack.mean(axis=1) > threshold)[0]
    cols = np.where(stack.mean(axis=0) > threshold)[0]
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, w, h)
    sy, sx = h / stack.shape[0], w / stack.shape[1]
    box = (
        math.floor(cols[0] * sx),
        math.floor(rows[0] * sy),
        math.ceil((cols[-1] + 1) * sx),
        math.ceil((rows[-1] + 1) * sy),
    )
    # Only trim clear bars; keep the frame if the content area would be tiny.
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw < 0.4 * w or bh < 0.4 * h or (bw > 0.97 * w and bh > 0.97 * h):
        return (0, 0, w, h)
    return box
