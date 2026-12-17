"""Video re-encoding, for robustness evaluation and test fixtures.

``social_reencode`` approximates what messaging and social apps do to an
upload: cap the frame at 480p-class size, re-encode with H.264 at a constant
rate factor around 30, and drop all metadata.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import av
import numpy as np

from mediaforensics.video.ingest import open_container, sniff_container


def _even(x: float) -> int:
    return max(2, round(x / 2) * 2)


def reencode(
    data: bytes,
    max_side: int = 854,
    crf: int = 30,
    fps: float | None = None,
    max_seconds: float = 30.0,
    codec: str = "libx264",
    short_side: int | None = None,
) -> bytes:
    """Re-encode the first video stream as H.264 MP4 without audio or metadata.

    The frame is capped at ``max_side`` on its long side, or, when
    ``short_side`` is given, at that many pixels on its short side. Frames are
    never upscaled.
    """
    fmt = sniff_container(data[:64])
    if fmt is None:
        raise ValueError("unsupported container")
    out_buf = io.BytesIO()
    with open_container(data, fmt) as src:
        stream = src.streams.video[0]
        stream.thread_type = "AUTO"
        rate = fps or float(stream.average_rate or 25)
        out = av.open(out_buf, "w", format="mp4")
        dst: Any = None
        start: float | None = None
        for index, frame in enumerate(src.decode(stream)):
            t = float(frame.time or 0.0)
            if start is None:
                start = t
            if t - start > max_seconds:
                break
            rotation = round(float(frame.rotation or 0))
            w, h = (frame.height, frame.width) if rotation % 180 else (frame.width, frame.height)
            if short_side is not None:
                scale = min(1.0, short_side / min(w, h))
            else:
                scale = min(1.0, max_side / max(w, h))
            size = (_even(w * scale), _even(h * scale))
            if dst is None:
                dst = out.add_stream(codec, rate=round(rate))
                dst.width, dst.height = size
                dst.pix_fmt = "yuv420p"
                dst.options = {"crf": str(crf), "preset": "veryfast"}
            if rotation:  # rare: go through PIL to apply the display rotation
                img = frame.to_image().rotate(rotation, expand=True).resize(size)
                vf = av.VideoFrame.from_ndarray(np.asarray(img.convert("RGB")), format="rgb24")
            else:  # resize in swscale, much faster than PIL for 1080p input
                vf = frame.reformat(
                    width=size[0], height=size[1], format="yuv420p", interpolation="AREA"
                )
            vf.pts = index
            vf.time_base = Fraction(1, round(rate))
            for packet in dst.encode(vf):
                out.mux(packet)
        if dst is not None:
            for packet in dst.encode():
                out.mux(packet)
        out.close()
    return out_buf.getvalue()


def social_reencode(data: bytes) -> bytes:
    return reencode(data, max_side=854, crf=30)


# Short sides typical of generator output (AIGVDBench: 192-768 px).
MATCHED_SHORT_SIDES = (320, 384, 480, 512, 576, 720)


def matched_reencode(data: bytes, key: str) -> bytes:
    """Re-encode at a generator-like resolution chosen from ``key`` (deterministic).

    Used on real test clips: every real clip in AIGVDBench is 1080p, so this
    checks whether the detector treats "low resolution" as "AI".
    """
    import hashlib

    digest = hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).digest()
    short = MATCHED_SHORT_SIDES[digest[0] % len(MATCHED_SHORT_SIDES)]
    return reencode(data, crf=23, short_side=short, max_seconds=8.0)


def random_video_augment(data: bytes, rng: np.random.Generator, p: float = 0.8) -> bytes:
    """Training augmentation applied to both classes before frames are sampled.

    With probability ``p`` the clip is re-encoded with H.264 at a random short
    side of 240-720 px (never upscaled) and CRF 18-32. Real AIGVDBench clips
    are all 1080p while generated clips are mostly 320-720p, so without this
    a detector could learn resolution and bitrate instead of content.
    """
    if rng.random() >= p:
        return data
    short = int(rng.integers(240, 721))
    crf = int(rng.integers(18, 33))
    return reencode(data, crf=crf, short_side=short, max_seconds=8.0)


PARITY_CODECS = ("libx264", "libx265", "libvpx-vp9")
_PARITY_CODEC_P = (0.6, 0.25, 0.15)
PARITY_SHORT_SIDES = (240, 360, 480, 540, 720, 1080, 1440, 2160)
_PARITY_FPS = (24.0, 25.0, 30.0)


@dataclass(frozen=True)
class ParityPass:
    codec: str
    crf: int
    short_side: int
    fps: float | None
    upscale: bool = True  # False: never enlarge (short_side is then only a cap)


def parity_plan(rng: np.random.Generator, src_short: int) -> list[ParityPass]:
    """Random encode chain for one clip, drawn the same way for both classes.

    Every random draw happens in a fixed order and none depends on the source,
    so a real and an AI clip with the same seed get the same codecs and CRFs.
    Only the short side is capped (at twice the source), so tiny clips are not
    blown up to 4K. Real training clips used to be all YouTube re-encodes
    (low bits per pixel) and AI clips clean generator output; this chain puts
    both classes through clean and heavy encodes alike.
    """
    n = 1 + int(rng.random() < 0.5)
    plan = []
    for _ in range(n):
        codec = PARITY_CODECS[int(rng.choice(len(PARITY_CODECS), p=_PARITY_CODEC_P))]
        crf = int(rng.integers(12, 37))
        target = PARITY_SHORT_SIDES[int(rng.integers(len(PARITY_SHORT_SIDES)))]
        fps = _PARITY_FPS[int(rng.integers(len(_PARITY_FPS)))] if rng.random() < 0.2 else None
        short = max(PARITY_SHORT_SIDES[0], min(target, 2 * src_short))
        plan.append(ParityPass(codec, crf, short, fps))
    return plan


def _encode_options(codec: str, crf: int) -> dict[str, str]:
    if codec == "libvpx-vp9":
        # VP9 CRF scale is 0-63; map 12-36 to roughly the same visual range.
        vp9_crf = str(min(63, int(crf * 1.4)))
        return {"crf": vp9_crf, "b": "0", "deadline": "realtime", "cpu-used": "8"}
    if codec == "libx265":
        return {"crf": str(crf), "preset": "superfast", "x265-params": "log-level=error"}
    return {"crf": str(crf), "preset": "veryfast"}


def _parity_pass(data: bytes, p: ParityPass, max_seconds: float) -> bytes:
    fmt = sniff_container(data[:64])
    if fmt is None:
        raise ValueError("unsupported container")
    out_buf = io.BytesIO()
    with open_container(data, fmt) as src:
        stream = src.streams.video[0]
        stream.thread_type = "AUTO"
        src_rate = float(stream.average_rate or 25)
        rate = p.fps or src_rate
        out = av.open(out_buf, "w", format="mp4" if p.codec != "libvpx-vp9" else "webm")
        dst: Any = None
        start: float | None = None
        n_out = 0
        for frame in src.decode(stream):
            t = float(frame.time or 0.0)
            if start is None:
                start = t
            if t - start > max_seconds:
                break
            # Frame-rate change: drop or repeat frames to follow the output clock.
            n_target = int((t - start) * rate + 1e-6) + 1
            if n_target <= n_out:
                continue
            w, h = frame.width, frame.height
            scale = p.short_side / min(w, h)
            if not p.upscale:
                scale = min(1.0, scale)
            size = (_even(w * scale), _even(h * scale))
            if dst is None:
                dst = out.add_stream(p.codec, rate=Fraction(rate).limit_denominator(1001))
                dst.width, dst.height = size
                dst.pix_fmt = "yuv420p"
                dst.options = _encode_options(p.codec, p.crf)
            vf = frame.reformat(
                width=size[0],
                height=size[1],
                format="yuv420p",
                interpolation="AREA" if scale < 1 else "BICUBIC",
            )
            while n_out < n_target:
                vf.pts = n_out
                vf.time_base = Fraction(1) / Fraction(rate).limit_denominator(1001)
                for packet in dst.encode(vf):
                    out.mux(packet)
                n_out += 1
        if dst is not None:
            for packet in dst.encode():
                out.mux(packet)
        out.close()
    return out_buf.getvalue()


def parity_reencode(data: bytes, plan: list[ParityPass], max_seconds: float = 8.0) -> bytes:
    for p in plan:
        data = _parity_pass(data, p, max_seconds)
    return data


def random_parity_augment(data: bytes, rng: np.random.Generator) -> bytes:
    """Training view ``parity``: always re-encode, with :func:`parity_plan`."""
    fmt = sniff_container(data[:64])
    if fmt is None:
        raise ValueError("unsupported container")
    with open_container(data, fmt) as src:
        s = src.streams.video[0].codec_context
        src_short = min(s.width, s.height)
    return parity_reencode(data, parity_plan(rng, src_short))


def synthetic_clip(
    seconds: float = 2.0,
    fps: int = 24,
    size: tuple[int, int] = (320, 240),
    codec: str = "libx264",
    seed: int = 0,
    tags: dict[str, str] | None = None,
    rotation: int = 0,
    container: str = "mp4",
) -> bytes:
    """A small moving-pattern clip, for tests and demos."""
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    out = av.open(buf, "w", format=container)
    for key, value in (tags or {}).items():
        out.metadata[key] = value
    st: Any = out.add_stream(codec, rate=fps)
    st.width, st.height = size
    st.pix_fmt = "yuv420p"
    if rotation:
        st.set_display_rotation(rotation)
    w, h = size
    base = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    for i in range(int(seconds * fps)):
        arr = np.roll(base, shift=i * 3, axis=1)
        arr[h // 3 : h // 3 + 30, (i * 5) % (w - 30) : (i * 5) % (w - 30) + 30] = 255
        for packet in st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
            out.mux(packet)
    for packet in st.encode():
        out.mux(packet)
    out.close()
    return buf.getvalue()
