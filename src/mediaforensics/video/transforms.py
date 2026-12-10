"""Video re-encoding, for robustness evaluation and test fixtures.

``social_reencode`` approximates what messaging and social apps do to an
upload: cap the frame at 480p-class size, re-encode with H.264 at a constant
rate factor around 30, and drop all metadata.
"""

from __future__ import annotations

import io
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
