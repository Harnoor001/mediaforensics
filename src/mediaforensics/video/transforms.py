"""Video re-encoding, for robustness evaluation and test fixtures.

``social_reencode`` approximates what messaging and social apps do to an
upload: cap the frame at 480p-class size, re-encode with H.264 at a constant
rate factor around 30, and drop all metadata.
"""

from __future__ import annotations

import io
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
) -> bytes:
    """Re-encode the first video stream as H.264 MP4 without audio or metadata."""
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
        for frame in src.decode(stream):
            t = float(frame.time or 0.0)
            if start is None:
                start = t
            if t - start > max_seconds:
                break
            img = frame.to_image()
            rotation = round(float(frame.rotation or 0))
            if rotation:
                img = img.rotate(rotation, expand=True)
            w, h = img.size
            scale = min(1.0, max_side / max(w, h))
            size = (_even(w * scale), _even(h * scale))
            if dst is None:
                dst = out.add_stream(codec, rate=round(rate))
                dst.width, dst.height = size
                dst.pix_fmt = "yuv420p"
                dst.options = {"crf": str(crf), "preset": "veryfast"}
            if img.size != size:
                img = img.resize(size)
            vf = av.VideoFrame.from_ndarray(np.asarray(img.convert("RGB")), format="rgb24")
            for packet in dst.encode(vf):
                out.mux(packet)
        if dst is not None:
            for packet in dst.encode():
                out.mux(packet)
        out.close()
    return out_buf.getvalue()


def social_reencode(data: bytes) -> bytes:
    return reencode(data, max_side=854, crf=30)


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
