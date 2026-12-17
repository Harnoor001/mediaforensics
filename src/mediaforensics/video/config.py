"""Video settings, read from ``MF_VIDEO_*`` environment variables.

Shared settings (device, runtime, thread count, data directory and the image
probe's weights) come from :class:`mediaforensics.config.Settings`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from mediaforensics.config import PACKAGE_DIR, Settings

# Fused CLIP probe + fine-tuned Community Forensics (v1.3); v1.1 stays in clip-l14-video-v1.
DEFAULT_VIDEO_WEIGHTS = PACKAGE_DIR / "weights" / "clip-commfor-video-v1"
DEFAULT_FACE_WEIGHTS = PACKAGE_DIR / "weights" / "clip-l14-face-v1"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class VideoSettings:
    base: Settings = field(default_factory=Settings)
    video_weights_dir: Path = DEFAULT_VIDEO_WEIGHTS
    face_weights_dir: Path = DEFAULT_FACE_WEIGHTS
    max_upload_mb: int = 200
    max_duration_s: float = 180.0
    # Frames the video probe sees (must match training).
    n_frames: int = 16
    # Extra frames for the timeline on long clips (about one per second).
    timeline_max_frames: int = 48
    decode_max_side: int = 1024
    faces: bool = True
    max_face_tracks: int = 2
    face_crops_per_track: int = 8
    # Whether the soundtrack's audio score feeds the video verdict. The default is the
    # verdict gate's result (docs/evaluation/merge/gate.md); the score is shown either way.
    soundtrack_in_verdict: bool = False
    load_model: bool = True

    @classmethod
    def from_env(cls, base: Settings | None = None) -> VideoSettings:
        default = cls()
        video_w = os.environ.get("MF_VIDEO_WEIGHTS_DIR")
        face_w = os.environ.get("MF_VIDEO_FACE_WEIGHTS_DIR")
        base = base or Settings.from_env()
        return cls(
            base=base,
            video_weights_dir=Path(video_w) if video_w else default.video_weights_dir,
            face_weights_dir=Path(face_w) if face_w else default.face_weights_dir,
            max_upload_mb=_env_int("MF_VIDEO_MAX_UPLOAD_MB", default.max_upload_mb),
            max_duration_s=_env_float("MF_VIDEO_MAX_DURATION_S", default.max_duration_s),
            n_frames=_env_int("MF_VIDEO_FRAMES", default.n_frames),
            timeline_max_frames=_env_int(
                "MF_VIDEO_TIMELINE_MAX_FRAMES", default.timeline_max_frames
            ),
            faces=_env_bool("MF_VIDEO_FACES", default.faces),
            soundtrack_in_verdict=_env_bool(
                "MF_SOUNDTRACK_IN_VERDICT", default.soundtrack_in_verdict
            ),
            load_model=_env_bool("MF_VIDEO_LOAD_MODEL", base.load_model),
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def data_dir(self) -> Path:
        return self.base.data_dir / "video"
