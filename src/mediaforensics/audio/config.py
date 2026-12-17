"""Settings for the audio detector, read from ``MF_AUDIO_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from mediaforensics.config import PACKAGE_DIR, Settings

DEFAULT_AUDIO_WEIGHTS = PACKAGE_DIR / "weights" / "xlsr300m-speech-probe-v1"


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


def _default_cache() -> Path:
    return Settings.from_env().data_dir / "audio"


@dataclass(frozen=True)
class AudioSettings:
    """Audio detector settings.

    Every field can be overridden with ``MF_AUDIO_<FIELD>`` (for example
    ``MF_AUDIO_MAX_DURATION_S=300``). ``data_dir`` defaults to
    ``$MF_DATA_DIR/audio``.
    """

    weights_dir: Path = DEFAULT_AUDIO_WEIGHTS
    max_upload_mb: int = 50
    max_duration_s: float = 600.0
    # Clips shorter than this after trimming silence are rejected.
    min_duration_s: float = 0.5
    max_channels: int = 8
    # Long files are scored on at most this many evenly spaced windows.
    max_windows: int = 150
    runtime: str = "auto"
    device: str = "auto"
    num_threads: int = 0
    # Windows per encoder forward pass. Smaller needs less memory; scores do not change.
    batch_size: int = 8
    load_model: bool = True
    data_dir: Path = field(default_factory=_default_cache)

    @classmethod
    def from_env(cls) -> AudioSettings:
        base = cls()
        weights = os.environ.get("MF_AUDIO_WEIGHTS_DIR")
        data = os.environ.get("MF_AUDIO_DATA_DIR")
        return cls(
            weights_dir=Path(weights) if weights else base.weights_dir,
            max_upload_mb=_env_int("MF_AUDIO_MAX_UPLOAD_MB", base.max_upload_mb),
            max_duration_s=_env_float("MF_AUDIO_MAX_DURATION_S", base.max_duration_s),
            min_duration_s=_env_float("MF_AUDIO_MIN_DURATION_S", base.min_duration_s),
            max_channels=_env_int("MF_AUDIO_MAX_CHANNELS", base.max_channels),
            max_windows=_env_int("MF_AUDIO_MAX_WINDOWS", base.max_windows),
            runtime=os.environ.get("MF_AUDIO_RUNTIME", os.environ.get("MF_RUNTIME", base.runtime)),
            device=os.environ.get("MF_AUDIO_DEVICE", os.environ.get("MF_DEVICE", base.device)),
            num_threads=_env_int("MF_AUDIO_NUM_THREADS", base.num_threads),
            batch_size=_env_int("MF_AUDIO_BATCH_SIZE", base.batch_size),
            load_model=_env_bool("MF_AUDIO_LOAD_MODEL", base.load_model),
            data_dir=Path(data) if data else base.data_dir,
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
