"""Runtime settings, read from ``MF_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# Image detector v1.4: the CLIP probe fused with fine-tuned Community Forensics.
DEFAULT_WEIGHTS_DIR = PACKAGE_DIR / "weights" / "clip-commfor-image-v1"
# The CLIP probe on its own (v1.1): the video baseline and the starting point for training.
CLIP_PROBE_WEIGHTS_DIR = PACKAGE_DIR / "weights" / "clip-l14-probe-v1"
DEFAULT_EDIT_WEIGHTS_DIR = PACKAGE_DIR / "weights" / "clip-l14-edit-v1"
# Face-swap ResNet. Its weights (~171 MB) are not committed: put the
# exported folder here or point MF_FACESWAP_WEIGHTS_DIR at it (see docs/MODEL_CARD_FACESWAP.md).
DEFAULT_FACESWAP_WEIGHTS_DIR = PACKAGE_DIR / "weights" / "faceswap-ffpp-r101-v4"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _default_data_dir() -> Path:
    return Path.home() / ".cache" / "mediaforensics"


@dataclass(frozen=True)
class Settings:
    """Application settings.

    Every field can be overridden with an environment variable of the same name,
    upper-cased and prefixed with ``MF_`` (for example ``MF_MAX_UPLOAD_MB=50``).
    """

    weights_dir: Path = DEFAULT_WEIGHTS_DIR
    edit_weights_dir: Path = DEFAULT_EDIT_WEIGHTS_DIR
    # The pixel-level edit detector runs when its weights exist and this is true.
    edit_detector: bool = True
    faceswap_weights_dir: Path = DEFAULT_FACESWAP_WEIGHTS_DIR
    # Whether the face-swap score (photos and video) feeds the verdict. The default is the
    # verdict gate's result (docs/evaluation/merge/gate.md); the score is shown either way.
    faceswap_in_verdict: bool = False
    device: str = "auto"
    runtime: str = "auto"
    max_upload_mb: int = 25
    max_pixels: int = 90_000_000
    max_crops: int = 3
    num_threads: int = 0
    # Crops per CLIP forward pass. Smaller needs less memory; scores do not change.
    batch_size: int = 16
    load_model: bool = True
    result_cache_size: int = 200
    data_dir: Path = field(default_factory=_default_data_dir)

    @property
    def clip_probe_dir(self) -> Path:
        """Weights for code that uses the CLIP probe without the fusion."""
        fused = (self.weights_dir / "fusion.json").is_file()
        return CLIP_PROBE_WEIGHTS_DIR if fused else self.weights_dir

    @classmethod
    def from_env(cls) -> Settings:
        base = cls()
        weights = os.environ.get("MF_WEIGHTS_DIR")
        edit_weights = os.environ.get("MF_EDIT_WEIGHTS_DIR")
        faceswap_weights = os.environ.get("MF_FACESWAP_WEIGHTS_DIR")
        data = os.environ.get("MF_DATA_DIR")
        return cls(
            weights_dir=Path(weights) if weights else base.weights_dir,
            edit_weights_dir=Path(edit_weights) if edit_weights else base.edit_weights_dir,
            edit_detector=_env_bool("MF_EDIT_DETECTOR", base.edit_detector),
            faceswap_weights_dir=(
                Path(faceswap_weights) if faceswap_weights else base.faceswap_weights_dir
            ),
            faceswap_in_verdict=_env_bool("MF_FACESWAP_IN_VERDICT", base.faceswap_in_verdict),
            device=os.environ.get("MF_DEVICE", base.device),
            runtime=os.environ.get("MF_RUNTIME", base.runtime),
            max_upload_mb=_env_int("MF_MAX_UPLOAD_MB", base.max_upload_mb),
            max_pixels=_env_int("MF_MAX_PIXELS", base.max_pixels),
            max_crops=_env_int("MF_MAX_CROPS", base.max_crops),
            num_threads=_env_int("MF_NUM_THREADS", base.num_threads),
            batch_size=_env_int("MF_BATCH_SIZE", base.batch_size),
            load_model=_env_bool("MF_LOAD_MODEL", base.load_model),
            result_cache_size=_env_int("MF_RESULT_CACHE_SIZE", base.result_cache_size),
            data_dir=Path(data) if data else base.data_dir,
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
