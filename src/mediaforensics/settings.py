"""Runtime configuration, read from environment variables (prefix ``MF_``) or ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LicensePolicy = Literal["research", "commercial"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MF_", env_file=".env", extra="ignore")

    image_head_path: Path = Path("models/image_head.npz")
    clip_model_id: str = "openai/clip-vit-large-patch14"
    device: str = "auto"
    crops: Literal[1, 5] = 1

    license_policy: LicensePolicy = "research"
    datasets_registry: Path = Path("configs/datasets.yaml")

    # Fallback decision thresholds on the fused probability. A trained head ships its own
    # thresholds (chosen on validation data at a fixed false-positive rate), which win.
    ai_threshold: float = Field(0.80, ge=0.0, le=1.0)
    real_threshold: float = Field(0.20, ge=0.0, le=1.0)

    max_upload_mb: int = Field(25, gt=0)
    max_image_pixels: int = Field(80_000_000, gt=0)

    # Comma-separated in the environment: MF_API_KEYS=key1,key2
    api_keys: str = ""

    @field_validator("real_threshold")
    @classmethod
    def _thresholds_ordered(cls, v: float, info: ValidationInfo) -> float:
        ai = info.data.get("ai_threshold", 0.8)
        if v >= ai:
            raise ValueError("real_threshold must be lower than ai_threshold")
        return v

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
