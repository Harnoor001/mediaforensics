"""Public result types returned by the analyzer, CLI and REST API."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    AI_GENERATED = "ai_generated"
    AI_EDITED = "ai_edited"
    LIKELY_AI_GENERATED = "likely_ai_generated"
    LIKELY_AI_EDITED = "likely_ai_edited"
    INCONCLUSIVE = "inconclusive"
    NO_AI_INDICATORS = "no_ai_indicators"


VERDICT_LABELS: dict[Verdict, str] = {
    Verdict.AI_GENERATED: "AI-generated (declared in provenance)",
    Verdict.AI_EDITED: "AI-edited (declared in provenance)",
    Verdict.LIKELY_AI_GENERATED: "Likely AI-generated",
    Verdict.LIKELY_AI_EDITED: "Likely AI-edited",
    Verdict.INCONCLUSIVE: "Inconclusive",
    Verdict.NO_AI_INDICATORS: "No AI indicators found",
}

MediaType = Literal["image", "video", "audio"]
# "container", "video" and "audio" are for evidence from video and audio files
# (container metadata, frame or track analysis).
Source = Literal[
    "model", "c2pa", "xmp", "exif", "png", "jpeg", "file", "container", "video", "audio"
]
Direction = Literal["ai", "authentic", "neutral"]
Strength = Literal["strong", "moderate", "weak", "info"]


class Evidence(BaseModel):
    """One observation that supports, weakens or merely describes a verdict."""

    source: Source
    code: str = Field(description="Stable machine-readable identifier, e.g. 'png.sd_parameters'.")
    title: str
    detail: str
    direction: Direction
    strength: Strength


class MediaFile(BaseModel):
    """File facts shared by every media type."""

    filename: str
    size_bytes: int
    sha256: str
    format: str
    mime_type: str


class FileInfo(MediaFile):
    """An image file."""

    width: int
    height: int
    mode: str
    frames: int = 1


class ModelScore(BaseModel):
    name: str
    version: str
    backbone: str
    runtime: str
    probability_ai: float = Field(ge=0.0, le=1.0, description="Calibrated probability.")
    logit: float
    threshold: float
    band_low: float
    band_high: float
    crops: int = Field(description="Number of 224 px crops or patches scored.")
    patch_probabilities: list[float] | None = Field(
        default=None, description="Edit detector only: score of each native-resolution patch."
    )


class FaceSwapResult(BaseModel):
    """One face in a photo, scored by the face-swap detector (information only)."""

    box: tuple[int, int, int, int] = Field(description="x, y, width, height in image pixels.")
    probability_face_swap: float = Field(
        ge=0.0, le=1.0, description="Face-swap detector's P(swapped) for this face (uncalibrated)."
    )
    thumbnail_jpeg: str | None = Field(default=None, description="Data URI of the face crop.")


class BaseAnalysis(BaseModel):
    """Fields every analysis result has, whatever the media type.

    Video and audio results subclass this (see :mod:`mediaforensics.plugins`)
    and add their own file details, detector scores and timelines.
    """

    id: str
    created_utc: datetime
    tool_version: str
    media_type: MediaType
    file: MediaFile
    verdict: Verdict
    verdict_label: str
    score: float = Field(ge=0.0, le=1.0, description="Overall calibrated score for 'AI'.")
    summary: str
    evidence: list[Evidence]
    timings_ms: dict[str, float] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class AnalysisResult(BaseAnalysis):
    """Result for a still image."""

    media_type: Literal["image"] = "image"
    file: FileInfo
    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "The higher of the two detectors' calibrated probabilities (AI-generated content, "
            "AI-rendered pixels) after file evidence has shifted them. A signed or embedded "
            "declaration of AI use sets it to at least 0.99. Read it together with the verdict: "
            "scores between a detector's bands mean 'inconclusive', not 'partly AI'."
        ),
    )
    model: ModelScore | None = Field(description="Content detector (whole image at 224 px).")
    edit_model: ModelScore | None = Field(
        default=None, description="Pixel-level edit detector (native-resolution patches)."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    heatmap_png: str | None = Field(
        default=None, description="Data URI of the content detector's relevance overlay."
    )
    edit_heatmap_png: str | None = Field(
        default=None, description="Data URI of the edit detector's patch-score overlay."
    )
    faces: list[FaceSwapResult] = Field(
        default_factory=list,
        description=(
            "Faces found in the photo (up to 8, largest first) with the face-swap detector's "
            "score. Information only: it does not change the verdict. Empty when no face was "
            "found or the face-swap detector is not installed."
        ),
    )
