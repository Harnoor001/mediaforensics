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

Source = Literal["model", "c2pa", "xmp", "exif", "png", "jpeg", "file"]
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


class FileInfo(BaseModel):
    filename: str
    size_bytes: int
    sha256: str
    format: str
    mime_type: str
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


class AnalysisResult(BaseModel):
    id: str
    created_utc: datetime
    tool_version: str
    file: FileInfo
    verdict: Verdict
    verdict_label: str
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
    summary: str
    model: ModelScore | None = Field(description="Content detector (whole image at 224 px).")
    edit_model: ModelScore | None = Field(
        default=None, description="Pixel-level edit detector (native-resolution patches)."
    )
    evidence: list[Evidence]
    metadata: dict[str, Any] = Field(default_factory=dict)
    heatmap_png: str | None = Field(
        default=None, description="Data URI of the content detector's relevance overlay."
    )
    edit_heatmap_png: str | None = Field(
        default=None, description="Data URI of the edit detector's patch-score overlay."
    )
    timings_ms: dict[str, float] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
