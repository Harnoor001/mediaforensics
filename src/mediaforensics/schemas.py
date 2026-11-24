"""Report types shared by the pipeline, CLI and API.

Field names and enum values are part of the public API contract: add fields freely,
but do not rename or remove them without bumping the API version.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Verdict(StrEnum):
    # Provenance data (C2PA, IPTC, generator metadata) says the file was made with AI.
    DECLARED_AI_GENERATED = "declared_ai_generated"
    LIKELY_AI_GENERATED = "likely_ai_generated"
    INCONCLUSIVE = "inconclusive"
    # Deliberately not "authentic": a detector can fail to find traces, it cannot prove absence.
    NO_AI_INDICATORS = "no_ai_indicators"


class Signal(StrEnum):
    AI = "ai"  # points towards AI generation
    EDITED = "edited"  # points towards editing, not necessarily AI
    CAPTURE = "capture"  # points towards a camera capture (all such claims are forgeable)
    INFO = "info"  # context only


Strength = Literal["strong", "moderate", "weak", "info"]
Layer = Literal["provenance", "metadata", "model"]


class Evidence(BaseModel):
    layer: Layer
    code: str = Field(description="Stable machine-readable identifier, e.g. 'png.sd_parameters'.")
    signal: Signal
    strength: Strength
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class C2PAStatus(BaseModel):
    present: bool = False
    verified: bool | None = Field(
        None, description="None if the c2pa library is not installed or reading failed."
    )
    claim_generator: str | None = None
    digital_source_types: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)


class MetadataReport(BaseModel):
    format: str | None
    width: int
    height: int
    mode: str
    exif: dict[str, str] = Field(default_factory=dict)
    text_chunk_keys: list[str] = Field(default_factory=list)
    xmp_present: bool = False
    iptc_digital_source_types: list[str] = Field(default_factory=list)
    c2pa: C2PAStatus = Field(default_factory=C2PAStatus)
    jpeg_quality_estimate: int | None = None
    jpeg_standard_tables: bool | None = None
    evidence: list[Evidence] = Field(default_factory=list)


class ModelResult(BaseModel):
    detector: str
    version: str | None = None
    available: bool
    probability_ai: float | None = Field(None, ge=0.0, le=1.0)
    logit: float | None = None
    note: str | None = None


class FileInfo(BaseModel):
    filename: str
    sha256: str
    size_bytes: int


class AnalysisReport(BaseModel):
    report_id: str
    created_at: datetime
    tool_version: str
    media_type: Literal["image"] = "image"
    file: FileInfo
    verdict: Verdict
    score: float | None = Field(
        None, ge=0.0, le=1.0, description="Fused probability that the content is AI-generated."
    )
    summary: str
    evidence: list[Evidence]
    metadata: MetadataReport
    models: list[ModelResult]
    thresholds: dict[str, float]
    timings_ms: dict[str, float]
    limitations: list[str]
