"""Result types for audio analysis (subclasses of the shared base types)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from mediaforensics.schemas import BaseAnalysis, MediaFile


class AudioFileInfo(MediaFile):
    """An audio file, as decoded."""

    duration_s: float = Field(description="Decoded duration of the whole file.")
    sample_rate: int = Field(description="Native sample rate of the stream, in Hz.")
    channels: int
    codec: str
    container: str
    bit_depth: int | None = None
    bitrate: int | None = Field(default=None, description="Bits per second, if known.")
    lossless: bool = False


class WindowScore(BaseModel):
    """Detector score for one window of the timeline."""

    start_s: float
    end_s: float
    probability_ai: float = Field(ge=0.0, le=1.0)
    logit: float = Field(description="Calibrated log-odds of the window.")
    speech_ratio: float = Field(ge=0.0, le=1.0, description="Share of frames with speech energy.")
    used: bool = Field(description="Counted in the clip score (False for near-silent windows).")


class AudioModelScore(BaseModel):
    name: str
    version: str
    backbone: str
    runtime: str
    probability_ai: float = Field(
        ge=0.0, le=1.0, description="Calibrated probability that the speech is synthetic."
    )
    logit: float = Field(description="Calibrated clip log-odds: mean of the used windows.")
    threshold: float
    band_low: float
    band_high: float
    windows: int = Field(description="Number of 4 s windows scored.")
    windows_used: int
    max_window_probability: float = Field(ge=0.0, le=1.0)
    analysed_s: float = Field(description="Seconds of audio after trimming silence.")
    trimmed_lead_s: float
    trimmed_trail_s: float


class AudioAnalysisResult(BaseAnalysis):
    """Result for an audio file (or a video's soundtrack)."""

    media_type: Literal["audio"] = "audio"
    file: AudioFileInfo
    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Calibrated probability that the speech is synthetic or voice-cloned, after file "
            "evidence has shifted it. A signed or embedded declaration of AI generation sets it "
            "to at least 0.99. Scores between the bands mean 'inconclusive', not 'partly AI'."
        ),
    )
    model: AudioModelScore | None
    timeline: list[WindowScore] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
