"""Result types for video analysis (subclasses of the shared result types)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from mediaforensics.audio.schemas import AudioModelScore
from mediaforensics.schemas import BaseAnalysis, MediaFile


class VideoFileInfo(MediaFile):
    """A video file: container and first video stream."""

    duration_s: float
    fps: float
    width: int = Field(description="Displayed width (after any rotation).")
    height: int
    frame_count: int = Field(description="Declared or estimated number of frames.")
    codec: str
    codec_long: str
    profile: str | None = None
    pix_fmt: str | None = None
    bit_rate: int | None = None
    rotation: int = 0
    has_audio: bool = False
    audio_codec: str | None = None


class VideoModelScore(BaseModel):
    """One detector's calibrated output for the whole clip."""

    name: str
    version: str
    backbone: str
    runtime: str
    probability_ai: float = Field(ge=0.0, le=1.0, description="Calibrated probability.")
    logit: float
    threshold: float
    band_low: float
    band_high: float
    frames: int = Field(description="Number of frames (or face crops) the score is based on.")
    method: str = Field(description="How frame features were combined into one score.")


class TimelinePoint(BaseModel):
    time_s: float
    probability_ai: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Video detector score of this frame (its share of the clip-level logit, "
            "calibrated). The clip score is the average of these points in log-odds."
        ),
    )
    image_probability_ai: float | None = Field(
        default=None, description="The still-image content detector's score of this frame."
    )


class SuspiciousFrame(BaseModel):
    time_s: float
    probability_ai: float
    thumbnail_jpeg: str = Field(description="Data URI of a small JPEG of the frame.")


class FaceTrack(BaseModel):
    """One person's face followed across the sampled frames."""

    track_id: int
    first_s: float
    last_s: float
    frames: int
    mean_size_px: float = Field(description="Average face box side in the decoded frame.")
    detector_confidence: float
    probability_manipulated: float | None = Field(
        default=None,
        description="Face-manipulation probe (face swap, lip-sync); null when not trained.",
    )
    probability_face_swap: float | None = Field(
        default=None,
        description=(
            "Face-swap detector: mean P(swapped) over the track's scored face crops. "
            "Part of the verdict only when MF_FACESWAP_IN_VERDICT is on; null when the "
            "detector is not installed or failed."
        ),
    )
    thumbnail_jpeg: str | None = None


class VideoAnalysisResult(BaseAnalysis):
    """Result for a video file."""

    media_type: Literal["video"] = "video"
    file: VideoFileInfo
    model: VideoModelScore | None = Field(
        default=None, description="AI-generated video detector (whole clip)."
    )
    frame_baseline: VideoModelScore | None = Field(
        default=None,
        description=(
            "The still-image content detector averaged over the same frames, for comparison. "
            "It does not affect the verdict."
        ),
    )
    face_model: VideoModelScore | None = Field(
        default=None, description="Face-manipulation detector, when faces were found."
    )
    soundtrack: AudioModelScore | None = Field(
        default=None,
        description=(
            "Audio detector on the soundtrack; part of the verdict only when "
            "MF_SOUNDTRACK_IN_VERDICT is on."
        ),
    )
    soundtrack_note: str | None = Field(
        default=None, description="Why the soundtrack was not scored, when it was not."
    )
    timeline: list[TimelinePoint] = Field(default_factory=list)
    suspicious_frames: list[SuspiciousFrame] = Field(default_factory=list)
    faces: list[FaceTrack] = Field(default_factory=list)
    frames_analyzed: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    poster_jpeg: str | None = Field(default=None, description="Data URI of a middle frame.")
