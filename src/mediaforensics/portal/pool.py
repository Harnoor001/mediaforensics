"""Every detector in one small process, for hosts with about 2.7 GB of memory.

The REST API gives each media type its own models, which costs two copies of
CLIP ViT-L/14 and up to two of the speech encoder. :class:`ModelPool` keeps one
CLIP for images and video, loads the speech encoder only for files that have
sound, releases it afterwards, and analyses one file at a time so that memory
peaks never add up. The detectors, and therefore the scores, are the same.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import math
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mediaforensics.config import Settings
from mediaforensics.errors import FileTooLargeError
from mediaforensics.routing import MediaKind, UnsupportedMediaError, analyze_as, route_media

if TYPE_CHECKING:
    from mediaforensics.analyzer import Analyzer
    from mediaforensics.audio.analyzer import AudioAnalyzer
    from mediaforensics.audio.config import AudioSettings
    from mediaforensics.detectors.backbone import ClipBackbone
    from mediaforensics.video.analyzer import VideoAnalyzer
    from mediaforensics.video.config import VideoSettings

logger = logging.getLogger(__name__)
MIB = 1024 * 1024


@dataclass(frozen=True)
class PortalLimits:
    """Upload limits, lower than the REST API's because the host is small and shared."""

    image_mb: float = 20
    video_mb: float = 50
    audio_mb: float = 25
    image_pixels: int = 50_000_000
    video_s: float = 60.0
    audio_s: float = 180.0
    # The host shares its machine: it shows every core but allows about two, and each
    # extra thread or bigger batch costs memory.
    threads: int = 2
    clip_batch: int = 4
    speech_batch: int = 2
    timeline_frames: int = 24

    def max_bytes(self, media: MediaKind) -> int:
        mb = {"image": self.image_mb, "video": self.video_mb, "audio": self.audio_mb}[media]
        return int(mb * MIB)

    def settings(self, base: Settings) -> tuple[Settings, VideoSettings, AudioSettings]:
        """Image, video and audio settings from the environment, with these limits."""
        from mediaforensics.audio.config import AudioSettings
        from mediaforensics.video.config import VideoSettings

        image = replace(
            base,
            max_upload_mb=math.ceil(self.image_mb),
            max_pixels=self.image_pixels,
            num_threads=self.threads,
            batch_size=self.clip_batch,
        )
        video = replace(
            VideoSettings.from_env(image),
            max_upload_mb=math.ceil(self.video_mb),
            max_duration_s=self.video_s,
            timeline_max_frames=self.timeline_frames,
        )
        audio = replace(
            AudioSettings.from_env(),
            max_upload_mb=math.ceil(self.audio_mb),
            max_duration_s=self.audio_s,
            num_threads=self.threads,
            batch_size=self.speech_batch,
        )
        return image, video, audio


@dataclass(frozen=True)
class PoolLoaders:
    """How the pool builds each model (tests pass stubs)."""

    clip: Callable[[], ClipBackbone]
    image: Callable[[ClipBackbone], Analyzer]
    video: Callable[[ClipBackbone, Callable[[], AudioAnalyzer]], VideoAnalyzer]
    speech: Callable[[], AudioAnalyzer]


@dataclass
class PortalAnalysis:
    media: MediaKind
    result: Any
    attachment: Any  # what the PDF report needs besides the result (video: the poster frame)


def default_loaders(limits: PortalLimits) -> PoolLoaders:
    image_settings, video_settings, audio_settings = limits.settings(Settings.from_env())

    def clip() -> ClipBackbone:
        from mediaforensics.detectors.backbone import ClipBackbone
        from mediaforensics.detectors.probe import LinearProbe

        cfg = LinearProbe.load(image_settings.weights_dir).config
        return ClipBackbone(
            model_id=cfg.backbone,
            layers=cfg.layers,
            device=image_settings.device,
            num_threads=image_settings.num_threads,
            runtime=image_settings.runtime,
            batch_size=image_settings.batch_size,
        )

    def image(backbone: ClipBackbone) -> Analyzer:
        from mediaforensics.analyzer import Analyzer

        return Analyzer.from_settings(image_settings, backbone=backbone)

    def video(backbone: ClipBackbone, speech: Callable[[], AudioAnalyzer]) -> VideoAnalyzer:
        from mediaforensics.video.analyzer import VideoAnalyzer

        return VideoAnalyzer.from_settings(video_settings, backbone=backbone, audio_analyzer=speech)

    def speech() -> AudioAnalyzer:
        from mediaforensics.audio.analyzer import AudioAnalyzer

        return AudioAnalyzer.from_settings(audio_settings)

    return PoolLoaders(clip=clip, image=image, video=video, speech=speech)


def release_memory() -> None:
    """Return freed memory to the system; glibc otherwise keeps much of it."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):  # musl has no malloc_trim
            logger.debug("malloc_trim is not available")


class ModelPool:
    def __init__(
        self, limits: PortalLimits | None = None, loaders: PoolLoaders | None = None
    ) -> None:
        self.limits = limits or PortalLimits()
        self._load = loaders or default_loaders(self.limits)
        self._lock = threading.Lock()
        self._clip: ClipBackbone | None = None
        self._image: Analyzer | None = None
        self._video: VideoAnalyzer | None = None
        self._speech: AudioAnalyzer | None = None

    @property
    def busy(self) -> bool:
        """Whether a file is being analysed right now (another visitor's, say)."""
        return self._lock.locked()

    @property
    def speech_loaded(self) -> bool:
        return self._speech is not None

    def warm_up(self) -> None:
        """Load CLIP ahead of the first file, and download the speech model."""
        with self._lock:
            try:
                self._get_clip()
                self._get_speech()
            finally:
                self._speech = None
                release_memory()

    def analyze(self, data: bytes, filename: str, explain: bool = False) -> PortalAnalysis:
        """Detect the media type and analyse the file, waiting for any file before it."""
        media = route_media(data, filename)
        if media is None:
            name = Path(filename).name or "This file"
            raise UnsupportedMediaError(f"{name} is not a supported image, video or audio file.")
        limit = self.limits.max_bytes(media)
        if len(data) > limit:
            raise FileTooLargeError(
                f"This {media} file is {len(data) / MIB:.1f} MB; the limit is {limit / MIB:g} MB."
            )
        with self._lock:
            try:
                result, attachment = analyze_as(
                    media, data, filename, self._analyzer(media), explain=explain
                )
            finally:
                self._speech = None
                release_memory()
        return PortalAnalysis(media, result, attachment)

    def _analyzer(self, media: MediaKind) -> Any:
        if media == "audio":
            return self._get_speech()
        backbone = self._get_clip()
        if media == "image":
            if self._image is None:
                self._image = self._load.image(backbone)
            return self._image
        if self._video is None:
            self._video = self._load.video(backbone, self._get_speech)
        return self._video

    def _get_clip(self) -> ClipBackbone:
        if self._clip is None:
            self._clip = self._load.clip()
        return self._clip

    def _get_speech(self) -> AudioAnalyzer:
        if self._speech is None:
            self._speech = self._load.speech()
        return self._speech
