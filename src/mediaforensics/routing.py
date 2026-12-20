"""One front door for any media file: pick the analyzer by what the bytes are.

The decision is made from the content. The file extension only breaks a tie
(a container that holds neither a video nor an audio stream we can find).
"""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mediaforensics.errors import AnalysisError
from mediaforensics.plugins import require_decoder

if TYPE_CHECKING:
    from mediaforensics.audio.schemas import AudioAnalysisResult
    from mediaforensics.schemas import AnalysisResult
    from mediaforensics.video.schemas import VideoAnalysisResult

MediaKind = Literal["image", "video", "audio"]

VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".wmv", ".mpg", ".mpeg", ".3gp", ".ogv"}
)
AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aiff", ".aif", ".amr"}
)
IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif"}
)
# Containers that can hold either kind, so a stream check decides.
_AMBIGUOUS = frozenset({"mp4", "webm", "asf", "ogg"})


class UnsupportedMediaError(AnalysisError):
    status_code = 415


def _is_image(data: bytes) -> bool:
    from PIL import Image

    import mediaforensics.heif  # noqa: F401  (lets Pillow open iPhone photos)

    try:
        with Image.open(io.BytesIO(data)) as img:
            return bool(img.format)
    except Exception:
        return False


def _is_container_magic(head: bytes) -> bool:
    """ISO-BMFF ``ftyp``, EBML (Matroska/WebM) or RIFF AVI."""
    return (
        head[4:8] == b"ftyp"
        or head[:4] == b"\x1a\x45\xdf\xa3"
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
    )


def _streams(data: bytes) -> tuple[bool, bool] | None:
    """(has_video, has_audio) as PyAV sees it, or None if it cannot open the bytes."""
    try:
        import av

        with av.open(io.BytesIO(data)) as container:
            video = any(
                s.type == "video" and not s.disposition & av.stream.Disposition.attached_pic
                for s in container.streams
            )
            audio = any(s.type == "audio" for s in container.streams)
            return video, audio
    except Exception:
        return None


def detect_media_type(data: bytes, filename: str) -> MediaKind | None:
    """Image, video or audio by content, or None if it is none of them."""
    from mediaforensics.audio.decode import sniff_format

    if _is_image(data):
        return "image"
    ext = Path(filename).suffix.lower()
    sniffed = sniff_format(data)
    if sniffed is not None and sniffed not in _AMBIGUOUS:
        return "audio"
    if sniffed in _AMBIGUOUS or _is_container_magic(data[:16]):
        streams = _streams(data)
        if streams is not None:
            video, audio = streams
            if video:
                return "video"
            if audio:
                return "audio"
        if ext in AUDIO_EXTENSIONS:
            return "audio"
        if ext in VIDEO_EXTENSIONS and streams is None:
            return "video"
        return None
    streams = _streams(data)  # anything else FFmpeg can demux (MPEG-PS, FLV, ...)
    if streams is not None and streams[0]:
        return "video"
    if streams is not None and streams[1] and ext in AUDIO_EXTENSIONS:
        return "audio"
    return None


def make_analyzer(media: MediaKind, *, no_model: bool = False) -> Any:
    """A fresh analyzer for ``media``, configured from the environment."""
    require_decoder(media)
    if media == "image":
        from mediaforensics.analyzer import Analyzer
        from mediaforensics.config import Settings

        return Analyzer.from_settings(Settings.from_env(), load_model=not no_model)
    if media == "video":
        from mediaforensics.video.analyzer import VideoAnalyzer
        from mediaforensics.video.config import VideoSettings

        settings = VideoSettings.from_env()
        if no_model:  # the face detector is a neural network too
            settings = replace(settings, faces=False)
        return VideoAnalyzer.from_settings(settings, load_model=not no_model)
    from mediaforensics.audio.analyzer import AudioAnalyzer
    from mediaforensics.audio.config import AudioSettings

    return AudioAnalyzer.from_settings(AudioSettings.from_env(), load_model=not no_model)


def route_media(data: bytes, filename: str) -> MediaKind | None:
    """:func:`detect_media_type`, but a file named like an image that no decoder reads is
    still sent to the image analyzer, which reports the decode error."""
    media = detect_media_type(data, filename)
    if media is None and Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
        return "image"
    return media


def analyze_as(
    media: MediaKind,
    data: bytes,
    filename: str,
    analyzer: Any = None,
    *,
    no_model: bool = False,
    explain: bool = False,
) -> tuple[Any, Any]:
    """Run the ``media`` analyzer. Returns ``(result, attachment)``.

    The attachment is what that media's report needs besides the result (the
    poster frame for video; None otherwise). Without an ``analyzer`` instance
    one is built from the environment settings.
    """
    if analyzer is None:
        analyzer = make_analyzer(media, no_model=no_model)
    if media == "image":
        return analyzer.analyze(data, filename=filename, explain=explain), None
    if media == "video":
        analysis = analyzer.analyze(data, filename)
        return analysis.result, analysis.poster
    return analyzer.analyze(data, filename, run_model=not no_model), None


def analyze_any(
    data: bytes,
    filename: str,
    *,
    no_model: bool = False,
    explain: bool = False,
    image_analyzer: Any = None,
    video_analyzer: Any = None,
    audio_analyzer: Any = None,
) -> AnalysisResult | VideoAnalysisResult | AudioAnalysisResult:
    """Detect the media type and analyze with the matching analyzer.

    Raises :class:`UnsupportedMediaError` (HTTP 415) for anything else.
    """
    media = route_media(data, filename)
    if media is None:
        raise UnsupportedMediaError(
            f"{Path(filename).name or 'This file'} is not a supported image, video or audio file."
        )
    analyzer = {"image": image_analyzer, "video": video_analyzer, "audio": audio_analyzer}[media]
    result, _ = analyze_as(media, data, filename, analyzer, no_model=no_model, explain=explain)
    return result  # type: ignore[no-any-return]
