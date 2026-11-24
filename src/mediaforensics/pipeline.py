"""End-to-end analysis of one image: decode, forensics, model, fusion, report."""

from __future__ import annotations

import hashlib
import io
import uuid
import warnings
from datetime import UTC, datetime
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError

from mediaforensics import __version__
from mediaforensics.detectors.base import ImageDetector
from mediaforensics.forensics.metadata import analyze_metadata
from mediaforensics.fusion import fuse
from mediaforensics.schemas import AnalysisReport, FileInfo
from mediaforensics.settings import Settings, get_settings

LIMITATIONS = [
    "Detectors can miss generators released after the model was trained.",
    "Heavy compression, resizing, screenshots and re-photographing reduce accuracy.",
    "Metadata can be stripped or forged; its absence is not evidence.",
    "Scores are probabilities, not proof. Use human review for consequential decisions.",
]


class UnsupportedMediaError(ValueError):
    """The bytes are not a decodable image, or exceed the configured size limits."""


def open_image(data: bytes, max_pixels: int) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            if img.width * img.height > max_pixels:
                raise UnsupportedMediaError(
                    f"image is {img.width}x{img.height}; limit is {max_pixels:,} pixels"
                )
            img.load()
    except UnsupportedMediaError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise UnsupportedMediaError(f"image too large: {exc}") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise UnsupportedMediaError(f"not a supported image: {exc}") from exc
    return img


class ImageAnalyzer:
    def __init__(self, settings: Settings | None = None, detector: ImageDetector | None = None):
        self.settings = settings or get_settings()
        if detector is None:
            from mediaforensics.detectors.image_detector import ClipImageDetector

            detector = ClipImageDetector(self.settings)
        self.detector = detector

    def thresholds(self) -> dict[str, float]:
        shipped = self.detector.thresholds() or {}
        return {
            "ai_threshold": shipped.get("ai_threshold", self.settings.ai_threshold),
            "real_threshold": shipped.get("real_threshold", self.settings.real_threshold),
        }

    def analyze(self, data: bytes, filename: str) -> AnalysisReport:
        timings: dict[str, float] = {}
        start = perf_counter()

        sha256 = hashlib.sha256(data).hexdigest()
        img = open_image(data, self.settings.max_image_pixels)
        timings["decode"] = (perf_counter() - start) * 1000

        t = perf_counter()
        metadata = analyze_metadata(data, img)
        timings["metadata"] = (perf_counter() - t) * 1000

        t = perf_counter()
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        model_result = self.detector.predict(rgb)
        timings["model"] = (perf_counter() - t) * 1000

        thresholds = self.thresholds()
        fused = fuse(metadata, [model_result], **thresholds)
        timings["total"] = (perf_counter() - start) * 1000

        limitations = list(LIMITATIONS)
        if getattr(img, "n_frames", 1) > 1:
            limitations.append("Animated image: only the first frame was analysed.")

        return AnalysisReport(
            report_id=str(uuid.uuid4()),
            created_at=datetime.now(UTC),
            tool_version=__version__,
            file=FileInfo(filename=filename, sha256=sha256, size_bytes=len(data)),
            verdict=fused.verdict,
            score=fused.score,
            summary=fused.summary,
            evidence=fused.evidence,
            metadata=metadata,
            models=[model_result],
            thresholds=thresholds,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
            limitations=limitations,
        )
