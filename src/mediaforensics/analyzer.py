"""Orchestrates decoding, file forensics, the detector and evidence fusion."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Protocol

from PIL import Image

from mediaforensics import __version__
from mediaforensics.config import Settings
from mediaforensics.detectors.backbone import ClipBackbone
from mediaforensics.detectors.edit import EditDetection, PatchProbeDetector
from mediaforensics.detectors.image import ClipProbeDetector, Detector
from mediaforensics.detectors.probe import CONFIG_FILE, LinearProbe
from mediaforensics.explain import overlay, to_data_uri
from mediaforensics.forensics import inspect_file
from mediaforensics.fusion import edit_evidence, fuse, model_evidence
from mediaforensics.loading import load_image
from mediaforensics.schemas import AnalysisResult, Evidence, ModelScore

logger = logging.getLogger(__name__)

LIMITATIONS = [
    "Scores are probabilistic. The detectors were trained on public datasets and can be "
    "wrong, especially on generators and photo editors released after training.",
    "Heavy recompression, resizing, screenshots and filters reduce accuracy.",
    "Metadata and provenance can be stripped by any app; their absence is not evidence.",
    "The edit detector looks for AI re-rendering of a photo's pixels. Phone beauty modes "
    "and AI filters also re-render pixels and can trigger it.",
    "Small local edits pasted into an untouched photo may not be detected.",
    "Heatmaps show which regions influenced the scores; they are not precise maps of "
    "manipulated pixels.",
]

_STRENGTH_ORDER = {"strong": 0, "moderate": 1, "weak": 2, "info": 3}
# Detector evidence first, always in this order; file evidence after, strongest first.
_MODEL_ORDER = {"model.score": 0, "model.edit_score": 1}


class EditDetector(Protocol):
    """Anything that scores an RGB image for AI re-rendering of its pixels."""

    name: str
    version: str
    backbone_id: str
    runtime: str
    probe: LinearProbe

    def predict(self, rgb: Image.Image, explain: bool = False) -> EditDetection: ...


def load_edit_detector(settings: Settings, backbone: ClipBackbone) -> PatchProbeDetector | None:
    """The edit detector, sharing the content detector's backbone, if its weights exist."""
    if not settings.edit_detector or not (settings.edit_weights_dir / CONFIG_FILE).is_file():
        return None
    probe = LinearProbe.load(settings.edit_weights_dir)
    if probe.config.backbone != backbone.model_id or tuple(probe.config.layers) != backbone.layers:
        logger.warning("edit detector expects a different backbone; it is disabled")
        return None
    return PatchProbeDetector(probe, backbone)


class Analyzer:
    def __init__(
        self,
        settings: Settings,
        detector: Detector | None,
        edit_detector: EditDetector | None = None,
    ) -> None:
        self.settings = settings
        self.detector = detector
        self.edit_detector = edit_detector

    @classmethod
    def from_settings(cls, settings: Settings, load_model: bool = True) -> Analyzer:
        if not load_model:
            return cls(settings, None)
        probe = LinearProbe.load(settings.weights_dir)
        backbone = ClipBackbone(
            model_id=probe.config.backbone,
            layers=probe.config.layers,
            device=settings.device,
            num_threads=settings.num_threads,
            runtime=settings.runtime,
        )
        detector = ClipProbeDetector(probe, backbone, max_crops=settings.max_crops)
        return cls(settings, detector, load_edit_detector(settings, backbone))

    def analyze(
        self, data: bytes, filename: str = "upload", explain: bool = False
    ) -> AnalysisResult:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        loaded = load_image(
            data,
            filename,
            max_bytes=self.settings.max_upload_bytes,
            max_pixels=self.settings.max_pixels,
        )
        timings["decode"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        report = inspect_file(loaded.raw, loaded.image, loaded.info.mime_type)
        timings["forensics"] = (time.perf_counter() - t1) * 1000

        evidence: list[Evidence] = list(report.evidence)
        model: ModelScore | None = None
        heatmap_uri: str | None = None
        if self.detector is not None:
            detection = self.detector.predict(loaded.rgb, explain=explain)
            timings["detector"] = detection.elapsed_ms
            cfg = self.detector.probe.config
            model = ModelScore(
                name=self.detector.name,
                version=self.detector.version,
                backbone=self.detector.backbone_id,
                runtime=self.detector.runtime,
                probability_ai=detection.probability,
                logit=detection.logit,
                threshold=cfg.threshold,
                band_low=cfg.band_low,
                band_high=cfg.band_high,
                crops=detection.crops,
            )
            evidence.insert(0, model_evidence(model))
            if detection.heatmap is not None:
                heatmap_uri = to_data_uri(overlay(loaded.rgb, detection.heatmap))

        edit_model: ModelScore | None = None
        edit_heatmap_uri: str | None = None
        if self.edit_detector is not None:
            edit = self.edit_detector.predict(loaded.rgb, explain=explain)
            timings["edit_detector"] = edit.elapsed_ms
            ecfg = self.edit_detector.probe.config
            edit_model = ModelScore(
                name=self.edit_detector.name,
                version=self.edit_detector.version,
                backbone=self.edit_detector.backbone_id,
                runtime=self.edit_detector.runtime,
                probability_ai=edit.probability,
                logit=edit.logit,
                threshold=ecfg.threshold,
                band_low=ecfg.band_low,
                band_high=ecfg.band_high,
                crops=edit.patches,
                patch_probabilities=[round(p, 4) for p in edit.patch_probabilities],
            )
            evidence.insert(1 if model else 0, edit_evidence(edit_model))
            if edit.heatmap is not None:
                # Patch scores are probabilities, so the overlay is not rescaled:
                # a uniformly cool map means no region looks AI-rendered.
                edit_heatmap_uri = to_data_uri(overlay(loaded.rgb, edit.heatmap))

        fused = fuse(model, evidence, edit_model)
        evidence.sort(
            key=lambda e: (_MODEL_ORDER.get(e.code, len(_MODEL_ORDER)), _STRENGTH_ORDER[e.strength])
        )
        timings["total"] = (time.perf_counter() - t0) * 1000
        return AnalysisResult(
            id=uuid.uuid4().hex,
            created_utc=datetime.now(timezone.utc),
            tool_version=__version__,
            file=loaded.info,
            verdict=fused.verdict,
            verdict_label=fused.verdict_label,
            score=fused.score,
            summary=fused.summary,
            model=model,
            edit_model=edit_model,
            evidence=evidence,
            metadata=report.fields,
            heatmap_png=heatmap_uri,
            edit_heatmap_png=edit_heatmap_uri,
            timings_ms={k: round(v, 1) for k, v in timings.items()},
            limitations=LIMITATIONS,
        )
