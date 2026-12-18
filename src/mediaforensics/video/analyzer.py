"""Orchestrates video decoding, container forensics, the detectors and fusion."""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from mediaforensics import __version__
from mediaforensics.audio import SAMPLE_RATE
from mediaforensics.audio.analyzer import score_waveform
from mediaforensics.audio.decode import AudioTooLongError, _decode_av
from mediaforensics.audio.preprocess import find_trim
from mediaforensics.audio.schemas import AudioModelScore
from mediaforensics.detectors.probe import CONFIG_FILE, LinearProbe
from mediaforensics.errors import AnalysisError, ModelUnavailableError
from mediaforensics.explain import to_data_uri
from mediaforensics.faceswap import FaceSwapScorer, load_face_swap
from mediaforensics.fusion import GatedScore, face_swap_gated
from mediaforensics.schemas import Evidence
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.container import inspect_container
from mediaforensics.video.detector import (
    FaceScorer,
    FusedVideoDetector,
    VideoDetector,
    VideoScores,
    load_video_detector,
)
from mediaforensics.video.faces import FaceDetector, Track, detect_tracks, track_crops
from mediaforensics.video.frames import model_crops, to_batch, trim_letterbox
from mediaforensics.video.fusion import (
    face_evidence,
    face_swap_evidence,
    fuse_video,
    soundtrack_evidence,
    soundtrack_gated,
    video_evidence,
)
from mediaforensics.video.ingest import (
    LoadedVideo,
    VideoLimits,
    decode_frames,
    load_video,
    sample_times,
)
from mediaforensics.video.schemas import (
    FaceTrack,
    SuspiciousFrame,
    TimelinePoint,
    VideoAnalysisResult,
    VideoFileInfo,
    VideoModelScore,
)

if TYPE_CHECKING:
    from mediaforensics.audio.analyzer import AudioAnalyzer
    from mediaforensics.detectors.backbone import ClipBackbone

logger = logging.getLogger(__name__)

# Video container label -> audio decoder container key (see audio.decode.AV_DEMUXERS).
SOUNDTRACK_CONTAINERS: dict[str, str] = {
    "mp4": "mp4",
    "mov": "mp4",
    "3gp": "mp4",
    "webm": "webm",
    "mkv": "webm",
    "avi": "avi",
}

LIMITATIONS = [
    "Scores are probabilistic. The video detector was trained on public datasets of "
    "generated clips and can be wrong, especially on generators released after training.",
    "Only a sample of frames is analysed (8 for the default score, about one per second for the "
    "timeline). A short AI-generated insert inside a long real video may be missed.",
    "Heavy recompression, very low resolution, screen recordings and strong filters reduce "
    "accuracy.",
    "The face detector was trained on talking-head and lip-sync deepfakes (face animation). "
    "Face swaps from other tools, and faces smaller than about 40 px, are less reliably "
    "detected.",
    "Metadata and Content Credentials are removed by most platforms; their absence is not "
    "evidence either way.",
    "Timeline values show where the score comes from; they are not a precise map of "
    "manipulated frames.",
]

_ORDER = {"model.video_score": 0, "model.face_score": 1}
_STRENGTH = {"strong": 0, "moderate": 1, "weak": 2, "info": 3}
THUMB_SIDE = 320
FACE_THUMB_SIDE = 112
TOP_FRAMES = 3


@dataclass
class VideoAnalysis:
    result: VideoAnalysisResult
    poster: Image.Image | None


def _thumb(img: Image.Image, side: int) -> str:
    small = img.copy()
    small.thumbnail((side, side))
    return to_data_uri(small.convert("RGB"), fmt="JPEG")


def _file_info(loaded: LoadedVideo) -> VideoFileInfo:
    p = loaded.probe
    return VideoFileInfo(
        filename=loaded.filename,
        size_bytes=len(loaded.raw),
        sha256=loaded.sha256,
        format=p.container.label,
        mime_type=p.container.mime_type,
        duration_s=p.duration_s,
        fps=p.fps,
        width=p.width,
        height=p.height,
        frame_count=p.frame_count,
        codec=p.codec,
        codec_long=p.codec_long,
        profile=p.profile,
        pix_fmt=p.pix_fmt,
        bit_rate=p.bit_rate,
        rotation=p.rotation,
        has_audio=p.has_audio,
        audio_codec=p.audio_codec,
    )


def _evenly(items: list[int], n: int) -> list[int]:
    if len(items) <= n:
        return items
    return [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def load_face_scorer(settings: VideoSettings, backbone: object) -> FaceScorer | None:
    if not (settings.face_weights_dir / CONFIG_FILE).is_file():
        return None
    probe = LinearProbe.load(settings.face_weights_dir)
    try:
        return FaceScorer(probe, backbone)  # type: ignore[arg-type]
    except ValueError as exc:
        logger.warning("face probe disabled: %s", exc)
        return None


class VideoAnalyzer:
    def __init__(
        self,
        settings: VideoSettings,
        detector: VideoDetector | None,
        face_detector: FaceDetector | None = None,
        face_scorer: FaceScorer | None = None,
        face_swap: FaceSwapScorer | None = None,
        audio_analyzer: Callable[[], AudioAnalyzer] | None = None,
    ) -> None:
        self.settings = settings
        self.detector = detector
        self.face_detector = face_detector
        self.face_scorer = face_scorer
        self.face_swap = face_swap
        # Scores the soundtrack; None uses the process-wide audio analyzer.
        self.audio_analyzer = audio_analyzer

    @classmethod
    def from_settings(
        cls,
        settings: VideoSettings,
        load_model: bool = True,
        backbone: ClipBackbone | None = None,
        audio_analyzer: Callable[[], AudioAnalyzer] | None = None,
    ) -> VideoAnalyzer:
        """``backbone`` is an already loaded CLIP to share; without one a new one is loaded."""
        face_detector = None
        if settings.faces:
            try:
                face_detector = FaceDetector()
            except (ImportError, FileNotFoundError) as exc:
                logger.warning("face detection disabled: %s", exc)
        if not load_model:
            return cls(settings, None, face_detector)
        from mediaforensics.detectors.backbone import ClipBackbone

        probe = LinearProbe.load(settings.video_weights_dir)
        base = settings.base
        image_probe = None
        if (base.clip_probe_dir / CONFIG_FILE).is_file():
            image_probe = LinearProbe.load(base.clip_probe_dir)
        backbone = backbone or ClipBackbone(
            model_id=probe.config.backbone,
            layers=probe.config.layers,
            device=base.device,
            num_threads=base.num_threads,
            runtime=base.runtime,
            batch_size=base.batch_size,
        )
        detector = load_video_detector(
            settings.video_weights_dir, backbone, image_probe, num_threads=base.num_threads
        )
        face_swap = load_face_swap(base.faceswap_weights_dir) if face_detector else None
        return cls(
            settings,
            detector,
            face_detector,
            load_face_scorer(settings, backbone),
            face_swap,
            audio_analyzer,
        )

    def _times(self, duration: float) -> tuple[list[float], list[int]]:
        """All frame times to decode, and the indices of the video probe's frames."""
        # The fused model runs on the frame count it was trained with.
        if isinstance(self.detector, FusedVideoDetector):
            n = self.detector.n_frames
        else:
            n = self.settings.n_frames
        model_times = [round(t, 3) for t in sample_times(duration, n)]
        extra: list[float] = []
        per_second = math.ceil(duration)
        if per_second > n:
            m = min(self.settings.timeline_max_frames, per_second)
            extra = [round(t, 3) for t in sample_times(duration, m)]
        times = sorted(set(model_times) | set(extra))
        index = {t: i for i, t in enumerate(times)}
        return times, [index[t] for t in model_times]

    def _score_soundtrack(self, loaded: LoadedVideo) -> tuple[AudioModelScore | None, str | None]:
        """Audio-detector score of the soundtrack, or the reason there is none."""
        if not loaded.probe.has_audio:
            return None, "no audio track"
        if self.detector is None:  # --no-model: no neural network may run
            return None, "model not loaded"
        try:
            # Demux with the container the video probe identified (AVI, and MOVs
            # that do not start with ftyp, have no audio magic bytes).
            container = SOUNDTRACK_CONTAINERS.get(loaded.probe.container.label)
            if container is None:
                return None, "audio could not be decoded"
            try:
                samples, _ = _decode_av(loaded.raw, container, self.settings.max_duration_s, 8)
            except AudioTooLongError as exc:
                logger.info("soundtrack not decoded: %s", exc)
                return None, "audio longer than the limit"
            except AnalysisError as exc:
                logger.info("soundtrack not decoded: %s", exc)
                return None, "audio could not be decoded"
            if find_trim(samples).silent:  # digital silence: do not ask the model
                return None, "too little sound"
            try:
                audio = self.audio_analyzer() if self.audio_analyzer is not None else None
                return score_waveform(samples, SAMPLE_RATE, audio).clip.model, None
            except ValueError:
                return None, "too little sound"
        except ModelUnavailableError:
            return None, "missing weights"
        except Exception:  # optional extra: never fail an otherwise successful analysis
            logger.warning("soundtrack scoring failed", exc_info=True)
            return None, "soundtrack check failed"

    def _score_face_swap(self, frames: list[Image.Image], tracks: list[Track]) -> dict[int, float]:
        """Mean face-swap P(fake) per track (largest tracks first, at most ``max_faces``),
        over the same crops' frames as the face probe. Never raises."""
        scorer = self.face_swap
        if scorer is None or not tracks:
            return {}
        try:
            chosen = sorted(tracks, key=lambda t: t.mean_size, reverse=True)[: scorer.max_faces]
            out: dict[int, float] = {}
            for track in chosen:
                crops = [scorer.crop(frames[b.frame], b) for b in track.boxes]
                if crops:
                    out[track.track_id] = float(np.mean(scorer.score(crops)))
            return out
        except Exception:  # information only: never fail an analysis that worked
            logger.warning("face-swap scoring failed", exc_info=True)
            return {}

    def _score_fused(
        self,
        loaded: LoadedVideo,
        model_times: list[float],
        timeline_feats: np.ndarray,
        limits: VideoLimits,
    ) -> VideoScores:
        """Fused score on the model frames, decoded at native resolution as in training."""
        from mediaforensics.video.commfor import NATIVE_MAX_SIDE, clip_crop, native_crop

        det = self.detector
        assert isinstance(det, FusedVideoDetector)
        native = decode_frames(loaded, model_times, max_side=NATIVE_MAX_SIDE, limits=limits)
        frames = trim_letterbox([f.image for f in native])
        clip_feats = det.backbone.features(to_batch([clip_crop(f) for f in frames]))
        commfor = det.commfor.logits([native_crop(f) for f in frames])
        return det.score_fused(clip_feats, timeline_feats, commfor)

    def analyze(self, data: bytes, filename: str = "upload") -> VideoAnalysis:
        s = self.settings
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        limits = VideoLimits(max_bytes=s.max_upload_bytes, max_duration_s=s.max_duration_s)
        loaded = load_video(data, filename, limits)
        timings["probe"] = (time.perf_counter() - t0) * 1000

        t = time.perf_counter()
        findings = inspect_container(loaded.raw, loaded.probe)
        timings["container"] = (time.perf_counter() - t) * 1000
        evidence: list[Evidence] = list(findings.evidence)

        t = time.perf_counter()
        times, model_idx = self._times(loaded.probe.duration_s)
        frames = decode_frames(loaded, times, max_side=s.decode_max_side, limits=limits)
        images = [f.image for f in frames]
        frame_times = [f.time_s for f in frames]
        timings["decode"] = (time.perf_counter() - t) * 1000

        tracks: list[Track] = []
        scored: list[Track] = []  # the same tracks, thinned to a few crops each
        if self.face_detector is not None:
            t = time.perf_counter()
            model_images = [images[i] for i in model_idx]
            model_frame_times = [frame_times[i] for i in model_idx]
            tracks = detect_tracks(self.face_detector, model_images, model_frame_times)
            tracks = tracks[: s.max_face_tracks]
            for track in tracks:  # boxes refer to model frames
                keep = _evenly(list(range(len(track.boxes))), s.face_crops_per_track)
                scored.append(Track(track.track_id, [track.boxes[k] for k in keep]))
            timings["faces"] = (time.perf_counter() - t) * 1000

        model: VideoModelScore | None = None
        baseline: VideoModelScore | None = None
        face_model: VideoModelScore | None = None
        timeline: list[TimelinePoint] = []
        suspicious: list[SuspiciousFrame] = []
        face_probs: dict[int, float] = {}
        if self.detector is not None:
            t = time.perf_counter()
            crops = model_crops(images)
            face_crops: list[Image.Image] = []
            spans: list[tuple[int, int]] = []
            if self.face_scorer is not None:
                model_images = [images[i] for i in model_idx]
                for track in scored:
                    tc = track_crops(model_images, track)
                    spans.append((len(crops) + len(face_crops), len(tc)))
                    face_crops.extend(tc)
            feats = self.detector.backbone.features(to_batch([*crops, *face_crops]))
            frame_feats = feats[: len(crops)]
            method = "calibrated logistic regression on " + "+".join(self.detector.blocks)
            if isinstance(self.detector, FusedVideoDetector):
                scores = self._score_fused(
                    loaded, [times[i] for i in model_idx], frame_feats, limits
                )
                method += " fused with Community Forensics (fine-tuned) frame logits"
            else:
                scores = self.detector.score(frame_feats[model_idx], frame_feats)
            timings["backbone"] = (time.perf_counter() - t) * 1000
            cfg = self.detector.probe.config
            model = VideoModelScore(
                name=self.detector.name,
                version=self.detector.version,
                backbone=self.detector.backbone_id,
                runtime=self.detector.runtime,
                probability_ai=scores.probability,
                logit=scores.logit,
                threshold=cfg.threshold,
                band_low=cfg.band_low,
                band_high=cfg.band_high,
                frames=len(model_idx),
                method=method,
            )
            evidence.insert(0, video_evidence(model))
            if scores.baseline_probability is not None and self.detector.image_probe:
                icfg = self.detector.image_probe.config
                baseline = VideoModelScore(
                    name="clip-probe (still-image detector)",
                    version=icfg.version,
                    backbone=icfg.backbone,
                    runtime=self.detector.runtime,
                    probability_ai=scores.baseline_probability,
                    logit=float(scores.baseline_logit or 0.0),
                    threshold=icfg.threshold,
                    band_low=icfg.band_low,
                    band_high=icfg.band_high,
                    frames=len(model_idx),
                    method="mean of per-frame logits",
                )
            image_frames = scores.image_frame_probabilities
            for i, (ft, p) in enumerate(zip(frame_times, scores.frame_probabilities, strict=True)):
                timeline.append(
                    TimelinePoint(
                        time_s=ft,
                        probability_ai=round(float(p), 4),
                        image_probability_ai=(
                            round(float(image_frames[i]), 4) if image_frames is not None else None
                        ),
                    )
                )
            order = np.argsort(-scores.frame_probabilities)[:TOP_FRAMES]
            suspicious = [
                SuspiciousFrame(
                    time_s=frame_times[int(i)],
                    probability_ai=round(float(scores.frame_probabilities[int(i)]), 4),
                    thumbnail_jpeg=_thumb(images[int(i)], THUMB_SIDE),
                )
                for i in sorted(order.tolist(), key=lambda k: frame_times[k])
            ]
            if self.face_scorer is not None and spans:
                best: tuple[float, float, int] | None = None
                for track, (start, count) in zip(scored, spans, strict=True):
                    p, z = self.face_scorer.score_track(feats[start : start + count])
                    face_probs[track.track_id] = p
                    if best is None or p > best[0]:
                        best = (p, z, count)
                if best is not None:
                    fcfg = self.face_scorer.probe.config
                    face_model = VideoModelScore(
                        name=self.face_scorer.name,
                        version=self.face_scorer.version,
                        backbone=self.face_scorer.backbone_id,
                        runtime=self.face_scorer.runtime,
                        probability_ai=best[0],
                        logit=best[1],
                        threshold=fcfg.threshold,
                        band_low=fcfg.band_low,
                        band_high=fcfg.band_high,
                        frames=sum(c for _, c in spans),
                        method="calibrated logistic regression on mean+std of face crops; "
                        "the most suspicious face counts",
                    )
                    evidence.insert(1, face_evidence(face_model, len(spans)))

        swap_probs: dict[int, float] = {}
        if self.face_swap is not None and scored:
            t = time.perf_counter()
            swap_probs = self._score_face_swap([images[i] for i in model_idx], scored)
            timings["face_swap"] = (time.perf_counter() - t) * 1000
        faces = [
            FaceTrack(
                track_id=tr.track_id,
                first_s=tr.boxes[0].time_s,
                last_s=tr.boxes[-1].time_s,
                frames=len(tr.boxes),
                mean_size_px=round(tr.mean_size, 1),
                detector_confidence=round(tr.mean_score, 3),
                probability_manipulated=(
                    round(face_probs[tr.track_id], 4) if tr.track_id in face_probs else None
                ),
                probability_face_swap=(
                    round(swap_probs[tr.track_id], 4) if tr.track_id in swap_probs else None
                ),
                thumbnail_jpeg=_thumb(
                    _face_thumb([images[i] for i in model_idx], tr), FACE_THUMB_SIDE
                ),
            )
            for tr in tracks
        ]
        if tracks and self.face_scorer is None:
            evidence.append(
                Evidence(
                    source="video",
                    code="video.faces_unscored",
                    title=f"{len(tracks)} face(s) found but not scored",
                    detail="No face-manipulation probe is installed, so faces were only located.",
                    direction="neutral",
                    strength="info",
                )
            )

        # Newer scores: shown either way, in the verdict only when their setting is on.
        gated: list[GatedScore] = []
        if self.face_swap is not None and swap_probs:
            n_crops = sum(len(tr.boxes) for tr in scored if tr.track_id in swap_probs)
            swap_in = s.base.faceswap_in_verdict
            evidence.append(
                face_swap_evidence(
                    list(swap_probs.values()),
                    n_crops,
                    self.face_swap.threshold,
                    self.face_swap.name,
                    swap_in,
                )
            )
            if swap_in:
                gated.append(face_swap_gated(max(swap_probs.values()), self.face_swap.threshold))
        soundtrack, soundtrack_note = self._score_soundtrack(loaded)
        if soundtrack is not None:
            evidence.append(soundtrack_evidence(soundtrack, s.soundtrack_in_verdict))
            if s.soundtrack_in_verdict:
                gated.append(soundtrack_gated(soundtrack))
        fused = fuse_video(model, evidence, face_model, gated)
        evidence.sort(key=lambda e: (_ORDER.get(e.code, len(_ORDER)), _STRENGTH[e.strength]))
        mid = images[model_idx[len(model_idx) // 2]] if model_idx else images[0]
        timings["total"] = (time.perf_counter() - t0) * 1000
        result = VideoAnalysisResult(
            id=uuid.uuid4().hex,
            created_utc=datetime.now(timezone.utc),
            tool_version=__version__,
            file=_file_info(loaded),
            verdict=fused.verdict,
            verdict_label=fused.verdict_label,
            score=fused.score,
            summary=fused.summary,
            evidence=evidence,
            model=model,
            frame_baseline=baseline,
            face_model=face_model,
            soundtrack=soundtrack,
            soundtrack_note=soundtrack_note,
            timeline=timeline,
            suspicious_frames=suspicious,
            faces=faces,
            frames_analyzed=len(frames),
            metadata=findings.fields,
            poster_jpeg=_thumb(mid, 640),
            timings_ms={k: round(v, 1) for k, v in timings.items()},
            limitations=LIMITATIONS,
        )
        return VideoAnalysis(result=result, poster=mid)


def _face_thumb(frames: list[Image.Image], track: Track) -> Image.Image:
    """Square crop around the track's largest detection."""
    box = max(track.boxes, key=lambda b: b.size)
    x, y, w, h = box.box
    cx, cy, half = x + w / 2, y + h / 2, max(w, h) * 0.75
    return frames[box.frame].crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
