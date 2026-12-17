"""Video detectors on frozen CLIP features.

* :class:`VideoDetector`: the video probe (a calibrated logistic regression
  on aggregated frame features) and, for comparison, the bundled still-image
  probe averaged over the same frames.
* :class:`FusedVideoDetector`: the video probe fused with the fine-tuned Community
  Forensics frame model (:mod:`mediaforensics.video.commfor`); used when the video
  weights directory holds a ``fusion.json``.
* :class:`FaceScorer`: the face-manipulation probe on aligned face crops of
  each tracked face.

Both share one :class:`~mediaforensics.detectors.backbone.ClipBackbone`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.video.aggregate import DEFAULT_BLOCKS, aggregate, block_dims, frame_logits
from mediaforensics.video.faces import aggregate_track

logger = logging.getLogger(__name__)


class Backbone(Protocol):
    model_id: str
    runtime: str
    layers: tuple[int, ...]

    @property
    def feature_dim(self) -> int: ...

    def features(self, pixel_values: np.ndarray, batch_size: int = 16) -> np.ndarray: ...


@dataclass
class VideoScores:
    probability: float
    logit: float
    frame_probabilities: np.ndarray  # timeline frames
    baseline_probability: float | None
    baseline_logit: float | None
    image_frame_probabilities: np.ndarray | None


def probe_blocks(probe: LinearProbe) -> tuple[str, ...]:
    return tuple(probe.config.training.get("blocks", DEFAULT_BLOCKS))


class VideoDetector:
    name = "clip-video-probe"

    def __init__(
        self,
        probe: LinearProbe,
        backbone: Backbone,
        image_probe: LinearProbe | None = None,
    ) -> None:
        self.probe = probe
        self.backbone = backbone
        self.blocks = probe_blocks(probe)
        self.n_frames = int(probe.config.training.get("n_frames", 16))
        dims = block_dims(backbone.feature_dim)
        expected = sum(dims[b] for b in self.blocks)
        if expected != probe.config.feature_dim:
            raise ValueError(
                f"video probe expects {probe.config.feature_dim} features; blocks "
                f"{self.blocks} on this backbone give {expected}"
            )
        if image_probe is not None and image_probe.config.feature_dim != backbone.feature_dim:
            logger.warning("image probe does not match the backbone; baseline disabled")
            image_probe = None
        self.image_probe = image_probe
        self.version = probe.config.version
        self.backbone_id = probe.config.backbone
        self.runtime = backbone.runtime

    def score(self, model_feats: np.ndarray, timeline_feats: np.ndarray) -> VideoScores:
        vec = aggregate(model_feats, self.blocks)
        logit = float(self.probe.decision(vec[None, :])[0])
        frame = frame_logits(
            timeline_feats,
            vec,
            self.probe.mean,
            self.probe.scale,
            self.probe.coef,
            self.probe.intercept,
            self.blocks,
        )
        base_p = base_logit = None
        image_frames = None
        if self.image_probe is not None:
            img_logits = self.image_probe.decision(model_feats)
            base_logit = float(np.mean(img_logits))
            base_p = float(self.image_probe.calibrate(base_logit))
            image_frames = self.image_probe.predict_proba(timeline_feats)
        return VideoScores(
            probability=float(self.probe.calibrate(logit)),
            logit=logit,
            frame_probabilities=np.asarray(self.probe.calibrate(frame)),
            baseline_probability=base_p,
            baseline_logit=base_logit,
            image_frame_probabilities=image_frames,
        )


FUSION_FILE = "fusion.json"


class FrameModel(Protocol):
    arch: str

    def logits(self, crops: list[Image.Image], batch_size: int = 8) -> np.ndarray: ...


@dataclass(frozen=True)
class FusionParams:
    """Fused logit = w_clip * probe decision + w_commfor * mean frame logit + bias.

    The probe config's Platt scaling, threshold and bands apply to the fused logit.
    """

    w_clip: float
    w_commfor: float
    bias: float
    commfor_file: str = "commfor.safetensors"

    @classmethod
    def load(cls, directory: Path) -> FusionParams:
        raw = json.loads((directory / FUSION_FILE).read_text(encoding="utf-8"))
        return cls(
            w_clip=float(raw["w_clip"]),
            w_commfor=float(raw["w_commfor"]),
            bias=float(raw["bias"]),
            commfor_file=str(raw.get("commfor_file", cls.commfor_file)),
        )


class FusedVideoDetector(VideoDetector):
    name = "clip-commfor-video-fusion"

    def __init__(
        self,
        probe: LinearProbe,
        backbone: Backbone,
        commfor: FrameModel,
        fusion: FusionParams,
        image_probe: LinearProbe | None = None,
    ) -> None:
        super().__init__(probe, backbone, image_probe)
        self.commfor = commfor
        self.fusion = fusion

    def score_fused(
        self, model_feats: np.ndarray, timeline_feats: np.ndarray, commfor_logits: np.ndarray
    ) -> VideoScores:
        """Score from CLIP features of the model frames and their Community Forensics logits.

        Timeline frames get the CLIP probe's per-frame logits plus the clip's mean Community
        Forensics logit, so their log-odds still average back to the clip's.
        """
        base = self.score(model_feats, timeline_feats)
        f = self.fusion
        c = float(np.mean(commfor_logits))
        logit = f.w_clip * base.logit + f.w_commfor * c + f.bias
        vec = aggregate(model_feats, self.blocks)
        frame = frame_logits(
            timeline_feats,
            vec,
            self.probe.mean,
            self.probe.scale,
            self.probe.coef,
            self.probe.intercept,
            self.blocks,
        )
        frame = f.w_clip * frame + f.w_commfor * c + f.bias
        return VideoScores(
            probability=float(self.probe.calibrate(logit)),
            logit=logit,
            frame_probabilities=np.asarray(self.probe.calibrate(frame)),
            baseline_probability=base.baseline_probability,
            baseline_logit=base.baseline_logit,
            image_frame_probabilities=base.image_frame_probabilities,
        )


def load_video_detector(
    directory: Path,
    backbone: Backbone,
    image_probe: LinearProbe | None = None,
    num_threads: int | None = None,
) -> VideoDetector:
    """The video detector in ``directory``: fused if it holds a ``fusion.json``."""
    probe = LinearProbe.load(directory)
    if not (directory / FUSION_FILE).is_file():
        return VideoDetector(probe, backbone, image_probe)
    from mediaforensics.video.commfor import CommForModel

    fusion = FusionParams.load(directory)
    commfor = CommForModel(directory / fusion.commfor_file, num_threads=num_threads)
    return FusedVideoDetector(probe, backbone, commfor, fusion, image_probe)


class FaceScorer:
    name = "clip-face-probe"

    def __init__(self, probe: LinearProbe, backbone: Backbone) -> None:
        if probe.config.feature_dim != 2 * backbone.feature_dim:
            raise ValueError("face probe does not match the backbone")
        self.probe = probe
        self.version = probe.config.version
        self.backbone_id = probe.config.backbone
        self.runtime = backbone.runtime

    def score_track(self, crop_feats: np.ndarray) -> tuple[float, float]:
        """(probability, raw logit) for one track's crop features."""
        logit = float(self.probe.decision(aggregate_track(crop_feats)[None, :])[0])
        return float(self.probe.calibrate(logit)), logit
