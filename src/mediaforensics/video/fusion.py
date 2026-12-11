"""Combine the video detectors with container evidence into one verdict.

Same rules as the image fusion (:mod:`mediaforensics.fusion`), whose evidence
weights are reused: container evidence shifts each detector's calibrated
log-odds, and signed or embedded declarations of AI use decide on their own.

* The video probe judges whether the clip was generated (``LIKELY_AI_GENERATED``).
* The face probe judges whether a face was animated, re-enacted or lip-synced
  (``LIKELY_AI_EDITED``: real footage of a person, manipulated).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mediaforensics.audio.schemas import AudioModelScore
from mediaforensics.fusion import (
    DECLARED_EDITED,
    DECLARED_GENERATED,
    DECLARED_SCORE_FLOOR,
    EVIDENCE_LOGIT,
    GATED_IN,
    GATED_OUT,
    MAX_SHIFT_AI,
    MAX_SHIFT_AUTHENTIC,
    FusionResult,
    GatedScore,
    gated_scores,
    gated_unsure,
)
from mediaforensics.schemas import VERDICT_LABELS, Evidence, Verdict
from mediaforensics.video.schemas import VideoModelScore

VIDEO_DECLARED_GENERATED = DECLARED_GENERATED | {"container.ai_tool"}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _fused(model: VideoModelScore | None, shift: float) -> float | None:
    if model is None:
        return None
    p = min(max(model.probability_ai, 1e-6), 1 - 1e-6)
    return _sigmoid(math.log(p / (1 - p)) + shift)


def video_evidence(model: VideoModelScore) -> Evidence:
    p = model.probability_ai
    if p >= model.band_high:
        direction, strength = "ai", ("strong" if p >= 0.95 else "moderate")
    elif p <= model.band_low:
        direction, strength = "authentic", ("moderate" if p <= 0.05 else "weak")
    else:
        direction, strength = "neutral", "weak"
    return Evidence(
        source="model",
        code="model.video_score",
        title=f"Video detector rates the clip {p:.0%} likely AI-generated",
        detail=(
            f"{model.name} v{model.version} on {model.backbone} features of {model.frames} "
            f"frames ({model.method}). Above {model.band_high:.0%} counts as likely AI and "
            f"below {model.band_low:.0%} as no indication; both thresholds come from "
            "validation data."
        ),
        direction=direction,
        strength=strength,
    )


def face_evidence(model: VideoModelScore, tracks: int) -> Evidence:
    p = model.probability_ai
    if p >= model.band_high:
        direction, strength = "ai", ("strong" if p >= 0.95 else "moderate")
    elif p <= model.band_low:
        # Clean faces say nothing about the rest of the scene.
        direction, strength = "authentic", "weak"
    else:
        direction, strength = "neutral", "weak"
    return Evidence(
        source="model",
        code="model.face_score",
        title=f"Face detector rates the most suspicious face {p:.0%} likely manipulated",
        detail=(
            f"{model.name} v{model.version} on {model.frames} aligned face crops from "
            f"{tracks} tracked face(s). It was trained on talking-head and lip-sync deepfakes "
            f"(face animation). Above {model.band_high:.0%} counts as likely manipulated; "
            f"below {model.band_low:.0%} as no indication."
        ),
        direction=direction,
        strength=strength,
    )


def soundtrack_evidence(score: AudioModelScore, in_verdict: bool = False) -> Evidence:
    """The soundtrack's audio-detector score.

    Information only unless ``MF_SOUNDTRACK_IN_VERDICT`` is on (``in_verdict``); then it is
    moderate evidence and its score enters the fusion (:func:`soundtrack_gated`).
    """
    p = score.probability_ai
    if p >= score.band_high:
        direction = "ai"
    elif p <= score.band_low:
        direction = "authentic"
    else:
        direction = "neutral"
    return Evidence(
        source="audio",
        code="audio.soundtrack_score",
        title=f"Audio detector rates the soundtrack {p:.0%} likely synthetic",
        detail=(
            f"{score.name} v{score.version} on {score.analysed_s:.1f} s of the video's audio. "
            + (GATED_IN if in_verdict else GATED_OUT)
        ),
        direction=direction,
        strength="moderate" if in_verdict else "info",
    )


def soundtrack_gated(score: AudioModelScore) -> GatedScore:
    """The soundtrack's audio-detector score as a verdict input."""
    return GatedScore(
        label="audio detector on the soundtrack",
        probability=score.probability_ai,
        band_low=score.band_low,
        band_high=score.band_high,
        verdict=Verdict.LIKELY_AI_EDITED,
        finding=(
            f"The audio detector rates the soundtrack {score.probability_ai:.0%} likely "
            "synthetic speech, while the picture alone does not look generated. This pattern "
            "fits real footage with a cloned or generated voice dubbed over it. No signed "
            "provenance confirms it, so treat it as an indication rather than proof."
        ),
    )


def face_swap_evidence(
    probabilities: list[float], crops: int, threshold: float, name: str, in_verdict: bool = False
) -> Evidence:
    """The face-swap detector's most suspicious face track.

    ``probabilities`` holds one mean P(swapped) per scored track. Information only unless
    ``MF_FACESWAP_IN_VERDICT`` is on (``in_verdict``); then it is moderate evidence and its
    score enters the fusion (:func:`mediaforensics.fusion.face_swap_gated`).
    """
    p = max(probabilities)
    return Evidence(
        source="model",
        code="model.face_swap",
        title=f"Face-swap detector rates the most suspicious face {p:.0%} likely swapped",
        detail=(
            f"{name}: a ResNet face classifier trained on FaceForensics++ face swaps and "
            f"re-enactments, averaged over {crops} face crop(s) from {len(probabilities)} "
            f"tracked face(s). Its threshold is {threshold:.0%}; it is weak on face-swap tools "
            "it was not trained on. " + (GATED_IN if in_verdict else GATED_OUT)
        ),
        direction="ai" if p >= threshold else "neutral",
        strength="moderate" if in_verdict else "info",
    )


def fuse_video(
    model: VideoModelScore | None,
    evidence: list[Evidence],
    face_model: VideoModelScore | None = None,
    gated: Sequence[GatedScore] = (),
) -> FusionResult:
    """``gated`` holds the newer scores whose ``MF_*_IN_VERDICT`` setting is on."""
    # Detector items (model, video, and the soundtrack's audio score) never shift the log-odds.
    file_evidence = [e for e in evidence if e.source not in ("model", "video", "audio")]
    shift = sum(EVIDENCE_LOGIT.get((e.direction, e.strength), 0.0) for e in file_evidence)
    shift = max(MAX_SHIFT_AUTHENTIC, min(MAX_SHIFT_AI, shift))
    score_v = _fused(model, shift)
    score_f = _fused(face_model, shift)
    g_scored = gated_scores(gated, shift)
    scores = [s for s in (score_v, score_f) if s is not None] + [s for _, s in g_scored]
    score = max(scores) if scores else _sigmoid(shift)

    strong = [e for e in file_evidence if e.strength == "strong"]
    declared_gen = [e for e in strong if e.code in VIDEO_DECLARED_GENERATED]
    declared_edit = [e for e in strong if e.code in DECLARED_EDITED]
    supports_ai = [e for e in file_evidence if e.direction == "ai"]
    supports_real = [e for e in file_evidence if e.direction == "authentic"]
    pv = f"{model.probability_ai:.0%}" if model else "not computed"
    pf = f"{face_model.probability_ai:.0%}" if face_model else "no face scored"
    detectors = f"Video detector: {pv}; face detector: {pf}."
    v_high = model is not None and score_v is not None and score_v >= model.band_high
    f_high = face_model is not None and score_f is not None and score_f >= face_model.band_high
    v_low = model is not None and score_v is not None and score_v <= model.band_low
    f_low = face_model is None or (score_f is not None and score_f <= face_model.band_low)
    g_high = [g for g, s in g_scored if s >= g.band_high]
    g_unsure = gated_unsure(g_scored)

    if declared_gen:
        verdict = Verdict.AI_GENERATED
        score = max(score, DECLARED_SCORE_FLOOR)
        summary = (
            f"The file itself declares that it was made with AI ({declared_gen[0].title}). "
            f"{detectors} Declarations like this can be forged, but rarely are. Re-encoding "
            "and re-uploading remove them, so the detectors matter when they are missing."
        )
    elif declared_edit:
        verdict = Verdict.AI_EDITED
        score = max(score, DECLARED_SCORE_FLOOR)
        summary = (
            f"The file declares that AI was used to edit it ({declared_edit[0].title}). {detectors}"
        )
    elif model is None:
        verdict = Verdict.INCONCLUSIVE
        summary = (
            "Only container forensics were run and they found no declaration of AI use. "
            "Load the video detector for a content-based assessment."
        )
    elif v_high:
        verdict = Verdict.LIKELY_AI_GENERATED
        summary = (
            f"The video detector rates this clip {pv} likely to be AI-generated"
            + (" and file metadata points the same way" if supports_ai else "")
            + ". No signed provenance confirms it, so treat this as a strong statistical "
            "indication rather than proof."
        )
    elif f_high:
        verdict = Verdict.LIKELY_AI_EDITED
        summary = (
            f"A face in the clip looks animated or lip-synced by AI ({pf}), while the scene "
            f"as a whole looks like ordinary footage ({pv}). This pattern fits a talking-head "
            "or lip-sync deepfake of a real person. No signed provenance confirms it, so treat "
            "it as a strong indication rather than proof."
        )
    elif g_high:
        verdict = g_high[0].verdict
        summary = f"{g_high[0].finding} {detectors}"
    elif v_low and f_low and not g_unsure:
        verdict = Verdict.NO_AI_INDICATORS
        summary = (
            f"Neither detector found signs of AI generation or face manipulation "
            f"({detectors[:-1]}) and the file declares no AI use. This does not prove the "
            "video is authentic: new generators, face swaps, edits to a few seconds and "
            "heavy recompression can evade detection."
        )
    else:
        verdict = Verdict.INCONCLUSIVE
        parts = []
        if model is not None and not v_low:
            parts.append(
                f"the video detector is unsure ({pv}, between {model.band_low:.0%} and "
                f"{model.band_high:.0%})"
            )
        if face_model is not None and not f_low:
            parts.append(
                f"the face detector is unsure ({pf}, between {face_model.band_low:.0%} and "
                f"{face_model.band_high:.0%})"
            )
        parts += g_unsure
        summary = (
            "The evidence is not strong enough either way: "
            + ("; ".join(parts) or detectors)
            + ". Some real videos land here, and so do clips from generators the detector "
            "has not seen."
        )
    raw_high = (
        (model is not None and model.probability_ai >= model.band_high)
        or (face_model is not None and face_model.probability_ai >= face_model.band_high)
        or any(g.probability >= g.band_high for g in gated)
    )
    if supports_real and raw_high:
        summary += " Note: device metadata conflicts with the detector score."
    if supports_ai and verdict is Verdict.NO_AI_INDICATORS:
        summary += " Note: some metadata hints at AI tools despite the low detector scores."
    return FusionResult(verdict, VERDICT_LABELS[verdict], score, summary)
