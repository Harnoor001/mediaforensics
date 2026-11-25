"""Combine the speech detector's score with file evidence into one verdict.

Uses the same evidence weights as the image pipeline
(:data:`mediaforensics.fusion.EVIDENCE_LOGIT`): file evidence shifts the
detector's calibrated log-odds, and signed or embedded declarations of AI
generation decide the verdict on their own.
"""

from __future__ import annotations

import math

from mediaforensics.audio.schemas import AudioModelScore, WindowScore
from mediaforensics.fusion import (
    DECLARED_EDITED,
    DECLARED_GENERATED,
    DECLARED_SCORE_FLOOR,
    EVIDENCE_LOGIT,
    MAX_SHIFT_AI,
    MAX_SHIFT_AUTHENTIC,
    FusionResult,
)
from mediaforensics.schemas import VERDICT_LABELS, Evidence, Verdict

# Under this much speech the score rests on one or two windows.
SHORT_SPEECH_S = 2.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def model_evidence(model: AudioModelScore) -> Evidence:
    p = model.probability_ai
    if p >= model.band_high:
        direction, strength = "ai", ("strong" if p >= 0.95 else "moderate")
    elif p <= model.band_low:
        direction, strength = "authentic", ("moderate" if p <= 0.05 else "weak")
    else:
        direction, strength = "neutral", "weak"
    return Evidence(
        source="model",
        code="model.speech_score",
        title=f"Speech detector rates the voice {p:.0%} likely synthetic",
        detail=(
            f"{model.name} v{model.version} on {model.backbone} features: "
            f"{model.windows_used} of {model.windows} 4 s window(s) with speech, "
            f"{model.analysed_s:.1f} s after trimming silence. Above {model.band_high:.0%} "
            f"counts as likely synthetic and below {model.band_low:.0%} as no indication; both "
            "thresholds come from validation data."
        ),
        direction=direction,
        strength=strength,
    )


def flagged_spans(timeline: list[WindowScore], band_high: float) -> list[tuple[float, float]]:
    """Merged time spans of windows scoring above ``band_high``."""
    spans: list[tuple[float, float]] = []
    for w in timeline:
        if not w.used or w.probability_ai < band_high:
            continue
        if spans and w.start_s <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], w.end_s))
        else:
            spans.append((w.start_s, w.end_s))
    return spans


def timeline_evidence(model: AudioModelScore, timeline: list[WindowScore]) -> list[Evidence]:
    out: list[Evidence] = []
    spans = flagged_spans(timeline, model.band_high)
    if spans and model.probability_ai < model.band_high and model.windows > 1:
        listed = ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in spans[:6])
        out.append(
            Evidence(
                source="audio",
                code="audio.segments_high",
                title=f"{len(spans)} segment(s) score above the 'likely synthetic' band",
                detail=(
                    f"Windows at {listed} score above {model.band_high:.0%} although the clip as a "
                    "whole does not. Single windows are noisier than the clip score; listen to "
                    "these segments for spliced or replaced speech."
                ),
                direction="neutral",
                strength="info",
            )
        )
    if model.analysed_s < SHORT_SPEECH_S:
        out.append(
            Evidence(
                source="audio",
                code="audio.short",
                title="Very little speech to analyse",
                detail=(
                    f"Only {model.analysed_s:.1f} s remain after trimming silence; scores on clips "
                    "this short are less reliable."
                ),
                direction="neutral",
                strength="info",
            )
        )
    if model.windows_used < model.windows:
        out.append(
            Evidence(
                source="audio",
                code="audio.quiet_windows",
                title=f"{model.windows - model.windows_used} near-silent window(s) left out",
                detail="Windows with little speech energy are shown on the timeline but not "
                "counted in the clip score.",
                direction="neutral",
                strength="info",
            )
        )
    return out


def fuse(model: AudioModelScore | None, evidence: list[Evidence]) -> FusionResult:
    file_evidence = [e for e in evidence if e.source not in ("model", "audio")]
    shift = sum(EVIDENCE_LOGIT.get((e.direction, e.strength), 0.0) for e in file_evidence)
    shift = max(MAX_SHIFT_AUTHENTIC, min(MAX_SHIFT_AI, shift))
    if model is not None:
        p = min(max(model.probability_ai, 1e-6), 1 - 1e-6)
        score = _sigmoid(math.log(p / (1 - p)) + shift)
    else:
        score = _sigmoid(shift)
    declared_gen = [
        e for e in file_evidence if e.code in DECLARED_GENERATED and e.strength == "strong"
    ]
    declared_edit = [
        e for e in file_evidence if e.code in DECLARED_EDITED and e.strength == "strong"
    ]
    supports_ai = [e for e in file_evidence if e.direction == "ai"]
    supports_real = [e for e in file_evidence if e.direction == "authentic"]
    pm = f"{model.probability_ai:.0%}" if model else "not computed"

    if declared_gen:
        verdict = Verdict.AI_GENERATED
        score = max(score, DECLARED_SCORE_FLOOR)
        summary = (
            f"The file itself declares that it was made with AI ({declared_gen[0].title}). "
            f"Speech detector: {pm}. Declarations can be forged but rarely are; re-encoding or "
            "re-recording removes them, so the detector matters when they are missing."
        )
    elif declared_edit:
        verdict = Verdict.AI_EDITED
        score = max(score, DECLARED_SCORE_FLOOR)
        summary = (
            f"The file declares that AI was used to edit it ({declared_edit[0].title}). "
            f"Speech detector: {pm}. Edited passages may be short, so a low clip score does not "
            "contradict the declaration."
        )
    elif model is None:
        verdict = Verdict.INCONCLUSIVE
        summary = (
            "Only file forensics were run and they found no declaration of AI use. Run the "
            "speech detector for a content-based assessment."
        )
    elif score >= model.band_high:
        verdict = Verdict.LIKELY_AI_GENERATED
        summary = (
            f"The speech detector rates this voice {pm} likely to be synthetic (text-to-speech "
            "or voice conversion)"
            + (" and file metadata points the same way" if supports_ai else "")
            + ". No signed provenance confirms it, so treat this as a strong statistical "
            "indication rather than proof."
        )
    elif score <= model.band_low:
        verdict = Verdict.NO_AI_INDICATORS
        summary = (
            f"The speech detector found no sign of synthetic speech ({pm}) and the file declares "
            "no AI use. This does not prove the recording is authentic: new voice-cloning "
            "systems, short clips and heavy compression can evade detection."
        )
    else:
        verdict = Verdict.INCONCLUSIVE
        summary = (
            f"The evidence is not strong enough either way: the speech detector scores {pm}, "
            f"between its {model.band_low:.0%} 'no indication' and {model.band_high:.0%} "
            "'likely synthetic' thresholds. Noisy or heavily compressed real recordings land "
            "here, and so do voices from synthesis systems unlike the training data."
        )
    if model is not None and supports_real and model.probability_ai >= model.band_high:
        summary += " Note: recorder metadata conflicts with the detector score."
    if supports_ai and verdict is Verdict.NO_AI_INDICATORS:
        summary += " Note: some metadata hints at AI tools despite the low detector score."
    return FusionResult(verdict, VERDICT_LABELS[verdict], score, summary)
