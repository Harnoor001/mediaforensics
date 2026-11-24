"""Combine metadata, provenance and model outputs into one verdict.

Rules, in order:

1. Strong AI evidence (the file declares itself AI-generated) gives
   ``declared_ai_generated`` regardless of the model.
2. Otherwise, if a model is available, its calibrated log-odds are nudged by the weaker
   metadata evidence and compared with the decision thresholds.
3. Without a model, the result is ``inconclusive``: metadata alone can show that a file
   is AI-generated, but never that it is not.

The nudges in ``_LOGIT_NUDGE`` are hand-set priors. Replace them with weights learned on
a validation set once the audio and video layers exist and there is more than one model.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.special import expit, logit

from mediaforensics.schemas import (
    Evidence,
    MetadataReport,
    ModelResult,
    Signal,
    Strength,
    Verdict,
)

_LOGIT_NUDGE: dict[tuple[Signal, str], float] = {
    (Signal.AI, "moderate"): 1.0,
    (Signal.AI, "weak"): 0.3,
    # A capture claim inside a *validly signed* C2PA manifest (cameras such as Leica,
    # Sony and Nikon can sign at capture). Unsigned capture claims get no weight.
    (Signal.CAPTURE, "moderate"): -1.0,
}
DECLARED_SCORE_FLOOR = 0.99


@dataclass(frozen=True)
class FusionResult:
    verdict: Verdict
    score: float | None
    summary: str
    evidence: list[Evidence]


def _model_evidence(result: ModelResult, ai_threshold: float) -> Evidence | None:
    if not result.available or result.probability_ai is None:
        return None
    p = result.probability_ai
    strength: Strength = "strong" if p >= ai_threshold else "moderate" if p >= 0.5 else "info"
    return Evidence(
        layer="model",
        code=f"model.{result.detector}",
        signal=Signal.AI if p >= 0.5 else Signal.INFO,
        strength=strength,
        message=f"Image model estimates a {p:.0%} probability that the image is AI-generated.",
        details={"probability_ai": round(p, 4), "version": result.version},
    )


def fuse(
    metadata: MetadataReport,
    models: list[ModelResult],
    ai_threshold: float,
    real_threshold: float,
) -> FusionResult:
    evidence = list(metadata.evidence)
    for result in models:
        ev = _model_evidence(result, ai_threshold)
        if ev is not None:
            evidence.append(ev)

    available = [m for m in models if m.available and m.probability_ai is not None]
    declared = [e for e in metadata.evidence if e.signal is Signal.AI and e.strength == "strong"]

    if declared:
        model_p = max((m.probability_ai or 0.0 for m in available), default=0.0)
        summary = f"The file declares itself AI-generated: {declared[0].message}"
        if available and model_p < 0.5:
            summary += " The image model alone did not flag it, which is common for declared files."
        return FusionResult(
            Verdict.DECLARED_AI_GENERATED, max(model_p, DECLARED_SCORE_FLOOR), summary, evidence
        )

    if not available:
        hints = [e for e in metadata.evidence if e.signal is Signal.AI]
        summary = "Inconclusive: no trained image model is loaded, so only metadata was checked"
        summary += (
            f", and it holds a weaker AI indicator: {hints[0].message}"
            if hints
            else ", and it holds no AI declaration."
        )
        return FusionResult(Verdict.INCONCLUSIVE, None, summary, evidence)

    # One image model today; average log-odds once there are several.
    base = sum(float(logit(min(max(m.probability_ai or 0.5, 1e-6), 1 - 1e-6))) for m in available)
    log_odds = base / len(available)
    log_odds += sum(_LOGIT_NUDGE.get((e.signal, e.strength), 0.0) for e in metadata.evidence)
    score = float(expit(log_odds))

    if score >= ai_threshold:
        verdict = Verdict.LIKELY_AI_GENERATED
        summary = f"Likely AI-generated (score {score:.0%})."
    elif score <= real_threshold:
        verdict = Verdict.NO_AI_INDICATORS
        summary = (
            f"No indicators of AI generation found (score {score:.0%}). "
            "This does not prove the image is authentic."
        )
    else:
        verdict = Verdict.INCONCLUSIVE
        summary = (
            f"Inconclusive (score {score:.0%}, between the {real_threshold:.0%} and "
            f"{ai_threshold:.0%} decision thresholds)."
        )
    return FusionResult(verdict, score, summary, evidence)
