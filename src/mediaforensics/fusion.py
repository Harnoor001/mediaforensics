"""Combine the detector's score with file evidence into one verdict.

The detector gives a calibrated log-odds. Each piece of file evidence shifts
those log-odds by a fixed amount depending on its direction and strength, and
the result is mapped back to a probability. Declarations that cannot happen by
accident (signed C2PA, IPTC source type, embedded generation parameters)
decide the verdict on their own. Every weight is listed here so the logic can
be audited.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from mediaforensics.schemas import VERDICT_LABELS, Evidence, FaceSwapResult, ModelScore, Verdict

EVIDENCE_LOGIT: dict[tuple[str, str], float] = {
    ("ai", "strong"): 5.0,
    ("ai", "moderate"): 2.0,
    ("ai", "weak"): 0.5,
    ("authentic", "strong"): -4.0,
    ("authentic", "moderate"): -1.5,
    ("authentic", "weak"): -0.5,
}
MAX_SHIFT_AI = 8.0
MAX_SHIFT_AUTHENTIC = -5.0

DECLARED_GENERATED = {
    "c2pa.ai_generated",
    "xmp.ai_generated",
    "png.sd_parameters",
    "exif.sd_parameters",
    "jpeg.sd_parameters",
    "png.comfyui_workflow",
    "png.generator_metadata",
    "meta.ai_tool",
}
DECLARED_EDITED = {"c2pa.ai_edited", "xmp.ai_edited"}


@dataclass
class FusionResult:
    verdict: Verdict
    verdict_label: str
    score: float
    summary: str


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def model_evidence(model: ModelScore) -> Evidence:
    p = model.probability_ai
    if p >= model.band_high:
        direction, strength = "ai", ("strong" if p >= 0.95 else "moderate")
    elif p <= model.band_low:
        direction, strength = "authentic", ("moderate" if p <= 0.05 else "weak")
    else:
        direction, strength = "neutral", "weak"
    reads = f" features of the whole image, averaged over {model.crops} crop(s)"
    origin = "both thresholds come from validation data"
    if "commfor" in model.name:
        reads = (
            f": CLIP reads the whole image in {model.crops} crop(s) and Community Forensics "
            "reads the central 384 px at native resolution"
        )
        origin = "both thresholds were set on v1.1's validation data and kept since"
    return Evidence(
        source="model",
        code="model.score",
        title=f"Content detector rates the image {p:.0%} likely AI-generated",
        detail=(
            f"{model.name} v{model.version} on {model.backbone}{reads}. "
            f"Above {model.band_high:.0%} counts as likely AI and below "
            f"{model.band_low:.0%} as no indication; {origin}."
        ),
        direction=direction,
        strength=strength,
    )


def edit_evidence(model: ModelScore) -> Evidence:
    p = model.probability_ai
    if p >= model.band_high:
        direction, strength = "ai", ("strong" if p >= 0.95 else "moderate")
    elif p <= model.band_low:
        # Clean pixels say little about content generated elsewhere, so this stays weak.
        direction, strength = "authentic", "weak"
    else:
        direction, strength = "neutral", "weak"
    return Evidence(
        source="model",
        code="model.edit_score",
        title=f"Pixel-level detector rates the image {p:.0%} likely AI-rendered",
        detail=(
            f"{model.name} v{model.version}: {model.crops} patches of 224 px at the image's own "
            "resolution. AI photo editors such as Gemini or ChatGPT re-render every pixel of a "
            "real photo, leaving texture traces even where the content still looks real. Above "
            f"{model.band_high:.0%} counts as likely AI-edited and below {model.band_low:.0%} as "
            "no indication; both thresholds come from validation data."
        ),
        direction=direction,
        strength=strength,
    )


def face_swap_evidence(
    faces: list[FaceSwapResult], threshold: float, name: str, in_verdict: bool = False
) -> Evidence:
    """The face-swap detector's most suspicious face.

    Information only unless ``MF_FACESWAP_IN_VERDICT`` is on (``in_verdict``); then it is
    moderate evidence and its score enters the fusion (:func:`face_swap_gated`).
    """
    p = max(f.probability_face_swap for f in faces)
    return Evidence(
        source="model",
        code="model.face_swap",
        title=f"Face-swap detector rates the most suspicious face {p:.0%} likely swapped",
        detail=(
            f"{name}: a ResNet face classifier trained on FaceForensics++ face swaps and "
            f"re-enactments, run on {len(faces)} face(s) found in the photo. Its threshold is "
            f"{threshold:.0%}; it is weak on face-swap tools it was not trained on. "
            + (GATED_IN if in_verdict else GATED_OUT)
        ),
        direction="ai" if p >= threshold else "neutral",
        strength="moderate" if in_verdict else "info",
    )


GATED_IN = "Its score is part of the verdict."
GATED_OUT = "Shown for information only; it does not change the verdict."


@dataclass(frozen=True)
class GatedScore:
    """A newer detector's score that feeds the verdict only when its ``MF_*_IN_VERDICT``
    setting is on (see docs/evaluation/merge/gate.md).

    The score, shifted by the file evidence like the other detectors, enters the
    max-of-scores fusion. At or above ``band_high`` it flags the file (``verdict``); between
    the bands it makes the verdict inconclusive. A detector with a single threshold has
    ``band_low == band_high``.
    """

    label: str
    probability: float
    band_low: float
    band_high: float
    verdict: Verdict
    finding: str


def face_swap_gated(probability: float, threshold: float) -> GatedScore:
    """The face-swap detector's most suspicious face as a verdict input."""
    return GatedScore(
        label="face-swap detector",
        probability=probability,
        band_low=threshold,
        band_high=threshold,
        verdict=Verdict.LIKELY_AI_EDITED,
        finding=(
            f"The face-swap detector rates a face {probability:.0%} likely swapped (its "
            f"threshold is {threshold:.0%}). This pattern fits a face swap or re-enactment "
            "of a real person. The detector is uncalibrated and was trained on FaceForensics++ "
            "only, and no signed provenance confirms it, so treat it as an indication rather "
            "than proof."
        ),
    )


def gated_scores(gated: Sequence[GatedScore], shift: float) -> list[tuple[GatedScore, float]]:
    """Each gated score with the file-evidence shift applied."""
    out = []
    for g in gated:
        p = min(max(g.probability, 1e-6), 1 - 1e-6)
        out.append((g, _sigmoid(math.log(p / (1 - p)) + shift)))
    return out


def gated_unsure(scored: list[tuple[GatedScore, float]]) -> list[str]:
    """Inconclusive-summary parts for gated scores between their bands."""
    return [
        f"the {g.label} is unsure ({g.probability:.0%}, between {g.band_low:.0%} and "
        f"{g.band_high:.0%})"
        for g, s in scored
        if g.band_low < s < g.band_high
    ]


# Signed or embedded declarations of AI use settle the verdict; the score then
# reflects the declaration rather than the detectors (which stay visible in
# the evidence and in ``model`` / ``edit_model``).
DECLARED_SCORE_FLOOR = 0.99


def _fused(model: ModelScore | None, shift: float) -> float | None:
    if model is None:
        return None
    p = min(max(model.probability_ai, 1e-6), 1 - 1e-6)
    return _sigmoid(math.log(p / (1 - p)) + shift)


def _between(model: ModelScore) -> str:
    return (
        f"{model.probability_ai:.0%}, between its {model.band_low:.0%} 'no indication' and "
        f"{model.band_high:.0%} 'likely AI' thresholds"
    )


def _inconclusive_summary(
    model: ModelScore | None, edit_model: ModelScore | None, c_low: bool, e_low: bool
) -> str:
    """Say which detector is unsure, so a borderline score is not read as a finding."""
    if model is not None and edit_model is not None and e_low:
        return (
            f"The pixel-level detector found no sign of AI editing "
            f"({edit_model.probability_ai:.0%}), but the content detector is unsure "
            f"({_between(model)}). It cannot tell whether the scene was generated, so the "
            "evidence is not strong enough either way. Some real photos land here, and so do "
            "some images from generators the detector has not seen."
        )
    if model is not None and edit_model is not None and c_low:
        return (
            f"The content detector sees a plausible real scene ({model.probability_ai:.0%}), "
            f"but the pixel-level detector is unsure ({_between(edit_model)}). A light AI "
            "edit can cause this, and so can strong filters, beauty modes or heavy "
            "recompression; the evidence is not strong enough either way."
        )
    parts = [
        f"{name} {_between(m)}"
        for name, m in (("content detector", model), ("pixel-level detector", edit_model))
        if m is not None
    ]
    return "The evidence is not strong enough either way: " + "; ".join(parts) + "."


def fuse(
    model: ModelScore | None,
    evidence: list[Evidence],
    edit_model: ModelScore | None = None,
    gated: Sequence[GatedScore] = (),
) -> FusionResult:
    """``gated`` holds the newer scores whose ``MF_*_IN_VERDICT`` setting is on."""
    file_evidence = [e for e in evidence if e.source != "model"]
    shift = sum(EVIDENCE_LOGIT.get((e.direction, e.strength), 0.0) for e in file_evidence)
    shift = max(MAX_SHIFT_AUTHENTIC, min(MAX_SHIFT_AI, shift))
    score_c = _fused(model, shift)
    score_e = _fused(edit_model, shift)
    g_scored = gated_scores(gated, shift)
    scores = [s for s in (score_c, score_e) if s is not None] + [s for _, s in g_scored]
    score = max(scores) if scores else _sigmoid(shift)

    declared_gen = [
        e for e in file_evidence if e.code in DECLARED_GENERATED and e.strength == "strong"
    ]
    declared_edit = [
        e for e in file_evidence if e.code in DECLARED_EDITED and e.strength == "strong"
    ]
    supports_ai = [e for e in file_evidence if e.direction == "ai"]
    supports_real = [e for e in file_evidence if e.direction == "authentic"]
    pc = f"{model.probability_ai:.0%}" if model else "not computed"
    pe = f"{edit_model.probability_ai:.0%}" if edit_model else "not computed"
    detectors = f"Content detector: {pc}; pixel-level edit detector: {pe}."
    c_high = model is not None and score_c is not None and score_c >= model.band_high
    e_high = edit_model is not None and score_e is not None and score_e >= edit_model.band_high
    c_low = model is None or (score_c is not None and score_c <= model.band_low)
    e_low = edit_model is None or (score_e is not None and score_e <= edit_model.band_low)
    g_high = [g for g, s in g_scored if s >= g.band_high]
    g_unsure = gated_unsure(g_scored)

    if declared_gen:
        verdict = Verdict.AI_GENERATED
        score = max(score, DECLARED_SCORE_FLOOR)
        summary = (
            f"The file itself declares that it was made with AI ({declared_gen[0].title}). "
            f"{detectors} Declarations like this can be forged, but rarely are, because they "
            "make an image look less authentic. Screenshots and re-uploads remove them, so "
            "the detectors matter when they are missing."
        )
    elif declared_edit:
        verdict = Verdict.AI_EDITED
        score = max(score, DECLARED_SCORE_FLOOR)
        summary = (
            f"The file declares that AI was used to edit it ({declared_edit[0].title}). "
            f"{detectors} Edited regions may be small, so low detector scores do not "
            "contradict the declaration."
        )
    elif model is None and edit_model is None:
        verdict = Verdict.INCONCLUSIVE
        summary = (
            "Only file forensics were run and they found no declaration of AI use. "
            "Run the detectors for a content-based assessment."
        )
    elif c_high:
        verdict = Verdict.LIKELY_AI_GENERATED
        summary = (
            f"The content detector rates this image {pc} likely to be AI-generated"
            + (" and the pixel-level detector agrees" if e_high else "")
            + (" and file metadata points the same way" if supports_ai else "")
            + ". No signed provenance confirms it, so treat this as a strong statistical "
            "indication rather than proof."
        )
    elif e_high:
        verdict = Verdict.LIKELY_AI_EDITED
        summary = (
            f"The pixel-level detector found traces of AI rendering ({pe}) although the "
            f"content detector sees a plausible real scene ({pc}). This pattern is typical of "
            "a real photo edited or re-rendered with an AI photo editor such as Gemini or "
            "ChatGPT; a fully generated image can look like this too. No signed provenance "
            "confirms it, so treat it as a strong indication rather than proof."
        )
    elif g_high:
        verdict = g_high[0].verdict
        summary = f"{g_high[0].finding} {detectors}"
    elif c_low and e_low and not g_unsure:
        verdict = Verdict.NO_AI_INDICATORS
        summary = (
            f"Neither detector found signs of AI generation or editing ({detectors[:-1]}) and "
            "the file declares no AI use. This does not prove the image is authentic: new "
            "generators, small local edits and heavy recompression can evade detection."
        )
    elif c_low and e_low:
        verdict = Verdict.INCONCLUSIVE
        summary = "The evidence is not strong enough either way: " + "; ".join(g_unsure) + "."
    else:
        verdict = Verdict.INCONCLUSIVE
        summary = _inconclusive_summary(model, edit_model, c_low, e_low)
    raw_high = (
        (model is not None and model.probability_ai >= model.band_high)
        or (edit_model is not None and edit_model.probability_ai >= edit_model.band_high)
        or any(g.probability >= g.band_high for g in gated)
    )
    if supports_real and raw_high:
        summary += " Note: camera or capture metadata conflicts with the detector score."
    if supports_ai and verdict is Verdict.NO_AI_INDICATORS:
        summary += " Note: some metadata hints at AI tools despite the low detector scores."
    return FusionResult(verdict, VERDICT_LABELS[verdict], score, summary)
