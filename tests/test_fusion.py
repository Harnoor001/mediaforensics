from __future__ import annotations

from mediaforensics.fusion import fuse
from mediaforensics.schemas import Evidence, MetadataReport, ModelResult, Signal, Verdict


def meta(*evidence: Evidence) -> MetadataReport:
    return MetadataReport(format="PNG", width=64, height=64, mode="RGB", evidence=list(evidence))


def model(p: float | None) -> ModelResult:
    return ModelResult(detector="stub", available=p is not None, probability_ai=p)


def ev(signal: Signal, strength: str, layer: str = "metadata") -> Evidence:
    return Evidence(layer=layer, code="x", signal=signal, strength=strength, message="m")  # type: ignore[arg-type]


THR = {"ai_threshold": 0.8, "real_threshold": 0.2}


def test_declaration_overrides_model() -> None:
    result = fuse(meta(ev(Signal.AI, "strong", "provenance")), [model(0.05)], **THR)
    assert result.verdict is Verdict.DECLARED_AI_GENERATED
    assert result.score is not None and result.score >= 0.99
    assert "did not flag" in result.summary


def test_model_bands() -> None:
    assert fuse(meta(), [model(0.95)], **THR).verdict is Verdict.LIKELY_AI_GENERATED
    assert fuse(meta(), [model(0.05)], **THR).verdict is Verdict.NO_AI_INDICATORS
    assert fuse(meta(), [model(0.5)], **THR).verdict is Verdict.INCONCLUSIVE


def test_no_model_is_inconclusive_without_score() -> None:
    result = fuse(meta(), [model(None)], **THR)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.score is None


def test_no_model_mentions_weak_hint() -> None:
    result = fuse(meta(ev(Signal.AI, "weak")), [model(None)], **THR)
    assert "weaker AI indicator" in result.summary


def test_weak_ai_hint_nudges_score_up() -> None:
    base = fuse(meta(), [model(0.5)], **THR).score
    nudged = fuse(meta(ev(Signal.AI, "weak")), [model(0.5)], **THR).score
    assert base is not None and nudged is not None and nudged > base


def test_signed_capture_claim_nudges_down_but_unsigned_does_not() -> None:
    base = fuse(meta(), [model(0.5)], **THR).score
    signed = fuse(meta(ev(Signal.CAPTURE, "moderate", "provenance")), [model(0.5)], **THR).score
    unsigned = fuse(meta(ev(Signal.CAPTURE, "weak")), [model(0.5)], **THR).score
    assert signed is not None and base is not None and signed < base
    assert unsigned == base


def test_model_evidence_added() -> None:
    result = fuse(meta(), [model(0.9)], **THR)
    assert any(e.layer == "model" for e in result.evidence)
