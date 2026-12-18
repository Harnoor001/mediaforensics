from __future__ import annotations

import pytest

from mediaforensics.fusion import fuse, model_evidence
from mediaforensics.schemas import Evidence, ModelScore, Verdict


def model(p: float) -> ModelScore:
    return ModelScore(
        name="m",
        version="1",
        backbone="b",
        runtime="r",
        probability_ai=p,
        logit=0.0,
        threshold=0.5,
        band_low=0.2,
        band_high=0.8,
        crops=1,
    )


def ev(code: str, direction: str, strength: str, source: str = "png") -> Evidence:
    return Evidence(
        source=source,  # type: ignore[arg-type]
        code=code,
        title=code,
        detail="d",
        direction=direction,  # type: ignore[arg-type]
        strength=strength,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (0.95, Verdict.LIKELY_AI_GENERATED),
        (0.5, Verdict.INCONCLUSIVE),
        (0.05, Verdict.NO_AI_INDICATORS),
        (0.81, Verdict.LIKELY_AI_GENERATED),
        (0.19, Verdict.NO_AI_INDICATORS),
    ],
)
def test_bands_without_file_evidence(p: float, expected: Verdict) -> None:
    result = fuse(model(p), [])
    assert result.verdict is expected
    assert result.score == pytest.approx(p, abs=1e-6)


def test_declared_generation_overrides_low_score() -> None:
    result = fuse(model(0.01), [ev("png.sd_parameters", "ai", "strong")])
    assert result.verdict is Verdict.AI_GENERATED
    assert result.score > 0.5


def test_declared_edit() -> None:
    result = fuse(model(0.3), [ev("c2pa.ai_edited", "ai", "strong", "c2pa")])
    assert result.verdict is Verdict.AI_EDITED


def test_moderate_declaration_does_not_decide_alone() -> None:
    result = fuse(model(0.3), [ev("c2pa.ai_generated", "ai", "moderate", "c2pa")])
    assert result.verdict is not Verdict.AI_GENERATED
    assert result.score > 0.3


def test_camera_evidence_lowers_score_and_flags_conflict() -> None:
    plain = fuse(model(0.85), [])
    camera = fuse(model(0.85), [ev("exif.camera", "authentic", "weak", "exif")])
    assert camera.score < plain.score
    assert "conflicts" in camera.summary


def test_model_evidence_is_ignored_by_fusion() -> None:
    m = model(0.5)
    assert fuse(m, [model_evidence(m)]).score == pytest.approx(0.5)


def test_no_model_is_inconclusive() -> None:
    result = fuse(None, [ev("exif.camera", "authentic", "weak", "exif")])
    assert result.verdict is Verdict.INCONCLUSIVE


def test_extreme_probabilities_do_not_overflow() -> None:
    assert fuse(model(1.0), []).verdict is Verdict.LIKELY_AI_GENERATED
    assert fuse(model(0.0), []).verdict is Verdict.NO_AI_INDICATORS


def test_model_evidence_direction() -> None:
    assert model_evidence(model(0.97)).direction == "ai"
    assert model_evidence(model(0.5)).direction == "neutral"
    assert model_evidence(model(0.03)).direction == "authentic"


def test_model_evidence_says_what_the_fused_model_reads() -> None:
    plain = model_evidence(model(0.5)).detail
    fused = model_evidence(model(0.5).model_copy(update={"name": "clip-commfor-image-fusion"}))
    assert "Community Forensics" not in plain
    assert "central 384 px at native resolution" in fused.detail
