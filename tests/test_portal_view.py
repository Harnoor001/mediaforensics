"""What the portal shows: detector rows, file facts, escaping, downloads."""

from __future__ import annotations

from typing import Any

import pytest

from mediaforensics.analyzer import Analyzer
from mediaforensics.portal import view
from mediaforensics.portal.pool import ModelPool, PortalAnalysis
from mediaforensics.schemas import Evidence, Verdict

from .audio_helpers import speechlike, wav_bytes
from .helpers import jpeg_bytes, noise_image
from .test_portal_pool import Counter
from .test_video_soundtrack import RATE, _mp4


@pytest.fixture
def pool(tmp_path: Any) -> ModelPool:
    return ModelPool(loaders=Counter(tmp_path).loaders())


def test_image_rows_and_facts(pool: ModelPool) -> None:
    result = pool.analyze(jpeg_bytes(noise_image(320, 240)), "cat.jpg").result
    rows = view.detector_rows(result)
    assert [r.name for r in rows] == ["Content"]
    assert rows[0].probability == result.model.probability_ai
    facts = dict(view.facts(result))
    assert facts["Dimensions"] == "320 × 240"
    assert facts["SHA-256"] == result.file.sha256


def test_video_rows_mark_the_soundtrack_as_information(pool: ModelPool) -> None:
    result = pool.analyze(_mp4(speechlike(2.0, RATE)), "a.mp4").result
    rows = {r.name: r for r in view.detector_rows(result)}
    assert not rows["AI-generated video"].info_only
    assert rows["Soundtrack speech"].info_only
    assert dict(view.facts(result))["Resolution"] == "160 × 120"


def test_audio_rows(pool: ModelPool) -> None:
    result = pool.analyze(wav_bytes(speechlike(2.0)), "a.wav").result
    assert [r.name for r in view.detector_rows(result)] == ["Synthetic speech"]
    assert dict(view.facts(result))["Sample rate"] == "16000 Hz"


def test_text_from_the_file_is_escaped() -> None:
    nasty = "<script>alert(1)</script>"
    item = Evidence(
        source="exif", code="x", title=nasty, detail=nasty, direction="ai", strength="weak"
    )
    row = view.DetectorRow(name=nasty, detail=nasty, probability=0.4, low=0.2, high=0.8)
    for markup in (
        view.evidence_html([item]),
        view.detectors_html([row]),
        view.verdict_html(Verdict.INCONCLUSIVE, nasty, 0.5, 0.2, 0.8),
        view.facts_html([("Name", nasty)]),
    ):
        assert "<script" not in markup
        assert "&lt;script&gt;" in markup


@pytest.mark.parametrize(
    ("verdict", "tone"),
    [
        (Verdict.LIKELY_AI_GENERATED, "ai"),
        (Verdict.AI_EDITED, "ai"),
        (Verdict.INCONCLUSIVE, "mid"),
        (Verdict.NO_AI_INDICATORS, "real"),
    ],
)
def test_verdict_tone(verdict: Verdict, tone: str) -> None:
    assert view.tone(verdict) == tone
    assert f"mf-{tone}" in view.verdict_html(verdict, "label", 0.5, 0.2, 0.8)


def test_scale_handles_missing_bands() -> None:
    assert "mf-band" not in view.scale_html(0.3, None, None)
    assert "left:30.0%" in view.scale_html(0.3, 0.2, 0.8)


def test_safe_stem_keeps_downloads_tidy() -> None:
    assert view.safe_stem("../../my clip (1).mp4", "video") == "my_clip__1_"
    assert view.safe_stem(".mp4", "video") == "video"


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_pdf_report_for_every_media_type(pool: ModelPool, kind: str) -> None:
    data, name = {
        "image": (jpeg_bytes(noise_image()), "a.jpg"),
        "video": (_mp4(None), "a.mp4"),
        "audio": (wav_bytes(speechlike(2.0)), "a.wav"),
    }[kind]
    analysis: PortalAnalysis = pool.analyze(data, name)
    assert analysis.media == kind
    assert view.report_pdf(analysis, data).startswith(b"%PDF")


def test_data_uri_bytes_round_trip(settings: Any, stub_detector: Any) -> None:
    result = Analyzer(settings, stub_detector).analyze(
        jpeg_bytes(noise_image()), "a.jpg", explain=True
    )
    assert result.heatmap_png is not None
    assert view.data_uri_bytes(result.heatmap_png)[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0")
