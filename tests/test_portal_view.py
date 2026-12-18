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


JARGON = ("detector", "clip", "threshold", "probe", "provenance", "c2pa", "metadata", "model", "%")


@pytest.mark.parametrize("verdict", list(Verdict))
@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_plain_summary_is_two_lines_without_jargon(verdict: Verdict, kind: str) -> None:
    plain = view.plain_summary(verdict, kind)  # type: ignore[arg-type]
    assert plain.label
    assert len(plain.lines) == (0 if verdict == Verdict.NO_AI_INDICATORS else 2)
    words = " ".join((plain.label, *plain.lines)).lower()
    for term in JARGON:
        assert term not in words, (verdict, kind, term)


def test_plain_summary_says_why() -> None:
    edited = view.plain_summary(Verdict.LIKELY_AI_EDITED, "image")
    assert edited.label == "Likely edited by AI"
    assert "edit" in edited.lines[1]
    voice = view.plain_summary(Verdict.LIKELY_AI_GENERATED, "audio")
    assert voice.label == "Likely made by AI"
    assert "voice" in voice.lines[1]
    declared = view.plain_summary(Verdict.AI_GENERATED, "video")
    assert "inside the file" in declared.lines[1]


def test_simple_verdict_card_shows_label_and_percent() -> None:
    markup = view.simple_verdict_html(Verdict.LIKELY_AI_GENERATED, "Likely made by AI", 0.873)
    assert "mf-ai" in markup
    assert "Likely made by AI" in markup
    assert "87%" in markup
    assert "mf-scale" not in markup


@pytest.mark.parametrize(
    ("setting", "app_path", "mode"),
    [
        ("simple", "/home/me/app.py", "simple"),
        ("full", "/mount/src/mediaforensics/streamlit_app/app.py", "full"),
        ("", "/mount/src/mediaforensics/streamlit_app/app.py", "simple"),
        ("", "C:/Users/me/mediaforensics/streamlit_app/app.py", "full"),
        ("nonsense", "/home/me/app.py", "full"),
    ],
)
def test_page_mode(setting: str, app_path: str, mode: str) -> None:
    assert view.page_mode(setting, app_path) == mode


def test_no_signs_of_ai_gets_no_explanation() -> None:
    plain = view.plain_summary(Verdict.NO_AI_INDICATORS, "image")
    assert plain.label == "No signs of AI"
    assert plain.lines == ()
    assert view.plain_lines_html(plain.lines) == ""
