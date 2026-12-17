"""The PDF report: page one answers the question in plain words, page two has the detail."""

from __future__ import annotations

from typing import Any

import pytest

from mediaforensics.portal.pool import ModelPool
from mediaforensics.portal.view import report_pdf
from mediaforensics.report import layout
from mediaforensics.schemas import Verdict

from .audio_helpers import speechlike, wav_bytes
from .helpers import jpeg_bytes, noise_image
from .test_portal_pool import Counter
from .test_video_soundtrack import RATE, _mp4

pdfium = pytest.importorskip("pypdfium2")
JARGON = ("SHA-256", "CLIP", "logit", "Platt", "threshold", "probe", "runtime", "band", "codec")


def _pages(pdf: bytes) -> list[str]:
    doc = pdfium.PdfDocument(pdf)
    return [" ".join(page.get_textpage().get_text_range().split()) for page in doc]


def _report(tmp_path: Any, kind: str) -> tuple[Any, list[str]]:
    data, name = {
        "image": (jpeg_bytes(noise_image()), "holiday.jpg"),
        "video": (_mp4(speechlike(2.0, RATE)), "holiday.mp4"),
        "audio": (wav_bytes(speechlike(2.0)), "holiday.wav"),
    }[kind]
    analysis = ModelPool(loaders=Counter(tmp_path).loaders()).analyze(data, name, explain=True)
    return analysis.result, _pages(report_pdf(analysis, data))


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_first_page_is_plain_and_the_second_is_technical(tmp_path: Any, kind: str) -> None:
    result, pages = _report(tmp_path, kind)
    assert 2 <= len(pages) <= 3
    first, second = pages[0], " ".join(pages[1:])
    assert result.verdict_label in first
    assert "holiday" in first
    assert "What we checked" in first
    assert "Keep in mind" in first
    for word in JARGON:
        assert word not in first, word
    assert "Technical details" in second
    assert result.file.sha256 in second.replace(" ", "")
    for item in result.evidence:
        assert item.title in second


def test_checks_outside_the_verdict_say_so(tmp_path: Any) -> None:
    _, pages = _report(tmp_path, "video")
    assert "Sound (not part of the verdict)" in pages[0]


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
@pytest.mark.parametrize("verdict", list(Verdict))
def test_every_verdict_has_one_plain_sentence(verdict: Verdict, kind: Any) -> None:
    text = layout.plain_sentence(verdict, kind)
    assert text.endswith(".")
    assert len(text) < 130


def test_no_indicators_is_never_presented_as_proof() -> None:
    assert "not proof" in layout.plain_sentence(Verdict.NO_AI_INDICATORS, "image")


@pytest.mark.parametrize(
    ("p", "level"), [(0.1, "Low"), (0.2, "Low"), (0.5, "Unclear"), (0.8, "High"), (0.95, "High")]
)
def test_levels_follow_the_detectors_bands(p: float, level: str) -> None:
    assert layout.Check("x", p, 0.2, 0.8).level == level


def test_long_names_and_markup_in_names_are_safe() -> None:
    name = layout.short_name("a" * 200 + ".jpg")
    assert name.endswith(".jpg")
    assert len(name) <= layout.NAME_CHARS
    assert layout.safe("<b>x</b>") == "&lt;b&gt;x&lt;/b&gt;"


def test_timeline_is_on_page_one_only_when_it_changes() -> None:
    """A clip that scores the same throughout gains nothing from a wall of colour."""
    high, low = (0.0, 1.0, 0.95, True), (1.0, 2.0, 0.05, True)
    silent = (2.0, 3.0, 0.5, False)
    assert layout.varies([high, low], 0.2, 0.8)
    assert not layout.varies([high, high], 0.2, 0.8)
    assert not layout.varies([high, silent], 0.2, 0.8)


def test_detector_facts_are_not_repeated_under_evidence(tmp_path: Any) -> None:
    _, pages = _report(tmp_path, "image")
    assert "both thresholds come from validation data" not in " ".join(pages)
