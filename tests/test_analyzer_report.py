from __future__ import annotations

import pytest

from mediaforensics.analyzer import Analyzer
from mediaforensics.config import Settings
from mediaforensics.errors import FileTooLargeError
from mediaforensics.imaging import decode, to_rgb
from mediaforensics.report.pdf import build_pdf
from mediaforensics.schemas import Verdict

from .helpers import A1111_PARAMETERS, StubDetector, jpeg_bytes, noise_image, png_bytes


def test_analyze_with_detector(analyzer: Analyzer, stub_detector: StubDetector) -> None:
    result = analyzer.analyze(jpeg_bytes(noise_image()), "photo.jpg", explain=True)
    assert result.verdict is Verdict.LIKELY_AI_GENERATED
    assert result.model is not None
    assert result.model.probability_ai == pytest.approx(0.9)
    assert result.evidence[0].source == "model"
    assert result.heatmap_png and result.heatmap_png.startswith("data:image/png")
    assert result.file.filename == "photo.jpg"
    assert result.timings_ms["total"] >= result.timings_ms["decode"]
    assert result.limitations
    assert stub_detector.calls == 1


def test_analyze_without_heatmap(analyzer: Analyzer) -> None:
    result = analyzer.analyze(jpeg_bytes(noise_image()), "photo.jpg", explain=False)
    assert result.heatmap_png is None


def test_declared_metadata_wins(settings: Settings) -> None:
    analyzer = Analyzer(settings, detector=StubDetector(probability=0.05))
    data = png_bytes(noise_image(), {"parameters": A1111_PARAMETERS})
    result = analyzer.analyze(data, "gen.png")
    assert result.verdict is Verdict.AI_GENERATED
    assert result.metadata["generation_parameters"]["Steps"] == "30"


def test_forensics_only_mode(settings: Settings) -> None:
    result = Analyzer(settings, detector=None).analyze(jpeg_bytes(noise_image()), "x.jpg")
    assert result.model is None
    assert result.verdict is Verdict.INCONCLUSIVE


def test_upload_limit(settings: Settings) -> None:
    big = b"\xff" * (settings.max_upload_bytes + 1)
    with pytest.raises(FileTooLargeError):
        Analyzer(settings, detector=None).analyze(big, "big.jpg")


def test_pdf_report(analyzer: Analyzer) -> None:
    data = png_bytes(noise_image(640, 480), {"parameters": A1111_PARAMETERS})
    result = analyzer.analyze(data, "résumé – 测试.png", explain=True)
    pdf = build_pdf(result, to_rgb(decode(data)))
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 5000


def test_pdf_report_without_image_or_model(settings: Settings) -> None:
    result = Analyzer(settings, detector=None).analyze(jpeg_bytes(noise_image()), "x.jpg")
    assert build_pdf(result).startswith(b"%PDF")
