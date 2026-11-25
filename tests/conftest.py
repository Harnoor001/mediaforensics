from __future__ import annotations

from pathlib import Path

import pytest

from mediaforensics.analyzer import Analyzer
from mediaforensics.config import Settings

from .helpers import StubDetector


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(weights_dir=tmp_path / "weights", max_upload_mb=2, max_pixels=4_000_000)


@pytest.fixture
def stub_detector() -> StubDetector:
    return StubDetector(probability=0.9)


@pytest.fixture
def analyzer(settings: Settings, stub_detector: StubDetector) -> Analyzer:
    return Analyzer(settings, detector=stub_detector)
