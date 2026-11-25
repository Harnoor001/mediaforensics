"""Tests that load the real CLIP backbone. Run with ``pytest -m slow``."""

from __future__ import annotations

import numpy as np
import pytest

from mediaforensics.config import DEFAULT_EDIT_WEIGHTS_DIR, DEFAULT_WEIGHTS_DIR, Settings
from mediaforensics.imaging import crop_views, normalize_batch

from .helpers import noise_image

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def backbone():
    from mediaforensics.detectors.backbone import ClipBackbone

    return ClipBackbone(runtime="torch")


def test_feature_shape(backbone) -> None:
    _, _, crops = crop_views(noise_image(448, 224))
    feats = backbone.features(normalize_batch(crops))
    assert feats.shape == (2, backbone.feature_dim)
    assert backbone.feature_dim == 4 * 1024 + 768
    assert np.isfinite(feats).all()


def test_relevance_maps(backbone) -> None:
    _, _, crops = crop_views(noise_image(224, 224))
    batch = normalize_batch(crops)
    import torch

    def score(features: torch.Tensor) -> torch.Tensor:
        return features[:, :10].sum(dim=1)

    maps, logits = backbone.relevance_maps(batch, score)
    assert maps.shape == (1, 16, 16)
    assert (maps >= 0).all()
    assert logits.shape == (1,)


@pytest.mark.skipif(
    not (DEFAULT_WEIGHTS_DIR / "probe.safetensors").is_file(), reason="no bundled probe"
)
def test_bundled_detector_end_to_end() -> None:
    from mediaforensics.detectors.image import ClipProbeDetector

    detector = ClipProbeDetector.from_settings(Settings(runtime="torch"))
    det = detector.predict(noise_image(640, 480), explain=True)
    assert 0.0 <= det.probability <= 1.0
    assert det.crops == 2
    assert det.heatmap is not None
    assert det.heatmap.shape == (224, 299)


@pytest.mark.skipif(
    not (DEFAULT_EDIT_WEIGHTS_DIR / "probe.safetensors").is_file(), reason="no bundled edit probe"
)
def test_bundled_analyzer_runs_both_detectors() -> None:
    import io

    from mediaforensics.analyzer import Analyzer

    analyzer = Analyzer.from_settings(Settings(runtime="torch"))
    assert analyzer.edit_detector is not None
    assert analyzer.edit_detector.backbone is analyzer.detector.backbone  # type: ignore[union-attr]
    buf = io.BytesIO()
    noise_image(900, 600).save(buf, format="PNG")
    result = analyzer.analyze(buf.getvalue(), "noise.png", explain=True)
    assert result.model is not None and result.edit_model is not None
    assert result.edit_model.crops == 4
    assert result.edit_heatmap_png is not None
