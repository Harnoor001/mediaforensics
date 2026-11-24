from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaforensics.detectors.clip_image import make_crops
from mediaforensics.detectors.image_detector import ClipImageDetector
from mediaforensics.detectors.linear_head import LinearHead
from mediaforensics.settings import Settings
from tests.conftest import REGISTRY


class FixedEmbedder:
    backbone = "test/backbone"
    crops = 1
    dim = 4

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        return np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(images), 1))


def make_head(policy: str = "research", backbone: str = "test/backbone") -> LinearHead:
    return LinearHead(
        mean=np.zeros(4),
        scale=np.ones(4),
        coef=np.array([2.0, 0.0, 0.0, 0.0]),
        intercept=0.0,
        meta={
            "head_id": "h1",
            "backbone": backbone,
            "license_policy": policy,
            "thresholds": {"ai_threshold": 0.9, "real_threshold": 0.1},
        },
    )


def settings_for(tmp_path: Path, **kwargs: object) -> Settings:
    return Settings(
        image_head_path=tmp_path / "head.npz",
        clip_model_id="test/backbone",
        datasets_registry=REGISTRY,
        _env_file=None,  # type: ignore[call-arg]
        **kwargs,  # type: ignore[arg-type]
    )


def test_missing_head_reports_unavailable(tmp_path: Path) -> None:
    det = ClipImageDetector(settings_for(tmp_path))
    status = det.status()
    assert not status.available
    assert status.note is not None and "No trained image head" in status.note
    assert det.thresholds() is None


def test_head_loaded_from_disk(tmp_path: Path) -> None:
    make_head().save(tmp_path / "head.npz")
    det = ClipImageDetector(settings_for(tmp_path), embedder=FixedEmbedder())
    result = det.predict(Image.new("RGB", (32, 32)))
    assert result.available
    assert result.probability_ai == pytest.approx(1 / (1 + np.exp(-2.0)))
    assert det.thresholds() == {"ai_threshold": 0.9, "real_threshold": 0.1}


def test_commercial_deployment_refuses_research_head(tmp_path: Path) -> None:
    det = ClipImageDetector(
        settings_for(tmp_path, license_policy="commercial"), head=make_head("research")
    )
    status = det.status()
    assert not status.available and status.note is not None and "commercial" in status.note


def test_backbone_mismatch_refused(tmp_path: Path) -> None:
    det = ClipImageDetector(settings_for(tmp_path), head=make_head(backbone="other/model"))
    assert not det.status().available


@pytest.mark.parametrize(("size", "n"), [((300, 260), 1), ((300, 260), 5), ((100, 50), 5)])
def test_make_crops_shapes(size: tuple[int, int], n: int) -> None:
    crops = make_crops(Image.new("RGB", size, (128, 128, 128)), n)
    assert crops.shape == (n, 3, 224, 224)
    assert crops.dtype == np.float32


def test_make_crops_rejects_bad_count() -> None:
    with pytest.raises(ValueError):
        make_crops(Image.new("RGB", (224, 224)), 3)


@pytest.mark.ml
def test_clip_embedder_with_tiny_random_model() -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from mediaforensics.detectors.clip_image import ClipImageEmbedder

    config = transformers.CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=224,
        patch_size=32,
        projection_dim=16,
    )
    model = transformers.CLIPVisionModelWithProjection(config)
    embedder = ClipImageEmbedder("tiny", device="cpu", crops=5, model=model)
    feats = embedder.embed([Image.new("RGB", (300, 240), "red"), Image.new("RGB", (240, 300))])
    assert feats.shape == (2, 16)
    np.testing.assert_allclose(np.linalg.norm(feats, axis=1), 1.0, atol=1e-5)
