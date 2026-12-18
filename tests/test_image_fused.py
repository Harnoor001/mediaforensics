"""Fused image detector: CLIP-L probe + fine-tuned Community Forensics on a native centre crop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaforensics.config import CLIP_PROBE_WEIGHTS_DIR, DEFAULT_WEIGHTS_DIR, Settings
from mediaforensics.detectors.image import (
    ClipProbeDetector,
    FusedImageDetector,
    load_image_detector,
)
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.portal.view import content_detail
from mediaforensics.video.commfor import native_crop
from mediaforensics.video.detector import FusionParams
from tests.helpers import make_probe

DIM = 8


class StubBackbone:
    feature_dim = DIM
    runtime = "stub"

    def features(self, batch: object) -> np.ndarray:
        arr = np.asarray(batch, dtype=np.float32)
        means = arr.reshape(arr.shape[0], -1).mean(axis=1)
        return np.repeat(means[:, None], DIM, axis=1) + np.arange(DIM, dtype=np.float32)


class StubCommFor:
    arch = "stub/commfor"

    def __init__(self) -> None:
        self.seen: list[tuple[int, int]] = []

    def logits(self, crops: list[Image.Image], batch_size: int = 8) -> np.ndarray:
        self.seen += [c.size for c in crops]
        return np.array([np.asarray(c, np.float32).mean() / 64.0 - 1.0 for c in crops])


def _noise(w: int, h: int, seed: int = 0) -> Image.Image:
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


FUSION = FusionParams(w_clip=0.8, w_commfor=0.3, bias=-0.2)


def _detectors(platt_a: float = 1.0, platt_b: float = 0.0):
    probe = make_probe(DIM, platt_a=platt_a, platt_b=platt_b, band_low=0.2, band_high=0.8)
    plain = ClipProbeDetector(probe, StubBackbone())  # type: ignore[arg-type]
    commfor = StubCommFor()
    fused = FusedImageDetector(probe, StubBackbone(), commfor, FUSION)  # type: ignore[arg-type]
    return plain, fused, commfor


def test_fused_score_adds_commfor_logit_of_the_native_centre_crop() -> None:
    plain, fused, commfor = _detectors(platt_a=0.9, platt_b=0.1)
    img = _noise(1600, 1000)
    clip_logit = plain.predict(img).logit
    c = float(StubCommFor().logits([native_crop(img)])[0])
    z = 0.8 * clip_logit + 0.3 * c - 0.2
    d = fused.predict(img)
    assert commfor.seen == [(384, 384)]
    assert d.logit == pytest.approx(z, abs=1e-6)
    assert d.calibrated_logit == pytest.approx(0.9 * z + 0.1, abs=1e-6)
    assert d.probability == pytest.approx(1 / (1 + np.exp(-(0.9 * z + 0.1))), abs=1e-6)
    assert d.crops == plain.predict(img).crops


def test_fused_detector_names_both_models() -> None:
    _, fused, _ = _detectors()
    assert fused.name == "clip-commfor-image-fusion"
    assert "Community Forensics" in fused.backbone_id


def test_loader_returns_plain_probe_without_fusion_file(tmp_path: Path) -> None:
    probe = make_probe(DIM)
    det = load_image_detector(tmp_path, probe, StubBackbone())  # type: ignore[arg-type]
    assert type(det) is ClipProbeDetector


def test_loader_returns_fused_detector_with_fusion_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fusion.json").write_text(
        json.dumps({"w_clip": 0.8, "w_commfor": 0.3, "bias": -0.2}), encoding="utf-8"
    )
    loaded: list[Path] = []

    class FakeCommFor(StubCommFor):
        def __init__(self, weights: Path, num_threads: int | None = None) -> None:
            super().__init__()
            loaded.append(weights)

    monkeypatch.setattr("mediaforensics.video.commfor.CommForModel", FakeCommFor)
    det = load_image_detector(tmp_path, make_probe(DIM), StubBackbone())  # type: ignore[arg-type]
    assert isinstance(det, FusedImageDetector)
    assert det.fusion == FUSION
    assert loaded == [tmp_path / "commfor.safetensors"]


def test_settings_point_probe_only_users_at_the_plain_probe(tmp_path: Path) -> None:
    """Video's still-image baseline and the training commands need the probe on its own."""
    assert Settings(weights_dir=tmp_path).clip_probe_dir == tmp_path
    (tmp_path / "fusion.json").write_text("{}")
    assert Settings(weights_dir=tmp_path).clip_probe_dir == CLIP_PROBE_WEIGHTS_DIR
    assert not (CLIP_PROBE_WEIGHTS_DIR / "fusion.json").exists()


def test_the_default_image_weights_are_the_fused_model() -> None:
    fused, plain = LinearProbe.load(DEFAULT_WEIGHTS_DIR), LinearProbe.load(CLIP_PROBE_WEIGHTS_DIR)
    fusion = FusionParams.load(DEFAULT_WEIGHTS_DIR)
    assert fused.config.version == "1.2.0"
    assert (DEFAULT_WEIGHTS_DIR / fusion.commfor_file).is_file()
    assert np.array_equal(fused.coef, plain.coef)
    for field in ("platt_a", "platt_b", "threshold", "band_low", "band_high"):
        assert getattr(fused.config, field) == getattr(plain.config, field)


def test_content_row_names_both_models_only_when_fused() -> None:
    assert content_detail("clip-probe") == "Whole image, CLIP ViT-L/14"
    assert content_detail(FusedImageDetector.name) == (
        "Whole image, CLIP ViT-L/14 + Community Forensics"
    )
