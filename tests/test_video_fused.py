"""Fused video detector: CLIP-L probe + fine-tuned Community Forensics (research doc s.9-11)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaforensics.imaging import resize_short_side
from mediaforensics.video.aggregate import DEFAULT_BLOCKS, aggregate, block_dims
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.commfor import clip_crop, native_crop
from mediaforensics.video.detector import FusedVideoDetector, FusionParams, load_video_detector
from mediaforensics.video.frames import center_crop
from mediaforensics.video.transforms import synthetic_clip
from tests.test_video import D, StubBackbone, stub_probe, vsettings


def _noise(w: int, h: int, seed: int = 0) -> Image.Image:
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_native_crop_cuts_the_centre_without_resizing_large_frames() -> None:
    img = _noise(1920, 1080)
    left, top = (1920 - 512) // 2 + 64, (1080 - 512) // 2 + 64
    expected = img.crop((left, top, left + 384, top + 384))
    assert np.array_equal(np.asarray(native_crop(img)), np.asarray(expected))


def test_native_crop_upscales_small_frames_to_512_first() -> None:
    img = _noise(320, 240)
    up = img.resize((683, 512), Image.BICUBIC)
    left = (683 - 512) // 2
    expected = up.crop((left, 0, left + 512, 512)).crop((64, 64, 448, 448))
    out = native_crop(img)
    assert out.size == (384, 384)
    assert np.array_equal(np.asarray(out), np.asarray(expected))


def test_clip_crop_resizes_to_256_then_crops_224() -> None:
    img = _noise(1280, 720)
    expected = center_crop(resize_short_side(img, 256))
    assert np.array_equal(np.asarray(clip_crop(img)), np.asarray(expected))


class StubCommFor:
    arch = "stub/commfor"

    def logits(self, crops: list[Image.Image]) -> np.ndarray:
        return np.array([np.asarray(c, np.float32).mean() / 64.0 - 1.0 for c in crops])


FUSION = FusionParams(w_clip=1.2, w_commfor=0.5, bias=0.1)


def fused_detector(platt_a: float = 1.0, platt_b: float = 0.0) -> FusedVideoDetector:
    dim = sum(block_dims(D)[b] for b in DEFAULT_BLOCKS)
    probe = stub_probe(dim, training={"blocks": list(DEFAULT_BLOCKS), "n_frames": 8})
    probe.config.platt_a, probe.config.platt_b = platt_a, platt_b
    return FusedVideoDetector(probe, StubBackbone(), StubCommFor(), FUSION)


def test_fused_score_combines_clip_decision_and_mean_commfor_logit() -> None:
    det = fused_detector(platt_a=0.9, platt_b=-0.2)
    rng = np.random.default_rng(3)
    feats = rng.standard_normal((8, D)).astype(np.float32)
    cl = np.array([0.5, -1.0, 2.0, 0.0, 1.0, 1.5, -0.5, 0.3])
    s = det.score_fused(feats, feats, cl)
    d = float(det.probe.decision(aggregate(feats, DEFAULT_BLOCKS)[None, :])[0])
    z = 1.2 * d + 0.5 * cl.mean() + 0.1
    assert s.logit == pytest.approx(z, abs=1e-5)
    assert s.probability == pytest.approx(1 / (1 + np.exp(-(0.9 * z - 0.2))), abs=1e-6)
    # Timeline log-odds average back to the clip's calibrated log-odds.
    lo = np.log(s.frame_probabilities / (1 - s.frame_probabilities))
    assert float(lo.mean()) == pytest.approx(0.9 * z - 0.2, abs=1e-4)


def test_load_video_detector_picks_the_fused_model(tmp_path: Path) -> None:
    timm = pytest.importorskip("timm")
    from safetensors.torch import save_file

    dim = sum(block_dims(D)[b] for b in DEFAULT_BLOCKS)
    stub_probe(dim, training={"blocks": list(DEFAULT_BLOCKS), "n_frames": 8}).save(tmp_path)
    vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
    save_file(
        {k: v.contiguous() for k, v in vit.state_dict().items()},
        str(tmp_path / "commfor.safetensors"),
    )
    (tmp_path / "fusion.json").write_text(
        json.dumps(
            {"w_clip": 1.0, "w_commfor": 0.5, "bias": 0.0, "commfor_file": "commfor.safetensors"}
        )
    )
    det = load_video_detector(tmp_path, StubBackbone())
    assert isinstance(det, FusedVideoDetector)
    assert det.n_frames == 8
    out = det.commfor.logits([native_crop(_noise(500, 400)), native_crop(_noise(300, 300, 1))])
    assert out.shape == (2,) and np.isfinite(out).all()


def test_load_video_detector_without_fusion_is_the_plain_probe(tmp_path: Path) -> None:
    dim = sum(block_dims(D)[b] for b in DEFAULT_BLOCKS)
    stub_probe(dim, training={"blocks": list(DEFAULT_BLOCKS), "n_frames": 16}).save(tmp_path)
    det = load_video_detector(tmp_path, StubBackbone())
    assert not isinstance(det, FusedVideoDetector)


def test_analyzer_runs_the_fused_detector_on_its_own_frame_count(tmp_path: Path) -> None:
    analyzer = VideoAnalyzer(vsettings(tmp_path, faces=False), fused_detector())
    r = analyzer.analyze(synthetic_clip(seconds=2.0, fps=24, size=(320, 240)), "a.mp4").result
    assert r.model is not None
    assert r.model.name == FusedVideoDetector.name
    assert r.model.frames == 8
    assert "Community Forensics" in r.model.method
    assert len(r.timeline) == 8
