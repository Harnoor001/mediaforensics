"""Imaging, probe, loading and augmentation."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaforensics.augment import heavy, random_degrade, social_media
from mediaforensics.detectors.image import stitch_maps
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.errors import FileTooLargeError, InvalidImageError, UnsupportedFormatError
from mediaforensics.explain import from_data_uri, overlay, to_data_uri
from mediaforensics.imaging import (
    INPUT_SIZE,
    crop_views,
    normalize_batch,
    num_crops,
    random_crop_view,
    to_rgb,
)
from mediaforensics.loading import load_image

from .helpers import jpeg_bytes, make_probe, noise_image, png_bytes


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((500, 500), 1),
        ((560, 500), 1),
        ((800, 600), 2),
        ((1920, 1080), 2),
        ((300, 900), 3),
        ((3000, 500), 3),
    ],
)
def test_crop_count(size: tuple[int, int], expected: int) -> None:
    assert num_crops(*size, max_crops=3) == expected


def test_crops_cover_the_whole_frame() -> None:
    resized, boxes, crops = crop_views(noise_image(1920, 1080))
    assert min(resized.size) == INPUT_SIZE
    assert boxes[0][0] == 0
    assert boxes[-1][2] == resized.width
    assert all(c.size == (INPUT_SIZE, INPUT_SIZE) for c in crops)


def test_small_images_are_upscaled_to_input_size() -> None:
    _, _, crops = crop_views(noise_image(64, 80))
    assert crops[0].size == (INPUT_SIZE, INPUT_SIZE)


def test_random_crop_is_square() -> None:
    crop = random_crop_view(noise_image(900, 300), np.random.default_rng(0))
    assert crop.size == (INPUT_SIZE, INPUT_SIZE)


def test_normalize_batch_shape() -> None:
    _, _, crops = crop_views(noise_image(400, 300))
    batch = normalize_batch(crops)
    assert batch.shape == (len(crops), 3, INPUT_SIZE, INPUT_SIZE)
    assert batch.dtype == np.float32


def test_to_rgb_composites_alpha_on_white() -> None:
    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert to_rgb(rgba).getpixel((0, 0)) == (255, 255, 255)


def test_to_rgb_applies_exif_orientation() -> None:
    img = Image.new("RGB", (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    decoded = Image.open(io.BytesIO(buf.getvalue()))
    assert to_rgb(decoded).size == (20, 40)


def test_probe_roundtrip_and_math(tmp_path: Path) -> None:
    probe = make_probe(dim=8, platt_a=2.0, platt_b=-1.0)
    probe.save(tmp_path)
    loaded = LinearProbe.load(tmp_path)
    x = np.random.default_rng(1).normal(size=(5, 8)).astype(np.float32)
    expected = ((x - probe.mean) / probe.scale) @ probe.coef + probe.intercept
    np.testing.assert_allclose(loaded.decision(x), expected, rtol=1e-5)
    p = loaded.predict_proba(x)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-(2.0 * expected - 1.0))), rtol=1e-5)
    assert loaded.config.platt_a == 2.0


def test_probe_torch_logit_matches_numpy() -> None:
    import torch

    probe = make_probe(dim=8)
    x = np.random.default_rng(2).normal(size=(3, 8)).astype(np.float32)
    torch_out = probe.torch_logit()(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(torch_out, probe.decision(x), rtol=1e-4, atol=1e-5)


def test_probe_rejects_wrong_shapes() -> None:
    probe = make_probe(dim=8)
    with pytest.raises(ValueError, match="coef"):
        LinearProbe(probe.mean, probe.scale, probe.coef[:4], 0.0, probe.config)


def test_probe_load_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LinearProbe.load(tmp_path)


def test_load_image_valid_png() -> None:
    data = png_bytes(noise_image(64, 48))
    loaded = load_image(data, "a.png", max_bytes=10**6, max_pixels=10**6)
    assert loaded.info.format == "PNG"
    assert loaded.info.mime_type == "image/png"
    assert (loaded.info.width, loaded.info.height) == (64, 48)
    assert len(loaded.info.sha256) == 64


@pytest.mark.parametrize("data", [b"", b"not an image at all", b"\x89PNG\r\n\x1a\nbroken"])
def test_load_image_rejects_garbage(data: bytes) -> None:
    with pytest.raises(InvalidImageError):
        load_image(data, "x", max_bytes=10**6, max_pixels=10**6)


def test_load_image_size_limits() -> None:
    data = png_bytes(noise_image(200, 200))
    with pytest.raises(FileTooLargeError):
        load_image(data, "x", max_bytes=100, max_pixels=10**6)
    with pytest.raises(FileTooLargeError):
        load_image(data, "x", max_bytes=10**6, max_pixels=1000)


def test_load_image_rejects_unsupported_format() -> None:
    buf = io.BytesIO()
    noise_image(32, 32).save(buf, format="ICO")
    with pytest.raises(UnsupportedFormatError):
        load_image(buf.getvalue(), "x.ico", max_bytes=10**6, max_pixels=10**6)


def test_degradations() -> None:
    rng = np.random.default_rng(0)
    big = noise_image(2000, 1500)
    out = random_degrade(big, rng)
    assert out.mode == "RGB"
    assert max(social_media(big).size) == 1080
    assert max(heavy(big).size) == 512
    small = noise_image(200, 100)
    assert social_media(small).size == (200, 100)


def test_stitch_maps_normalises() -> None:
    maps = np.random.default_rng(0).random((2, 16, 16)).astype(np.float32)
    out = stitch_maps(maps, [(0, 0, 224, 224), (100, 0, 324, 224)], (324, 224))
    assert out.shape == (224, 324)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_overlay_and_data_uri_roundtrip() -> None:
    img = noise_image(400, 300)
    heat = np.random.default_rng(0).random((224, 298)).astype(np.float32)
    uri = to_data_uri(overlay(img, heat))
    assert uri.startswith("data:image/png;base64,")
    assert from_data_uri(uri).size == (400, 300)


def test_jpeg_helper_produces_decodable_file() -> None:
    data = jpeg_bytes(noise_image(), exif={0x010F: "X"})
    assert Image.open(io.BytesIO(data)).format == "JPEG"


@pytest.mark.parametrize("mode", ["I;16", "I", "F"])
def test_to_rgb_scales_high_bit_depth_greyscale(mode: str) -> None:
    ramp = np.linspace(0, 1, 64 * 64).reshape(64, 64)
    if mode == "F":
        img = Image.fromarray(ramp.astype(np.float32), mode="F")
    else:
        img = Image.fromarray((ramp * 65535).astype(np.uint16)).convert(mode)
    out = np.asarray(to_rgb(img))
    assert out.shape == (64, 64, 3)
    assert out.min() == 0 and out.max() >= 254
    assert 120 < out.mean() < 135  # a linear ramp stays mid-grey, not clipped to white


def test_load_image_accepts_avif() -> None:
    from PIL import features

    if not features.check("avif"):
        pytest.skip("Pillow was built without AVIF support")
    buf = io.BytesIO()
    noise_image(64, 48).save(buf, format="AVIF")
    loaded = load_image(buf.getvalue(), "x.avif", max_bytes=10**7, max_pixels=10**7)
    assert loaded.info.format == "AVIF"
    assert loaded.info.mime_type == "image/avif"
    assert loaded.rgb.size == (64, 48)
