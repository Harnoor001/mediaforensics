from __future__ import annotations

import io

import pytest

from mediaforensics.loading import load_image
from mediaforensics.routing import detect_media_type

from .helpers import noise_image


def test_iphone_photos_load_and_route_as_images() -> None:
    pytest.importorskip("pillow_heif")
    buf = io.BytesIO()
    noise_image().save(buf, "HEIF", quality=90)
    data = buf.getvalue()
    assert detect_media_type(data, "IMG_0001.HEIC") == "image"
    loaded = load_image(data, "IMG_0001.HEIC", 10**8, 10**8)
    assert (loaded.info.format, loaded.info.mime_type) == ("HEIF", "image/heif")
    assert loaded.rgb.mode == "RGB"
