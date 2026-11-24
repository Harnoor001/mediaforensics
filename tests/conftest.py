from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from mediaforensics.schemas import ModelResult
from mediaforensics.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "datasets.yaml"

XMP_AI = (
    b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
    b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description rdf:about="" '
    b'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
    b'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
    b"Iptc4xmpExt:DigitalSourceType="
    b'"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" '
    b'xmp:CreatorTool="Example Studio 2.0"/>'
    b'</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
)


def _noise(size: tuple[int, int], seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _insert_segment(jpeg: bytes, marker: int, payload: bytes) -> bytes:
    segment = bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload
    return jpeg[:2] + segment + jpeg[2:]


def png_bytes(
    size: tuple[int, int] = (64, 48),
    text: dict[str, str] | None = None,
    itxt: dict[str, str] | None = None,
) -> bytes:
    info = PngInfo()
    for key, value in (text or {}).items():
        info.add_text(key, value)
    for key, value in (itxt or {}).items():
        info.add_itxt(key, value)
    buf = io.BytesIO()
    _noise(size).save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def jpeg_bytes(
    size: tuple[int, int] = (64, 48),
    quality: int = 90,
    exif: dict[int, str] | None = None,
    xmp: bytes | None = None,
    app11: bytes | None = None,
) -> bytes:
    kwargs: dict[str, object] = {"quality": quality}
    if exif:
        exif_obj = Image.Exif()
        for tag, value in exif.items():
            exif_obj[tag] = value
        kwargs["exif"] = exif_obj.tobytes()
    buf = io.BytesIO()
    _noise(size).save(buf, format="JPEG", **kwargs)
    data = buf.getvalue()
    if xmp is not None:
        data = _insert_segment(data, 0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + xmp)
    if app11 is not None:
        data = _insert_segment(data, 0xEB, app11)
    return data


def open_bytes(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


class StubDetector:
    """Detector with a fixed output, so pipeline and API tests need no model."""

    name = "stub"

    def __init__(self, probability: float | None, thresholds: dict[str, float] | None = None):
        self.probability = probability
        self._thresholds = thresholds

    def status(self) -> ModelResult:
        if self.probability is None:
            return ModelResult(detector=self.name, available=False, note="stub: no model")
        return ModelResult(detector=self.name, version="test", available=True)

    def predict(self, image: Image.Image) -> ModelResult:
        if self.probability is None:
            return self.status()
        return ModelResult(
            detector=self.name, version="test", available=True, probability_ai=self.probability
        )

    def thresholds(self) -> dict[str, float] | None:
        return self._thresholds


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        image_head_path=tmp_path / "missing_head.npz",
        datasets_registry=REGISTRY,
        _env_file=None,  # type: ignore[call-arg]
    )
