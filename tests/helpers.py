"""Image factories and fakes shared by the tests."""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass

import numpy as np
from PIL import ExifTags, Image, PngImagePlugin

from mediaforensics.detectors.edit import EditDetection, patch_map
from mediaforensics.detectors.image import Detection
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig


def noise_image(width: int = 320, height: int = 240, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def png_bytes(img: Image.Image, text: dict[str, str] | None = None) -> bytes:
    info = PngImagePlugin.PngInfo()
    for key, value in (text or {}).items():
        info.add_text(key, value)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def jpeg_bytes(
    img: Image.Image,
    *,
    quality: int = 90,
    exif: dict[int, object] | None = None,
    exif_ifd: dict[int, object] | None = None,
    xmp: str | None = None,
) -> bytes:
    kwargs: dict[str, object] = {"format": "JPEG", "quality": quality}
    if exif or exif_ifd:
        e = Image.Exif()
        for tag, value in (exif or {}).items():
            e[tag] = value
        if exif_ifd:
            sub = e.get_ifd(ExifTags.IFD.Exif)
            sub.update(exif_ifd)
        kwargs["exif"] = e.tobytes()
    buf = io.BytesIO()
    img.save(buf, **kwargs)
    data = buf.getvalue()
    if xmp:
        data = insert_xmp_segment(data, xmp)
    return data


def insert_xmp_segment(jpeg: bytes, xmp: str) -> bytes:
    """Insert an APP1 XMP segment right after the JPEG SOI marker."""
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp.encode("utf-8")
    segment = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return jpeg[:2] + segment + jpeg[2:]


def xmp_packet(body: str) -> str:
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" '
        'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"{body}</rdf:Description></rdf:RDF></x:xmpmeta>"
    )


A1111_PARAMETERS = (
    "a photo of an astronaut riding a horse, highly detailed\n"
    "Negative prompt: blurry, low quality\n"
    "Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1234567, Size: 1024x1024, "
    "Model hash: 31e35c80fc, Model: sd_xl_base_1.0, Version: v1.10.1"
)

COMFYUI_PROMPT = json.dumps(
    {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 42,
                "steps": 20,
                "cfg": 8.0,
                "sampler_name": "euler",
                "model": ["4", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "flux1-dev.safetensors"},
        },
    }
)


def make_probe(dim: int = 8, seed: int = 0, **config: object) -> LinearProbe:
    rng = np.random.default_rng(seed)
    cfg = ProbeConfig(
        backbone="test/backbone",
        layers=[1, 2],
        feature_dim=dim,
        version="0.0-test",
        created_utc="2026-01-01T00:00:00+00:00",
        **config,  # type: ignore[arg-type]
    )
    return LinearProbe(
        mean=rng.normal(size=dim).astype(np.float32),
        scale=(rng.random(dim) + 0.5).astype(np.float32),
        coef=rng.normal(size=dim).astype(np.float32),
        intercept=0.1,
        config=cfg,
    )


@dataclass
class StubDetector:
    """Detector that returns a fixed probability (no neural network)."""

    probability: float = 0.5
    with_heatmap: bool = True
    name: str = "stub"
    version: str = "0.0-test"
    backbone_id: str = "test/backbone"
    runtime: str = "stub"

    def __post_init__(self) -> None:
        self.probe = make_probe(band_low=0.2, band_high=0.8, threshold=0.5)
        self.calls = 0

    def predict(self, rgb: Image.Image, explain: bool = False) -> Detection:
        self.calls += 1
        p = self.probability
        logit = float(np.log(p / (1 - p)))
        heat = None
        if explain and self.with_heatmap:
            heat = np.linspace(0, 1, 32 * 32, dtype=np.float32).reshape(32, 32)
        return Detection(
            probability=p,
            logit=logit,
            calibrated_logit=logit,
            crops=1,
            heatmap=heat,
            elapsed_ms=1.0,
        )


@dataclass
class StubEditDetector:
    """Edit detector that returns a fixed probability for four patches."""

    probability: float = 0.5
    name: str = "stub-patch"
    version: str = "0.0-test"
    backbone_id: str = "test/backbone"
    runtime: str = "stub"

    def __post_init__(self) -> None:
        self.probe = make_probe(
            band_low=0.2, band_high=0.8, threshold=0.5, input="native-patches", max_side=512
        )

    def predict(self, rgb: Image.Image, explain: bool = False) -> EditDetection:
        p = self.probability
        boxes = [(0, 0, 224, 224), (96, 0, 320, 224), (0, 16, 224, 240), (96, 16, 320, 240)]
        probs = [p, p, min(1.0, p + 0.05), max(0.0, p - 0.05)]
        return EditDetection(
            probability=p,
            logit=float(np.log(p / (1 - p))),
            patches=len(boxes),
            patch_probabilities=probs,
            boxes=boxes,
            frame_size=rgb.size,
            heatmap=patch_map(probs, boxes, rgb.size) if explain else None,
            elapsed_ms=1.0,
        )


class FakeBackbone:
    """Deterministic stand-in for CLIP: features are simple pixel statistics."""

    model_id = "test/backbone"
    layers = (1, 2)
    runtime = "fake"
    feature_dim = 8

    def features(self, pixel_values: np.ndarray, batch_size: int = 16) -> np.ndarray:
        x = np.asarray(pixel_values, dtype=np.float32)
        mean = x.mean(axis=(2, 3))
        std = x.std(axis=(2, 3))
        diff = np.abs(np.diff(x, axis=3)).mean(axis=(1, 2, 3))[:, None]
        return np.concatenate([mean, std, diff, mean.mean(axis=1, keepdims=True)], axis=1)
