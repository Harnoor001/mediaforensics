"""Frozen CLIP image encoder used as the feature extractor for AI-image detection.

Follows the "universal" linear-probe recipe (Ojha et al., CVPR 2023): CLIP features
generalise to unseen generators far better than a CNN trained end to end, and only a
linear head is trained. Images are centre-cropped to 224 px rather than resized, because
resizing smooths away the high-frequency traces generators leave behind.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from mediaforensics.detectors.base import MissingDependencyError

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
CROP_SIZE = 224


def _crop_boxes(width: int, height: int, n: int, size: int) -> list[tuple[int, int, int, int]]:
    left, top = (width - size) // 2, (height - size) // 2
    boxes = [(left, top, left + size, top + size)]
    if n == 5:
        boxes += [
            (0, 0, size, size),
            (width - size, 0, width, size),
            (0, height - size, size, height),
            (width - size, height - size, width, height),
        ]
    return boxes


def make_crops(image: Image.Image, n: int = 1, size: int = CROP_SIZE) -> np.ndarray:
    """Return ``(n, 3, size, size)`` float32 crops normalised with CLIP statistics.

    Images smaller than ``size`` on either side are upscaled (bicubic) just enough to fit.
    """
    if n not in (1, 5):
        raise ValueError("n must be 1 or 5")
    img = image.convert("RGB")
    short = min(img.size)
    if short < size:
        factor = size / short
        img = img.resize(
            (max(size, round(img.width * factor)), max(size, round(img.height * factor))),
            Image.Resampling.BICUBIC,
        )
    crops = []
    for box in _crop_boxes(img.width, img.height, n, size):
        arr = np.asarray(img.crop(box), dtype=np.float32) / 255.0
        crops.append(((arr - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1))
    return np.stack(crops).astype(np.float32)


def resolve_device(preference: str = "auto") -> str:
    import torch

    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClipImageEmbedder:
    """L2-normalised CLIP image embeddings, averaged over 1 or 5 crops."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        device: str = "auto",
        crops: int = 1,
        model: Any = None,
    ) -> None:
        try:
            import torch
            from transformers import CLIPVisionModelWithProjection
        except ImportError as exc:
            raise MissingDependencyError(
                "The image model needs torch and transformers: pip install -e '.[ml]'"
            ) from exc

        self._torch = torch
        self.backbone = model_id
        self.crops = crops
        self.device = resolve_device(device)
        self.model = model or CLIPVisionModelWithProjection.from_pretrained(model_id)
        self.model.to(self.device).eval()
        self._half = self.device.startswith("cuda")
        if self._half:
            self.model.half()

    @property
    def dim(self) -> int:
        return int(self.model.config.projection_dim)

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self._torch
        batch = np.concatenate([make_crops(img, self.crops) for img in images])
        pixels = torch.from_numpy(batch).to(self.device)
        if self._half:
            pixels = pixels.half()
        with torch.inference_mode():
            feats = self.model(pixel_values=pixels).image_embeds.float()
        feats = torch.nn.functional.normalize(feats, dim=-1)
        feats = feats.view(len(images), self.crops, -1).mean(dim=1)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        out: np.ndarray = feats.cpu().numpy().astype(np.float32)
        return out
