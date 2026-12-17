"""Community Forensics frame model, fine-tuned on our parity-encoded training clips.

The base model is ``OwensLab/commfor-model-384`` (MIT licence): a timm ViT-S/16 at 384 px
trained on images from 4,803 generators, then fine-tuned end to end on AIGVDBench + YouTube-UGC
clips (research doc ``2026-12-14-shortcuts-and-generalisation.md``, sections 9-11).

It reads unresized pixels: each frame is centre-cropped at native resolution (frames whose short
side is under 512 px are first upscaled to 512), exactly as in training.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from mediaforensics.imaging import resize_short_side
from mediaforensics.video.frames import center_crop

ARCH = "vit_small_patch16_384"
INPUT = 384
NATIVE = 512  # training stored 512 px native crops, then cut the centre 384
CLIP_PRE = 256  # training resized CLIP frames to a 256 px short side first
NATIVE_MAX_SIDE = 8192  # decode cap for the model frames (no downscaling in practice)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def native_crop(img: Image.Image) -> Image.Image:
    """Centre 384 px crop of the 512 px native crop (upscaling only frames under 512 px)."""
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < NATIVE:
        s = NATIVE / min(w, h)
        img = img.resize(
            (max(NATIVE, round(w * s)), max(NATIVE, round(h * s))), Image.Resampling.BICUBIC
        )
        w, h = img.size
    left, top = (w - NATIVE) // 2, (h - NATIVE) // 2
    img = img.crop((left, top, left + NATIVE, top + NATIVE))
    m = (NATIVE - INPUT) // 2
    return img.crop((m, m, m + INPUT, m + INPUT))


def clip_crop(img: Image.Image) -> Image.Image:
    """The CLIP input the fused probe was trained on: 256 px short side, then centre 224."""
    return center_crop(resize_short_side(img.convert("RGB"), CLIP_PRE))


class CommForModel:
    """Fine-tuned Community Forensics; ``logits`` gives one fake logit per crop."""

    arch = ARCH

    def __init__(self, weights: Path, num_threads: int | None = None) -> None:
        import timm
        import torch
        from safetensors.torch import load_file

        if num_threads:
            torch.set_num_threads(num_threads)
        self._torch = torch
        self.model = timm.create_model(ARCH, pretrained=False, num_classes=1)
        self.model.load_state_dict(
            {k: v.float() for k, v in load_file(str(weights)).items()}, strict=True
        )
        self.model.eval()

    def logits(self, crops: Sequence[Image.Image], batch_size: int = 8) -> np.ndarray:
        """Fake logits for crops already cut by :func:`native_crop`."""
        torch = self._torch
        if any(c.size != (INPUT, INPUT) for c in crops):
            raise ValueError(f"expected {INPUT} px crops from native_crop()")
        arr = np.stack([np.asarray(c.convert("RGB"), dtype=np.float32) for c in crops]) / 255.0
        arr = ((arr - IMAGENET_MEAN) / IMAGENET_STD).transpose(0, 3, 1, 2)
        out = []
        with torch.inference_mode():
            for i in range(0, len(arr), batch_size):
                x = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch_size]))
                out.append(self.model(x)[:, 0].numpy())
        return np.concatenate(out).astype(np.float64)
