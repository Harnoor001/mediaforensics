"""Face-swap scorer: a ResNet classifier of square face crops, P(face swapped).

Ported from the Ips-Hsk research repo (``src/models.py::ResNetDetector``, fine-tuned on
FaceForensics++ c23 face crops). Faces are found with YuNet
(:class:`mediaforensics.video.faces.FaceDetector`) and cropped as in the Task 4 crop check
(``scripts/compare/faceswap.py``), which reproduced Ips-Hsk's own AUC:

* a square box of side ``int(max(w, h) * (1 + margin))`` centred on the face box, clipped
  to the frame, resized to ``size`` px with OpenCV's default (bilinear) interpolation;
* RGB scaled to [0, 1], ImageNet mean/std; ``sigmoid(logit)`` = P(fake).

The weights directory holds ``config.json`` (``arch``, ``crop.margin``, ``crop.size``,
``threshold``, provenance) and the state dict named by ``weights`` (default ``model.pt``,
loadable with ``torch.load(..., weights_only=True)``). The weights are not shipped with
the package; when they are missing :meth:`FaceSwapScorer.from_dir` returns ``None``.

The score feeds the verdict only when ``MF_FACESWAP_IN_VERDICT`` is on
(:func:`mediaforensics.fusion.face_swap_gated`); otherwise it is information only.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from mediaforensics.video.faces import FaceBox

logger = logging.getLogger(__name__)

CONFIG_FILE = "config.json"
DEFAULT_WEIGHTS_FILE = "model.pt"
ARCHS = ("resnet18", "resnet50", "resnet101")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BATCH = 16


def build_network(arch: str) -> Any:
    """Ips-Hsk ``ResNetDetector(arch, pretrained=False)``: a torchvision ResNet whose ``fc``
    is replaced by ``Dropout(0.3) -> Linear(dim, 1)``; one logit per image.

    No ImageNet weights are downloaded: the fine-tuned state dict replaces every weight.
    """
    from torch import nn
    from torchvision import models

    ctors = {
        "resnet18": models.resnet18,
        "resnet50": models.resnet50,
        "resnet101": models.resnet101,
    }
    if arch not in ctors:
        raise ValueError(f"unknown face-swap architecture {arch!r}; expected one of {ARCHS}")

    class ResNetDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = ctors[arch](weights=None)
            dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, 1))

        def forward(self, x: Any) -> Any:
            return self.head(self.backbone(x)).squeeze(1)

    return ResNetDetector()


class FaceSwapScorer:
    """P(face swapped) for square face crops."""

    def __init__(
        self,
        net: Any,
        *,
        arch: str,
        margin: float = 0.3,
        size: int = 224,
        threshold: float = 0.5,
        max_faces: int = 8,
        name: str = "faceswap-ffpp-r101",
        version: str = "1",
    ) -> None:
        self.net = net
        self.arch = arch
        self.margin = margin
        self.size = size
        self.threshold = threshold
        self.max_faces = max_faces
        self.name = name
        self.version = version

    @staticmethod
    def weights_present(path: Path) -> bool:
        """True when ``path`` holds a config and the weights file it names."""
        cfg_path = Path(path) / CONFIG_FILE
        if not cfg_path.is_file():
            return False
        try:
            cfg = json.loads(cfg_path.read_text("utf-8"))
        except (OSError, ValueError):
            return False
        return (Path(path) / str(cfg.get("weights", DEFAULT_WEIGHTS_FILE))).is_file()

    @classmethod
    def from_dir(cls, path: Path) -> FaceSwapScorer | None:
        """Load the scorer from a weights directory; ``None`` if its files are missing."""
        path = Path(path)
        if not cls.weights_present(path):
            return None
        import torch

        cfg = json.loads((path / CONFIG_FILE).read_text("utf-8"))
        crop = cfg.get("crop") or {}
        arch = str(cfg["arch"])
        net = build_network(arch)
        state = torch.load(
            path / str(cfg.get("weights", DEFAULT_WEIGHTS_FILE)),
            map_location="cpu",
            weights_only=True,
        )
        net.load_state_dict(state, strict=True)
        net.eval()
        return cls(
            net,
            arch=arch,
            margin=float(crop.get("margin", 0.3)),
            size=int(crop.get("size", 224)),
            threshold=float(cfg.get("threshold", 0.5)),
            max_faces=int(cfg.get("max_faces", 8)),
            name=str(cfg.get("name", f"faceswap-{arch}")),
            version=str(cfg.get("version", "0")),
        )

    def crop(self, img: Image.Image, box: FaceBox) -> Image.Image:
        """Square crop around the face, clipped to the frame, resized to ``size`` px."""
        return self.crop_array(np.asarray(img.convert("RGB")), box)

    def crop_array(self, rgb: np.ndarray, box: FaceBox) -> Image.Image:
        """:meth:`crop` on an ``(H, W, 3)`` RGB array (convert an image once for many faces)."""
        import cv2

        h, w = rgb.shape[:2]
        x, y, bw, bh = (round(v) for v in box.box)
        s = int(max(bw, bh) * (1 + self.margin))
        cx, cy = x + bw // 2, y + bh // 2
        x0, y0 = max(cx - s // 2, 0), max(cy - s // 2, 0)
        x1, y1 = min(x0 + s, w), min(y0 + s, h)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"face box {box.box} lies outside the {w}x{h} frame")
        return Image.fromarray(np.asarray(cv2.resize(rgb[y0:y1, x0:x1], (self.size, self.size))))

    def score(self, crops: list[Image.Image]) -> np.ndarray:
        """P(fake) per crop, shape ``(len(crops),)``."""
        import cv2
        import torch

        out: list[float] = []
        for i in range(0, len(crops), BATCH):
            arrs = []
            for c in crops[i : i + BATCH]:
                a = np.asarray(c.convert("RGB"))
                if a.shape[:2] != (self.size, self.size):
                    a = np.asarray(cv2.resize(a, (self.size, self.size)))
                arrs.append(a)
            x = (np.stack(arrs).astype(np.float32) / 255.0 - MEAN) / STD
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
            with torch.inference_mode():
                out.extend(torch.sigmoid(self.net(t)).double().tolist())
        return np.asarray(out, dtype=np.float64)


_LOADED: dict[Path, FaceSwapScorer] = {}
_LOAD_LOCK = threading.Lock()


def load_face_swap(path: Path) -> FaceSwapScorer | None:
    """:meth:`FaceSwapScorer.from_dir`, but a broken install only logs a warning.

    A loaded scorer is shared per weights folder, so the image and the video analyzer hold
    one ResNet copy between them (inference only, no per-call state). A missing or broken
    folder is not cached: installing the weights later takes effect on the next load.
    """
    key = Path(path).resolve()
    try:
        with _LOAD_LOCK:
            if key not in _LOADED:
                scorer = FaceSwapScorer.from_dir(path)
                if scorer is None:
                    return None
                _LOADED[key] = scorer
            return _LOADED[key]
    except Exception:  # optional extra: never stop the main detectors from loading
        logger.warning("face-swap scorer disabled: could not load %s", path, exc_info=True)
        return None
