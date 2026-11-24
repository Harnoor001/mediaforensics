"""Interfaces shared by detectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image

from mediaforensics.schemas import ModelResult


class MissingDependencyError(RuntimeError):
    """An optional dependency (for example the ``ml`` extra) is not installed."""


class ImageEmbedder(Protocol):
    """Maps RGB images to fixed-size feature vectors."""

    backbone: str
    crops: int

    @property
    def dim(self) -> int: ...

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray: ...


class ImageDetector(Protocol):
    name: str

    def predict(self, image: Image.Image) -> ModelResult: ...

    def status(self) -> ModelResult:
        """Availability without running inference (used by the health endpoint)."""
        ...

    def thresholds(self) -> dict[str, float] | None:
        """Decision thresholds shipped with the trained model, if any."""
        ...
