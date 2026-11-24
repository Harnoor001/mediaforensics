"""AI-generated image detector: frozen CLIP features + trained linear head."""

from __future__ import annotations

import threading

from PIL import Image

from mediaforensics.detectors.base import ImageEmbedder, MissingDependencyError
from mediaforensics.detectors.linear_head import LinearHead
from mediaforensics.licensing import head_allowed
from mediaforensics.schemas import ModelResult
from mediaforensics.settings import Settings


class ClipImageDetector:
    name = "clip_linear_probe"

    def __init__(
        self,
        settings: Settings,
        head: LinearHead | None = None,
        embedder: ImageEmbedder | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._lock = threading.Lock()
        self._note: str | None = None
        self._head = self._check_head(head) if head is not None else self._load_head()

    # ------------------------------------------------------------------ loading
    def _load_head(self) -> LinearHead | None:
        path = self._settings.image_head_path
        if not path.exists():
            self._note = f"No trained image head at {path}. Train one with `mediaforensics train`."
            return None
        try:
            head = LinearHead.load(path)
        except (OSError, ValueError, KeyError) as exc:
            self._note = f"Could not load image head {path}: {exc}"
            return None
        return self._check_head(head)

    def _check_head(self, head: LinearHead) -> LinearHead | None:
        head_policy = head.meta.get("license_policy")
        if not head_allowed(head_policy, self._settings.license_policy):
            self._note = (
                f"Image head was trained under the '{head_policy}' licence policy and cannot "
                "be used while MF_LICENSE_POLICY=commercial."
            )
            return None
        backbone = head.meta.get("backbone")
        if backbone and backbone != self._settings.clip_model_id:
            self._note = (
                f"Image head was trained on backbone '{backbone}' but MF_CLIP_MODEL_ID is "
                f"'{self._settings.clip_model_id}'."
            )
            return None
        return head

    def _get_embedder(self) -> ImageEmbedder:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    from mediaforensics.detectors.clip_image import ClipImageEmbedder

                    crops: int = self._settings.crops
                    if self._head is not None:
                        crops = int(self._head.meta.get("crops") or crops)
                    self._embedder = ClipImageEmbedder(
                        self._settings.clip_model_id, self._settings.device, crops
                    )
        return self._embedder

    # ------------------------------------------------------------------ API
    def thresholds(self) -> dict[str, float] | None:
        if self._head is None:
            return None
        return self._head.thresholds or None

    def status(self) -> ModelResult:
        if self._head is None:
            return ModelResult(detector=self.name, available=False, note=self._note)
        return ModelResult(detector=self.name, version=self._head.version, available=True)

    def predict(self, image: Image.Image) -> ModelResult:
        if self._head is None:
            return self.status()
        try:
            embedder = self._get_embedder()
        except MissingDependencyError as exc:
            return ModelResult(
                detector=self.name, version=self._head.version, available=False, note=str(exc)
            )
        features = embedder.embed([image])
        return ModelResult(
            detector=self.name,
            version=self._head.version,
            available=True,
            probability_ai=float(self._head.predict_proba(features)[0]),
            logit=float(self._head.calibrated_logits(features)[0]),
        )
