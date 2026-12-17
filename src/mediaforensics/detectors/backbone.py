"""Frozen CLIP vision encoder that exposes multi-layer CLS features.

The probe reads the CLS token from several intermediate transformer blocks as
well as the final projected embedding. Intermediate layers keep more low-level
information than the last layer, which helps separate generated images from
camera images (see RINE, Koutlis & Papadopoulos, ECCV 2024).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

logger = logging.getLogger(__name__)

DEFAULT_BACKBONE = "openai/clip-vit-large-patch14"
DEFAULT_LAYERS: tuple[int, ...] = (12, 16, 20, 24)
RUNTIMES = ("auto", "torch", "openvino")


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class _FeatureNet(torch.nn.Module):
    """Graph that outputs the concatenated features directly (for export)."""

    def __init__(self, model: torch.nn.Module, layers: Sequence[int]) -> None:
        super().__init__()
        self.model = model
        self.layers = tuple(layers)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixel_values, output_hidden_states=True)
        cls_tokens = [out.hidden_states[i][:, 0, :] for i in self.layers]
        return torch.cat([*cls_tokens, out.image_embeds], dim=1)


def _compile_openvino(
    model: torch.nn.Module,
    model_id: str,
    layers: Sequence[int],
    cache_dir: Path,
    device: str,
    precision: str,
) -> Any:
    """Convert the feature graph to OpenVINO once, cache it, and compile it."""
    import openvino as ov

    core = ov.Core()
    if device not in core.available_devices:
        raise RuntimeError(f"OpenVINO device {device!r} not available: {core.available_devices}")
    tag = hashlib.sha1(f"{model_id}:{list(layers)}".encode(), usedforsecurity=False).hexdigest()[
        :12
    ]
    cache_dir.mkdir(parents=True, exist_ok=True)
    xml = cache_dir / f"clip-features-{tag}.xml"
    if not xml.is_file():
        logger.info("converting %s to OpenVINO (one-off)", model_id)
        example = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            ov_model = ov.convert_model(
                _FeatureNet(model, layers).eval(),
                example_input=example,
                input=[(-1, 3, 224, 224)],
            )
        ov.save_model(ov_model, str(xml), compress_to_fp16=False)
    core.set_property({"CACHE_DIR": str(cache_dir / "blobs")})
    return core.compile_model(str(xml), device, {"INFERENCE_PRECISION_HINT": precision})


class ClipBackbone:
    """Wraps ``CLIPVisionModelWithProjection`` and returns concatenated features.

    ``runtime="openvino"`` runs the forward pass with OpenVINO (for example on
    an Intel integrated GPU), which is several times faster than PyTorch on a
    laptop CPU. ``runtime="auto"`` uses OpenVINO only when it is installed and a
    GPU device is present. Gradients for heatmaps always use PyTorch.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_BACKBONE,
        layers: Sequence[int] = DEFAULT_LAYERS,
        device: str = "auto",
        num_threads: int = 0,
        runtime: str = "torch",
        cache_dir: Path | None = None,
        openvino_device: str = "GPU",
        openvino_precision: str = "f16",
        batch_size: int = 16,
    ) -> None:
        from transformers import CLIPVisionModelWithProjection
        from transformers.utils import logging as hf_logging

        if runtime not in RUNTIMES:
            raise ValueError(f"runtime must be one of {RUNTIMES}")
        if num_threads > 0:
            torch.set_num_threads(num_threads)
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        self.model_id = model_id
        self.batch_size = batch_size
        self.layers = tuple(int(i) for i in layers)
        self.device = resolve_device(device)
        # transformers' annotations are incomplete; treat the model dynamically.
        self.model: Any = cast("Any", CLIPVisionModelWithProjection.from_pretrained(model_id))
        self.model.eval().requires_grad_(False)
        self.model.to(self.device)
        cfg = self.model.config
        if max(self.layers) > cfg.num_hidden_layers or min(self.layers) < 1:
            raise ValueError(f"layers {self.layers} outside 1..{cfg.num_hidden_layers}")
        self.hidden_size = int(cfg.hidden_size)
        self.projection_dim = int(cfg.projection_dim)
        self.patch_grid = int(cfg.image_size // cfg.patch_size)
        self._lock = threading.Lock()
        self._ov_model: Any = None
        self.runtime = "torch"
        if runtime in ("auto", "openvino") and self.device.type == "cpu":
            try:
                self._ov_model = _compile_openvino(
                    self.model,
                    model_id,
                    self.layers,
                    cache_dir or Path.home() / ".cache" / "mediaforensics" / "openvino",
                    openvino_device,
                    openvino_precision,
                )
                self.runtime = f"openvino-{openvino_device.lower()}-{openvino_precision}"
            except (ImportError, RuntimeError) as exc:
                if runtime == "openvino":
                    raise
                logger.info("OpenVINO unavailable (%s); using PyTorch", exc)
        logger.info("Loaded %s (runtime=%s, device=%s)", model_id, self.runtime, self.device)

    @property
    def feature_dim(self) -> int:
        return self.hidden_size * len(self.layers) + self.projection_dim

    def _features_from_output(self, out: object) -> torch.Tensor:
        hidden = out.hidden_states  # type: ignore[attr-defined]
        cls_tokens = [hidden[i][:, 0, :] for i in self.layers]
        return torch.cat([*cls_tokens, out.image_embeds], dim=1)  # type: ignore[attr-defined]

    def features(self, pixel_values: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """Features for an NCHW float32 batch, as an ``(N, feature_dim)`` array."""
        batch_size = batch_size or self.batch_size
        chunks: list[np.ndarray] = []
        with self._lock:
            for start in range(0, len(pixel_values), batch_size):
                batch = pixel_values[start : start + batch_size]
                if self._ov_model is not None:
                    result = self._ov_model(batch)
                    chunks.append(np.asarray(result[0], dtype=np.float32).copy())
                    continue
                with torch.inference_mode():
                    out = self.model(
                        pixel_values=torch.from_numpy(batch).to(self.device),
                        output_hidden_states=True,
                    )
                    chunks.append(self._features_from_output(out).float().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def relevance_maps(
        self,
        pixel_values: np.ndarray,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Grad x activation relevance of patch tokens for the probe's decision.

        ``score_fn`` maps features to one logit per crop. The map is taken at the
        block just before the first probed layer, because every probed CLS token
        depends on those patch tokens. Returns ``(maps, logits)`` where ``maps`` has
        shape ``(N, grid, grid)`` and is non-negative.
        """
        target_layer = layer if layer is not None else max(1, min(self.layers) - 1)
        with self._lock, torch.enable_grad():
            # The weights are frozen, so let the input carry the autograd graph.
            x = torch.from_numpy(pixel_values).to(self.device).requires_grad_(True)
            out = self.model(pixel_values=x, output_hidden_states=True)
            target = out.hidden_states[target_layer]
            target.retain_grad()
            logits = score_fn(self._features_from_output(out))
            logits.sum().backward()
            grad = target.grad
            if grad is None:  # pragma: no cover - defensive
                raise RuntimeError("no gradient reached the relevance layer")
            cam = (grad[:, 1:, :] * target[:, 1:, :]).sum(dim=-1).clamp(min=0)
            maps = cam.reshape(-1, self.patch_grid, self.patch_grid).detach().float().cpu()
        return maps.numpy(), logits.detach().float().cpu().numpy()
