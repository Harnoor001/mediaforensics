"""Frozen self-supervised speech encoder that returns pooled multi-layer features.

For each window of 16 kHz audio the encoder produces one hidden-state sequence
per transformer layer (plus the input to the first layer). Every requested
layer is summarised by the mean and the standard deviation of its frames over
time, so a window becomes an ``(L, 2, D)`` array. Intermediate layers keep more
acoustic detail than the last one, which is what separates vocoder output from
recorded speech (see Pascu et al., Interspeech 2024, on frozen SSL features with
a logistic-regression back end).

The forward pass runs in PyTorch or, like :class:`~mediaforensics.detectors.
backbone.ClipBackbone`, in OpenVINO on an Intel GPU. Only layers up to the
deepest requested one are computed.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

logger = logging.getLogger(__name__)
MAX_COMPILED = 2

DEFAULT_SPEECH_BACKBONE = "facebook/wav2vec2-xls-r-300m"
RUNTIMES = ("auto", "torch", "openvino")


def standardize(windows: np.ndarray) -> np.ndarray:
    """Zero mean and unit variance per window (removes gain and DC offset)."""
    x = np.asarray(windows, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return np.asarray((x - mean) / np.maximum(std, 1e-5), dtype=np.float32)


class _PooledNet(torch.nn.Module):
    """Encoder truncated after ``max(layers)`` that outputs pooled statistics."""

    def __init__(self, model: torch.nn.Module, layers: Sequence[int]) -> None:
        super().__init__()
        self.model = model
        self.layers = tuple(layers)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        out = self.model(input_values=input_values, output_hidden_states=True)
        stats = []
        for i in self.layers:
            h = out.hidden_states[i]
            mean = h.mean(dim=1)
            # XLS-R has a few "massive activation" dimensions whose squared
            # deviations exceed the FP16 range (65,504) on the GPU. Scaling each
            # dimension by its largest deviation keeps every square <= 1:
            # std = s * sqrt(mean((d / s)^2)), which is exact in real arithmetic.
            dev = h - mean[:, None, :]
            scale = torch.clamp(dev.abs().amax(dim=1), min=1e-3)
            std = scale * torch.sqrt((dev / scale[:, None, :]).pow(2).mean(dim=1))
            stats.append(torch.stack([mean, std], dim=1))
        return torch.stack(stats, dim=1)


def _truncate(model: Any, max_layer: int) -> None:
    """Drop transformer blocks after ``max_layer`` so they are never computed."""
    encoder = model.encoder
    total = len(encoder.layers)
    if max_layer >= total:
        return
    encoder.layers = encoder.layers[:max_layer]
    # Stable-layer-norm encoders (XLS-R) normalise the output of the *last*
    # block; after truncation that would alter the deepest kept layer, whose
    # full-model hidden state is un-normalised.
    if getattr(model.config, "do_stable_layer_norm", False):
        encoder.layer_norm = torch.nn.Identity()


class _OpenVinoRunner:
    """Converts the pooled graph once, then compiles one static shape per (batch, length).

    The Intel GPU plug-in is several times slower on a dynamic time axis than on
    a static one. Each compiled graph embeds a copy of the weights (about 640 MB
    for XLS-R in FP16), so only the two most recent shapes are kept; the
    detector feeds one shape only (batch x 4 s).
    """

    def __init__(
        self, net: _PooledNet, tag_src: str, cache_dir: Path, device: str, precision: str
    ) -> None:
        import openvino as ov

        self.core = ov.Core()
        if device not in self.core.available_devices:
            raise RuntimeError(
                f"OpenVINO device {device!r} not available: {self.core.available_devices}"
            )
        tag = hashlib.sha1(tag_src.encode(), usedforsecurity=False).hexdigest()[:12]
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.xml = cache_dir / f"speech-features-{tag}.xml"
        if not self.xml.is_file():
            logger.info("converting speech encoder to OpenVINO (one-off)")
            with torch.no_grad():
                ov_model = ov.convert_model(
                    net.eval(), example_input=torch.zeros(1, 64_000), input=[(-1, -1)]
                )
            ov.save_model(ov_model, str(self.xml), compress_to_fp16=False)
        self.core.set_property({"CACHE_DIR": str(cache_dir / "blobs")})
        self.device = device
        self.precision = precision
        self._compiled: dict[tuple[int, int], Any] = {}

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        shape = (int(batch.shape[0]), int(batch.shape[1]))
        compiled = self._compiled.pop(shape, None)
        if compiled is None:
            while len(self._compiled) >= MAX_COMPILED:
                self._compiled.pop(next(iter(self._compiled)))
            model = self.core.read_model(str(self.xml))
            model.reshape(list(shape))
            compiled = self.core.compile_model(
                model, self.device, {"INFERENCE_PRECISION_HINT": self.precision}
            )
        self._compiled[shape] = compiled
        return np.asarray(compiled(batch)[0], dtype=np.float32).copy()


class SpeechBackbone:
    """Wraps a wav2vec2-style encoder (wav2vec 2.0, XLS-R, WavLM, HuBERT).

    ``layers`` index ``hidden_states``: 0 is the input to the first transformer
    block, ``i`` the output of block ``i``. ``runtime="auto"`` uses OpenVINO on
    an Intel GPU when available and falls back to PyTorch.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_SPEECH_BACKBONE,
        layers: Sequence[int] | None = None,
        device: str = "auto",
        num_threads: int = 0,
        runtime: str = "torch",
        cache_dir: Path | None = None,
        openvino_device: str = "GPU",
        openvino_precision: str = "f16",
        batch_size: int = 8,
    ) -> None:
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging

        if runtime not in RUNTIMES:
            raise ValueError(f"runtime must be one of {RUNTIMES}")
        if num_threads > 0:
            torch.set_num_threads(num_threads)
        hf_logging.set_verbosity_error()  # type: ignore[no-untyped-call]
        hf_logging.disable_progress_bar()  # type: ignore[no-untyped-call]
        self.model_id = model_id
        self.batch_size = batch_size
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        model: Any = cast("Any", AutoModel.from_pretrained(model_id))
        model.eval().requires_grad_(False)
        cfg = model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.layers = (
            tuple(range(self.num_layers + 1)) if layers is None else tuple(int(i) for i in layers)
        )
        if not self.layers or min(self.layers) < 0 or max(self.layers) > self.num_layers:
            raise ValueError(f"layers {self.layers} outside 0..{self.num_layers}")
        _truncate(model, max(self.layers))
        net = _PooledNet(model, self.layers).eval().to(self.device)
        del model
        self.net: _PooledNet | None = net
        self._lock = threading.Lock()
        self._ov: Any = None
        self.runtime = "torch"
        if runtime in ("auto", "openvino") and self.device.type == "cpu":
            try:
                self._ov = _OpenVinoRunner(
                    net,
                    f"{model_id}:{list(self.layers)}:pooled-v2",
                    cache_dir or Path.home() / ".cache" / "mediaforensics" / "openvino",
                    openvino_device,
                    openvino_precision,
                )
                self.runtime = f"openvino-{openvino_device.lower()}-{openvino_precision}"
                # The compiled graph is self-contained; free the PyTorch weights.
                self.net = None
            except (ImportError, RuntimeError) as exc:
                if runtime == "openvino":
                    raise
                logger.info("OpenVINO unavailable (%s); using PyTorch", exc)
        del net
        logger.info("Loaded %s (runtime=%s, layers=%s)", model_id, self.runtime, self.layers)

    @property
    def feature_shape(self) -> tuple[int, int, int]:
        return (len(self.layers), 2, self.hidden_size)

    def _run(self, batch: np.ndarray, batch_size: int) -> np.ndarray:
        if self._ov is not None:
            rows = len(batch)
            if rows * 2 <= batch_size:
                # A short clip: run a batch-1 graph per window rather than padding
                # a full batch (the two cached shapes are (1, T) and (batch, T)).
                return np.concatenate([self._ov(batch[i : i + 1]) for i in range(rows)])
            # Pad to a fixed batch so each window length compiles only once.
            if rows < batch_size:
                pad = np.zeros((batch_size - rows, batch.shape[1]), dtype=np.float32)
                batch = np.concatenate([batch, pad])
            return cast("np.ndarray", self._ov(batch)[:rows])
        if self.net is None:  # pragma: no cover - only OpenVINO drops the net
            raise RuntimeError("PyTorch model was released")
        with torch.inference_mode():
            out = self.net(torch.from_numpy(batch).to(self.device))
        return cast("np.ndarray", out.float().cpu().numpy())

    def features(self, windows: Sequence[np.ndarray], batch_size: int | None = None) -> np.ndarray:
        """Pooled features for 16 kHz windows, as an ``(N, L, 2, D)`` float32 array.

        Each window is standardised. Windows of equal length are batched together
        and never zero-padded (padding changes the features of encoders with
        group normalisation). The detector always passes 4 s windows.
        """
        batch_size = batch_size or self.batch_size
        n = len(windows)
        out = np.zeros((n, *self.feature_shape), dtype=np.float32)
        lengths = np.array([len(w) for w in windows], dtype=np.int64)
        if n and lengths.min() < 400:
            raise ValueError("windows must hold at least 400 samples (25 ms)")
        with self._lock:
            for length in np.unique(lengths):
                idx = np.flatnonzero(lengths == length)
                for start in range(0, len(idx), batch_size):
                    rows = idx[start : start + batch_size]
                    batch = standardize(np.stack([windows[j] for j in rows]))
                    out[rows] = self._run(batch, batch_size)
        return out
