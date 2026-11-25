"""Video-level features built from per-frame CLIP features.

A clip of ``T`` frames gives a ``(T, D)`` matrix (``D`` = 4,864 for CLIP
ViT-L/14 layers 12/16/20/24 plus the projected embedding). The video probe
sees a fixed-length vector made of named blocks:

* ``mean``: the average frame (what an image probe averaged over frames sees);
* ``std``: how much each feature varies over the clip;
* ``max``: the largest value of each feature over the clip;
* ``temporal``: for each backbone block, statistics of the cosine similarity
  between consecutive sampled frames, plus the mean absolute change of the
  projected embedding. Generated clips often move too smoothly, or drift.

Because the probe is linear and the ``mean`` block is an average, the video
logit equals the average over frames of a per-frame logit (see
:func:`frame_logits`), which gives an exact per-frame timeline.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BLOCKS: tuple[str, ...] = ("mean", "std", "max", "temporal")
DEFAULT_BLOCKS: tuple[str, ...] = ("mean", "std", "temporal")


def layer_slices(hidden: int, n_layers: int, projection: int) -> list[slice]:
    """Column ranges of each backbone block (layer CLS tokens, then the projection)."""
    out = [slice(i * hidden, (i + 1) * hidden) for i in range(n_layers)]
    out.append(slice(n_layers * hidden, n_layers * hidden + projection))
    return out


def default_slices(dim: int) -> list[slice]:
    if dim == 4 * 1024 + 768:
        return layer_slices(1024, 4, 768)
    return [slice(0, dim)]


def temporal_dim(dim: int) -> int:
    slices = default_slices(dim)
    return 4 * len(slices) + int(slices[-1].stop - slices[-1].start)


def temporal_features(frames: np.ndarray) -> np.ndarray:
    """Consecutive-frame statistics for one clip, shape ``(temporal_dim,)``."""
    f = np.asarray(frames, dtype=np.float32)
    slices = default_slices(f.shape[1])
    stats: list[np.ndarray] = []
    for sl in slices:
        block = f[:, sl]
        unit = block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-6)
        if len(f) > 1:
            cos = np.sum(unit[1:] * unit[:-1], axis=1)
            stats.append(np.array([cos.mean(), cos.std(), cos.min(), cos.max()], np.float32))
        else:
            stats.append(np.array([1.0, 0.0, 1.0, 1.0], np.float32))
    proj = f[:, slices[-1]]
    diff = np.abs(np.diff(proj, axis=0)).mean(axis=0) if len(f) > 1 else np.zeros(proj.shape[1])
    return np.concatenate([*stats, diff.astype(np.float32)])


def block_dims(dim: int) -> dict[str, int]:
    return {"mean": dim, "std": dim, "max": dim, "temporal": temporal_dim(dim)}


def aggregate(frames: np.ndarray, blocks: Sequence[str] = DEFAULT_BLOCKS) -> np.ndarray:
    """Video-level feature vector for one clip's ``(T, D)`` frame features."""
    f = np.asarray(frames, dtype=np.float32)
    if f.ndim != 2 or len(f) == 0:
        raise ValueError(f"expected a (T, D) array with T >= 1, got {f.shape}")
    parts: list[np.ndarray] = []
    for name in blocks:
        if name == "mean":
            parts.append(f.mean(axis=0))
        elif name == "std":
            parts.append(f.std(axis=0))
        elif name == "max":
            parts.append(f.max(axis=0))
        elif name == "temporal":
            parts.append(temporal_features(f))
        else:
            raise ValueError(f"unknown block {name!r}; choose from {BLOCKS}")
    return np.concatenate(parts).astype(np.float32)


def aggregate_many(clips: np.ndarray, blocks: Sequence[str] = DEFAULT_BLOCKS) -> np.ndarray:
    """Aggregate a ``(N, T, D)`` stack of clips into ``(N, F)``."""
    return np.stack([aggregate(c, blocks) for c in clips])


def frame_logits(
    frames: np.ndarray,
    video_vector: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    blocks: Sequence[str],
) -> np.ndarray:
    """Per-frame logits whose average equals the video logit.

    The ``mean`` block's contribution is split across frames; every other
    block (std, max, temporal) is a property of the whole clip and adds the
    same amount to each frame. Requires ``"mean"`` in ``blocks``.
    """
    if "mean" not in blocks:
        raise ValueError("per-frame logits need the 'mean' block")
    f = np.asarray(frames, dtype=np.float32)
    dim = f.shape[1]
    z = (np.asarray(video_vector, np.float32) - mean) / scale
    offset = 0
    mean_slice = slice(0, 0)
    for name in blocks:
        width = block_dims(dim)[name]
        if name == "mean":
            mean_slice = slice(offset, offset + width)
        offset += width
    rest = float(z @ coef - z[mean_slice] @ coef[mean_slice])
    z_frames = (f - mean[mean_slice]) / scale[mean_slice]
    return np.asarray(z_frames @ coef[mean_slice] + rest + intercept, dtype=np.float64)
