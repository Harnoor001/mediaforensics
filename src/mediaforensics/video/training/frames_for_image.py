"""Export video-frame features in the image detector's cached-feature format.

The still-image probe catches only about two thirds of AI video frames found
in the wild, because its training set has few of them. This writes the
``train`` view of the video training clips (seen families and real clips,
training split only, never the held-out test families) as rows that
:func:`mediaforensics.training.features.load_view` reads with view
``"train"``::

    <out>/runtime.json
    <out>/train/parts/video-0000.npz   # label, generator, kind, row_id, format,
                                       # width, height, feat_train, idx_train

Every frame was augmented like ``training/extract.py`` does for images
(random downscale, blur, JPEG re-encode, random crop), with one random draw
per clip. ``kind`` is ``"video_frame"`` and ``generator`` is prefixed with
``video:``, so the rows are easy to weight or filter.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from mediaforensics.video.data.sources import HELD_OUT_FAMILIES
from mediaforensics.video.training.extract import load_clip_features

ROWS_PER_PART = 4096


def export_frames_for_image(
    features_dir: Path, out_dir: Path, frames_per_clip: int = 16
) -> dict[str, int]:
    clips = load_clip_features(features_dir, "train")
    keep = (clips.splits == "train") & ~np.isin(clips.families, list(HELD_OUT_FAMILIES))
    clips = clips.subset(keep)
    n, t, d = clips.feats.shape
    step = max(1, t // frames_per_clip)
    frame_idx = list(range(0, t, step))[:frames_per_clip]
    parts_dir = out_dir / "train" / "parts"
    if parts_dir.is_dir():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)
    rows: dict[str, np.ndarray] = {
        "feat": clips.feats[:, frame_idx, :].reshape(-1, d).astype(np.float16),
        "label": np.repeat(clips.labels, len(frame_idx)).astype(np.int8),
        "generator": np.repeat(
            np.array([f"video:{g}" for g in clips.generators], dtype=str), len(frame_idx)
        ),
        "kind": np.array(["video_frame"] * (n * len(frame_idx))),
        "row_id": np.array([f"{c}#{i}" for c in clips.clip_ids for i in frame_idx], dtype=str),
        "format": np.array(["mp4"] * (n * len(frame_idx))),
        "width": np.repeat(clips.widths, len(frame_idx)).astype(np.int32),
        "height": np.repeat(clips.heights, len(frame_idx)).astype(np.int32),
    }
    total = len(rows["label"])
    for part, start in enumerate(range(0, total, ROWS_PER_PART)):
        sl = slice(start, start + ROWS_PER_PART)
        arrays = {k: v[sl] for k, v in rows.items() if k != "feat"}
        arrays["feat_train"] = rows["feat"][sl]
        arrays["idx_train"] = np.arange(len(arrays["label"]), dtype=np.int32)
        np.savez(parts_dir / f"video-{part:04d}.npz", **arrays)  # type: ignore[arg-type]
    meta = features_dir / "runtime.json"
    info = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    info["source"] = "mediaforensics video frames (AIGVDBench train split, seen families)"
    (out_dir / "runtime.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {
        "clips": n,
        "rows": total,
        "ai_rows": int(rows["label"].sum()),
        "real_rows": int((rows["label"] == 0).sum()),
    }
