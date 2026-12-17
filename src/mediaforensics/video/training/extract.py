"""Decode clips, sample frames and cache per-frame CLIP features.

Three views of each clip can be cached:

* ``clean``: the inference pipeline unchanged (validation and test);
* ``train``: the image detector's augmentation, one random draw per clip;
* ``social``: the clip re-encoded like a social-media upload (480p H.264,
  CRF 30, no metadata), then the inference pipeline (robustness test);
* ``matched``: the clip re-encoded at a generator-like resolution (320-720 px
  short side), for checking that low resolution alone does not look "AI";
* ``parity``: training view of probe v1.2. Every clip of both classes goes
  through a random 1-2 pass encode chain (H.264 / H.265 / VP9, CRF 12-36,
  240-2160 px, occasional fps change), then the image augmentation;
* ``q_clean`` / ``q_heavy``: the same clip near-lossless (H.264 CRF 12, source
  size) and heavy (H.264 CRF 32, 480p); the score gap between them measures
  how much encoding quality alone moves the probe.

The ``train`` view first re-encodes the clip at a random 240-720 px short side
and CRF 18-32 (p=0.8, both classes; see
:func:`mediaforensics.video.transforms.random_video_augment`), then applies the
image augmentation per frame.

Output is append-only: each run writes new ``.npz`` parts for clips not yet
cached, so a run can stop at any time (for example when its time budget in
the shared heavy-job lock is used up) and the next run continues.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from mediaforensics.video.data.fetch import ClipRecord, read_manifest
from mediaforensics.video.data.sources import stable_unit
from mediaforensics.video.frames import N_MODEL_FRAMES, augmented_crops, model_crops, to_batch
from mediaforensics.video.ingest import VideoLimits, decode_frames, load_video, sample_times
from mediaforensics.video.transforms import (
    ParityPass,
    matched_reencode,
    parity_reencode,
    random_parity_augment,
    random_video_augment,
    social_reencode,
)

logger = logging.getLogger(__name__)

View = Literal["clean", "train", "social", "matched", "parity", "q_clean", "q_heavy"]
VIEWS: tuple[View, ...] = ("clean", "train", "social", "matched", "parity", "q_clean", "q_heavy")
TRAINING_LIMITS = VideoLimits(max_bytes=400 * 1024 * 1024, max_duration_s=1200.0)


@dataclass
class ExtractConfig:
    manifests: list[Path]
    raw_dir: Path
    out_dir: Path
    view: View
    splits: tuple[str, ...]
    n_frames: int = N_MODEL_FRAMES
    max_side: int = 1024
    batch_size: int = 16
    prep_workers: int = 4
    part_size: int = 96
    seed: int = 0
    max_minutes: float = 40.0
    limit: int | None = None
    labels: tuple[int, ...] = (0, 1)


@dataclass
class Prepared:
    record: ClipRecord
    crops: list[Image.Image]
    times: list[float]
    facts: dict[str, Any] = field(default_factory=dict)


def view_dir(out_dir: Path, view: str) -> Path:
    return out_dir / view / "parts"


def done_clip_ids(out_dir: Path, view: str) -> set[str]:
    done: set[str] = set()
    for part in sorted(view_dir(out_dir, view).glob("*.npz")):
        with np.load(part) as z:
            done.update(str(c) for c in z["clip_id"])
    failed = out_dir / view / "failed.json"
    if failed.is_file():
        done.update(json.loads(failed.read_text(encoding="utf-8")))
    return done


def prepare(rec: ClipRecord, cfg: ExtractConfig) -> Prepared | None:
    """Decode one clip and build its crops for the configured view (thread-safe)."""
    try:
        data = (cfg.raw_dir / rec.path).read_bytes()
        seed = int(stable_unit(f"{cfg.seed}:{rec.clip_id}") * 2**31)
        if cfg.view == "social":
            data = social_reencode(data)
        elif cfg.view == "matched":
            data = matched_reencode(data, rec.clip_id)
        elif cfg.view == "train":
            data = random_video_augment(data, np.random.default_rng(seed + 1))
        elif cfg.view == "parity":
            data = random_parity_augment(data, np.random.default_rng(seed + 2))
        elif cfg.view == "q_clean":
            data = parity_reencode(data, [ParityPass("libx264", 12, 4320, None, upscale=False)])
        elif cfg.view == "q_heavy":
            data = parity_reencode(data, [ParityPass("libx264", 32, 480, None, upscale=False)])
        loaded = load_video(data, rec.path, TRAINING_LIMITS)
        probe = loaded.probe
        times = sample_times(probe.duration_s, cfg.n_frames)
        frames = decode_frames(loaded, times, max_side=cfg.max_side, limits=TRAINING_LIMITS)
        images = [f.image for f in frames]
        augment = cfg.view in ("train", "parity")
        crops = augmented_crops(images, seed) if augment else model_crops(images)
    except Exception as exc:
        logger.warning("skipping %s: %s", rec.clip_id, exc)
        return None
    facts = {
        "width": probe.width,
        "height": probe.height,
        "fps": probe.fps,
        "duration": probe.duration_s,
        "codec": probe.codec,
        "bit_rate": probe.bit_rate or 0,
        "size": len(data),
        "has_audio": probe.has_audio,
    }
    return Prepared(rec, crops, [f.time_s for f in frames], facts)


def _records(cfg: ExtractConfig) -> list[ClipRecord]:
    recs: list[ClipRecord] = []
    for manifest in cfg.manifests:
        recs.extend(read_manifest(manifest))
    recs = [
        r
        for r in recs
        if r.split in cfg.splits and r.label in cfg.labels and (cfg.raw_dir / r.path).is_file()
    ]
    recs.sort(key=lambda r: stable_unit(f"order:{r.clip_id}"))
    return recs


def _write_part(cfg: ExtractConfig, rows: list[tuple[Prepared, np.ndarray]]) -> Path:
    directory = view_dir(cfg.out_dir, cfg.view)
    directory.mkdir(parents=True, exist_ok=True)
    existing = sorted(directory.glob("part-*.npz"))
    index = 1 + max((int(p.stem.split("-")[1]) for p in existing), default=-1)
    arrays: dict[str, np.ndarray] = {
        "feats": np.stack([f for _, f in rows]).astype(np.float16),
        "times": np.array([p.times for p, _ in rows], dtype=np.float32),
        "clip_id": np.array([p.record.clip_id for p, _ in rows], dtype=str),
        "label": np.array([p.record.label for p, _ in rows], dtype=np.int8),
        "generator": np.array([p.record.generator for p, _ in rows], dtype=str),
        "family": np.array([p.record.family for p, _ in rows], dtype=str),
        "split": np.array([p.record.split for p, _ in rows], dtype=str),
        "source": np.array([p.record.source for p, _ in rows], dtype=str),
        "codec": np.array([p.facts["codec"] for p, _ in rows], dtype=str),
    }
    for key in ("width", "height", "bit_rate", "size"):
        arrays[key] = np.array([p.facts[key] for p, _ in rows], dtype=np.int64)
    for key in ("fps", "duration"):
        arrays[key] = np.array([p.facts[key] for p, _ in rows], dtype=np.float32)
    arrays["has_audio"] = np.array([p.facts["has_audio"] for p, _ in rows], dtype=bool)
    path = directory / f"part-{index:04d}.npz"
    tmp = directory / f"part-{index:04d}.tmp.npz"
    np.savez(tmp, **arrays)  # type: ignore[arg-type]
    tmp.replace(path)
    return path


def _prepared_stream(
    todo: list[ClipRecord], cfg: ExtractConfig, pool: ThreadPoolExecutor
) -> Iterator[tuple[ClipRecord, Prepared | None]]:
    # Keep a bounded number of clips in flight so memory stays flat.
    window = cfg.prep_workers * 3
    futures = [(r, pool.submit(prepare, r, cfg)) for r in todo[:window]]
    nxt = window
    while futures:
        rec, fut = futures.pop(0)
        if nxt < len(todo):
            futures.append((todo[nxt], pool.submit(prepare, todo[nxt], cfg)))
            nxt += 1
        yield rec, fut.result()


def run_extraction(cfg: ExtractConfig, backbone: Any) -> dict[str, int]:
    """Cache features for clips not done yet; stops after ``cfg.max_minutes``."""
    done = done_clip_ids(cfg.out_dir, cfg.view)
    todo = [r for r in _records(cfg) if r.clip_id not in done]
    if cfg.limit is not None:
        todo = todo[: cfg.limit]
    meta = cfg.out_dir / "runtime.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(
        json.dumps(
            {
                "runtime": backbone.runtime,
                "backbone": backbone.model_id,
                "layers": list(backbone.layers),
                "n_frames": cfg.n_frames,
            }
        ),
        encoding="utf-8",
    )
    logger.info("%s: %d clips to extract (%d already cached)", cfg.view, len(todo), len(done))
    start = time.perf_counter()
    rows: list[tuple[Prepared, np.ndarray]] = []
    failed: list[str] = []
    n_done = 0
    pending: list[Prepared] = []

    def flush_backbone() -> None:
        if not pending:
            return
        crops = [c for p in pending for c in p.crops]
        feats = backbone.features(to_batch(crops), batch_size=cfg.batch_size)
        offset = 0
        for p in pending:
            rows.append((p, feats[offset : offset + len(p.crops)]))
            offset += len(p.crops)
        pending.clear()

    with ThreadPoolExecutor(cfg.prep_workers) as pool:
        for rec, prepared in _prepared_stream(todo, cfg, pool):
            if prepared is None:
                failed.append(rec.clip_id)
                continue
            pending.append(prepared)
            if sum(len(p.crops) for p in pending) >= cfg.batch_size * 4:
                flush_backbone()
            if len(rows) >= cfg.part_size:
                _write_part(cfg, rows)
                n_done += len(rows)
                rows = []
                elapsed = time.perf_counter() - start
                logger.info(
                    "%s: %d/%d clips (%.2f clips/s)", cfg.view, n_done, len(todo), n_done / elapsed
                )
                if elapsed > cfg.max_minutes * 60:
                    logger.info("time budget used; stopping (resumable)")
                    break
        flush_backbone()
        if rows:
            _write_part(cfg, rows)
            n_done += len(rows)
    if failed:
        # Remember clips that cannot be decoded so they are not retried forever.
        path = cfg.out_dir / cfg.view / "failed.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        path.write_text(json.dumps(sorted(set(old) | set(failed))), encoding="utf-8")
    remaining = len(todo) - n_done - len(failed)
    return {"extracted": n_done, "failed": len(failed), "remaining": max(0, remaining)}


@dataclass
class ClipFeatures:
    """All cached clips of one view."""

    feats: np.ndarray  # (N, T, D) float32
    times: np.ndarray
    labels: np.ndarray
    clip_ids: np.ndarray
    generators: np.ndarray
    families: np.ndarray
    splits: np.ndarray
    sources: np.ndarray
    codecs: np.ndarray
    widths: np.ndarray
    heights: np.ndarray
    fps: np.ndarray
    durations: np.ndarray
    bit_rates: np.ndarray
    sizes: np.ndarray
    has_audio: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, mask: np.ndarray) -> ClipFeatures:
        return ClipFeatures(**{k: getattr(self, k)[mask] for k in self.__dataclass_fields__})

    def concat(self, other: ClipFeatures) -> ClipFeatures:
        """Rows of both sets (clip ids may repeat across views)."""
        return ClipFeatures(
            **{
                k: np.concatenate([getattr(self, k), getattr(other, k)])
                for k in self.__dataclass_fields__
            }
        )


_KEYS = {
    "feats": "feats",
    "times": "times",
    "labels": "label",
    "clip_ids": "clip_id",
    "generators": "generator",
    "families": "family",
    "splits": "split",
    "sources": "source",
    "codecs": "codec",
    "widths": "width",
    "heights": "height",
    "fps": "fps",
    "durations": "duration",
    "bit_rates": "bit_rate",
    "sizes": "size",
    "has_audio": "has_audio",
}


def load_clip_features(out_dir: Path, view: str) -> ClipFeatures:
    parts = [p for p in sorted(view_dir(out_dir, view).glob("*.npz")) if ".tmp" not in p.name]
    if not parts:
        raise FileNotFoundError(f"no {view} features in {view_dir(out_dir, view)}")
    cols: dict[str, list[np.ndarray]] = {k: [] for k in _KEYS}
    for part in parts:
        with np.load(part) as z:
            for attr, key in _KEYS.items():
                arr = z[key]
                cols[attr].append(arr.astype(np.float32) if attr == "feats" else arr)
    merged = {k: np.concatenate(v) for k, v in cols.items()}
    merged["labels"] = merged["labels"].astype(np.int64)
    _, first = np.unique(merged["clip_ids"], return_index=True)
    keep = np.sort(first)
    return ClipFeatures(**{k: v[keep] for k, v in merged.items()})
