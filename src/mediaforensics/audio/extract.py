"""Turn downloaded clips into cached encoder features.

Each raw part (one parquet file of up to 100 clips) becomes one ``.npz`` part
holding, for every window, the pooled statistics of *all* encoder layers in
float16, plus per-clip facts used for evaluation and shortcut checks
(duration, trimmed silence, native sample rate, codec). Storing every layer
lets the layer and pooling ablation run without touching audio again.

Parts are written atomically and skipped when present, so an interrupted run
resumes; ``max_minutes`` bounds one run so other jobs can use the GPU.

Views:

* ``train`` - random 4 s windows (two for clips of 8 s or more) after a random
  degradation chain from :mod:`mediaforensics.audio.augment`, same for both
  classes;
* ``clean`` - up to ``eval_windows`` evenly spaced windows, no degradation;
* ``codec`` - like ``clean`` after one random lossy re-encode (robustness).
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mediaforensics.audio import SAMPLE_RATE
from mediaforensics.audio.augment import CODECS, random_degrade, reencode
from mediaforensics.audio.datasets import (
    Assignment,
    assign,
    iter_clips,
    raw_parts,
    stable_unit,
)
from mediaforensics.audio.decode import decode_audio
from mediaforensics.audio.preprocess import (
    WINDOW_SAMPLES,
    find_trim,
    make_windows,
    speech_ratio,
    tile,
    window_length,
)

logger = logging.getLogger(__name__)

VIEWS = ("train", "clean", "codec")
# Windows of several parts are batched together, so short clips of many
# different lengths still fill the encoder's fixed-size batches.
PARTS_PER_BATCH = 4

# Share of clips kept per (source, split, subset); 1.0 when not listed. Spoofed
# clips outnumber bona fide ones up to 9:1 in the ASVspoof mirrors, so they are
# thinned to keep extraction affordable and classes roughly balanced.
KEEP: dict[tuple[str, str, str], float] = {
    ("asv19", "train", "seen"): 0.2,
    ("asv19", "val", "seen"): 0.2,
    ("asv19", "test", "seen"): 0.1,
    ("asv19", "test", "heldout"): 0.4,
    ("asv5", "train", "seen"): 0.5,
    ("asv5", "val", "seen"): 0.5,
    ("asv5", "test", "seen"): 0.25,
    ("asv5", "test", "heldout"): 0.5,
    ("mlaad", "val", "valsys"): 0.5,
    ("mlaad", "test", "seen"): 0.3,
    ("mlaad", "test", "de"): 0.55,
}


@dataclass
class ExtractConfig:
    split: str
    view: str
    out_dir: Path
    data_dir: Path
    sources: tuple[str, ...]
    seed: int = 0
    eval_windows: int = 2
    batch_size: int = 8
    max_minutes: float = 40.0
    workers: int = 4
    keep: dict[tuple[str, str, str], float] = field(default_factory=lambda: dict(KEEP))


@dataclass
class ClipJob:
    meta: dict[str, Any]
    windows: list[np.ndarray]
    starts: list[float]
    speech: list[float]
    aug: str


def keep_clip(cfg: ExtractConfig, source: str, clip_id: str, a: Assignment) -> bool:
    share = cfg.keep.get((source, a.split, a.subset), 1.0)
    return share >= 1.0 or stable_unit(f"keep:{clip_id}") < share


def _prepare(row: dict[str, Any], a: Assignment, cfg: ExtractConfig) -> ClipJob | None:
    """Decode, trim, (degrade) and window one clip. Runs in a worker thread."""
    try:
        decoded = decode_audio(row["audio"], max_bytes=1 << 30, max_duration_s=1200.0)
    except Exception as exc:
        logger.warning("skipping %s: %s", row["clip_id"], exc)
        return None
    x = decoded.samples
    trim = find_trim(x)
    y = x[trim.start : trim.end]
    if window_length(len(y)) == 0:
        return None
    rng = np.random.default_rng(int(stable_unit(f"{cfg.seed}:{row['clip_id']}") * 2**32))
    aug = "none"
    if cfg.view == "train":
        y, aug = random_degrade(y, rng)
    elif cfg.view == "codec":
        codec = str(rng.choice(list(CODECS)))
        kbps = int(rng.choice(list(CODECS[codec][2])))
        y = reencode(y, codec, kbps)
        aug = f"{codec}{kbps}k"
    if cfg.view == "train":
        length = window_length(len(y))
        count = 2 if len(y) >= 2 * WINDOW_SAMPLES else 1
        starts_i = sorted(int(rng.integers(0, len(y) - length + 1)) for _ in range(count))
        crops = [y[s : s + length] for s in starts_i]
        windows = [tile(c) for c in crops]
        starts = [trim.lead_s + s / SAMPLE_RATE for s in starts_i]
        speech = [speech_ratio(c, trim.threshold_db) for c in crops]
    else:
        wins = make_windows(y, trim.threshold_db, trim.lead_s, max_windows=cfg.eval_windows)
        windows = [w.samples for w in wins]
        starts = [w.start_s for w in wins]
        speech = [w.speech_ratio for w in wins]
    info = decoded.info
    extra = json.loads(row.get("extra") or "{}")
    meta = {
        "clip_id": row["clip_id"],
        "label": int(row["label"]),
        "system": row["system"],
        "speaker": row["speaker"],
        "language": row["language"],
        "subset": a.subset,
        "duration_s": info.duration_s,
        "speech_s": len(x[trim.start : trim.end]) / SAMPLE_RATE,
        "lead_s": trim.lead_s,
        "trail_s": trim.trail_s,
        "native_sr": info.sample_rate,
        "codec": str(extra.get("codec") or info.codec),
        "level_db": float(20 * np.log10(np.sqrt(np.mean(np.square(y))) + 1e-10)),
    }
    return ClipJob(meta, windows, starts, speech, aug)


def _save_part(path: Path, jobs: list[ClipJob], feats: np.ndarray) -> None:
    clip_cols = list(jobs[0].meta) if jobs else []
    arrays: dict[str, np.ndarray] = {"feats": feats.astype(np.float16)}
    win_clip = [i for i, j in enumerate(jobs) for _ in j.windows]
    arrays["win_clip"] = np.asarray(win_clip, dtype=np.int32)
    arrays["win_start"] = np.asarray([s for j in jobs for s in j.starts], dtype=np.float32)
    arrays["win_speech"] = np.asarray([s for j in jobs for s in j.speech], dtype=np.float32)
    arrays["aug"] = np.asarray([j.aug for j in jobs])
    for col in clip_cols:
        arrays[col] = np.asarray([j.meta[col] for j in jobs])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)  # type: ignore[arg-type]
    tmp.replace(path)


def _select(cfg: ExtractConfig, source: str, raw: Path) -> list[tuple[dict[str, Any], Assignment]]:
    rows = []
    for row in iter_clips(raw):
        extra = json.loads(row.get("extra") or "{}")
        a = assign(source, int(row["label"]), row["system"], row["group"], row["language"], extra)
        if a is not None and a.split == cfg.split and keep_clip(cfg, source, row["clip_id"], a):
            rows.append((row, a))
    return rows


def extract(cfg: ExtractConfig, backbone: Any) -> dict[str, int]:
    """Extract one split/view for the given sources. Returns counts of parts and windows.

    While the encoder runs on one part, worker threads decode and degrade the
    clips of the next.
    """
    parts_dir = cfg.out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "backbone.json").write_text(
        json.dumps(
            {
                "backbone": backbone.model_id,
                "layers": list(backbone.layers),
                "runtime": backbone.runtime,
                "split": cfg.split,
                "view": cfg.view,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    todo = [
        (source, raw, parts_dir / f"{source}--{raw.stem}.npz")
        for source in cfg.sources
        for raw in raw_parts(cfg.data_dir, source)
    ]
    stats = {"parts": 0, "skipped": 0, "clips": 0, "windows": 0}
    stats["skipped"] = sum(1 for _, _, target in todo if target.is_file())
    todo = [t for t in todo if not t[2].is_file()]
    start = time.monotonic()
    pool = ThreadPoolExecutor(cfg.workers)
    groups = [todo[i : i + PARTS_PER_BATCH] for i in range(0, len(todo), PARTS_PER_BATCH)]

    def submit(gi: int) -> list[list[Future[ClipJob | None]]]:
        return [
            [pool.submit(_prepare, row, a, cfg) for row, a in _select(cfg, source, raw)]
            for source, raw, _ in groups[gi]
        ]

    try:
        pending = submit(0) if groups else []
        for gi, group in enumerate(groups):
            current = pending
            out_of_time = time.monotonic() - start > cfg.max_minutes * 60
            pending = submit(gi + 1) if gi + 1 < len(groups) and not out_of_time else []
            part_jobs = [
                [j for j in (f.result() for f in futures) if j is not None and j.windows]
                for futures in current
            ]
            windows = [w for jobs in part_jobs for j in jobs for w in j.windows]
            feats = (
                backbone.features(windows, batch_size=cfg.batch_size)
                if windows
                else np.zeros((0, *backbone.feature_shape), np.float32)
            )
            bad = int((~np.isfinite(feats)).any(axis=(1, 2, 3)).sum()) if len(feats) else 0
            if bad:
                logger.error("%d of %d windows have non-finite features", bad, len(feats))
                stats["nonfinite"] = stats.get("nonfinite", 0) + bad
            offset = 0
            for (source, _raw, target), jobs in zip(group, part_jobs, strict=True):
                count = sum(len(j.windows) for j in jobs)
                for j in jobs:
                    j.meta["source"] = source
                _save_part(target, jobs, feats[offset : offset + count])
                offset += count
                stats["parts"] += 1
                stats["clips"] += len(jobs)
                stats["windows"] += count
            elapsed = time.monotonic() - start
            logger.info(
                "%s/%s: %d/%d parts (%s), %d windows so far, %.1f windows/s",
                cfg.split,
                cfg.view,
                stats["parts"],
                len(todo),
                group[-1][1].stem,
                stats["windows"],
                stats["windows"] / max(elapsed, 1e-6),
            )
            if out_of_time:
                logger.info("time budget reached; run again to continue")
                break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    stats["remaining"] = len(todo) - stats["parts"]
    return stats
