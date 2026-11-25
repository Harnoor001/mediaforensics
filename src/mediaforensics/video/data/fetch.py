"""Plan and download a balanced sample of AIGVDBench clips.

The plan is deterministic (seeded), written once to ``manifest.jsonl`` and then
downloaded in resumable chunks. Each chunk runs inside
:func:`mediaforensics.plugins.heavy_job_lock`, so other heavy jobs on the
machine get turns between chunks.

Split rules (see :mod:`mediaforensics.video.data.sources`):

* Real clips and open-source generations share AIGVDBench's official
  train/val/test split by source-clip id. Open-source clips are drawn from the
  same ids as the real clips, so both classes show the same scenes.
* Commercial generations are named by prompt number and are split by a hash of
  that number.
* Families in :data:`HELD_OUT_FAMILIES` contribute only test clips.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mediaforensics.video.data.remote_zip import RemoteZip, ZipMember, cached_index
from mediaforensics.video.data.sources import (
    AIGVDBENCH_AI,
    AIGVDBENCH_REAL,
    AIGVDBENCH_REPO,
    EXTERNAL_ZIPS,
    HELD_OUT_FAMILIES,
    NFI_FOLDERS,
    NFI_LICENSE,
    NFI_REPO,
    Split,
    ZipSource,
    by_key,
    prompt_bucket,
)

logger = logging.getLogger(__name__)

MAX_CLIP_BYTES = 40 * 1024 * 1024
# The lock is not fair: pause after releasing it so waiting jobs can take a turn.
LOCK_PAUSE_S = 5.0


@dataclass(frozen=True)
class PlanSizes:
    """How many clips to draw per source and split."""

    ai_train: int = 100
    ai_val: int = 25
    ai_test: int = 100
    real_train: int = 1000
    real_val: int = 300
    real_test: int = 400


@dataclass
class ClipRecord:
    clip_id: str  # unique: <source key>/<file name>
    source: str
    generator: str
    family: str
    label: int
    split: str
    member: str
    path: str  # relative to the raw directory
    size: int
    license: str
    repo: str = AIGVDBENCH_REPO


def official_split(cache_dir: Path) -> dict[str, Split]:
    """AIGVDBench's own split, keyed by clip file name."""
    from huggingface_hub import hf_hub_download

    out: dict[str, Split] = {}
    for split in ("train", "val", "test"):
        path = hf_hub_download(
            AIGVDBENCH_REPO, f"Split/{split}.jsonl", repo_type="dataset", cache_dir=cache_dir
        )
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out[json.loads(line)["Video_id"]] = split
    return out


def _basename(member: ZipMember) -> str:
    return member.name.rsplit("/", 1)[-1]


def _record(source: ZipSource, member: ZipMember, split: str) -> ClipRecord:
    name = _basename(member)
    return ClipRecord(
        clip_id=f"{source.key}/{name}",
        source=source.key,
        generator=source.generator,
        family=source.family,
        label=source.label,
        split=split,
        member=member.name,
        path=f"aigvd/{source.key}/{name}",
        size=member.file_size,
        license=source.license,
    )


def build_plan(index_dir: Path, sizes: PlanSizes, seed: int = 0) -> list[ClipRecord]:
    """Choose which clips to download. Deterministic for a given seed."""
    rng = random.Random(seed)
    split_of = official_split(index_dir / "hf")
    records: list[ClipRecord] = []

    real_members = {
        _basename(m): m
        for m in cached_index(AIGVDBENCH_REAL.repo_id, AIGVDBENCH_REAL.path, index_dir)
        if m.file_size <= MAX_CLIP_BYTES
    }
    pools: dict[str, list[str]] = defaultdict(list)
    for name in sorted(real_members):
        pools[split_of.get(name, "train")].append(name)
    want_real = {"train": sizes.real_train, "val": sizes.real_val, "test": sizes.real_test}
    chosen_ids: dict[str, list[str]] = {}
    for split, n in want_real.items():
        ids = rng.sample(pools[split], min(n, len(pools[split])))
        chosen_ids[split] = ids
        records.extend(_record(AIGVDBENCH_REAL, real_members[i], split) for i in ids)

    for source in AIGVDBENCH_AI:
        members = [
            m
            for m in cached_index(source.repo_id, source.path, index_dir)
            if m.file_size <= MAX_CLIP_BYTES
        ]
        held_out = source.family in HELD_OUT_FAMILIES
        want: dict[str, int] = (
            {"test": sizes.ai_test} if held_out else {"train": sizes.ai_train, "val": sizes.ai_val}
        )
        by_name = {_basename(m): m for m in members}
        open_source = any(n in split_of for n in list(by_name)[:20])
        for split, n in want.items():
            if open_source:
                # Prefer the ids already drawn for real clips, so scenes match.
                preferred = [i for i in chosen_ids[split] if i in by_name]
                rest = sorted(
                    i for i in by_name if split_of.get(i) == split and i not in set(preferred)
                )
                rng.shuffle(preferred)
                rng.shuffle(rest)
                names = (preferred + rest)[:n]
            else:
                pool = sorted(i for i in by_name if prompt_bucket(i.rsplit(".", 1)[0]) == split)
                names = rng.sample(pool, min(n, len(pool)))
            records.extend(_record(source, by_name[i], split) for i in names)
    return records


def build_external_plan(index_dir: Path, per_source: int = 80, seed: int = 0) -> list[ClipRecord]:
    """Clips from newer generators (Sora 2, Veo 3) and the NFI portraits; test only."""
    from huggingface_hub import HfApi

    rng = random.Random(seed)
    records: list[ClipRecord] = []
    for source in EXTERNAL_ZIPS:
        members = sorted(
            (
                m
                for m in cached_index(source.repo_id, source.path, index_dir)
                if m.file_size <= MAX_CLIP_BYTES
            ),
            key=lambda m: m.name,
        )
        for m in rng.sample(members, min(per_source, len(members))):
            rec = _record(source, m, "external")
            rec.repo = source.repo_id
            rec.path = f"ext/{source.key}/{_basename(m)}"
            records.append(rec)
    files = HfApi().list_repo_files(NFI_REPO, repo_type="dataset")
    for name in sorted(files):
        folder = name.rsplit("/", 1)[0]
        if folder not in NFI_FOLDERS or not name.endswith(".mp4"):
            continue
        generator, family = NFI_FOLDERS[folder]
        stem = name.rsplit("/", 1)[-1]
        key = "nfi-" + folder.split("/")[-1].lower()
        records.append(
            ClipRecord(
                clip_id=f"{key}/{stem}",
                source=key,
                generator=generator,
                family=family,
                label=1,
                split="external",
                member=name,
                path=f"ext/{key}/{stem}",
                size=0,
                license=NFI_LICENSE,
                repo=NFI_REPO,
            )
        )
    return records


def download_hub_files(
    records: list[ClipRecord],
    raw_dir: Path,
    workers: int = 4,
    chunk_bytes: int = 900 * 1024 * 1024,
    lock: bool = True,
) -> int:
    """Fetch individually stored clips (``member`` is the path inside ``repo``)."""
    import contextlib
    import shutil
    import tempfile

    from huggingface_hub import hf_hub_download

    from mediaforensics import plugins

    todo = [r for r in records if not (raw_dir / r.path).is_file()]
    logger.info("%d of %d hub files missing", len(todo), len(records))
    raw_dir.mkdir(parents=True, exist_ok=True)

    def fetch(rec: ClipRecord) -> bool:
        target = raw_dir / rec.path
        try:
            with tempfile.TemporaryDirectory(dir=raw_dir) as tmp:
                got = hf_hub_download(rec.repo, rec.member, repo_type="dataset", local_dir=tmp)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(got, target)
        except Exception as exc:
            logger.warning("skipping %s: %s", rec.clip_id, exc)
            return False
        rec.size = target.stat().st_size
        return True

    def run(batch: list[ClipRecord]) -> int:
        guard = plugins.heavy_job_lock() if lock else contextlib.nullcontext()
        with guard, ThreadPoolExecutor(workers) as pool:
            got = sum(pool.map(fetch, batch))
        if lock:
            time.sleep(LOCK_PAUSE_S)
        return got

    fetched = 0
    chunk: list[ClipRecord] = []
    est = 0
    for rec in todo:
        chunk.append(rec)
        est += rec.size or 2_000_000
        if est >= chunk_bytes:
            fetched += run(chunk)
            logger.info("hub files: %d fetched", fetched)
            chunk, est = [], 0
    if chunk:
        fetched += run(chunk)
    return fetched


def shrink_plan(records: list[ClipRecord], sizes: PlanSizes, raw_dir: Path) -> list[ClipRecord]:
    """Keep at most ``sizes`` clips per source and split, preferring clips already on disk.

    Lets a plan be cut down (for example on a slow connection) without
    throwing away downloads; which clips were downloaded first was random.
    """
    from mediaforensics.video.data.sources import stable_unit

    limit = {
        (1, "train"): sizes.ai_train,
        (1, "val"): sizes.ai_val,
        (1, "test"): sizes.ai_test,
        (0, "train"): sizes.real_train,
        (0, "val"): sizes.real_val,
        (0, "test"): sizes.real_test,
    }
    groups: dict[tuple[str, str], list[ClipRecord]] = defaultdict(list)
    for rec in records:
        groups[(rec.source, rec.split)].append(rec)
    kept: list[ClipRecord] = []
    for (_, split), recs in sorted(groups.items()):
        recs.sort(key=lambda r: (not (raw_dir / r.path).is_file(), stable_unit(r.clip_id)))
        kept.extend(recs[: limit.get((recs[0].label, split), len(recs))])
    return kept


def write_manifest(records: Iterable[ClipRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec)) + "\n")
    tmp.replace(path)


def read_manifest(path: Path) -> list[ClipRecord]:
    with path.open(encoding="utf-8") as fh:
        return [ClipRecord(**json.loads(line)) for line in fh if line.strip()]


def summarize(records: list[ClipRecord]) -> dict[str, Any]:
    by_split = Counter((r.split, "ai" if r.label else "real") for r in records)
    return {
        "clips": len(records),
        "gigabytes": round(sum(r.size for r in records) / 1e9, 2),
        "by_split": {f"{s}/{k}": n for (s, k), n in sorted(by_split.items())},
        "generators": len({r.generator for r in records if r.label}),
    }


def download(
    records: list[ClipRecord],
    raw_dir: Path,
    index_dir: Path,
    chunk_bytes: int = 900 * 1024 * 1024,
    workers: int = 4,
    max_chunks: int | None = None,
    lock: bool = True,
) -> int:
    """Fetch missing clips in chunks, each inside the heavy-job lock. Returns clips fetched.

    ``lock=False`` is for small fetches (well under 1 GB in total).
    """
    import contextlib

    import httpx

    from mediaforensics import plugins

    todo = [r for r in records if not (raw_dir / r.path).is_file()]
    logger.info("%d of %d clips missing", len(todo), len(records))
    sources = by_key()
    members: dict[str, dict[str, ZipMember]] = {}
    remotes: dict[str, RemoteZip] = {}
    for key in sorted({r.source for r in todo}):
        src = sources[key]
        members[key] = {m.name: m for m in cached_index(src.repo_id, src.path, index_dir)}
        remotes[key] = RemoteZip(src.repo_id, src.path)

    chunks: list[list[ClipRecord]] = [[]]
    size = 0
    for rec in todo:
        if size >= chunk_bytes:
            chunks.append([])
            size = 0
        chunks[-1].append(rec)
        size += rec.size
    fetched = 0
    local = threading.local()

    def client() -> Any:
        if not hasattr(local, "client"):
            local.client = httpx.Client(follow_redirects=True, timeout=120)
        return local.client

    def fetch(rec: ClipRecord) -> bool:
        target = raw_dir / rec.path
        try:
            data = remotes[rec.source].fetch(members[rec.source][rec.member], client())
        except Exception as exc:
            logger.warning("skipping %s: %s", rec.clip_id, exc)
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        return True

    for n, chunk in enumerate(chunks):
        if not chunk or (max_chunks is not None and n >= max_chunks):
            break
        start = time.perf_counter()
        guard = plugins.heavy_job_lock() if lock else contextlib.nullcontext()
        with guard, ThreadPoolExecutor(workers) as pool:
            ok = sum(pool.map(fetch, chunk))
        if lock:
            time.sleep(LOCK_PAUSE_S)  # let other jobs waiting on the lock take a turn
        fetched += ok
        mb = sum(r.size for r in chunk) / 1e6
        secs = time.perf_counter() - start
        logger.info(
            "chunk %d/%d: %d clips, %.0f MB in %.0f s (%.1f MB/s)",
            n + 1,
            len(chunks),
            ok,
            mb,
            secs,
            mb / max(secs, 1e-6),
        )
    return fetched
