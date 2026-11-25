"""Sample rows from the OpenFake dataset on the Hugging Face Hub.

OpenFake (ComplexDataLab, CC BY-NC 4.0) has about 4M images in ~5 GB parquet
shards. Reading whole shards is unnecessary: parquet is split into row groups
of ~70-150 images, and ``HfFileSystem`` issues HTTP range requests, so we pick
random row groups across many shards and download only those.

Splits used here:

* ``train`` / ``validation`` - real photos (LAION, Pexels) and fakes from
  SD 1.5-3.5, SDXL fine-tunes, Flux 1/2, DALL-E 3, Imagen, GPT-image-1 and more.
* ``test`` - different real sources (ImageNet, DOCCI) and newer generators
  (Z-Image, Flux.2 Klein, GPT-image-1.5/2, Midjourney 7, Recraft, Veo/Sora frames).
* ``reddit`` - images collected from Reddit, the closest thing to in-the-wild data.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

REPO_PATH = "datasets/ComplexDataLab/OpenFake"
SPLIT_GLOBS: dict[str, str] = {
    "train": "core/train-*.parquet",
    "validation": "core/validation-*.parquet",
    "test": "core/test-*.parquet",
    "reddit": "reddit/test-*.parquet",
}
COLUMNS = ["image", "label", "model", "type", "row_id"]


@dataclass(frozen=True)
class RowGroupRef:
    path: str
    index: int
    num_rows: int

    @property
    def key(self) -> str:
        return f"{PurePosixPath(self.path).stem}-rg{self.index:03d}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Sample:
    image: bytes
    label: int  # 1 = AI-generated, 0 = real
    generator: str
    kind: str
    row_id: str


def hub_filesystem() -> Any:
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def list_shards(split: str, fs: Any) -> list[str]:
    if split not in SPLIT_GLOBS:
        raise ValueError(f"unknown split {split!r}; choose from {sorted(SPLIT_GLOBS)}")
    return sorted(fs.glob(f"{REPO_PATH}/{SPLIT_GLOBS[split]}"))


def row_group_sizes(fs: Any, path: str) -> list[int]:
    import pyarrow.parquet as pq

    with fs.open(path, "rb", block_size=1 << 20) as f:
        meta = pq.ParquetFile(f).metadata
        return [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]


def plan_row_groups(
    shards: Sequence[str],
    target_rows: int,
    sizes_for: Any,
    seed: int = 0,
    prefetch: int = 8,
) -> list[RowGroupRef]:
    """Choose random row groups, one per shard per pass, until ``target_rows``.

    ``sizes_for(paths)`` returns the row-group sizes for each path; it is passed
    in so planning can be tested without network access.
    """
    rng = np.random.default_rng(seed)
    order = [shards[i] for i in rng.permutation(len(shards))]
    sizes: dict[str, list[int]] = {}
    used: set[tuple[str, int]] = set()
    refs: list[RowGroupRef] = []
    total = 0
    while total < target_rows:
        progressed = False
        for pos, path in enumerate(order):
            if path not in sizes:
                batch = [p for p in order[pos : pos + prefetch] if p not in sizes]
                sizes.update(zip(batch, sizes_for(batch), strict=True))
            free = [i for i in range(len(sizes[path])) if (path, i) not in used]
            if not free:
                continue
            idx = int(rng.choice(free))
            used.add((path, idx))
            refs.append(RowGroupRef(path, idx, sizes[path][idx]))
            total += sizes[path][idx]
            progressed = True
            if total >= target_rows:
                break
        if not progressed:
            logger.warning("split exhausted at %d rows (wanted %d)", total, target_rows)
            break
    return refs


def plan_split(split: str, target_rows: int, seed: int = 0, fs: Any = None) -> list[RowGroupRef]:
    fs = fs or hub_filesystem()
    shards = list_shards(split, fs)
    if not shards:
        raise RuntimeError(f"no shards found for split {split!r}")

    def sizes_for(paths: Sequence[str]) -> list[list[int]]:
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda p: row_group_sizes(fs, p), paths))

    est_per_group = 100
    prefetch = max(8, math.ceil(target_rows / est_per_group / 4))
    return plan_row_groups(shards, target_rows, sizes_for, seed=seed, prefetch=prefetch)


def read_row_group(fs: Any, ref: RowGroupRef, retries: int = 4) -> list[Sample]:
    import pyarrow.parquet as pq

    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            with fs.open(ref.path, "rb", block_size=8 << 20) as f:
                table = pq.ParquetFile(f).read_row_group(ref.index, columns=COLUMNS)
            break
        except Exception as exc:  # network errors surface as many exception types
            if attempt == retries:
                raise
            logger.warning("retrying %s after %s (attempt %d)", ref.key, exc, attempt)
            time.sleep(delay)
            delay *= 2
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    generators = table.column("model").to_pylist()
    kinds = table.column("type").to_pylist()
    row_ids = table.column("row_id").to_pylist()
    samples = []
    for img, label, gen, kind, rid in zip(images, labels, generators, kinds, row_ids, strict=True):
        if not img or not img.get("bytes"):
            continue
        samples.append(
            Sample(
                image=img["bytes"],
                label=1 if str(label).lower() == "fake" else 0,
                generator=str(gen or "unknown"),
                kind=str(kind or "").lower(),
                row_id=str(rid),
            )
        )
    return samples


def iter_row_groups(
    refs: Sequence[RowGroupRef], fs: Any = None, workers: int = 4
) -> Iterator[tuple[RowGroupRef, list[Sample]]]:
    """Download row groups in parallel and yield them in plan order."""
    fs = fs or hub_filesystem()
    window = workers + 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: list[tuple[RowGroupRef, Future[list[Sample]]]] = []
        it = iter(refs)
        for ref in it:
            pending.append((ref, pool.submit(read_row_group, fs, ref)))
            if len(pending) >= window:
                break
        while pending:
            ref, fut = pending.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(read_row_group, fs, nxt)))
            yield ref, fut.result()
