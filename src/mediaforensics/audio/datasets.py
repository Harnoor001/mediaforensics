"""Open speech corpora for training and evaluation.

The connection is slow, so nothing is downloaded whole. Parquet mirrors are
sampled by row group (100 clips each) through HTTP range requests, and each
row group is stored locally as a small parquet file with one common schema.
Runs are resumable: a row group that is already on disk is skipped.

==============  ===========================================  ===============================
Source          Content                                      Licence
==============  ===========================================  ===============================
``asv19``       ASVspoof 2019 LA, evaluation partition:      ODC-By 1.0
                VCTK speakers, 13 TTS/VC systems A07-A19
``asv5``        ASVspoof 5, evaluation partition: MLS        ODC-By 1.0
                speakers, 16 attacks A17-A32, 11 codec
                conditions
``mlaad``       MLAAD-tiny: 64 English and 15 German TTS     Spoof: CC BY-NC 4.0 (MLAAD v8);
                systems (2019-2025), 100 clips each;         bona fide: M-AILABS licence
                M-AILABS audiobook speech as bona fide       (BSD-style, attribution)
``librispeech`` LibriSpeech read speech (bona fide only)     CC BY 4.0
``peoples``     People's Speech: lectures, meetings, radio   CC BY 2.0-4.0 / CC BY-SA 3.0-4.0
                and interviews from archive.org (bona fide   (per recording)
                only)
``itw``         In-the-Wild (Müller et al. 2022): real and   Apache-2.0 per the parquet
                deepfaked speech of 58 public figures        mirror; CC BY-SA 4.0 per the
                (evaluation only)                            authors' repository
==============  ===========================================  ===============================

Common Voice (CC0) would add more varied real speech, but its downloads now
require an account, so it is not used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RAW_COLUMNS = ("clip_id", "label", "system", "speaker", "group", "language", "extra", "audio")


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    licence: str
    description: str
    # glob (inside the dataset repo) -> number of row groups to sample from it
    shards: tuple[tuple[str, int], ...] = ()


SOURCES: dict[str, Source] = {
    "asv19": Source(
        "asv19",
        "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
        "ODC-By 1.0",
        "ASVspoof 2019 LA evaluation partition (VCTK speakers, systems A07-A19)",
        (("data/test-*.parquet", 120),),
    ),
    "asv5": Source(
        "asv5",
        "SpeechAntiSpoofingBenchmarks/ASVspoof5",
        "ODC-By 1.0",
        "ASVspoof 5 evaluation partition (MLS speakers, attacks A17-A32, codec conditions)",
        (("data/test-*.parquet", 60),),
    ),
    "itw": Source(
        "itw",
        "SpeechAntiSpoofingBenchmarks/InTheWild",
        "Apache-2.0 (parquet mirror); CC BY-SA 4.0 (authors' repository)",
        "In-the-Wild: real and deepfaked speech of 58 public figures (evaluation only)",
        (("data/test-*.parquet", 60),),
    ),
    "librispeech": Source(
        "librispeech",
        "openslr/librispeech_asr",
        "CC BY 4.0",
        "LibriSpeech read English speech (bona fide only)",
        (
            ("all/train.clean.100/*.parquet", 8),
            ("all/train.other.500/*.parquet", 4),
            ("all/validation.clean/*.parquet", 2),
            ("all/validation.other/*.parquet", 2),
            ("all/test.clean/*.parquet", 3),
            ("all/test.other/*.parquet", 3),
        ),
    ),
    "peoples": Source(
        "peoples",
        "MLCommons/peoples_speech",
        "CC BY 2.0-4.0 / CC BY-SA 3.0-4.0 (per recording)",
        "People's Speech: varied real-world English speech from archive.org (bona fide only)",
        (
            ("clean/train-*.parquet", 10),
            ("validation/*.parquet", 3),
            ("test/*.parquet", 4),
        ),
    ),
    "mlaad": Source(
        "mlaad",
        "mueller91/MLAAD-tiny",
        "spoof: CC BY-NC 4.0 (MLAAD v8); bona fide: M-AILABS licence (BSD-style)",
        "MLAAD-tiny: 64 English + 15 German TTS systems; M-AILABS bona fide",
    ),
}
MLAAD_BONAFIDE_EN = 3000
MLAAD_BONAFIDE_DE = 1320


def raw_dir(data_dir: Path, source: str) -> Path:
    return data_dir / "raw" / source


def stable_unit(text: str) -> float:
    """Deterministic value in [0, 1) derived from ``text``."""
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


# ---------------------------------------------------------------- splits

ASV19_HELDOUT = frozenset({"A10", "A17", "A18", "A19"})
ASV19_VAL_ONLY = frozenset({"A13"})
ASV5_HELDOUT = frozenset({f"A{i}" for i in range(25, 33)})
ASV5_VAL_ONLY = frozenset({"A23", "A24"})
MLAAD_HELDOUT_SHARE = 0.30
MLAAD_VAL_ONLY_SHARE = 0.15
TRAIN_SHARE, VAL_SHARE = 0.55, 0.15


@dataclass(frozen=True)
class Assignment:
    split: str  # train / val / test
    subset: str  # bonafide / seen / valsys / heldout / de / wild


def _by_group(group: str, salt: str) -> str:
    u = stable_unit(f"{salt}:{group}")
    return "train" if u < TRAIN_SHARE else ("val" if u < TRAIN_SHARE + VAL_SHARE else "test")


def mlaad_system_role(system: str) -> str:
    """``heldout`` (test only), ``valsys`` (validation only) or ``seen``."""
    u = stable_unit(f"mlaad-system:{system}")
    if u < MLAAD_HELDOUT_SHARE:
        return "heldout"
    if u < MLAAD_HELDOUT_SHARE + MLAAD_VAL_ONLY_SHARE:
        return "valsys"
    return "seen"


def assign(
    source: str, label: int, system: str, group: str, language: str, extra: dict[str, Any]
) -> Assignment | None:
    """Split and subset of one clip, or None if it is not used.

    * Speakers (books for MLAAD) are split 55/15/30 into train/val/test, so no
      speaker appears in two splits.
    * Attack systems come in three roles. *Seen* systems appear in train, val
      and test. *Validation-only* systems (ASVspoof 2019 A13, ASVspoof 5 A23-A24,
      15% of MLAAD's English systems) appear only in val, so model selection and
      calibration reward generalisation. *Held-out* systems (ASVspoof 2019 A10,
      A17-A19; ASVspoof 5 A25-A32; 30% of MLAAD's English systems) appear only in
      test. MLAAD systems are assigned by a hash of their name.
    * MLAAD German and In-the-Wild are test only.
    """
    if source == "itw":
        return Assignment("test", "wild")
    if source in ("librispeech", "peoples"):
        split = {"train": "train", "validation": "val", "test": "test"}[extra["hf_split"]]
        return Assignment(split, "bonafide")
    if source == "mlaad":
        if language != "en":
            return Assignment("test", "de")
        if label == 0:
            return Assignment(_by_group(group, "mlaad"), "bonafide")
        role = mlaad_system_role(system)
        if role == "heldout":
            return Assignment("test", "heldout")
        if role == "valsys":
            return Assignment("val", "valsys")
        return Assignment(_by_group(group, "mlaad"), "seen")
    if source in ("asv19", "asv5"):
        split = _by_group(group, source)
        if label == 0:
            return Assignment(split, "bonafide")
        heldout = ASV19_HELDOUT if source == "asv19" else ASV5_HELDOUT
        val_only = ASV19_VAL_ONLY if source == "asv19" else ASV5_VAL_ONLY
        if system in heldout:
            return Assignment("test", "heldout") if split == "test" else None
        if system in val_only:
            return Assignment("val", "valsys") if split == "val" else None
        return Assignment(split, "seen")
    raise ValueError(f"unknown source {source!r}")


# ---------------------------------------------------------------- download


@dataclass(frozen=True)
class RowGroupRef:
    path: str  # full HfFileSystem path
    index: int
    rows: int

    @property
    def key(self) -> str:
        stem = self.path.rsplit("/", 1)[-1].removesuffix(".parquet")
        folder = self.path.rsplit("/", 2)[-2]
        return f"{folder}--{stem}--rg{self.index:04d}"


def hub_filesystem() -> Any:
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def plan_source(source: Source, fs: Any, seed: int = 0) -> list[RowGroupRef]:
    """Pick row groups at random (seeded) from every shard glob of a parquet source."""
    import pyarrow.parquet as pq

    rng = random.Random(f"{source.name}:{seed}")
    plan: list[RowGroupRef] = []
    for pattern, count in source.shards:
        files = sorted(f for f in fs.glob(f"datasets/{source.repo}/{pattern}") if "labels" not in f)
        if not files:
            raise FileNotFoundError(f"no files match {source.repo}/{pattern}")
        refs: list[RowGroupRef] = []
        for path in files:
            with fs.open(path, "rb") as fh:
                meta = pq.ParquetFile(fh).metadata
            refs += [
                RowGroupRef(path, i, meta.row_group(i).num_rows) for i in range(meta.num_row_groups)
            ]
        rng.shuffle(refs)
        plan += refs[:count]
        logger.info(
            "%s: %d of %d row groups from %s",
            source.name,
            min(count, len(refs)),
            len(refs),
            pattern,
        )
    return plan


def _asv19_protocol() -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        SOURCES["asv19"].repo, "protocols/ASVspoof2019.LA.cm.eval.trl.txt", repo_type="dataset"
    )
    systems: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            systems[parts[1]] = "bonafide" if parts[4] == "bonafide" else parts[3]
    return systems


def _convert(source: str, table: Any, ctx: dict[str, Any], hf_split: str) -> Any:
    """Map one mirror row group to the common raw schema."""
    import pyarrow as pa

    cols: dict[str, list[Any]] = {c: [] for c in RAW_COLUMNS}
    rows = table.to_pylist()
    for row in rows:
        audio = (row.get("audio") or {}).get("bytes")
        if not audio:
            continue
        if source == "librispeech":
            clip_id = str(row["id"])
            label, system = 0, "bonafide"
            speaker = group = f"ls-{row['speaker_id']}"
            extra: dict[str, Any] = {"hf_split": hf_split, "chapter": row["chapter_id"]}
            language = "en"
        elif source == "peoples":
            clip_id = str(row["id"])
            label, system = 0, "bonafide"
            speaker = group = clip_id.split("/", 1)[0]  # the source recording
            extra = {"hf_split": hf_split}
            language = "en"
        else:
            notes = json.loads(row.get("notes") or "{}")
            clip_id = str(notes.get("utterance_id") or row["path"])
            label = int(row["label"])
            language = "en"
            extra = {}
            if source == "asv19":
                system = ctx["protocol"].get(clip_id, "unknown")
                if (system == "bonafide") != (label == 0):
                    raise ValueError(f"label mismatch for {clip_id}")
                speaker = group = str(notes.get("speaker_id"))
            elif source == "asv5":
                system = "bonafide" if label == 0 else str(notes.get("attack_id"))
                speaker = group = str(notes.get("speaker_id"))
                extra = {
                    k: notes.get(k) for k in ("codec", "attack_condition", "gender", "source_id")
                }
            elif source == "itw":
                system = "bonafide" if label == 0 else "itw-deepfake"
                speaker = group = str(notes.get("speaker"))
            else:  # pragma: no cover
                raise ValueError(source)
        cols["clip_id"].append(clip_id)
        cols["label"].append(label)
        cols["system"].append(system)
        cols["speaker"].append(speaker)
        cols["group"].append(group)
        cols["language"].append(language)
        cols["extra"].append(json.dumps(extra))
        cols["audio"].append(audio)
    return pa.table(
        {
            **{
                c: pa.array(cols[c], type=pa.string())
                for c in RAW_COLUMNS
                if c not in ("audio", "label")
            },
            "label": pa.array(cols["label"], type=pa.int8()),
            "audio": pa.array(cols["audio"], type=pa.binary()),
        }
    )


def _write_atomic(table: Any, path: Path) -> None:
    import pyarrow.parquet as pq

    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="none")
    tmp.replace(path)


def _hf_split(path: str) -> str:
    """Split named by the shard's folder (LibriSpeech) or file name (People's Speech)."""
    folder, name = path.rsplit("/", 2)[-2:]
    for split in ("train", "validation", "test"):
        if folder.startswith(split) or name.startswith(split):
            return split
    return "test"


def download_parquet_source(
    name: str,
    data_dir: Path,
    seed: int = 0,
    max_minutes: float = 40.0,
    fs: Any = None,
    workers: int = 4,
) -> tuple[int, int]:
    """Download the planned row groups of a parquet source; returns (done, total)."""
    import pyarrow.parquet as pq

    source = SOURCES[name]
    out = raw_dir(data_dir, name)
    out.mkdir(parents=True, exist_ok=True)
    fs = fs or hub_filesystem()
    plan_file = out / "plan.json"
    if plan_file.is_file():
        plan = [RowGroupRef(**r) for r in json.loads(plan_file.read_text(encoding="utf-8"))]
    else:
        plan = plan_source(source, fs, seed)
        plan_file.write_text(json.dumps([r.__dict__ for r in plan], indent=1), encoding="utf-8")
    ctx: dict[str, Any] = {"protocol": _asv19_protocol()} if name == "asv19" else {}
    start = time.monotonic()
    todo = [ref for ref in plan if not (out / f"{ref.key}.parquet").is_file()]
    done = len(plan) - len(todo)

    def fetch(ref: RowGroupRef) -> None:
        for attempt in range(4):
            try:
                with fs.open(ref.path, "rb", block_size=8 * 1024 * 1024) as fh:
                    table = pq.ParquetFile(fh).read_row_group(ref.index)
                break
            except Exception as exc:  # network hiccups
                if attempt == 3:
                    raise
                logger.warning("retrying %s rg %d: %s", ref.path, ref.index, exc)
                time.sleep(5 * (attempt + 1))
        _write_atomic(_convert(name, table, ctx, _hf_split(ref.path)), out / f"{ref.key}.parquet")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(todo), workers):
            if time.monotonic() - start > max_minutes * 60:
                logger.info("%s: time budget reached; run again to continue", name)
                break
            batch = todo[i : i + workers]
            list(pool.map(fetch, batch))
            done += len(batch)
            logger.info("%s: %d/%d row groups", name, done, len(plan))
    return done, len(plan)


def _mlaad_files(seed: int) -> dict[str, list[str]]:
    """MLAAD-tiny files to fetch, grouped into parts of at most 100 files."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(SOURCES["mlaad"].repo)
    names = [s.rfilename for s in info.siblings or []]
    parts: dict[str, list[str]] = {}
    for name in names:
        bits = name.split("/")
        if bits[0] == "fake" and len(bits) == 4 and name.endswith(".wav"):
            parts.setdefault(f"fake--{bits[1]}--{bits[2]}", []).append(name)
    rng = random.Random(f"mlaad:{seed}")
    for lang, count in (("en", MLAAD_BONAFIDE_EN), ("de", MLAAD_BONAFIDE_DE)):
        files = sorted(n for n in names if n.startswith(f"original/{lang}/") and n.endswith(".wav"))
        rng.shuffle(files)
        files = sorted(files[:count])
        for i in range(0, len(files), 100):
            parts[f"original--{lang}--{i // 100:03d}"] = files[i : i + 100]
    return parts


def _mlaad_book(filename: str) -> str:
    """``wives_and_daughters_60_f000362.wav`` -> ``wives_and_daughters``."""
    stem = filename.rsplit("/", 1)[-1].removesuffix(".wav")
    bits = stem.split("_")
    while bits and (bits[-1].isdigit() or (bits[-1][:1] == "f" and bits[-1][1:].isdigit())):
        bits.pop()
    return "_".join(bits) or stem


def _http_client() -> Any:
    import httpx

    return httpx.Client(follow_redirects=True, timeout=120, limits=httpx.Limits(max_connections=64))


def _fetch_file(client: Any, repo: str, name: str, retries: int = 4) -> bytes:
    from urllib.parse import quote

    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(name)}"
    for attempt in range(retries):
        try:
            response = client.get(url)
            response.raise_for_status()
            return bytes(response.content)
        except Exception as exc:
            if attempt == retries - 1:
                raise
            logger.warning("retrying %s: %s", name, exc)
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def download_mlaad(
    data_dir: Path, seed: int = 0, max_minutes: float = 40.0, workers: int = 32
) -> tuple[int, int]:
    """Fetch MLAAD-tiny files part by part (each part = one system or 100 bona fide files).

    Small files from the Hub are latency-bound, so many are fetched at once.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa

    out = raw_dir(data_dir, "mlaad")
    out.mkdir(parents=True, exist_ok=True)
    plan_file = out / "plan.json"
    if plan_file.is_file():
        parts = json.loads(plan_file.read_text(encoding="utf-8"))
    else:
        parts = _mlaad_files(seed)
        plan_file.write_text(json.dumps(parts, indent=1), encoding="utf-8")
    repo = SOURCES["mlaad"].repo
    start = time.monotonic()
    done = 0
    with _http_client() as client, ThreadPoolExecutor(workers) as pool:
        for key, files in parts.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
            target = out / f"{safe}.parquet"
            if target.is_file():
                done += 1
                continue
            if time.monotonic() - start > max_minutes * 60:
                break
            kind, lang, system = key.split("--", 2)
            blobs = list(pool.map(lambda name: _fetch_file(client, repo, name), files))
            label = 1 if kind == "fake" else 0
            books = [_mlaad_book(f) for f in files]
            n = len(files)
            table = pa.table(
                {
                    "clip_id": pa.array([f"mlaad/{f}" for f in files], type=pa.string()),
                    "label": pa.array([label] * n, type=pa.int8()),
                    "system": pa.array([system if label else "bonafide"] * n, pa.string()),
                    "speaker": pa.array(books, type=pa.string()),
                    "group": pa.array(books, type=pa.string()),
                    "language": pa.array([lang] * n, type=pa.string()),
                    "extra": pa.array(["{}"] * n, type=pa.string()),
                    "audio": pa.array(blobs, type=pa.binary()),
                }
            )
            _write_atomic(table, target)
            done += 1
            logger.info("mlaad: %s (%d files) -> %d/%d parts", key, n, done, len(parts))
    return done, len(parts)


def download(
    name: str, data_dir: Path, seed: int = 0, max_minutes: float = 40.0
) -> tuple[int, int]:
    downloader: Callable[..., tuple[int, int]] = (
        download_mlaad if name == "mlaad" else download_parquet_source
    )
    if name == "mlaad":
        return downloader(data_dir, seed, max_minutes)
    return downloader(name, data_dir, seed, max_minutes)


def raw_parts(data_dir: Path, source: str) -> list[Path]:
    return sorted(raw_dir(data_dir, source).glob("*.parquet"))


def iter_clips(part: Path, with_audio: bool = True) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    columns = list(RAW_COLUMNS) if with_audio else [c for c in RAW_COLUMNS if c != "audio"]
    yield from pq.read_table(part, columns=columns).to_pylist()
