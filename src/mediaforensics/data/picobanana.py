"""Real photos paired with AI edits of the same photo, from Pico-Banana-400K.

Pico-Banana-400K (Apple, 2025; CC BY-NC-ND 4.0) pairs Open Images photos
(CC BY 2.0) with edits made by Google's Gemini 2.5 Flash Image ("Nano Banana"),
the model behind Gemini's photo editing. A pair differs only in what the AI
changed, and because the model re-renders the whole frame, every pixel of the
edit carries generator traces. That is what the edit detector learns.

The record file is 178 MB, so random byte ranges are sampled instead of reading
it all. Source photos come from the Open Images mirror on S3: Flickr, where the
records point, rate-limits bulk downloads.
"""

from __future__ import annotations

import json
import logging
import random
import time
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

BASE_URL = "https://ml-site.cdn-apple.com/datasets/pico-banana-300k/nb/"
RECORDS_URL = BASE_URL + "jsonl/sft.jsonl"
OPEN_IMAGES_INDEX = (
    "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
)
OPEN_IMAGES_S3 = "https://s3.amazonaws.com/open-images-dataset/train/{}.jpg"
RECORDS_FILE = "records.jsonl"
USER_AGENT = {"User-Agent": "mediaforensics-data/1.0"}

# Edits that turn a photo into a drawing are trivially visible; the detector is
# meant for photorealistic edits.
STYLIZED = (
    "cartoon", "anime", "manga", "comic", "sketch", "sticker", "lego", "funko",
    "artistic style", "caricature",
)  # fmt: skip
# Edits of people, oversampled so real and edited faces are both well covered.
HUMAN = ("pose tweak", "clothing", "accessories", "age / gender", "expression", "hair", "makeup")


def is_stylized(edit_type: str) -> bool:
    t = edit_type.lower()
    return any(k in t for k in STYLIZED)


def is_human(edit_type: str) -> bool:
    t = edit_type.lower()
    return any(k in t for k in HUMAN)


def pair_id(record: dict[str, Any]) -> str:
    return Path(str(record["output_image"])).stem


def flickr_id(url: str) -> str:
    return url.rsplit("/", 1)[-1].split("_", 1)[0]


def _fetch(url: str, byte_range: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    headers = dict(USER_AGENT)
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data: bytes = resp.read()
                return data
        except Exception as exc:
            code = getattr(exc, "code", None)
            if attempt == tries - 1 or code in (403, 404, 410):
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=USER_AGENT)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


def sample_records(n_ranges: int, seed: int, chunk: int = 40_000) -> list[dict[str, Any]]:
    """Parse whole lines from ``n_ranges`` random byte ranges of the record file."""
    size = _remote_size(RECORDS_URL)
    rng = random.Random(seed)
    starts = sorted(rng.sample(range(0, size - chunk), n_ranges))
    records: dict[str, dict[str, Any]] = {}
    for start in starts:
        text = _fetch(RECORDS_URL, (start, start + chunk)).decode("utf-8", errors="ignore")
        for line in text.split("\n")[1:-1]:  # first and last lines are cut off
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "output_image" in rec and "open_image_input_url" in rec:
                records[pair_id(rec)] = rec
    return list(records.values())


def select_records(
    records: Iterable[dict[str, Any]], n: int, human_share: float, seed: int
) -> list[dict[str, Any]]:
    """Drop stylised edits and oversample edits of people up to ``human_share``."""
    rng = random.Random(seed)
    usable = [r for r in records if not is_stylized(str(r.get("edit_type", "")))]
    human = [r for r in usable if is_human(str(r["edit_type"]))]
    other = [r for r in usable if not is_human(str(r["edit_type"]))]
    rng.shuffle(human)
    rng.shuffle(other)
    n_human = min(len(human), round(n * human_share))
    chosen = human[:n_human] + other[: n - n_human]
    rng.shuffle(chosen)
    return chosen


def map_to_open_images(records: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Flickr photo id -> Open Images ImageID, streaming the 640 MB index once."""
    wanted = {flickr_id(str(r["open_image_input_url"])) for r in records}
    found: dict[str, str] = {}
    req = urllib.request.Request(OPEN_IMAGES_INDEX, headers=USER_AGENT)
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            parts = raw.decode("utf-8", errors="ignore").split(",", 3)
            if len(parts) > 2:
                fid = flickr_id(parts[2])
                if fid in wanted:
                    found[fid] = parts[0]
    return found


def download_pair(record: dict[str, Any], out_dir: Path) -> dict[str, Any] | None:
    """Fetch one edit and its source photo; return its manifest entry or None."""
    pid = pair_id(record)
    edit_path, src_path = out_dir / f"{pid}_edit.png", out_dir / f"{pid}_src.jpg"
    try:
        if not edit_path.exists():
            edit_path.write_bytes(_fetch(BASE_URL + str(record["output_image"])))
        if not src_path.exists():
            src_path.write_bytes(_fetch(OPEN_IMAGES_S3.format(record["image_id"])))
        sizes = []
        for path in (edit_path, src_path):
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                sizes.append(list(im.size))
    except Exception as exc:
        for path in (edit_path, src_path):
            path.unlink(missing_ok=True)
        logger.debug("skipping pair %s: %s", pid, exc)
        return None
    return {
        "id": pid,
        "edit_type": record["edit_type"],
        "human": is_human(str(record["edit_type"])),
        "summary": record.get("summarized_text", ""),
        "image_id": record["image_id"],
        "edit_size": sizes[0],
        "src_size": sizes[1],
    }


def load_manifest(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / RECORDS_FILE
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def download_edit_pairs(
    out_dir: Path,
    pairs: int,
    human_share: float = 0.35,
    seed: int = 7,
    workers: int = 6,
) -> int:
    """Download pairs until ``out_dir`` holds ``pairs`` of them (resumable).

    Returns the number of pairs in the manifest afterwards.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    have = {r["id"] for r in load_manifest(out_dir)}
    missing = pairs - len(have)
    if missing <= 0:
        return len(have)
    # Edits of people are about 5% of the records; sample enough to fill the quota.
    n_ranges = max(40, min(1000, round(missing * max(human_share, 0.05) / 0.05 / 55 * 1.3)))
    logger.info("sampling %d byte ranges of the record file", n_ranges)
    candidates = [r for r in sample_records(n_ranges, seed) if pair_id(r) not in have]
    chosen = select_records(candidates, round(missing * 1.15), human_share, seed)
    logger.info("mapping %d source photos to Open Images ids", len(chosen))
    ids = map_to_open_images(chosen)
    chosen = [
        dict(r, image_id=ids[flickr_id(str(r["open_image_input_url"]))])
        for r in chosen
        if flickr_id(str(r["open_image_input_url"])) in ids
    ]
    added = 0
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (out_dir / RECORDS_FILE).open("a", encoding="utf-8") as manifest,
    ):
        for entry in pool.map(lambda r: download_pair(r, out_dir), chosen):
            if entry is None or added >= missing:
                continue
            manifest.write(json.dumps(entry) + "\n")
            manifest.flush()
            added += 1
            if added % 100 == 0:
                logger.info("%d/%d pairs downloaded", added, missing)
    return len(have) + added
