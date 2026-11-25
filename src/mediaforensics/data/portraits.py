"""Real photos of people with large faces, from Open Images V7.

The content detector rates many real close-ups of faces as possibly
AI-generated: generators produce huge numbers of portraits, and casual
selfies or head-and-shoulders shots are rare among its real training photos
(LAION, Pexels). These photos measure that bias, and were used in an
experiment to reduce it (see the model card). They come from the Open Images
validation and test sets, which no other source here uses (the Pico-Banana
edit pairs use Open Images train). A photo qualifies when its
largest human-annotated "Human face" box covers at least ``min_area`` of the
frame and is not a drawing, statue or other depiction.

Images are listed by Open Images as CC BY 2.0 (Flickr); annotations are
CC BY 4.0. Only the code is in this repository, not the photos.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import random
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mediaforensics.data.picobanana import _fetch

logger = logging.getLogger(__name__)

BBOX_URL = "https://storage.googleapis.com/openimages/v5/{split}-annotations-bbox.csv"
IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
FACE_LABEL = "/m/0dzct"  # "Human face"
SPLITS = ("validation", "test")
RECORDS_FILE = "records.jsonl"
MIN_SIDE = 256


@dataclass(frozen=True)
class FaceRecord:
    image_id: str
    oi_split: str
    box: tuple[float, float, float, float]  # largest face: xmin, ymin, xmax, ymax in [0, 1]
    area: float  # share of the frame covered by that face
    faces: int  # real (non-depicted) faces annotated in the photo

    @property
    def file(self) -> str:
        return f"{self.oi_split}-{self.image_id}.jpg"


def largest_faces(
    rows: Iterable[dict[str, str]], oi_split: str, min_area: float
) -> list[FaceRecord]:
    """Photos whose largest real face box covers at least ``min_area`` of the frame."""
    best: dict[str, tuple[float, tuple[float, float, float, float]]] = {}
    counts: dict[str, int] = {}
    for row in rows:
        if row["LabelName"] != FACE_LABEL or row["IsDepiction"] == "1" or row["IsGroupOf"] == "1":
            continue
        box = (float(row["XMin"]), float(row["YMin"]), float(row["XMax"]), float(row["YMax"]))
        area = (box[2] - box[0]) * (box[3] - box[1])
        image_id = row["ImageID"]
        counts[image_id] = counts.get(image_id, 0) + 1
        if area > best.get(image_id, (0.0, box))[0]:
            best[image_id] = (area, box)
    return [
        FaceRecord(image_id, oi_split, box, round(area, 5), counts[image_id])
        for image_id, (area, box) in sorted(best.items())
        if area >= min_area
    ]


def face_index(out_dir: Path, oi_split: str, min_area: float) -> list[FaceRecord]:
    """Download (once) and parse the box annotations of one Open Images split."""
    path = out_dir / "annotations" / f"{oi_split}-annotations-bbox.csv"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading %s face boxes", oi_split)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(_fetch(BBOX_URL.format(split=oi_split)))
        tmp.replace(path)
    with path.open(newline="", encoding="utf-8") as fh:
        return largest_faces(csv.DictReader(fh), oi_split, min_area)


def download_one(record: FaceRecord, out_dir: Path) -> dict[str, Any] | None:
    """Fetch one photo; return its manifest entry, or None if unusable."""
    path = out_dir / record.file
    try:
        data = (
            path.read_bytes()
            if path.is_file()
            else _fetch(IMAGE_URL.format(split=record.oi_split, image_id=record.image_id))
        )
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            size = list(im.size)
        if min(size) < MIN_SIDE:
            return None
        if not path.is_file():
            path.write_bytes(data)
    except Exception as exc:
        path.unlink(missing_ok=True)
        logger.debug("skipping %s: %s", record.image_id, exc)
        return None
    return {**asdict(record), "file": record.file, "size": size}


def load_manifest(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / RECORDS_FILE
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def download_portraits(
    out_dir: Path,
    photos: int,
    min_area: float = 0.05,
    seed: int = 11,
    workers: int = 8,
) -> int:
    """Download photos until ``out_dir`` holds ``photos`` of them (resumable).

    Returns the number of photos in the manifest afterwards.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    have = {r["image_id"] for r in load_manifest(out_dir)}
    missing = photos - len(have)
    if missing <= 0:
        return len(have)
    candidates = [
        r
        for split in SPLITS
        for r in face_index(out_dir, split, min_area)
        if r.image_id not in have
    ]
    random.Random(seed).shuffle(candidates)
    logger.info("%d candidate photos, downloading %d", len(candidates), missing)
    added = 0
    queue = iter(candidates)
    pending: set[Future[dict[str, Any] | None]] = set()
    # A fixed number of downloads in flight: one slow request never stalls the rest.
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (out_dir / RECORDS_FILE).open("a", encoding="utf-8") as manifest,
    ):

        def submit_next() -> None:
            record = next(queue, None)
            if record is not None:
                pending.add(pool.submit(download_one, record, out_dir))

        for _ in range(workers * 2):
            submit_next()
        while pending and added < missing:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pending.discard(future)
                entry = future.result()
                if entry is not None and added < missing:
                    manifest.write(json.dumps(entry) + "\n")
                    manifest.flush()
                    added += 1
                    if added % 200 == 0:
                        logger.info("%d/%d photos downloaded", added, missing)
                submit_next()
        for future in pending:
            future.cancel()
    return len(have) + added
