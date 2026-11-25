"""Real portrait photos for the content detector: selection, download, crops, features."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaforensics.data import portraits as data_portraits
from mediaforensics.fusion import fuse
from mediaforensics.schemas import ModelScore, Verdict
from mediaforensics.training import portraits as tp
from mediaforensics.training.features import load_view

from .helpers import FakeBackbone, noise_image

HEADER = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,"
    "IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside"
)


def _row(
    image_id: str,
    box: tuple[float, float, float, float],
    *,
    label: str = "/m/0dzct",
    group: str = "0",
    depiction: str = "0",
) -> dict[str, str]:
    xmin, ymin, xmax, ymax = box
    values = [
        image_id,
        "xclick",
        label,
        "1",
        str(xmin),
        str(xmax),
        str(ymin),
        str(ymax),
        "0",
        "0",
        group,
        depiction,
        "0",
    ]
    return dict(zip(HEADER.split(","), values, strict=True))


def test_largest_faces_keeps_big_real_faces() -> None:
    rows = [
        _row("a", (0.1, 0.1, 0.5, 0.6)),  # 0.4 x 0.5 = 0.2
        _row("a", (0.6, 0.6, 0.7, 0.7)),  # a second, smaller face
        _row("b", (0.0, 0.0, 0.1, 0.1)),  # 1% of the frame: too small
        _row("c", (0.0, 0.0, 0.9, 0.9), depiction="1"),  # a painting of a face
        _row("d", (0.0, 0.0, 0.9, 0.9), group="1"),  # one box around a crowd
        _row("e", (0.0, 0.0, 0.9, 0.9), label="/m/01g317"),  # "Person", not a face
    ]
    found = data_portraits.largest_faces(rows, "validation", min_area=0.05)
    assert [r.image_id for r in found] == ["a"]
    assert found[0].faces == 2
    assert found[0].area == pytest.approx(0.2)
    assert found[0].box == (0.1, 0.1, 0.5, 0.6)
    assert found[0].file == "validation-a.jpg"


def _jpeg(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    noise_image(width, height).save(buf, format="JPEG")
    return buf.getvalue()


def test_download_portraits_is_resumable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = [
        data_portraits.FaceRecord(f"id{i}", "test", (0.2, 0.2, 0.6, 0.7), 0.2, 1) for i in range(6)
    ]
    monkeypatch.setattr(
        data_portraits, "face_index", lambda out, split, area: records if split == "test" else []
    )
    fetched: list[str] = []

    def fake_fetch(url: str, *args: object, **kwargs: object) -> bytes:
        fetched.append(url)
        if "id3" in url:
            return _jpeg(200, 150)  # under the 256 px minimum: skipped
        return _jpeg(400, 300)

    monkeypatch.setattr(data_portraits, "_fetch", fake_fetch)
    assert data_portraits.download_portraits(tmp_path, photos=3, workers=2) == 3
    manifest = data_portraits.load_manifest(tmp_path)
    assert len(manifest) == 3
    assert all((tmp_path / r["file"]).is_file() for r in manifest)
    assert manifest[0]["size"] == [400, 300]
    assert "open-images-dataset/test/" in fetched[0]
    # A second run tops up without re-adding what is already there.
    assert data_portraits.download_portraits(tmp_path, photos=5, workers=2) == 5
    ids = [r["image_id"] for r in data_portraits.load_manifest(tmp_path)]
    assert len(ids) == len(set(ids)) == 5
    assert "id3" not in ids
    assert data_portraits.download_portraits(tmp_path, photos=4) == 5  # already enough


def test_face_crop_frames_head_and_shoulders() -> None:
    img = Image.new("RGB", (1000, 800))
    crop = tp.face_crop(img, (0.4, 0.2, 0.5, 0.35), expand=2.0)  # face 100 x 120 px
    assert crop is not None
    assert crop.size == (240, 288)  # 2 x the larger side, 1.2 x as tall
    edge = tp.face_crop(img, (0.0, 0.0, 0.2, 0.25), expand=3.0)  # face in the corner
    assert edge is not None and edge.size == (600, 720)  # shifted inside, not shrunk
    huge = tp.face_crop(img, (0.1, 0.0, 0.9, 0.9), expand=2.5)
    assert huge is not None and huge.size == (1000, 800)  # clipped to the frame
    assert tp.face_crop(img, (0.5, 0.5, 0.52, 0.52), expand=2.0) is None  # too small


def test_portrait_split_is_stable_and_roughly_70_10_20() -> None:
    splits = [tp.portrait_split(f"img{i}") for i in range(3000)]
    assert splits == [tp.portrait_split(f"img{i}") for i in range(3000)]
    share = {s: splits.count(s) / len(splits) for s in ("train", "validation", "test")}
    assert share["train"] == pytest.approx(0.7, abs=0.04)
    assert share["validation"] == pytest.approx(0.1, abs=0.03)
    assert share["test"] == pytest.approx(0.2, abs=0.03)


def _portrait_folder(data_dir: Path, n: int) -> list[dict[str, object]]:
    root = data_dir / tp.PORTRAITS_DIR
    root.mkdir(parents=True)
    records = []
    for i in range(n):
        name = f"test-p{i}.jpg"
        noise_image(480, 360, seed=i).save(root / name, format="JPEG")
        records.append({"image_id": f"p{i}", "file": name, "box": [0.3, 0.2, 0.6, 0.6]})
    (root / data_portraits.RECORDS_FILE).write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return records


def test_extract_portrait_features(tmp_path: Path) -> None:
    records = _portrait_folder(tmp_path / "data", 40)
    out = tmp_path / "features"
    counts = tp.extract_portrait_features(
        tmp_path / "data",
        out,
        FakeBackbone(),
        part_size=8,
        prep_workers=2,  # type: ignore[arg-type]
    )
    assert sum(counts.values()) == len(records)
    pdir = out / tp.FEATURES_SUBDIR
    train = load_view(pdir / "train", "train")
    assert len(train) == 2 * counts["train"]  # whole photo + face crop
    assert set(train.labels.tolist()) == {0}
    assert set(train.generators.tolist()) == {tp.SOURCE}
    for split in ("validation", "test"):
        if counts.get(split):
            assert len(load_view(pdir / split, "clean")) == counts[split]
            assert len(load_view(pdir / split, "face")) == counts[split]
    parts = sorted((pdir / "train" / "parts").glob("*.npz"))
    mtimes = [p.stat().st_mtime_ns for p in parts]
    backbone = FakeBackbone()
    tp.extract_portrait_features(tmp_path / "data", out, backbone, part_size=8)  # type: ignore[arg-type]
    assert [p.stat().st_mtime_ns for p in parts] == mtimes  # resumed: nothing recomputed
    # Another part size replaces the old parts instead of adding to them.
    tp.extract_portrait_features(tmp_path / "data", out, backbone, part_size=400)  # type: ignore[arg-type]
    assert len(list((pdir / "train" / "parts").glob("*.npz"))) == 1
    assert len(load_view(pdir / "train", "train")) == 2 * counts["train"]


def test_extract_portrait_features_needs_photos(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data portraits"):
        tp.extract_portrait_features(tmp_path, tmp_path / "f", FakeBackbone())  # type: ignore[arg-type]


def _score(p: float, low: float = 0.2, high: float = 0.8) -> ModelScore:
    return ModelScore(
        name="m",
        version="1",
        backbone="b",
        runtime="r",
        probability_ai=p,
        logit=0.0,
        threshold=0.5,
        band_low=low,
        band_high=high,
        crops=1,
    )


def test_inconclusive_summary_names_the_unsure_detector() -> None:
    content_unsure = fuse(_score(0.28), [], _score(0.03, 0.15, 0.85))
    assert content_unsure.verdict is Verdict.INCONCLUSIVE
    assert "no sign of AI editing (3%)" in content_unsure.summary
    assert "content detector is unsure (28%, between its 20%" in content_unsure.summary
    pixels_unsure = fuse(_score(0.02), [], _score(0.5, 0.15, 0.85))
    assert "pixel-level detector is unsure (50%" in pixels_unsure.summary
    both = fuse(_score(0.5), [], _score(0.5, 0.15, 0.85))
    assert "content detector 50%" in both.summary and "pixel-level detector 50%" in both.summary
    alone = fuse(_score(0.5), [])
    assert "content detector 50%" in alone.summary


def test_train_probe_adds_portraits(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from mediaforensics.training.train import train_probe

    from .test_training import _write_part

    features = tmp_path / "features"
    _write_part(features / "train", "train", 200, seed=1)
    _write_part(features / "validation", "clean", 100, seed=2)
    with pytest.raises(FileNotFoundError, match="portrait-features"):
        train_probe(features, tmp_path / "w0", portraits=True)
    rng = np.random.default_rng(0)
    for split, views in (("train", ["train"]), ("validation", ["clean", "face"])):
        n = 30
        arrays: dict[str, np.ndarray] = {
            "label": np.zeros(n, np.int8),
            "generator": np.array([tp.SOURCE] * n),
            "kind": np.array(["portrait"] * n),
            "row_id": np.array([f"{split}{i}" for i in range(n)]),
            "format": np.array(["JPEG"] * n),
            "width": np.full(n, 640, np.int32),
            "height": np.full(n, 480, np.int32),
        }
        for view in views:
            arrays[f"feat_{view}"] = rng.normal(size=(n, 16)).astype(np.float16)
            arrays[f"idx_{view}"] = np.arange(n, dtype=np.int32)
        parts = features / tp.FEATURES_SUBDIR / split / "parts"
        parts.mkdir(parents=True)
        np.savez(parts / "part-00000-0030.npz", **arrays)  # type: ignore[arg-type]
    # Validation not pooled: only the 30 portrait *training* photos are added.
    without = train_probe(features, tmp_path / "w1", portraits=False, pool_validation=False)
    with_portraits = train_probe(features, tmp_path / "w2", portraits=True, pool_validation=False)
    assert with_portraits.config.training["n_train"] == without.config.training["n_train"] + 30
    assert with_portraits.config.training["real_sources"][tp.SOURCE] == 30
    # Pooled (the default): the 60 portrait validation rows (whole + face) train too.
    pooled = train_probe(features, tmp_path / "w3", portraits=True)
    assert pooled.config.training["real_sources"][tp.SOURCE] == 90
    assert with_portraits.config.training["extra_real"]
    assert without.config.training["extra_real"] is None
    assert with_portraits.config.validation_metrics["n"] == 160  # 100 + 30 whole + 30 face
