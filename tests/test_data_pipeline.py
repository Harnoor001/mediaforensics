from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaforensics.training.features import extract_features
from mediaforensics.training.manifest import ManifestError, read_manifest
from mediaforensics.training.perturb import parse_perturbation


class MeanColourEmbedder:
    backbone = "test/backbone"
    crops = 1
    dim = 3

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        return np.array([np.asarray(i, dtype=np.float32).mean(axis=(0, 1)) for i in images])


def write_manifest(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "manifest.csv"
    path.write_text(body, encoding="utf-8")
    return path


def test_manifest_resolves_paths_and_filters_split(tmp_path: Path) -> None:
    path = write_manifest(
        tmp_path,
        "path,label,dataset,split,generator\n"
        "real/a.png,real,open_images_v7,train,\n"
        "fake/b.png,fake,self_generated,train,sdxl_base_1_0\n"
        "fake/c.png,1,self_generated,val,flux1_schnell\n",
    )
    rows = read_manifest(path, "train")
    assert [r.path for r in rows] == [tmp_path / "real/a.png", tmp_path / "fake/b.png"]
    assert [r.label for r in rows] == [0, 1]
    assert rows[1].generator == "sdxl_base_1_0"


def test_manifest_clears_generator_on_real_rows(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, "path,label,dataset,split,generator\na.png,real,d,train,oops\n")
    assert read_manifest(path)[0].generator == ""


def test_manifest_errors(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="missing columns"):
        read_manifest(write_manifest(tmp_path, "path,label\na.png,real\n"))
    with pytest.raises(ManifestError, match="unknown label"):
        read_manifest(write_manifest(tmp_path, "path,label,dataset,split\na.png,maybe,d,train\n"))
    with pytest.raises(ManifestError, match="no rows"):
        read_manifest(
            write_manifest(tmp_path, "path,label,dataset,split\na.png,real,d,val\n"), "train"
        )


def test_perturbations() -> None:
    img = Image.new("RGB", (2000, 1000), "blue")
    assert parse_perturbation("none") is None
    jpeg = parse_perturbation("jpeg:70")
    assert jpeg is not None and jpeg(img).format == "JPEG"
    resize = parse_perturbation("resize:0.5")
    assert resize is not None and resize(img).size == (1000, 500)
    social = parse_perturbation("social")
    assert social is not None and max(social(img).size) == 1080
    chained = parse_perturbation("resize:0.25,blur:1,jpeg:90")
    assert chained is not None and chained(img).size == (500, 250)
    with pytest.raises(ValueError, match="unknown perturbation"):
        parse_perturbation("sharpen:2")


def test_extract_features_skips_unreadable_files(tmp_path: Path) -> None:
    Image.new("RGB", (32, 32), (255, 0, 0)).save(tmp_path / "red.png")
    Image.new("RGB", (32, 32), (0, 0, 255)).save(tmp_path / "blue.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    path = write_manifest(
        tmp_path,
        "path,label,dataset,split,generator\n"
        "red.png,real,open_images_v7,train,\n"
        "broken.png,fake,self_generated,train,sdxl_base_1_0\n"
        "blue.png,fake,self_generated,train,sdxl_base_1_0\n",
    )
    fs = extract_features(read_manifest(path), MeanColourEmbedder(), batch_size=1)
    assert len(fs) == 2
    np.testing.assert_allclose(fs.X, [[255, 0, 0], [0, 0, 255]])
    assert list(fs.y) == [0, 1]
    assert fs.meta["skipped"] == [str(tmp_path / "broken.png")]
    assert fs.meta["backbone"] == "test/backbone"
