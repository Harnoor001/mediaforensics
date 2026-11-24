from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mediaforensics.cli import app
from mediaforensics.settings import get_settings
from tests.conftest import ROOT, png_bytes
from tests.helpers import synthetic_features

runner = CliRunner()


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MF_IMAGE_HEAD_PATH", str(tmp_path / "head.npz"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_datasets_lists_registry() -> None:
    result = runner.invoke(app, ["datasets"])
    assert result.exit_code == 0
    assert "faceforensics_pp" in result.output and "commercial_use=false" in result.output


def test_analyze_declared_png(tmp_path: Path) -> None:
    image = tmp_path / "gen.png"
    image.write_bytes(png_bytes(text={"parameters": "x\nSteps: 20, Sampler: Euler, Seed: 3"}))
    result = runner.invoke(app, ["analyze", str(image), "--out", str(tmp_path / "reports")])
    assert result.exit_code == 0, result.output
    assert "declared_ai_generated" in result.output
    assert "No trained image head" in result.output
    assert (tmp_path / "reports" / "gen.report.json").exists()


def test_analyze_rejects_non_image(tmp_path: Path) -> None:
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    assert runner.invoke(app, ["analyze", str(bad)]).exit_code == 1


def test_train_then_evaluate(tmp_path: Path) -> None:
    for name, seed in (("train", 0), ("val", 1), ("test", 2)):
        synthetic_features(seed=seed).save(tmp_path / f"{name}.npz")
    head = tmp_path / "head.npz"
    result = runner.invoke(
        app,
        ["train", "--train", str(tmp_path / "train.npz"), "--val", str(tmp_path / "val.npz"),
         "--out", str(head), "--policy", "commercial"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert head.exists()

    result = runner.invoke(
        app, ["evaluate", str(tmp_path / "test.npz"), "--head", str(head),
              "--out-dir", str(tmp_path / "eval")],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert (tmp_path / "eval" / "test.md").exists()


def test_train_licence_failure_exit_code(tmp_path: Path) -> None:
    fs = synthetic_features(real_dataset="genimage", fake_dataset="genimage")
    fs.save(tmp_path / "f.npz")
    result = runner.invoke(
        app,
        ["train", "--train", str(tmp_path / "f.npz"), "--val", str(tmp_path / "f.npz"),
         "--out", str(tmp_path / "h.npz"), "--policy", "commercial"],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "genimage" in result.output
