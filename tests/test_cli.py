from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from mediaforensics import __version__
from mediaforensics.cli import app

from .helpers import A1111_PARAMETERS, noise_image, png_bytes

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_analyze_forensics_only_json(tmp_path: Path) -> None:
    img = tmp_path / "gen.png"
    img.write_bytes(png_bytes(noise_image(), {"parameters": A1111_PARAMETERS}))
    report = tmp_path / "out.pdf"
    result = runner.invoke(
        app, ["analyze", str(img), "--no-model", "--json", "--report", str(report)]
    )
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["verdict"] == "ai_generated"
    assert report.read_bytes().startswith(b"%PDF")


def test_analyze_table_output(tmp_path: Path) -> None:
    img = tmp_path / "plain.png"
    img.write_bytes(png_bytes(noise_image()))
    result = runner.invoke(app, ["analyze", str(img), "--no-model"])
    assert result.exit_code == 0, result.output
    assert "Inconclusive" in result.stdout


def test_analyze_invalid_file_exits_nonzero(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    result = runner.invoke(app, ["analyze", str(bad), "--no-model"])
    assert result.exit_code == 1
