"""``mediaforensics audio ...``: analyse files, build data, train and evaluate the probe."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from mediaforensics.audio.config import DEFAULT_AUDIO_WEIGHTS, AudioSettings

app = typer.Typer(no_args_is_help=True, help="Detect synthetic speech and voice clones.")
data_app = typer.Typer(no_args_is_help=True, help="Download corpora and cache encoder features.")
app.add_typer(data_app, name="data")
console = Console()

VERDICT_STYLE = {
    "ai_generated": "bold red",
    "ai_edited": "bold magenta",
    "likely_ai_generated": "red",
    "likely_ai_edited": "magenta",
    "inconclusive": "yellow",
    "no_ai_indicators": "green",
}
DEFAULT_SHIPPED_LAYERS = "4,6,8"


def _logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _features_root(settings: AudioSettings, backbone: str) -> Path:
    return settings.data_dir / "features" / backbone.rsplit("/", 1)[-1]


def _layers(text: str) -> list[int]:
    return [int(t) for t in text.split(",") if t.strip()]


@app.command()
def analyze(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Audio file.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the full JSON result.")] = False,
    report: Annotated[Path | None, typer.Option(help="Also write a PDF report here.")] = None,
    no_model: Annotated[bool, typer.Option("--no-model", help="File forensics only.")] = False,
    verbose: bool = False,
) -> None:
    """Analyse one audio file and print the verdict."""
    _logging(verbose)
    from mediaforensics.audio.analyzer import AudioAnalyzer
    from mediaforensics.errors import AnalysisError

    settings = AudioSettings.from_env()
    try:
        analyzer = AudioAnalyzer.from_settings(settings, load_model=not no_model)
        result = analyzer.analyze(path.read_bytes(), path.name, run_model=not no_model)
    except AnalysisError as exc:
        console.print(f"[red]Error:[/red] {exc.message}")
        raise typer.Exit(2) from exc
    if report is not None:
        from mediaforensics.audio.report import build_audio_pdf

        report.write_bytes(build_audio_pdf(result))
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    style = VERDICT_STYLE.get(result.verdict.value, "white")
    console.print(f"[{style}]{result.verdict_label}[/{style}]  score {result.score:.1%}")
    console.print(result.summary)
    if result.timeline:
        line = " ".join(f"{w.start_s:.0f}s:{w.probability_ai:.0%}" for w in result.timeline[:20])
        console.print(f"[dim]timeline {line}{' ...' if len(result.timeline) > 20 else ''}[/dim]")
    table = Table("Source", "Finding", "Direction")
    for e in result.evidence:
        table.add_row(e.source, e.title, f"{e.direction} ({e.strength})")
    console.print(table)
    if report is not None:
        console.print(f"Report written to {report}")


@data_app.command("download")
def data_download(
    source: Annotated[
        list[str] | None, typer.Option(help="asv19, asv5, itw, librispeech, mlaad (repeatable).")
    ] = None,
    max_minutes: Annotated[float, typer.Option(help="Per locked chunk.")] = 35.0,
    seed: int = 0,
    verbose: bool = False,
) -> None:
    """Sample row groups / files of the open corpora into $MF_DATA_DIR/audio/raw."""
    _logging(verbose)
    from mediaforensics import plugins
    from mediaforensics.audio.datasets import SOURCES, download

    settings = AudioSettings.from_env()
    for name in source or list(SOURCES):
        while True:
            with plugins.heavy_job_lock():
                done, total = download(name, settings.data_dir, seed, max_minutes)
            console.print(f"{name}: {done}/{total} parts")
            if done >= total:
                break


@data_app.command("status")
def data_status() -> None:
    """Show downloaded parts and cached feature parts."""
    from mediaforensics.audio.datasets import SOURCES, raw_parts

    settings = AudioSettings.from_env()
    table = Table("Source", "Raw parts", "Licence")
    for name, src in SOURCES.items():
        table.add_row(name, str(len(raw_parts(settings.data_dir, name))), src.licence)
    console.print(table)
    root = settings.data_dir / "features"
    if root.is_dir():
        for split_dir in sorted(root.glob("*/*")):
            n = len([p for p in (split_dir / "parts").glob("*.npz") if ".tmp" not in p.name])
            console.print(f"features {split_dir.relative_to(root)}: {n} parts")


@data_app.command("extract")
def data_extract(
    split: Annotated[str, typer.Option(help="train, val or test.")],
    view: Annotated[str, typer.Option(help="train (augmented), clean or codec.")] = "clean",
    source: Annotated[list[str] | None, typer.Option(help="Sources (repeatable).")] = None,
    backbone: Annotated[str, typer.Option(help="Hugging Face encoder id.")] = (
        "facebook/wav2vec2-xls-r-300m"
    ),
    runtime: str = "auto",
    max_minutes: Annotated[float, typer.Option(help="Per locked chunk.")] = 40.0,
    eval_windows: int = 2,
    once: Annotated[bool, typer.Option(help="Run one chunk and stop.")] = False,
    verbose: bool = False,
) -> None:
    """Cache pooled features of every encoder layer for one split and view."""
    _logging(verbose)
    from mediaforensics import plugins
    from mediaforensics.audio.backbone import SpeechBackbone
    from mediaforensics.audio.datasets import SOURCES
    from mediaforensics.audio.extract import VIEWS, ExtractConfig, extract

    if view not in VIEWS:
        raise typer.BadParameter(f"view must be one of {VIEWS}")
    settings = AudioSettings.from_env()
    sources = tuple(source or [s for s in SOURCES if not (split != "test" and s == "itw")])
    out = _features_root(settings, backbone) / f"{split}-{view}"
    cfg = ExtractConfig(
        split=split,
        view=view,
        out_dir=out,
        data_dir=settings.data_dir,
        sources=sources,
        eval_windows=eval_windows,
        max_minutes=max_minutes,
    )
    while True:
        waited = time.monotonic()
        with plugins.heavy_job_lock():
            console.print(f"lock acquired after {time.monotonic() - waited:.0f} s")
            model = SpeechBackbone(
                backbone,
                runtime=runtime,
                cache_dir=settings.data_dir / "openvino",
                num_threads=settings.num_threads,
            )
            stats = extract(cfg, model)
            del model
        console.print(json.dumps(stats))
        if once or stats["remaining"] == 0:
            break


@app.command()
def train(
    layers: Annotated[str, typer.Option(help="Encoder layers, comma-separated.")] = (
        DEFAULT_SHIPPED_LAYERS
    ),
    pooling: Annotated[str, typer.Option(help="mean+std, mean or std.")] = "mean+std",
    backbone: str = "facebook/wav2vec2-xls-r-300m",
    out: Annotated[Path, typer.Option(help="Weights directory.")] = DEFAULT_AUDIO_WEIGHTS,
    version: str = "1.0.0",
    verbose: bool = False,
) -> None:
    """Fit, calibrate and save the speech probe from cached features."""
    _logging(verbose)
    from mediaforensics.audio.detector import FeatureSpec
    from mediaforensics.audio.train import load_features, train_probe

    settings = AudioSettings.from_env()
    root = _features_root(settings, backbone)
    lay = _layers(layers)
    tr = load_features(root / "train-train", lay, pooling)
    va = load_features(root / "val-clean", lay, pooling)
    runtime = json.loads((root / "train-train" / "backbone.json").read_text("utf-8"))["runtime"]
    probe = train_probe(
        tr, va, FeatureSpec(backbone, lay, pooling), out, version=version, runtime=runtime
    )
    m = probe.config.validation_metrics
    console.print(
        f"saved {out}: val ROC-AUC {m['roc_auc']:.4f}, threshold {probe.config.threshold:.3f}, "
        f"bands {probe.config.band_low:.3f} / {probe.config.band_high:.3f}"
    )


@app.command()
def evaluate(
    weights: Annotated[Path, typer.Option(help="Weights directory.")] = DEFAULT_AUDIO_WEIGHTS,
    out: Annotated[Path, typer.Option(help="Where to write metrics.json and tables.")] = Path(
        "docs/evaluation/audio"
    ),
    verbose: bool = False,
) -> None:
    """Evaluate the probe on validation, held-out systems, In-the-Wild and real-only sets."""
    _logging(verbose)
    from mediaforensics.audio.detector import FeatureSpec
    from mediaforensics.audio.evaluate import evaluate as run_eval
    from mediaforensics.audio.report_eval import write_reports
    from mediaforensics.audio.train import load_features
    from mediaforensics.detectors.probe import LinearProbe

    settings = AudioSettings.from_env()
    probe = LinearProbe.load(weights)
    spec = FeatureSpec.load(weights)
    root = _features_root(settings, spec.backbone)
    sets = {
        "val": load_features(root / "val-clean", spec.layers, spec.pooling),
        "test": load_features(root / "test-clean", spec.layers, spec.pooling),
    }
    results = run_eval(probe, sets, out)
    from mediaforensics.audio.evaluate import shortcut_aucs

    train_meta = load_features(root / "train-train", spec.layers[:1], "mean")
    results["shortcuts_train"] = shortcut_aucs(train_meta)
    del train_meta
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    codec_dir = root / "test-codec"
    if (codec_dir / "parts").is_dir():
        codec = load_features(codec_dir, spec.layers, spec.pooling)
        results["codec_view"] = run_eval(probe, {"test": codec}, None)["sets"]
        (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    write_reports(results, probe, out)
    table = Table("Set", "Clips", "ROC-AUC", "EER", "Bal. acc.", "FPR")
    for row in results["sets"].values():
        auc, e = row["roc_auc"], row["eer"]
        table.add_row(
            row["title"],
            str(row["n"]),
            "-" if auc is None else f"{auc:.3f}",
            "-" if e is None else f"{e:.1%}",
            "-" if row["balanced_accuracy"] is None else f"{row['balanced_accuracy']:.1%}",
            "-" if row["fpr"] is None else f"{row['fpr']:.1%}",
        )
    console.print(table)


@app.command()
def ablate(
    backbone: str = "facebook/wav2vec2-xls-r-300m",
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("docs/evaluation/audio"),
    verbose: bool = False,
) -> None:
    """Compare layer subsets and pooling choices (selection uses validation only)."""
    _logging(verbose)
    from mediaforensics.audio.ablation import run_ablation

    settings = AudioSettings.from_env()
    rows = run_ablation(_features_root(settings, backbone), out)
    table = Table("Layers", "Pooling", "Val AUC", "Val-only systems AUC", "ITW AUC")
    for r in rows:
        table.add_row(
            r["layers"],
            r["pooling"],
            f"{r['val']:.4f}",
            f"{r['val_valsys']:.4f}",
            f"{r['itw']:.4f}",
        )
    console.print(table)


if __name__ == "__main__":  # pragma: no cover
    app()
