"""Command-line interface: ``mediaforensics --help``."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from mediaforensics import __version__

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Detect AI-generated images and produce forensic reports.",
)
data_app = typer.Typer(no_args_is_help=True, help="Build training and evaluation features.")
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


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"mediaforensics {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """MediaForensics command-line interface."""


def _build_report(media: str, result: object, data: bytes, attachment: object) -> bytes:
    if media == "video":
        from mediaforensics.video.report import build_video_pdf

        return build_video_pdf(result, attachment)  # type: ignore[arg-type]
    if media == "audio":
        from mediaforensics.audio.report import build_audio_pdf

        return build_audio_pdf(result)  # type: ignore[arg-type]
    from mediaforensics.imaging import decode, to_rgb
    from mediaforensics.report.pdf import build_pdf

    return build_pdf(result, to_rgb(decode(data)))  # type: ignore[arg-type]


def _expand(paths: list[Path]) -> list[Path]:
    """Files as given; a folder stands for the files directly inside it."""
    files: list[Path] = []
    for path in paths:
        files += sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    return files


@app.command()
def analyze(
    paths: Annotated[
        list[Path],
        typer.Argument(help="Image, video or audio files (or folders of them).", exists=True),
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON results.")] = False,
    report: Annotated[
        Path | None,
        typer.Option(help="Write a PDF report (single file) or a folder of reports."),
    ] = None,
    explain: Annotated[
        bool, typer.Option(help="Compute the relevance heatmap (images only).")
    ] = False,
    no_model: Annotated[
        bool, typer.Option("--no-model", help="Run file forensics only (no neural network).")
    ] = False,
) -> None:
    """Analyse images, videos and audio files; each file is routed by its content."""
    from mediaforensics.errors import AnalysisError
    from mediaforensics.routing import (
        UnsupportedMediaError,
        analyze_as,
        make_analyzer,
        route_media,
    )

    files = _expand(paths)
    analyzers: dict[str, object] = {}
    results = []
    for path in files:
        data = path.read_bytes()
        media = route_media(data, path.name)  # optional extras are imported lazily, safely
        try:
            if media is None:
                raise UnsupportedMediaError(
                    f"{path.name} is not a supported image, video or audio file."
                )
            if media not in analyzers:
                analyzers[media] = make_analyzer(media, no_model=no_model)
            result, attachment = analyze_as(
                media, data, path.name, analyzers[media], no_model=no_model, explain=explain
            )
        except AnalysisError as exc:
            console.print(f"[red]{path.name}: {exc.message}[/]")
            continue
        except ImportError as exc:  # the media's optional extra (PyAV, soundfile, ...) is missing
            missing = f" (missing package '{exc.name}')" if exc.name else f" ({exc})"
            console.print(
                f"[red]{path.name}: {media} support is not installed{missing}: "
                f"install the {media} extra[/]"
            )
            continue
        results.append(result)
        if report is not None:
            # The full file name, so clip.mp4 and clip.wav get separate reports.
            target = report / f"{path.name}-report.pdf" if len(files) > 1 else report
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_build_report(media, result, data, attachment))
    if not results:
        raise typer.Exit(code=1)
    if as_json:
        payload = [r.model_dump(mode="json", exclude={"heatmap_png"}) for r in results]
        sys.stdout.write(json.dumps(payload if len(payload) > 1 else payload[0], indent=2) + "\n")
        return
    mixed = len({r.media_type for r in results}) > 1
    table = Table(title="MediaForensics results", show_lines=True)
    table.add_column("File")
    if mixed:
        table.add_column("Type")
    table.add_column("Verdict")
    table.add_column("P(AI)", justify="right")
    table.add_column("Key evidence")
    for r in results:
        evidence = "\n".join(e.title for e in r.evidence if e.strength != "info")[:300]
        cells = [r.file.filename]
        if mixed:
            cells.append(r.media_type)
        cells += [
            f"[{VERDICT_STYLE[r.verdict.value]}]{r.verdict_label}[/]",
            f"{r.score:.1%}",
            evidence or "-",
        ]
        table.add_row(*cells)
    console.print(table)
    if report is not None:
        console.print(f"Report written to [bold]{report}[/]")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Auto-reload on code changes (dev).")] = False,
) -> None:
    """Start the web app and REST API."""
    import uvicorn

    uvicorn.run(
        "mediaforensics.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )


@app.command("model-info")
def model_info() -> None:
    """Show the bundled probes' configuration and validation metrics."""
    from mediaforensics.config import Settings
    from mediaforensics.detectors.probe import CONFIG_FILE, LinearProbe

    settings = Settings.from_env()
    info = {"content_detector": LinearProbe.load(settings.weights_dir).config.__dict__}
    if (settings.edit_weights_dir / CONFIG_FILE).is_file():
        info["edit_detector"] = LinearProbe.load(settings.edit_weights_dir).config.__dict__
    console.print_json(json.dumps(info, default=str))


@data_app.command("extract")
def data_extract(
    split: Annotated[str, typer.Option(help="train, validation, test or reddit.")],
    rows: Annotated[int, typer.Option(help="Approximate number of images to sample.")],
    out_dir: Annotated[
        Path | None, typer.Option(help="Feature cache (default: $MF_DATA_DIR/features).")
    ] = None,
    mode: Annotated[str, typer.Option(help="'train' (augmented) or 'eval' (clean).")] = "eval",
    robust_fraction: Annotated[
        float, typer.Option(help="Share of eval rows also scored after recompression.")
    ] = 0.0,
    augment_copies: Annotated[int, typer.Option(help="Augmented views per train image.")] = 1,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
    workers: Annotated[int, typer.Option(help="Parallel downloads.")] = 4,
    prep_workers: Annotated[int, typer.Option(help="Threads decoding images.")] = 6,
    batch_size: Annotated[int, typer.Option(help="Backbone batch size.")] = 16,
    runtime: Annotated[str, typer.Option(help="auto, torch or openvino.")] = "auto",
    verbose: bool = False,
) -> None:
    """Sample OpenFake and cache backbone features for one split."""
    from mediaforensics.config import Settings
    from mediaforensics.detectors.backbone import ClipBackbone
    from mediaforensics.training.extract import ExtractConfig, run_extraction

    _setup_logging(verbose)
    if mode not in ("train", "eval"):
        raise typer.BadParameter("mode must be 'train' or 'eval'")
    settings = Settings.from_env()
    cfg = ExtractConfig(
        split=split,
        target_rows=rows,
        out_dir=out_dir or settings.data_dir / "features",
        mode=mode,  # type: ignore[arg-type]
        seed=seed,
        robust_fraction=robust_fraction,
        augment_copies=augment_copies,
        batch_size=batch_size,
        workers=workers,
        prep_workers=prep_workers,
    )
    backbone = ClipBackbone(
        device=settings.device, num_threads=settings.num_threads, runtime=runtime
    )
    run_extraction(cfg, backbone)


@data_app.command("samples")
def data_samples(
    out_dir: Annotated[Path, typer.Option(help="Folder to save images into.")] = Path("samples"),
    per_class: Annotated[int, typer.Option(help="Images per class (real / AI).")] = 6,
    split: Annotated[str, typer.Option(help="OpenFake split to draw from.")] = "test",
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
) -> None:
    """Download a few labelled OpenFake images (CC BY-NC 4.0) to try the app with."""
    from mediaforensics.data.samples import download_samples

    saved = download_samples(out_dir, per_class=per_class, split=split, seed=seed)
    for path in saved:
        console.print(str(path))
    console.print(f"Saved {len(saved)} images to [bold]{out_dir}[/]")


@data_app.command("edits")
def data_edits(
    pairs: Annotated[int, typer.Option(help="Total real/edited pairs to hold.")] = 3000,
    out_dir: Annotated[
        Path | None, typer.Option(help="Folder (default: $MF_DATA_DIR/edits/picobanana).")
    ] = None,
    human_share: Annotated[float, typer.Option(help="Share of edits of people.")] = 0.35,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 7,
    workers: Annotated[int, typer.Option(help="Parallel downloads.")] = 6,
    verbose: bool = False,
) -> None:
    """Download real photos and their Nano-Banana edits (Pico-Banana-400K, CC BY-NC-ND)."""
    from mediaforensics.config import Settings
    from mediaforensics.data.picobanana import download_edit_pairs

    _setup_logging(verbose)
    target = out_dir or Settings.from_env().data_dir / "edits" / "picobanana"
    total = download_edit_pairs(
        target, pairs=pairs, human_share=human_share, seed=seed, workers=workers
    )
    console.print(f"{total} pairs in [bold]{target}[/]")


@data_app.command("raw")
def data_raw(
    split: Annotated[str, typer.Option(help="OpenFake split.")] = "train",
    per_class: Annotated[int, typer.Option(help="Images per class (real / AI).")] = 2000,
    out_dir: Annotated[
        Path | None, typer.Option(help="Folder (default: $MF_DATA_DIR/raw/openfake-<split>).")
    ] = None,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 21,
    verbose: bool = False,
) -> None:
    """Save original OpenFake image files for native-resolution patch features."""
    from mediaforensics.config import Settings
    from mediaforensics.data.samples import download_raw

    _setup_logging(verbose)
    target = out_dir or Settings.from_env().data_dir / "raw" / f"openfake-{split}"
    counts = download_raw(target, per_class=per_class, split=split, seed=seed)
    console.print(f"{counts} in [bold]{target}[/]")


@data_app.command("portraits")
def data_portraits(
    photos: Annotated[int, typer.Option(help="Total photos to hold.")] = 4000,
    out_dir: Annotated[
        Path | None, typer.Option(help="Folder (default: $MF_DATA_DIR/portraits/openimages).")
    ] = None,
    min_area: Annotated[
        float, typer.Option(help="Smallest share of the frame the largest face must cover.")
    ] = 0.05,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 11,
    workers: Annotated[int, typer.Option(help="Parallel downloads.")] = 16,
    verbose: bool = False,
) -> None:
    """Download real close-up photos of people (Open Images V7, CC BY 2.0)."""
    from mediaforensics.config import Settings
    from mediaforensics.data.portraits import download_portraits

    _setup_logging(verbose)
    target = out_dir or Settings.from_env().data_dir / "portraits" / "openimages"
    total = download_portraits(target, photos=photos, min_area=min_area, seed=seed, workers=workers)
    console.print(f"{total} photos in [bold]{target}[/]")


@data_app.command("portrait-features")
def data_portrait_features(
    out_dir: Annotated[
        Path | None, typer.Option(help="Feature cache (default: $MF_DATA_DIR/features).")
    ] = None,
    workers: Annotated[int, typer.Option(help="Threads decoding images.")] = 6,
    runtime: Annotated[str, typer.Option(help="auto, torch or openvino.")] = "auto",
    verbose: bool = False,
) -> None:
    """Cache content-detector features for the portrait photos (whole and face crop).

    The held-out test photos measure how often real close-ups are flagged.
    """
    from mediaforensics.config import Settings
    from mediaforensics.detectors.backbone import ClipBackbone
    from mediaforensics.training.portraits import extract_portrait_features

    _setup_logging(verbose)
    settings = Settings.from_env()
    backbone = ClipBackbone(
        device=settings.device, num_threads=settings.num_threads, runtime=runtime
    )
    counts = extract_portrait_features(
        settings.data_dir,
        out_dir or settings.data_dir / "features",
        backbone,
        max_crops=settings.max_crops,
        prep_workers=workers,
    )
    console.print(f"Portrait features per split: {counts}")


@data_app.command("edit-features")
def data_edit_features(
    out_dir: Annotated[
        Path | None, typer.Option(help="Feature folder (default: $MF_DATA_DIR/edit-features).")
    ] = None,
    max_side: Annotated[int, typer.Option(help="Cap on the long side before patching.")] = 1536,
    max_per_side: Annotated[int, typer.Option(help="Most patches per row/column.")] = 3,
    workers: Annotated[int, typer.Option(help="Threads decoding images.")] = 6,
    runtime: Annotated[str, typer.Option(help="auto, torch or openvino.")] = "auto",
    verbose: bool = False,
) -> None:
    """Cut native-resolution patches from edit pairs and raw OpenFake files; cache features."""
    from mediaforensics.config import Settings
    from mediaforensics.detectors.backbone import ClipBackbone
    from mediaforensics.training.patches import extract_patch_features

    _setup_logging(verbose)
    settings = Settings.from_env()
    backbone = ClipBackbone(
        device=settings.device, num_threads=settings.num_threads, runtime=runtime
    )
    extract_patch_features(
        settings.data_dir,
        out_dir or settings.data_dir / "edit-features",
        backbone,
        max_side=max_side,
        max_per_side=max_per_side,
        workers=workers,
    )


@app.command("train-edit")
def train_edit(
    features_dir: Annotated[
        Path | None, typer.Option(help="Patch features (default: $MF_DATA_DIR/edit-features).")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Where to write the edit probe.")] = None,
    version: Annotated[str, typer.Option(help="Model version string.")] = "1.0.0",
    include_generated: Annotated[
        bool, typer.Option(help="Also train on fully generated images (not recommended).")
    ] = False,
) -> None:
    """Fit the pixel-level edit detector on cached patch features."""
    from mediaforensics.config import DEFAULT_EDIT_WEIGHTS_DIR, Settings
    from mediaforensics.training.train_edit import train_edit_probe

    _setup_logging(False)
    settings = Settings.from_env()
    probe = train_edit_probe(
        features_dir or settings.data_dir / "edit-features",
        out or DEFAULT_EDIT_WEIGHTS_DIR,
        version=version,
        include_generated=include_generated,
    )
    console.print_json(json.dumps(probe.config.validation_metrics))


@app.command("evaluate-edit")
def evaluate_edit(
    features_dir: Annotated[
        Path | None, typer.Option(help="Patch features (default: $MF_DATA_DIR/edit-features).")
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="Where to write metrics and plots.")] = Path(
        "docs/evaluation/edits"
    ),
    with_content: Annotated[
        bool, typer.Option(help="Also run the content detector to simulate verdicts.")
    ] = True,
    readme: Annotated[Path, typer.Option(help="README with an EDIT-RESULTS block.")] = Path(
        "README.md"
    ),
    model_card: Annotated[Path, typer.Option(help="Model card with an EDIT-CARD block.")] = Path(
        "docs/MODEL_CARD.md"
    ),
) -> None:
    """Score the bundled edit detector on held-out pairs and outside images."""
    from mediaforensics.config import Settings
    from mediaforensics.training.evaluate import inject_between_markers
    from mediaforensics.training.evaluate_edit import evaluate_edit_detector, headline_markdown

    _setup_logging(False)
    settings = Settings.from_env()
    summary = evaluate_edit_detector(
        features_dir or settings.data_dir / "edit-features",
        settings.edit_weights_dir,
        out_dir,
        data_dir=settings.data_dir,
        with_content=with_content,
    )
    for path, marker in ((readme, "EDIT-RESULTS"), (model_card, "EDIT-CARD")):
        try:
            prefix = out_dir.resolve().relative_to(path.resolve().parent).as_posix() + "/"
        except ValueError:
            prefix = out_dir.as_posix() + "/"
        if inject_between_markers(path, marker, headline_markdown(summary, prefix)):
            console.print(f"Updated edit results in [bold]{path}[/]")
    console.print_json(json.dumps(summary["sets"]))


@app.command()
def train(
    features_dir: Annotated[
        Path | None, typer.Option(help="Feature cache (default: $MF_DATA_DIR/features).")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Where to write the probe.")] = None,
    version: Annotated[str, typer.Option(help="Model version string.")] = "1.1.0",
    portraits: Annotated[
        bool,
        typer.Option(
            help="Also train on the real portrait photos (`data portrait-features`); an "
            "experiment, see the model card."
        ),
    ] = False,
    balance_sources: Annotated[
        bool,
        typer.Option(help="Weight each generator / real source by 1/sqrt(count)."),
    ] = True,
    pool_validation: Annotated[
        bool,
        typer.Option(
            help="Also train on the validation split, calibrating on cross-fitted scores."
        ),
    ] = True,
) -> None:
    """Fit the linear probe on cached features and calibrate it on validation scores.

    ``--no-balance-sources --no-pool-validation --version 1.0.0`` reproduces v1.0.
    """
    from mediaforensics.config import CLIP_PROBE_WEIGHTS_DIR, Settings
    from mediaforensics.training.train import train_probe

    _setup_logging(False)
    settings = Settings.from_env()
    probe = train_probe(
        features_dir or settings.data_dir / "features",
        out or CLIP_PROBE_WEIGHTS_DIR,
        version=version,
        portraits=portraits,
        balance_sources=balance_sources,
        pool_validation=pool_validation,
    )
    console.print_json(json.dumps(probe.config.validation_metrics))


@app.command()
def evaluate(
    features_dir: Annotated[
        Path | None, typer.Option(help="Feature cache (default: $MF_DATA_DIR/features).")
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="Where to write metrics and plots.")] = Path(
        "docs/evaluation"
    ),
    readme: Annotated[
        Path, typer.Option(help="Update the RESULTS block of this README (if present).")
    ] = Path("README.md"),
    model_card: Annotated[
        Path, typer.Option(help="Update the CARD block of this model card (if present).")
    ] = Path("docs/MODEL_CARD.md"),
) -> None:
    """Score the bundled probe on every cached split and write a report."""
    from mediaforensics.config import Settings
    from mediaforensics.training.evaluate import (
        evaluate_all,
        headline_markdown,
        inject_between_markers,
    )

    _setup_logging(False)
    settings = Settings.from_env()
    aucs = evaluate_all(
        features_dir or settings.data_dir / "features", settings.clip_probe_dir, out_dir
    )
    summary = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for path, marker in ((readme, "RESULTS"), (model_card, "CARD")):
        try:
            prefix = out_dir.resolve().relative_to(path.resolve().parent).as_posix() + "/"
        except ValueError:
            prefix = out_dir.as_posix() + "/"
        if inject_between_markers(path, marker, headline_markdown(summary, prefix)):
            console.print(f"Updated results in [bold]{path}[/]")
    console.print_json(json.dumps(aucs))


def _add_media_commands() -> None:
    """``mediaforensics video ...``, ``mediaforensics audio ...`` when those packages exist."""
    from mediaforensics import plugins

    for media in plugins.MEDIA_PACKAGES:
        module = plugins.load_media_module(media, "cli")
        if module is not None:
            app.add_typer(module.app, name=media)


_add_media_commands()


if __name__ == "__main__":  # pragma: no cover
    app()
