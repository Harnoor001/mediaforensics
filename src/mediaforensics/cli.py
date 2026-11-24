"""Command-line interface: ``mediaforensics --help``."""

from __future__ import annotations

import json
import logging
from enum import StrEnum
from pathlib import Path

import typer

from mediaforensics import __version__
from mediaforensics.settings import LicensePolicy, get_settings

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Detect AI-generated and manipulated media.",
)


class Policy(StrEnum):
    research = "research"
    commercial = "commercial"


def _policy(policy: Policy) -> LicensePolicy:
    return "commercial" if policy is Policy.commercial else "research"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Log progress.")) -> None:
    _setup_logging(verbose)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def analyze(
    paths: list[Path] = typer.Argument(..., exists=True, dir_okay=False, help="Image files."),
    as_json: bool = typer.Option(False, "--json", help="Print the full JSON report."),
    out: Path | None = typer.Option(None, help="Directory to write one JSON report per file."),
) -> None:
    """Analyse one or more images."""
    from mediaforensics.pipeline import ImageAnalyzer, UnsupportedMediaError

    analyzer = ImageAnalyzer(get_settings())
    failed = False
    for path in paths:
        try:
            report = analyzer.analyze(path.read_bytes(), path.name)
        except UnsupportedMediaError as exc:
            typer.echo(f"{path}: {exc}", err=True)
            failed = True
            continue
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{path.stem}.report.json").write_text(
                report.model_dump_json(indent=2), encoding="utf-8"
            )
        if as_json:
            typer.echo(report.model_dump_json(indent=2))
            continue
        score = "n/a" if report.score is None else f"{report.score:.2f}"
        typer.echo(f"{path.name}: {report.verdict.value} (score {score})")
        typer.echo(f"  {report.summary}")
        for ev in report.evidence:
            typer.echo(f"  - [{ev.layer}/{ev.strength}] {ev.message}")
        for model in report.models:
            if not model.available and model.note:
                typer.echo(f"  ! {model.note}")
    raise typer.Exit(1 if failed else 0)


@app.command("extract-features")
def extract_features_cmd(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    split: str = typer.Option(..., help="Manifest split to embed: train, val or test."),
    out: Path = typer.Option(..., help="Output .npz file."),
    perturb: str = typer.Option("none", help="Degradation, e.g. jpeg:75 or resize:0.5,jpeg:75."),
    batch_size: int = typer.Option(32, min=1),
    device: str | None = typer.Option(None, help="auto, cpu, cuda or mps (default: settings)."),
    crops: int | None = typer.Option(None, help="1 or 5 crops per image (default: settings)."),
    policy: Policy = typer.Option(Policy.research, help="Licence policy to check against."),
) -> None:
    """Embed the images in a manifest with the frozen backbone."""
    from mediaforensics.detectors.clip_image import ClipImageEmbedder
    from mediaforensics.licensing import check_usage, load_registry
    from mediaforensics.training.features import extract_features
    from mediaforensics.training.manifest import read_manifest
    from mediaforensics.training.perturb import parse_perturbation

    settings = get_settings()
    rows = read_manifest(manifest, split)
    registry = load_registry(settings.datasets_registry)
    pairs = {(r.dataset, r.generator or None) for r in rows}
    for warning in check_usage(registry, pairs, _policy(policy)):
        typer.echo(f"licence warning: {warning}", err=True)

    embedder = ClipImageEmbedder(
        settings.clip_model_id, device or settings.device, crops or settings.crops
    )
    features = extract_features(rows, embedder, batch_size, parse_perturbation(perturb), perturb)
    features.save(out)
    typer.echo(
        f"wrote {len(features)} feature rows to {out} ({len(features.meta['skipped'])} skipped)"
    )


@app.command()
def train(
    train_features: Path = typer.Option(..., "--train", exists=True, dir_okay=False),
    val_features: Path = typer.Option(..., "--val", exists=True, dir_okay=False),
    out: Path = typer.Option(Path("models/image_head.npz"), help="Where to save the head."),
    policy: Policy = typer.Option(Policy.research, help="Licence policy recorded in the head."),
) -> None:
    """Train, calibrate and save the linear head."""
    from mediaforensics.licensing import LicenseError
    from mediaforensics.training.features import FeatureSet
    from mediaforensics.training.train import summarise, train_head

    settings = get_settings()
    try:
        head = train_head(
            FeatureSet.load(train_features),
            FeatureSet.load(val_features),
            policy=_policy(policy),
            registry_path=settings.datasets_registry,
        )
    except LicenseError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    path = head.save(out)
    typer.echo(json.dumps(summarise(head), indent=2))
    typer.echo(f"saved head to {path}")


@app.command()
def evaluate(
    features: list[Path] = typer.Argument(..., exists=True, dir_okay=False),
    head_path: Path | None = typer.Option(None, "--head", help="Default: MF_IMAGE_HEAD_PATH."),
    out_dir: Path = typer.Option(Path("reports/eval")),
) -> None:
    """Evaluate a head on one or more held-out feature files."""
    from mediaforensics.detectors.linear_head import LinearHead
    from mediaforensics.training.evaluate import evaluate as run_eval
    from mediaforensics.training.evaluate import write_report
    from mediaforensics.training.features import FeatureSet

    head = LinearHead.load(head_path or get_settings().image_head_path)
    for path in features:
        result = run_eval(head, FeatureSet.load(path))
        _, md_path = write_report(result, out_dir, path.stem)
        overall = result["overall"]
        typer.echo(
            f"{path.name}: AUC {overall.get('auc', float('nan')):.3f}, "
            f"EER {overall.get('eer', float('nan')):.3f}, report {md_path}"
        )


@app.command()
def datasets() -> None:
    """List the licence registry."""
    from mediaforensics.licensing import load_registry

    registry = load_registry(get_settings().datasets_registry)
    for title, entries in (("datasets", registry.datasets), ("generators", registry.generators)):
        typer.echo(f"{title}:")
        for entry in entries.values():
            typer.echo(f"  {entry.name:<22} commercial_use={entry.commercial_use:<8} {entry.terms}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
    workers: int = typer.Option(1, min=1),
) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run(
        "mediaforensics.api.app:create_app", factory=True, host=host, port=port, workers=workers
    )


if __name__ == "__main__":
    app()
