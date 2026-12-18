"""``mediaforensics video ...`` commands (mounted by :mod:`mediaforensics.plugins`)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from mediaforensics.video.data.fetch import LOCK_PAUSE_S

app = typer.Typer(help="Analyse videos, and build, train and evaluate the video detectors.")
data_app = typer.Typer(help="Plan and download the open video datasets.")
faces_app = typer.Typer(help="Face-manipulation probe: extract, train, evaluate.")
app.add_typer(data_app, name="data")
app.add_typer(faces_app, name="faces")
console = Console()


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for name in ("httpx", "httpcore", "huggingface_hub", "filelock", "fsspec"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _video_root() -> Path:
    from mediaforensics.video.config import VideoSettings

    return VideoSettings.from_env().data_dir


@app.command()
def analyze(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Video file.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the full JSON result.")] = False,
    report: Annotated[Path | None, typer.Option(help="Write a PDF report here.")] = None,
    no_model: Annotated[
        bool, typer.Option("--no-model", help="Container forensics only (no neural network).")
    ] = False,
) -> None:
    """Analyse one video file."""
    from mediaforensics.errors import AnalysisError
    from mediaforensics.video.analyzer import VideoAnalyzer
    from mediaforensics.video.config import VideoSettings

    settings = VideoSettings.from_env()
    analyzer = VideoAnalyzer.from_settings(settings, load_model=not no_model)
    try:
        analysis = analyzer.analyze(path.read_bytes(), path.name)
    except AnalysisError as exc:
        console.print(f"[red]{exc.message}[/]")
        raise typer.Exit(code=2) from exc
    result = analysis.result
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
    else:
        f = result.file
        console.print(
            f"[bold]{f.filename}[/]  {f.width}x{f.height}, {f.fps:g} fps, "
            f"{f.duration_s:.1f} s, {f.codec}"
        )
        console.print(f"[bold]{result.verdict_label}[/]  (score {result.score:.1%})")
        console.print(result.summary)
        if result.model:
            console.print(f"Video detector: {result.model.probability_ai:.1%}")
        if result.frame_baseline:
            console.print(
                f"Still-image detector, frame average: "
                f"{result.frame_baseline.probability_ai:.1%} (comparison only)"
            )
        if result.faces:
            for t in result.faces:
                p = t.probability_manipulated
                console.print(
                    f"Face {t.track_id + 1}: {t.frames} frames, ~{t.mean_size_px:.0f}px"
                    + (f", {p:.1%} manipulated" if p is not None else ", not scored")
                    + (
                        f", face swap {t.probability_face_swap:.1%} (info)"
                        if t.probability_face_swap is not None
                        else ""
                    )
                )
        for e in result.evidence:
            console.print(f"  [{e.direction}/{e.strength}] {e.title}")
        console.print(f"[dim]{result.timings_ms.get('total', 0):.0f} ms[/]")
    if report is not None:
        from mediaforensics.video.report import build_video_pdf

        report.write_bytes(build_video_pdf(result, analysis.poster))
        console.print(f"Report written to [bold]{report}[/]")


# ------------------------------------------------------------------- data


@data_app.command("plan")
def data_plan(
    ai_train: int = 70,
    ai_val: int = 20,
    ai_test: int = 60,
    real_train: int = 700,
    real_val: int = 200,
    real_test: int = 300,
    seed: int = 0,
) -> None:
    """Choose AIGVDBench clips (plus external and face sets) and write the manifests."""
    from mediaforensics.video.data.faces import build_face_plan
    from mediaforensics.video.data.fetch import (
        PlanSizes,
        build_external_plan,
        build_plan,
        summarize,
        write_manifest,
    )

    _setup_logging()
    root = _video_root()
    sizes = PlanSizes(ai_train, ai_val, ai_test, real_train, real_val, real_test)
    recs = build_plan(root / "index", sizes, seed)
    write_manifest(recs, root / "manifest.jsonl")
    console.print_json(json.dumps(summarize(recs)))
    write_manifest(build_external_plan(root / "index", seed=seed), root / "manifest_external.jsonl")
    write_manifest(build_face_plan(seed=seed), root / "manifest_faces.jsonl")
    console.print(f"Manifests written to [bold]{root}[/]")


@data_app.command("fetch")
def data_fetch(
    which: Annotated[str, typer.Option(help="main, external or faces.")] = "main",
    workers: int = 8,
) -> None:
    """Download planned clips (resumable; >1 GB jobs take the shared heavy-job lock)."""
    from mediaforensics.video.data.fetch import download, download_hub_files, read_manifest

    _setup_logging()
    root = _video_root()
    if which == "main":
        recs = read_manifest(root / "manifest.jsonl")
        from mediaforensics.video.data.sources import stable_unit

        # Split by split, in a shuffled order, so a partial download is balanced.
        order = {"val": 0, "train": 1, "test": 2}
        recs.sort(key=lambda r: (order.get(r.split, 3), stable_unit(f"fetch:{r.clip_id}")))
        n = download(recs, root / "raw", root / "index", workers=workers)
    elif which == "external":
        recs = read_manifest(root / "manifest_external.jsonl")
        n = download_hub_files([r for r in recs if r.source.startswith("nfi-")], root / "raw")
        n += download(
            [r for r in recs if r.source.startswith("ext-")],
            root / "raw",
            root / "index",
            workers=workers,
            lock=False,
        )
    elif which == "faces":
        n = download_hub_files(
            read_manifest(root / "manifest_faces.jsonl"), root / "raw", workers=workers
        )
    else:
        raise typer.BadParameter("which must be main, external or faces")
    console.print(f"Fetched {n} clips.")


@data_app.command("status")
def data_status() -> None:
    """How many planned clips are on disk."""
    from collections import Counter

    from mediaforensics.video.data.fetch import read_manifest

    root = _video_root()
    for name in ("manifest.jsonl", "manifest_external.jsonl", "manifest_faces.jsonl"):
        path = root / name
        if not path.is_file():
            continue
        recs = read_manifest(path)
        have = Counter(r.split for r in recs if (root / "raw" / r.path).is_file())
        total = Counter(r.split for r in recs)
        console.print(
            f"[bold]{name}[/]: " + ", ".join(f"{s} {have[s]}/{total[s]}" for s in sorted(total))
        )


# ------------------------------------------------------------- features


def _backbone(runtime: str) -> object:
    from mediaforensics.detectors.backbone import ClipBackbone

    return ClipBackbone(runtime=runtime)


@app.command()
def extract(
    view: Annotated[
        str, typer.Option(help="clean, train, social, matched, parity, q_clean or q_heavy.")
    ] = "clean",
    splits: Annotated[str, typer.Option(help="Comma-separated splits.")] = "val,test,external",
    clips: Annotated[
        str, typer.Option(help="main (AIGVDBench + external) or faces (face sets, own folder).")
    ] = "main",
    real_only: Annotated[
        bool, typer.Option(help="Only real clips (for the matched view).")
    ] = False,
    minutes: Annotated[float, typer.Option(help="Time budget per locked chunk.")] = 40.0,
    until_done: Annotated[bool, typer.Option(help="Repeat chunks until nothing is left.")] = False,
    runtime: str = "auto",
    limit: int | None = None,
) -> None:
    """Cache per-frame CLIP features for planned clips (inside the heavy-job lock)."""
    from mediaforensics import plugins
    from mediaforensics.video.training.extract import ExtractConfig, run_extraction

    _setup_logging()
    root = _video_root()
    if clips == "faces":
        manifests, out_dir = [root / "manifest_faces.jsonl"], root / "features_facesets"
    else:
        names = ("manifest.jsonl", "manifest_external.jsonl", "manifest_ugc.jsonl")
        manifests = [root / n for n in names if (root / n).is_file()]
        out_dir = root / "features"
    cfg = ExtractConfig(
        manifests=manifests,
        raw_dir=root / "raw",
        out_dir=out_dir,
        labels=(0,) if real_only else (0, 1),
        view=view,  # type: ignore[arg-type]
        splits=tuple(s.strip() for s in splits.split(",")),
        max_minutes=minutes,
        limit=limit,
    )
    while True:
        with plugins.heavy_job_lock():
            stats = run_extraction(cfg, _backbone(runtime))
        console.print_json(json.dumps(stats))
        if not until_done or stats["extracted"] == 0 or stats["remaining"] == 0:
            break
        time.sleep(LOCK_PAUSE_S)  # let other jobs waiting on the lock take a turn


@app.command()
def train(
    out_dir: Annotated[Path | None, typer.Option(help="Weights folder.")] = None,
    version: str = "1.0.0",
    extra_real_view: Annotated[
        list[str] | None,
        typer.Option(help="Add this view's real train/val clips (e.g. matched). Repeatable."),
    ] = None,
    crossfit: Annotated[
        bool,
        typer.Option(help="v1.2 protocol: parity view, grouped out-of-fold selection/calibration."),
    ] = False,
    train_view: Annotated[
        str, typer.Option(help="Crossfit only: training view(s), e.g. parity or train+parity.")
    ] = "parity",
) -> None:
    """Train the video probe on cached features (seen families only)."""
    from mediaforensics.video.config import DEFAULT_VIDEO_WEIGHTS
    from mediaforensics.video.training.train import train_video_probe, train_video_probe_crossfit

    _setup_logging()
    root = _video_root()
    if crossfit:
        probe = train_video_probe_crossfit(
            root / "features",
            out_dir or DEFAULT_VIDEO_WEIGHTS,
            version=version,
            train_view=train_view,
        )
        console.print_json(json.dumps(probe.config.validation_metrics))
        return
    probe = train_video_probe(
        root / "features",
        out_dir or DEFAULT_VIDEO_WEIGHTS,
        version=version,
        ablation_path=root / "features" / "block_ablation.json",
        extra_real_views=tuple(extra_real_view or ()),
    )
    console.print_json(json.dumps(probe.config.validation_metrics))


@app.command()
def evaluate(
    out_dir: Annotated[Path, typer.Option(help="Where to write metrics.")] = Path(
        "docs/evaluation/video"
    ),
    weights_dir: Annotated[Path | None, typer.Option(help="Video probe weights.")] = None,
) -> None:
    """Score the video probe on held-out families, external sets and re-encodes."""
    from mediaforensics.config import Settings
    from mediaforensics.video.config import DEFAULT_VIDEO_WEIGHTS
    from mediaforensics.video.training.evaluate import evaluate_video

    _setup_logging()
    summary = evaluate_video(
        _video_root() / "features",
        weights_dir or DEFAULT_VIDEO_WEIGHTS,
        Settings.from_env().clip_probe_dir,
        out_dir,
    )
    console.print((out_dir / "summary.md").read_text(encoding="utf-8"))
    console.print(f"Full metrics: {out_dir / 'metrics.json'} ({len(summary)} sections)")


@app.command("frames-for-image")
def frames_for_image(
    out_dir: Annotated[
        Path | None, typer.Option(help="Default $MF_DATA_DIR/video/frames_for_image.")
    ] = None,
) -> None:
    """Export augmented video-frame features for the image detector's training."""
    from mediaforensics.video.training.frames_for_image import export_frames_for_image

    root = _video_root()
    stats = export_frames_for_image(root / "features", out_dir or root / "frames_for_image")
    console.print_json(json.dumps(stats))


# ------------------------------------------------------------------ faces


@faces_app.command("extract")
def faces_extract(
    view: Annotated[str, typer.Option(help="clean or train.")] = "clean",
    splits: Annotated[str, typer.Option(help="Comma-separated splits.")] = "val,test",
    wild: Annotated[
        bool,
        typer.Option(help="Also take faces from AIGVDBench real test clips and NFI portraits."),
    ] = False,
    aigvd_real: Annotated[
        str,
        typer.Option(help="Also take faces from AIGVDBench real clips of these splits, this view."),
    ] = "",
    minutes: float = 40.0,
    runtime: str = "auto",
    limit: int | None = None,
) -> None:
    """Cache aligned face-crop features (inside the heavy-job lock)."""
    from mediaforensics import plugins
    from mediaforensics.video.faces import FaceDetector
    from mediaforensics.video.training.faces import FaceExtractConfig, run_face_extraction

    _setup_logging()
    root = _video_root()
    jobs = [
        FaceExtractConfig(
            manifests=[root / "manifest_faces.jsonl"],
            raw_dir=root / "raw",
            out_dir=root / "face_features",
            view=view,
            splits=tuple(s.strip() for s in splits.split(",")),
            max_minutes=minutes,
            limit=limit,
        )
    ]
    if aigvd_real:
        jobs.append(
            FaceExtractConfig(
                manifests=[root / "manifest.jsonl"],
                raw_dir=root / "raw",
                out_dir=root / "face_features",
                view=view,
                splits=tuple(s.strip() for s in aigvd_real.split(",")),
                labels=(0,),
                max_minutes=minutes,
                limit=limit,
            )
        )
    if wild and view == "clean":
        jobs.append(
            FaceExtractConfig(
                manifests=[root / "manifest.jsonl"],
                raw_dir=root / "raw",
                out_dir=root / "face_features",
                view="clean",
                splits=("test",),
                labels=(0,),
                max_minutes=minutes,
                limit=limit,
            )
        )
        jobs.append(
            FaceExtractConfig(
                manifests=[root / "manifest_external.jsonl"],
                raw_dir=root / "raw",
                out_dir=root / "face_features",
                view="clean",
                splits=("external",),
                sources=tuple(
                    f"nfi-{k}"
                    for k in (
                        "klingai_syn",
                        "luma_syn",
                        "pika_syn",
                        "pixverse_syn",
                        "runway_syn",
                        "sora_syn",
                    )
                ),
                max_minutes=minutes,
                limit=limit,
            )
        )
    with plugins.heavy_job_lock():
        backbone = _backbone(runtime)
        detector = FaceDetector()
        for cfg in jobs:
            console.print_json(json.dumps(run_face_extraction(cfg, backbone, detector)))


@faces_app.command("train")
def faces_train(
    out_dir: Annotated[Path | None, typer.Option(help="Weights folder.")] = None,
    version: str = "1.0.0",
    wild_real: Annotated[
        bool, typer.Option(help="Add faces from AIGVDBench real train/val clips as real.")
    ] = False,
) -> None:
    """Train the face-manipulation probe."""
    from mediaforensics.video.config import DEFAULT_FACE_WEIGHTS
    from mediaforensics.video.training.faces import train_face_probe

    _setup_logging()
    probe = train_face_probe(
        _video_root() / "face_features",
        out_dir or DEFAULT_FACE_WEIGHTS,
        version,
        wild_real=wild_real,
    )
    console.print_json(json.dumps(probe.config.validation_metrics))


@faces_app.command("evaluate")
def faces_evaluate(
    out_dir: Annotated[Path, typer.Option(help="Where to write metrics.")] = Path(
        "docs/evaluation/video"
    ),
    weights_dir: Annotated[Path | None, typer.Option(help="Face probe weights.")] = None,
) -> None:
    """Score the face probe on unseen identities, unseen methods and in-the-wild faces."""
    from mediaforensics.video.config import DEFAULT_FACE_WEIGHTS
    from mediaforensics.video.training.faces import evaluate_face_probe

    out = evaluate_face_probe(
        _video_root() / "face_features", weights_dir or DEFAULT_FACE_WEIGHTS, out_dir
    )
    console.print_json(json.dumps(out))
