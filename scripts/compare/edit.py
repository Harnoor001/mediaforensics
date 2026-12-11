"""Edit head-to-head: the Ips-Hsk MagicBrush ResNet against the whole mediaforensics image pipeline.

Ips-Hsk trained ResNet-18 and ResNet-101 classifiers of "AI-edited vs original photo" on MagicBrush
(DALL-E 2 local edits). This script decides whether one of them adds anything over mediaforensics.

1. Pick the ResNet: whichever of ``magicbrush-resnet18`` / ``magicbrush-resnet101`` has the higher
   mean AUC over CocoGlide, OpenSDI SD1.5 and OpenSDI Flux.1, read from each run's ``results.json``
   (the source of Ips-Hsk ``RESULTS.md``, "Trained on MagicBrush: Image AUC").
2. Score both systems on the same stored images, ``D:/deepfake-data/prepared/<set>/images.npy``
   (uint8, 512 x 512 RGB: shorter side resized to 512 and centre-cropped by
   ``Ips-Hsk/src/prepare_edits.py``). MagicBrush uses ``split == "test"`` only; the other sets are
   used whole, as in Ips-Hsk.

   * ResNet: as ``Ips-Hsk/src/data.py::edit_eval_transform`` scores it: the whole 512 px image, no
     resize, scaled to [0, 1] with ImageNet mean/std; score = sigmoid(logit). The network is
     ``mediaforensics.faceswap.scorer.build_network`` (Ips-Hsk ``ResNetDetector``), no ImageNet
     download. The MagicBrush test AUC must reproduce ``results.json`` within ``REPRO_TOL``.
   * Pipeline: each image is encoded to PNG and passed to ``Analyzer.analyze`` with models on (face
     swap off). Score = max(content P(AI), edit P(edited)).
3. Decide: the ResNet is ported only if its AUC is higher than the pipeline's on at least
   ``WINS_NEEDED`` of the four sets.

Images are reported by kind where ``meta.csv`` tells: OpenSDI keys start with ``entire/`` (fully
generated) or ``partial/`` (local edit). Labels: original photo = 0.

Scores are cached one line per image in JSON-lines files, so an interrupted run resumes.

Usage::

    PYTHONPATH=src python scripts/compare/edit.py --score resnet     # score uncached images, report
    PYTHONPATH=src python scripts/compare/edit.py --score pipeline
    PYTHONPATH=src python scripts/compare/edit.py                    # report from the caches only
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IPS_HSK = Path.home() / "OneDrive/Desktop/Ips-Hsk"
RUN_DIRS = {
    "resnet18": "runs/magicbrush-resnet18",
    "resnet101": "runs_gpu/20261209-161520_colab-t4_r101/runs/magicbrush-resnet101",
}
DATA = Path("D:/deepfake-data")
CACHE_DIR = DATA / "features/merge"
OUT_DIR = ROOT / "docs/evaluation/merge"
LOG = ROOT / "logs/edit-scoring.log"

# Set name -> (label in Ips-Hsk results.json, shown name, rows used)
SETS = {
    "magicbrush": ("magicbrush (test 20%)", "MagicBrush (DALL-E 2 edits), test 20%", "test"),
    "cocoglide": ("cocoglide (unseen)", "CocoGlide (GLIDE inpainting)", "all"),
    "opensdi_sd15": ("opensdi_sd15 (unseen)", "OpenSDI SD1.5", "all"),
    "opensdi_flux": ("opensdi_flux (unseen)", "OpenSDI Flux.1", "all"),
}
UNSEEN = ("cocoglide", "opensdi_sd15", "opensdi_flux")
WINS_NEEDED = 2
REPRO_TOL = 0.005
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BATCH = 8
BOOTSTRAP = 2000
SEED = 0

# What the fakes of each set are, where meta.csv does not say it per row.
FAKE_KIND = {
    "magicbrush": "edited",  # DALL-E 2 text-guided local edit of the original photo
    "cocoglide": "edited",  # GLIDE inpainting of a masked region of a COCO photo
}

log = logging.getLogger("edit")


# ---------------------------------------------------------------- inputs
def read_meta(data: Path, name: str) -> list[dict[str, str]]:
    with (data / "prepared" / name / "meta.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def set_rows(meta: list[dict[str, str]], split: str) -> list[int]:
    return [i for i, r in enumerate(meta) if split == "all" or r["split"] == split]


def kind(name: str, row: dict[str, str]) -> str:
    """original / edited / generated / unmarked (a fake whose kind meta.csv does not give)."""
    if row["label"] == "0":
        return "original"
    key = row["video"]
    if key.startswith("entire/"):
        return "generated"
    if key.startswith("partial/"):
        return "edited"
    return FAKE_KIND.get(name, "unmarked")


def native_results(ips_hsk: Path) -> dict[str, dict[str, Any]]:
    """Per arch: Ips-Hsk's own AUC/EER per set (results.json) and the mean over the unseen sets."""
    out: dict[str, dict[str, Any]] = {}
    for arch, run in RUN_DIRS.items():
        res = json.loads((ips_hsk / run / "results.json").read_text("utf-8"))["datasets"]
        per = {
            name: {
                "auc": res[key]["frame_auc"],
                "eer": res[key]["frame_eer"],
                "n": res[key]["n_frames"],
            }
            for name, (key, _, _) in SETS.items()
        }
        out[arch] = {
            "run": f"Ips-Hsk/{run}",
            "sets": per,
            "mean_unseen_auc": float(np.mean([per[s]["auc"] for s in UNSEEN])),
        }
    return out


def pick_arch(native: dict[str, dict[str, Any]]) -> str:
    return max(native, key=lambda a: native[a]["mean_unseen_auc"])


# ---------------------------------------------------------------- caches
def cache_path(cache_dir: Path, system: str) -> Path:
    return cache_dir / f"edit_{system}.jsonl"


def read_cache(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["set"], int(r["row"]))] = r
    return rows


def todo(
    data: Path, cache: dict[tuple[str, int], dict[str, Any]], limit: int
) -> list[tuple[str, int]]:
    jobs = [
        (name, i)
        for name, (_, _, split) in SETS.items()
        for i in set_rows(read_meta(data, name), split)
        if (name, i) not in cache
    ]
    return jobs[:limit] if limit else jobs


def progress(done: int, total: int, t0: float, what: str) -> None:
    rate = done / max(time.time() - t0, 1e-9)
    log.info(
        "%s: %d/%d (%.2f img/s, %.0f min left)",
        what,
        done,
        total,
        rate,
        (total - done) / max(rate, 1e-9) / 60,
    )


# ---------------------------------------------------------------- scoring
def load_resnet(ips_hsk: Path, arch: str) -> Any:
    import torch

    from mediaforensics.faceswap.scorer import build_network

    net = build_network(arch)
    state = torch.load(ips_hsk / RUN_DIRS[arch] / "model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def resnet_p(net: Any, imgs: np.ndarray) -> list[float]:
    """data.py::edit_eval_transform (whole image, ImageNet mean/std) + sigmoid."""
    import torch

    x = (imgs.astype(np.float32) / 255.0 - MEAN) / STD
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    with torch.inference_mode():
        return [float(p) for p in torch.sigmoid(net(t)).double().tolist()]


def score_resnet(args: argparse.Namespace, arch: str) -> None:
    path = cache_path(args.cache_dir, f"resnet_{arch}")
    jobs = todo(args.data, read_cache(path), args.limit)
    log.info("resnet %s: %d images to score", arch, len(jobs))
    if not jobs:
        return
    net = load_resnet(args.ips_hsk, arch)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    arrays: dict[str, np.ndarray] = {}
    with path.open("a", encoding="utf-8") as f:
        for k in range(0, len(jobs), BATCH):
            batch = jobs[k : k + BATCH]
            for name, _ in batch:
                if name not in arrays:
                    arrays[name] = np.load(
                        args.data / "prepared" / name / "images.npy", mmap_mode="r"
                    )
            # one batch may straddle two sets: score per set
            for name in dict.fromkeys(n for n, _ in batch):
                idx = [i for n, i in batch if n == name]
                ps = resnet_p(net, np.stack([np.asarray(arrays[name][i]) for i in idx]))
                for i, p in zip(idx, ps, strict=True):
                    f.write(json.dumps({"set": name, "row": i, "p": p}) + "\n")
            f.flush()
            done += len(batch)
            if (k // BATCH) % 25 == 0 or done == len(jobs):
                progress(done, len(jobs), t0, f"resnet {arch}")


def score_pipeline(args: argparse.Namespace) -> None:
    path = cache_path(args.cache_dir, "pipeline")
    jobs = todo(args.data, read_cache(path), args.limit)
    log.info("pipeline: %d images to score", len(jobs))
    if not jobs:
        return
    # Face swap is irrelevant here and slow: point it at an empty folder.
    empty = args.cache_dir / "empty-faceswap"
    empty.mkdir(parents=True, exist_ok=True)
    os.environ["MF_FACESWAP_WEIGHTS_DIR"] = str(empty)
    from mediaforensics.analyzer import Analyzer
    from mediaforensics.config import Settings

    analyzer = Analyzer.from_settings(Settings.from_env(), load_model=True)
    if analyzer.edit_detector is None:
        raise SystemExit("the edit detector did not load: the pipeline comparison needs it")
    t0, done = time.time(), 0
    arrays: dict[str, np.ndarray] = {}
    with path.open("a", encoding="utf-8") as f:
        for name, i in jobs:
            if name not in arrays:
                arrays[name] = np.load(args.data / "prepared" / name / "images.npy", mmap_mode="r")
            buf = io.BytesIO()
            Image.fromarray(np.asarray(arrays[name][i])).save(buf, "PNG")
            r = analyzer.analyze(buf.getvalue(), f"{name}_{i}.png")
            if r.model is None or r.edit_model is None:
                raise SystemExit(f"{name}/{i}: a model score is missing")
            rec = {
                "set": name,
                "row": i,
                "p_content": r.model.probability_ai,
                "p_edit": r.edit_model.probability_ai,
                "verdict": str(r.verdict.value),
                "runtime": r.model.runtime,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            if done % 100 == 0 or done == len(jobs):
                progress(done, len(jobs), t0, "pipeline")


# ---------------------------------------------------------------- metrics
def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def eer(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def delta_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """95% paired bootstrap interval of AUC(a) - AUC(b), resampling within each class."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(BOOTSTRAP):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(auc(y[idx], a[idx]) - auc(y[idx], b[idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def block(y: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(y), "n_fake": int(y.sum()), "n_real": int((1 - y).sum())}
    if out["n_fake"] == 0 or out["n_real"] == 0:
        out["note"] = "one class only: no AUC"
        return out
    for k, s in scores.items():
        out[k] = {"auc": auc(y, s), "eer": eer(y, s)}
    lo, hi = delta_ci(y, scores["resnet"], scores["pipeline"])
    out["delta_auc"] = out["resnet"]["auc"] - out["pipeline"]["auc"]
    out["delta_ci95"] = [lo, hi]
    return out


def evaluate(
    data: Path,
    resnet: dict[tuple[str, int], dict[str, Any]],
    pipe: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (_, shown, split) in SETS.items():
        meta = read_meta(data, name)
        rows = set_rows(meta, split)
        have = [i for i in rows if (name, i) in resnet and (name, i) in pipe]
        entry: dict[str, Any] = {
            "shown": shown,
            "rows": split,
            "n_rows": len(rows),
            "n_scored": len(have),
        }
        kinds = [kind(name, meta[i]) for i in have]
        entry["kinds"] = {k: kinds.count(k) for k in sorted(set(kinds))}
        if len(have) < len(rows):
            entry["incomplete"] = True
        if not have:
            out[name] = entry
            continue
        y = np.array([int(meta[i]["label"]) for i in have])
        pc = np.array([pipe[(name, i)]["p_content"] for i in have])
        pe = np.array([pipe[(name, i)]["p_edit"] for i in have])
        scores = {
            "resnet": np.array([resnet[(name, i)]["p"] for i in have]),
            "pipeline": np.maximum(pc, pe),
            "content": pc,
            "edit": pe,
        }
        entry["all"] = block(y, scores)
        k = np.array(kinds)
        for sub in ("edited", "generated", "unmarked"):
            if (k == sub).any():
                m = (k == "original") | (k == sub)
                entry[f"{sub}_only"] = block(y[m], {s: v[m] for s, v in scores.items()})
        out[name] = entry
    return out


def decide(sets: dict[str, Any], arch: str, repro: dict[str, Any]) -> dict[str, Any]:
    wins = [
        n
        for n, e in sets.items()
        if "all" in e
        and "auc" in e["all"].get("resnet", {})
        and e["all"]["resnet"]["auc"] > e["all"]["pipeline"]["auc"]
    ]
    complete = all(not e.get("incomplete") and "all" in e for e in sets.values())
    port = complete and repro.get("ok", False) and len(wins) >= WINS_NEEDED
    return {
        "arch": arch,
        "resnet_wins_on": wins,
        "wins_needed": WINS_NEEDED,
        "complete": complete,
        "port": bool(port),
    }


def reproduction(native: dict[str, Any], sets: dict[str, Any], arch: str) -> dict[str, Any]:
    out: dict[str, Any] = {"tolerance": REPRO_TOL, "sets": {}}
    for name, e in sets.items():
        if "all" in e and "resnet" in e["all"]:
            ref = native[arch]["sets"][name]["auc"]
            got = e["all"]["resnet"]["auc"]
            out["sets"][name] = {"ips_hsk": ref, "here": got, "diff": got - ref}
    mb = out["sets"].get("magicbrush")
    out["ok"] = bool(mb and abs(mb["diff"]) <= REPRO_TOL)
    return out


# ---------------------------------------------------------------- report
def fmt(x: float | None, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def signed(x: float | None) -> str:
    return "–" if x is None else f"{x:+.3f}"


def table_rows(result: dict[str, Any], sub: str) -> list[str]:
    lines = []
    for e in result["sets"].values():
        b = e.get(sub)
        if not b or "resnet" not in b:
            continue
        lo, hi = b["delta_ci95"]
        lines.append(
            f"| {e['shown']} | {b['n_fake']} / {b['n_real']} | {fmt(b['resnet']['auc'])} | "
            f"{fmt(b['pipeline']['auc'])} | {fmt(b['content']['auc'])} | {fmt(b['edit']['auc'])} | "
            f"{signed(b['delta_auc'])} [{signed(lo)}, {signed(hi)}] | {fmt(b['resnet']['eer'])} | "
            f"{fmt(b['pipeline']['eer'])} |"
        )
    return lines


HEAD = (
    "| set | fake / real | ResNet AUC | pipeline AUC | content AUC | edit AUC | "
    "ResNet − pipeline [95% CI] | ResNet EER | pipeline EER |\n"
    "|:--|--:|--:|--:|--:|--:|:--|--:|--:|"
)


def write_markdown(result: dict[str, Any], path: Path) -> None:
    arch = result["decision"]["arch"]
    nat = result["native"]
    d = result["decision"]
    lines = [
        "# Edit head-to-head: Ips-Hsk MagicBrush ResNet vs the mediaforensics image pipeline",
        "",
        "Generated by `scripts/compare/edit.py` from `edit.json`. Do not edit by hand.",
        "",
        "## Decision",
        "",
        (
            f"**{'Ported' if d['port'] else 'Not ported'}.** The {arch} beats the pipeline's AUC "
            "on "
            f"{len(d['resnet_wins_on'])} of {len(result['sets'])} sets "
            f"({', '.join(d['resnet_wins_on']) or 'none'}); the rule needs at least "
            f"{d['wins_needed']}."
        ),
        "",
        "## Which ResNet",
        "",
        "Mean AUC over the three sets Ips-Hsk did not train on, from each run's `results.json` "
        "(the numbers in Ips-Hsk `RESULTS.md`):",
        "",
        "| model | CocoGlide | OpenSDI SD1.5 | OpenSDI Flux.1 | mean | MagicBrush test |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for a, r in nat.items():
        s = r["sets"]
        lines.append(
            f"| {a} | {fmt(s['cocoglide']['auc'])} | {fmt(s['opensdi_sd15']['auc'])} | "
            f"{fmt(s['opensdi_flux']['auc'])} | {fmt(r['mean_unseen_auc'], 4)} | "
            f"{fmt(s['magicbrush']['auc'])} |"
        )
    lines += ["", f"Chosen: **{arch}** (higher mean).", "", "## Reproduction check", ""]
    rp = result["reproduction"]
    lines += [
        f"The {arch} was re-scored here on the stored images (CPU, float32). Ips-Hsk scored it "
        "on a Colab T4 with mixed precision. The MagicBrush test AUC must match within "
        f"{rp['tolerance']}: **{'passed' if rp['ok'] else 'FAILED'}**.",
        "",
        "| set | Ips-Hsk AUC | here | difference |",
        "|:--|--:|--:|--:|",
    ]
    for name, r in rp["sets"].items():
        lines.append(
            f"| {result['sets'][name]['shown']} | {fmt(r['ips_hsk'], 4)} | {fmt(r['here'], 4)} | "
            f"{r['diff']:+.4f} |"
        )
    lines += [
        "",
        "## Results",
        "",
        "Pipeline = max(content P(AI), edit P(edited)) from `Analyzer.analyze` with models on. "
        "The content and edit columns are the two halves of the pipeline on their own. "
        "ResNet = sigmoid of the fine-tuned network on the whole 512 px image. "
        f"95% CI: paired bootstrap ({BOOTSTRAP} resamples within each class).",
        "",
        "### All images of each set",
        "",
        HEAD,
        *table_rows(result, "all"),
    ]
    for sub, title in (
        ("edited_only", "Local edits only (originals vs edited images)"),
        ("generated_only", "Fully generated only (originals vs fully generated images)"),
        ("unmarked_only", "Fakes whose kind meta.csv does not mark (originals vs those fakes)"),
    ):
        rows = table_rows(result, sub)
        if rows:
            lines += ["", f"### {title}", "", HEAD, *rows]
    lines += ["", "### What the fakes are", "", "| set | rows | kinds |", "|:--|:--|:--|"]
    for e in result["sets"].values():
        kinds = ", ".join(f"{k} {v}" for k, v in e["kinds"].items())
        lines.append(
            f"| {e['shown']} | {e['rows']} ({e['n_scored']}/{e['n_rows']} scored) | {kinds} |"
        )
    lines += ["", "## Notes", ""]
    lines += [f"- {n}" for n in result["notes"]]
    lines += ["", "## Sources", ""]
    lines += [f"- {k}: `{v}`" for k, v in result["sources"].items()]
    path.write_text("\n".join(lines) + "\n", "utf-8")


NOTES = [
    "Same pixels for both systems: the stored 512 x 512 arrays in `prepared/<set>/images.npy` "
    "(shorter side resized to 512 with bicubic, centre crop; MagicBrush edits first resized to "
    "their original's size). The pipeline therefore also sees a downsized, cropped image, not "
    "the original file; the original full-resolution files in `D:/deepfake-data/raw` were not "
    "used. Each array is saved as a lossless PNG before `Analyzer.analyze`.",
    "Train/test hygiene: the CLIP edit probe trained on Pico-Banana-400K edits (Open Images "
    "photos) and OpenFake real photos; the CLIP content probe trained on OpenFake (LAION/Pexels"
    " reals and 70 generators, including SD 1.5 and Flux.1 variants). Neither trained on "
    "MagicBrush, CocoGlide or OpenSDI images, so no rows are excluded. The content probe has "
    "seen the SD 1.5 and Flux.1 generator families (other images), which favours it on OpenSDI."
    " The ResNet trained on the MagicBrush train split; only the test split (by photo) is used "
    "here.",
    "OpenSDI: every Flux.1 fake in the prepared set has an `entire/` key (fully generated) and "
    "every real one a `partial/.../real` key, so the Flux.1 set has no local edits. The SD1.5 "
    "fakes have plain keys and the raw shard has no masks; they are PNGs at Stable Diffusion "
    "generation sizes (512 x 512, 624 x 416, 680 x 384, ...) while the real photos are ~1024 px"
    " JPEGs, so they look fully generated too, and are reported as 'unmarked'. Only MagicBrush "
    "and CocoGlide hold local edits.",
    "Face-swap scoring was switched off for this run (empty `MF_FACESWAP_WEIGHTS_DIR`); it does"
    " not touch the content or edit scores.",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ips-hsk", type=Path, default=IPS_HSK, help="Ips-Hsk folder")
    ap.add_argument("--data", type=Path, default=DATA, help="deepfake-data root")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument(
        "--score",
        choices=["resnet", "pipeline"],
        action="append",
        default=[],
        help="score uncached images with this system first (repeatable)",
    )
    ap.add_argument("--limit", type=int, default=0, help="score at most this many images (smoke)")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.log, "a", "utf-8")],
    )
    native = native_results(args.ips_hsk)
    arch = pick_arch(native)
    log.info(
        "chosen ResNet: %s (mean unseen AUC %s)",
        arch,
        {a: round(r["mean_unseen_auc"], 4) for a, r in native.items()},
    )
    if "resnet" in args.score:
        score_resnet(args, arch)
    if "pipeline" in args.score:
        score_pipeline(args)

    resnet = read_cache(cache_path(args.cache_dir, f"resnet_{arch}"))
    pipe = read_cache(cache_path(args.cache_dir, "pipeline"))
    sets = evaluate(args.data, resnet, pipe)
    repro = reproduction(native, sets, arch)
    result: dict[str, Any] = {
        "native": native,
        "reproduction": repro,
        "sets": sets,
        "decision": decide(sets, arch, repro),
        "notes": NOTES,
        "sources": {
            "resnet": f"Ips-Hsk/{RUN_DIRS[arch]}/model.pt",
            "images": "D:/deepfake-data/prepared/<set>/{images.npy,meta.csv}",
            "resnet_cache": f"D:/deepfake-data/features/merge/edit_resnet_{arch}.jsonl",
            "pipeline_cache": "D:/deepfake-data/features/merge/edit_pipeline.jsonl",
        },
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "edit.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    write_markdown(result, args.out_dir / "edit.md")
    log.info("decision: %s", json.dumps(result["decision"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
