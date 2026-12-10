"""Face-swap crop check: do the Ips-Hsk ResNet-101 face-swap models survive YuNet face crops?

Ips-Hsk trained two ResNet-101 face-swap detectors (one on Celeb-DF-v1, one on FF++ c23) on
DeepfakeBench's pre-made face crops. mediaforensics finds faces with YuNet instead. This script
re-crops faces the mediaforensics way and checks how much video AUC is lost, then picks which
model (if either) Task 7 ports.

Crop (both tests): the largest YuNet face per frame, a square box ``max(w, h) * (1 + 0.3)``
around its centre, clipped to the frame and resized to 224 px; the same arithmetic as
``Ips-Hsk/src/predict.py::face_crops``, with YuNet in place of the Haar cascade. Pixels are
normalised as ``Ips-Hsk/src/data.py::eval_transform`` (scale to [0, 1], ImageNet mean/std).
Frame score = sigmoid(logit) = P(fake); video score = mean over the frames with a face.

1. Native AUCs: video AUC per dataset for both models, read from each run's ``results.json``.
2. Real test (FF++): the unique ``video`` ids of ``split == "test"`` in the Ips-Hsk ``ffpp_large``
   meta.csv, looked up in the raw FF++ c23 copy (``videos/{train,test}/<method>.zip``; that copy has
   its own split, so both folders are searched). Each video is opened with the mediaforensics
   pipeline (``load_video``, ``sample_times(duration, 8)``, ``decode_frames`` at 1024 px, YuNet).
   The stored native crops of the same videos are scored too, as a same-videos control.
3. Stand-in (Celeb-DF-v1, DFDC-Preview): YuNet is run on the stored DeepfakeBench crops and the
   face is re-cropped the same way. Sets follow Ips-Hsk RESULTS.md: Celeb-DF-v1 is the test 20%
   for the Celeb-DF model ("own") and the whole set for the FF++ model ("unseen"); DFDC-Preview is
   the whole set for both. Reported as "stand-in, does not decide".
4. Decision: the model with the higher mean native video AUC over the datasets it did not train on
   (every "(unseen)" entry of its results.json) is picked. ``chosen`` = that model if its FF++
   YuNet AUC >= its native FF++ AUC - 0.03, otherwise ``null`` (do not port).

Scores are cached per (set, crop, video) in a JSON-lines file, so an interrupted run resumes.

Usage::

    PYTHONPATH=src python scripts/compare/faceswap.py --score   # score missing videos, then report
    PYTHONPATH=src python scripts/compare/faceswap.py           # report from the cache only
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IPS_HSK = Path.home() / "OneDrive/Desktop/Ips-Hsk"
RUNS = "runs_gpu/20261209-161520_colab-t4_r101/runs"
MODELS = ("celebdf_v1-resnet101", "ffpp_large-resnet101")
DATA = Path("D:/deepfake-data")
FFPP_RAW = "raw/KoreaPeter/faceforensics-c23"
CACHE = DATA / "features/merge/faceswap_scores.jsonl"
OUT_DIR = ROOT / "docs/evaluation/merge"
LOG = ROOT / "logs/faceswap-scoring.log"

MARGIN = 0.3
SIZE = 224
N_FRAMES = 8
DECODE_MAX_SIDE = 1024  # mediaforensics VideoSettings.decode_max_side
AUC_DROP = 0.03
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BOOTSTRAP = 2000
SEED = 0

# Dataset names as they appear in results.json, and how they are shown.
SET_NAMES = {
    "ffpp_large": "FF++ c23",
    "celebdf_v1": "Celeb-DF-v1",
    "dfdcp": "DFDC-Preview",
    "uadfv": "UADFV",
}
TRAIN_SET = {"celebdf_v1-resnet101": "celebdf_v1", "ffpp_large-resnet101": "ffpp_large"}
CHECK_SETS = ("ffpp_large", "celebdf_v1", "dfdcp")  # the spec's crop-check sets

log = logging.getLogger("faceswap")


# ---------------------------------------------------------------- inputs
def native_aucs(ips_hsk: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Per model, per dataset: the native-crop video AUC from the run's results.json."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for model in MODELS:
        res = json.loads((ips_hsk / RUNS / model / "results.json").read_text("utf-8"))
        sets: dict[str, dict[str, Any]] = {}
        for key, r in res["datasets"].items():
            name, _, role = key.partition(" (")
            sets[name] = {
                "role": "own" if role.startswith("test") else "unseen",
                "split": role.rstrip(")"),
                "video_auc": r["video_auc"],
                "n_videos": r["n_videos"],
            }
        out[model] = sets
    return out


def read_meta(data: Path, name: str) -> list[dict[str, str]]:
    with (data / "prepared" / name / "meta.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ffpp_member(video: str) -> tuple[str, str]:
    """Ips-Hsk video id -> (method folder, mp4 member) in the raw FF++ c23 zips."""
    parts = video.split("/")
    vid = parts[-1]
    method = "original" if parts[0] == "original_sequences" else parts[1]
    return method, f"{method}/{vid}.mp4"


def locate_ffpp(data: Path, videos: list[str]) -> dict[str, tuple[str, str] | None]:
    """Map each test video to (zip path relative to the data root, member), or None if absent."""
    index: dict[str, str] = {}
    for split in ("test", "train"):
        for zp in sorted((data / FFPP_RAW / "videos" / split).glob("*.zip")):
            with zipfile.ZipFile(zp) as z:
                for n in z.namelist():
                    index.setdefault(n, zp.relative_to(data).as_posix())
    found: dict[str, tuple[str, str] | None] = {}
    for v in videos:
        _, member = ffpp_member(v)
        found[v] = (index[member], member) if member in index else None
    return found


def video_groups(meta: list[dict[str, str]], rows: list[int]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i in rows:
        groups[meta[i]["video"]].append(i)
    return dict(groups)


# ---------------------------------------------------------------- crops and models
def square_crop(rgb: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """predict.py::face_crops arithmetic on one (x, y, w, h) box: 0.3 margin, resized to 224."""
    import cv2

    h, w = rgb.shape[:2]
    x, y, bw, bh = (round(v) for v in box)
    s = int(max(bw, bh) * (1 + MARGIN))
    cx, cy = x + bw // 2, y + bh // 2
    x0, y0 = max(cx - s // 2, 0), max(cy - s // 2, 0)
    x1, y1 = min(x0 + s, w), min(y0 + s, h)
    return np.asarray(cv2.resize(rgb[y0:y1, x0:x1], (SIZE, SIZE)))


def yunet_crop(detector: Any, img: Image.Image) -> np.ndarray | None:
    """Largest YuNet face, cropped; None if YuNet finds no face."""
    faces = detector.detect(img)
    if not faces:
        return None
    best = max(faces, key=lambda f: f.box[2] * f.box[3])
    return square_crop(np.asarray(img.convert("RGB")), best.box)


def load_models(ips_hsk: Path) -> dict[str, Any]:
    """Both ResNet-101s, built with Ips-Hsk's models.py and loaded as predict.py::load_model."""
    import torch

    spec = importlib.util.spec_from_file_location("ipshsk_models", ips_hsk / "src/models.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {ips_hsk / 'src/models.py'}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    for name in MODELS:
        run = ips_hsk / RUNS / name
        args = json.loads((run / "results.json").read_text("utf-8"))["args"]
        assert args["model"] == "resnet101" and not args["frozen"], args
        # build("resnet101") with pretrained=False: same network, but no ImageNet download
        # (the fine-tuned state dict below replaces every weight anyway).
        net = mod.ResNetDetector(args["model"], pretrained=False)
        net.load_state_dict(torch.load(run / "model.pt", map_location="cpu"), strict=True)
        out[name] = net.eval()
    return out


def p_fake(net: Any, crops: np.ndarray, batch: int = 32) -> list[float]:
    """data.py::eval_transform (224 input, so its Resize is a no-op) + sigmoid."""
    import torch

    out: list[float] = []
    for i in range(0, len(crops), batch):
        x = (crops[i : i + batch].astype(np.float32) / 255.0 - MEAN) / STD
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
        with torch.inference_mode():
            out.extend(torch.sigmoid(net(t)).double().tolist())
    return out


# ---------------------------------------------------------------- scoring units
def read_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["set"], r["crop"], r["video"])] = r
    return rows


def decode_ffpp(data: Path, zip_rel: str, member: str) -> list[Image.Image]:
    from mediaforensics.video.ingest import VideoLimits, decode_frames, load_video, sample_times

    with zipfile.ZipFile(data / zip_rel) as z:
        raw = z.read(member)
    limits = VideoLimits(max_duration_s=1200.0)
    loaded = load_video(raw, member, limits)
    times = sample_times(loaded.probe.duration_s, N_FRAMES)
    frames = decode_frames(loaded, times, max_side=DECODE_MAX_SIDE, limits=limits)
    return [f.image for f in frames]


def build_jobs(data: Path, found: dict[str, tuple[str, str] | None]) -> list[dict[str, Any]]:
    """Every (set, crop, video) unit to score, with the models that need it."""
    jobs: list[dict[str, Any]] = []
    ff = read_meta(data, "ffpp_large")
    test_rows = [i for i, r in enumerate(ff) if r["split"] == "test"]
    for video, rows in video_groups(ff, test_rows).items():
        if found.get(video) is None:
            continue
        base = {
            "set": "ffpp_large",
            "video": video,
            "label": int(ff[rows[0]]["label"]),
            "method": ff[rows[0]]["method"],
            "models": list(MODELS),
        }
        jobs.append({**base, "crop": "yunet", "source": found[video]})
        jobs.append({**base, "crop": "native", "rows": rows})
    for name in ("dfdcp", "celebdf_v1"):
        meta = read_meta(data, name)
        for video, rows in video_groups(meta, list(range(len(meta)))).items():
            split = meta[rows[0]]["split"]
            models = [m for m in MODELS if TRAIN_SET[m] != name]  # unseen: the whole set
            models += [m for m in MODELS if TRAIN_SET[m] == name and split == "test"]  # own
            if not models:
                continue
            base = {
                "set": name,
                "video": video,
                "label": int(meta[rows[0]]["label"]),
                "method": meta[rows[0]]["method"],
                "split": split,
                "models": models,
            }
            jobs.append({**base, "crop": "yunet", "rows": rows})
            jobs.append({**base, "crop": "native", "rows": rows})
    return jobs


def run_job(
    job: dict[str, Any],
    data: Path,
    detector: Any,
    nets: dict[str, Any],
    images: dict[str, np.ndarray],
) -> dict[str, Any]:
    out = {k: job[k] for k in ("set", "crop", "video", "label", "method")}
    crops: list[np.ndarray] = []
    n_frames = 0
    try:
        if job["set"] == "ffpp_large" and job["crop"] == "yunet":
            frames = decode_ffpp(data, *job["source"])
            n_frames = len(frames)
            crops = [c for c in (yunet_crop(detector, f) for f in frames) if c is not None]
        else:
            stored = images[job["set"]][sorted(job["rows"])]
            n_frames = len(stored)
            if job["crop"] == "native":
                crops = list(stored)
            else:
                found = (yunet_crop(detector, Image.fromarray(np.asarray(a))) for a in stored)
                crops = [c for c in found if c is not None]
    except Exception as exc:  # a broken video is reported, not fatal
        out["error"] = f"{type(exc).__name__}: {exc}"
    out.update({"frames": n_frames, "faces": len(crops), "scores": {}})
    if crops:
        batch = np.stack(crops)
        out["scores"] = {m: p_fake(nets[m], batch) for m in job["models"]}
    return out


def score(args: argparse.Namespace, found: dict[str, tuple[str, str] | None]) -> None:
    from mediaforensics.video.faces import FaceDetector

    jobs = build_jobs(args.data, found)
    done = read_cache(args.cache)
    todo = [j for j in jobs if (j["set"], j["crop"], j["video"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    log.info("%d units, %d cached, %d to score", len(jobs), len(done), len(todo))
    if not todo:
        return
    nets = load_models(args.ips_hsk)
    detector = FaceDetector()
    images = {
        n: np.load(args.data / "prepared" / n / "images.npy", mmap_mode="r")
        for n in ("ffpp_large", "celebdf_v1", "dfdcp")
    }
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.cache.open("a", encoding="utf-8") as f:
        for k, job in enumerate(todo, 1):
            row = run_job(job, args.data, detector, nets, images)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                rate = k / (time.time() - t0)
                log.info(
                    "%d/%d units (%s %s), %.2f units/s, about %.0f min left",
                    k,
                    len(todo),
                    job["set"],
                    job["crop"],
                    rate,
                    (len(todo) - k) / rate / 60,
                )


# ---------------------------------------------------------------- metrics
def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def video_table(rows: list[dict[str, Any]], model: str) -> dict[str, tuple[int, float]]:
    """video -> (label, mean frame score) for the rows that scored ``model``."""
    return {
        r["video"]: (r["label"], float(np.mean(r["scores"][model])))
        for r in rows
        if model in r.get("scores", {})
    }


def evaluate(
    cache: dict[tuple[str, str, str], dict[str, Any]], native: dict[str, dict[str, dict[str, Any]]]
) -> dict[str, Any]:
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (name, crop, _), r in cache.items():
        by[(name, crop)].append(r)
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {}
    for model in MODELS:
        res: dict[str, Any] = {}
        for name in CHECK_SETS:
            nat = native[model][name]
            yun = video_table(by[(name, "yunet")], model)
            ctl = video_table(by[(name, "native")], model)
            expected = set(ctl)  # every video of this model's set
            missing_face = sorted(expected - set(yun))
            both = sorted(set(yun) & set(ctl))
            y = np.array([ctl[v][0] for v in both])
            s_yun = np.array([yun[v][1] for v in both])
            s_nat = np.array([ctl[v][1] for v in both])
            entry: dict[str, Any] = {
                "role": nat["role"],
                "split": nat["split"],
                "test": "real" if name == "ffpp_large" else "stand-in, does not decide",
                "native_auc": nat["video_auc"],
                "native_n_videos": nat["n_videos"],
            }
            if both and len(set(y.tolist())) == 2:
                ys = [r for r in by[(name, "yunet")] if model in r.get("scores", {})]
                frames = sum(r["frames"] for r in ys)
                faces = sum(r["faces"] for r in ys)
                drops = []
                for _ in range(BOOTSTRAP):  # paired over videos
                    i = rng.integers(0, len(both), len(both))
                    if len(set(y[i].tolist())) == 2:
                        drops.append(auc(y[i], s_nat[i]) - auc(y[i], s_yun[i]))
                entry.update(
                    {
                        "yunet_auc": auc(y, s_yun),
                        "native_same_videos_auc": auc(y, s_nat),
                        "n_videos": len(both),
                        "n_videos_no_face": len(missing_face),
                        "face_rate": faces / frames if frames else None,
                        "drop_vs_native": nat["video_auc"] - auc(y, s_yun),
                        "drop_same_videos": auc(y, s_nat) - auc(y, s_yun),
                        "drop_same_videos_ci95": [
                            float(np.percentile(drops, 2.5)),
                            float(np.percentile(drops, 97.5)),
                        ],
                    }
                )
            res[name] = entry
        unseen = {k: v["video_auc"] for k, v in native[model].items() if v["role"] == "unseen"}
        res["native_unseen"] = unseen
        res["native_unseen_mean"] = float(np.mean(list(unseen.values())))
        spec_unseen = [v for k, v in unseen.items() if k in CHECK_SETS]
        res["native_unseen_mean_check_sets"] = float(np.mean(spec_unseen))
        out[model] = res
    return out


def decide(aucs: dict[str, Any]) -> dict[str, Any]:
    pick = max(MODELS, key=lambda m: aucs[m]["native_unseen_mean"])
    alt = max(MODELS, key=lambda m: aucs[m]["native_unseen_mean_check_sets"])
    ff = aucs[pick]["ffpp_large"]
    bar = ff["native_auc"] - AUC_DROP
    yun = ff.get("yunet_auc")
    passed = yun is not None and yun >= bar
    return {
        "picked": pick,
        "picked_on_check_sets_only": alt,
        "ffpp_native_auc": ff["native_auc"],
        "ffpp_yunet_auc": yun,
        "bar": bar,
        "passes": passed,
        "chosen": pick if passed else None,
    }


# ---------------------------------------------------------------- report
def fmt(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def signed(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.3f}"


def write_markdown(result: dict[str, Any], path: Path) -> None:
    a, d, ff = result["auc"], result["decision"], result["ffpp_videos"]
    lines = [
        "# Face swap: crop check and model choice",
        "",
        f"Generated by `scripts/compare/faceswap.py` on {result['generated'][:10]}; every number "
        "below is read from `faceswap.json`.",
        "",
        "## Question",
        "",
        "Ips-Hsk's two fine-tuned ResNet-101 face-swap models (`celebdf_v1-resnet101`, "
        "`ffpp_large-resnet101`) were trained and tested on DeepfakeBench's pre-made face crops. "
        "mediaforensics finds faces with YuNet. Do the models keep their video AUC when the face "
        "is found and cropped by YuNet, and which one should be ported?",
        "",
        "## Method",
        "",
        f"- **Crop:** the largest YuNet face per frame; a square box of side "
        f"max(w, h) x {1 + result['crop']['margin']:.1f} around its centre, clipped to the frame, "
        f"resized to {result['crop']['size']} px (the arithmetic of Ips-Hsk "
        "`predict.py::face_crops`, "
        "YuNet in place of the Haar cascade). Normalisation as Ips-Hsk `data.py::eval_transform`.",
        "- **Video score:** mean P(fake) over the frames where YuNet found a face; video AUC.",
        f"- **Real test (FF++ c23, decides):** the {ff['test_videos']} videos of Ips-Hsk's FF++ "
        f"test 20%, found in the raw FF++ c23 copy ({ff['found']} found, {ff['missing']} missing). "
        f"Each is opened with the mediaforensics pipeline: `load_video`, {result['n_frames']} "
        f"evenly spaced frames (`sample_times`), `decode_frames` at {DECODE_MAX_SIDE} px, YuNet.",
        "- **Stand-in (Celeb-DF-v1, DFDC-Preview, does not decide):** only DeepfakeBench crops "
        "exist (stored at 224 px), so YuNet runs on those crops and the face is re-cropped the "
        "same way. Sets mirror Ips-Hsk RESULTS.md: Celeb-DF-v1 is its test 20% for the Celeb-DF "
        "model (own) and the whole set for the FF++ model (unseen); DFDC-Preview is the whole "
        "set for both.",
        "- **Native AUC:** each run's `results.json` (the figures in Ips-Hsk RESULTS.md). As a "
        "control the stored native crops of exactly the videos scored with YuNet are re-scored "
        'here ("native, same videos"); the paired difference and a bootstrap 95% interval '
        f"({BOOTSTRAP} resamples over videos) show how much of a drop is noise.",
        "",
        "## Native video AUC (results.json)",
        "",
        "| model | "
        + " | ".join(SET_NAMES[s] for s in ("ffpp_large", "celebdf_v1", "uadfv", "dfdcp"))
        + " | mean, unseen | mean, unseen check sets |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        cells = []
        for s in ("ffpp_large", "celebdf_v1", "uadfv", "dfdcp"):
            n = result["native"][m][s]
            cells.append(f"{fmt(n['video_auc'])} ({n['split']})")
        lines.append(
            f"| `{m}` | " + " | ".join(cells) + f" | {fmt(a[m]['native_unseen_mean'])} | "
            f"{fmt(a[m]['native_unseen_mean_check_sets'])} |"
        )
    lines += [
        "",
        '"Check sets" are the spec\'s three crop-check sets (FF++, Celeb-DF-v1, DFDC-Preview), '
        "i.e. without UADFV.",
        "",
        "## Native vs YuNet crops",
        "",
        "| model | dataset | test | native (results.json) | native, same videos | YuNet "
        "| drop vs results.json | drop, same videos [95% CI] | videos | frames with a face |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        for s in CHECK_SETS:
            e = a[m][s]
            ci = e.get("drop_same_videos_ci95")
            ci_txt = f" [{signed(ci[0])}, {signed(ci[1])}]" if ci else ""
            nf = e.get("n_videos_no_face", 0)
            vids = f"{e.get('n_videos', 0)}" + (f" (+{nf} no face)" if nf else "")
            rate = e.get("face_rate")
            lines.append(
                f"| `{m}` | {SET_NAMES[s]} ({e['split']}) | {e['test']} | {fmt(e['native_auc'])} "
                f"| {fmt(e.get('native_same_videos_auc'))} | {fmt(e.get('yunet_auc'))} "
                f"| {signed(e.get('drop_vs_native'))} "
                f"| {signed(e.get('drop_same_videos'))}{ci_txt} "
                f"| {vids} | {'n/a' if rate is None else f'{rate:.1%}'} |"
            )
    lines += [
        "",
        "A positive drop means YuNet crops score lower than native crops.",
        "",
        "## Decision",
        "",
        f"- **Pick:** the model with the higher mean native AUC on datasets it did not train on is "
        f"`{d['picked']}` ({fmt(a[d['picked']]['native_unseen_mean'])} against "
        f"{fmt(min(a[m]['native_unseen_mean'] for m in MODELS))}). Restricted to the check sets "
        f"the pick is `{d['picked_on_check_sets_only']}`"
        + (" (the same)." if d["picked_on_check_sets_only"] == d["picked"] else " (different!)."),
        f"- **Crop check (FF++, real test):** native {fmt(d['ffpp_native_auc'])}, bar "
        f"{fmt(d['ffpp_native_auc'])} - {AUC_DROP} = {fmt(d['bar'])}; YuNet "
        f"{fmt(d['ffpp_yunet_auc'])} -> {'passes' if d['passes'] else 'fails'}.",
        "- **`chosen` = "
        + (
            f"`{d['chosen']}`**: port it in Task 7 with the crop above."
            if d["chosen"]
            else "`null`**: do not port; report back."
        ),
        "",
    ]
    lines += notes(result)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def notes(result: dict[str, Any]) -> list[str]:
    """Caveats computed from the numbers (so they stay true when the cache changes)."""
    a = result["auc"]
    out = ["## Notes", ""]
    cel = a["celebdf_v1-resnet101"]["ffpp_large"]
    out.append(
        f"- The Celeb-DF model's native FF++ figure ({fmt(cel['native_auc'])}) is on the whole "
        f"FF++ set ({cel['native_n_videos']} videos, unseen), while its YuNet figure is on the "
        f'test 20% only; the "native, same videos" column '
        f"({fmt(cel.get('native_same_videos_auc'))}) "
        "is the like-for-like comparison."
    )
    ffm = a["ffpp_large-resnet101"]["ffpp_large"]
    if ffm.get("native_same_videos_auc") is not None:
        out.append(
            "- Reproduction check: re-scoring the stored FF++ test crops with the FF++ model "
            "gives "
            f"{fmt(ffm['native_same_videos_auc'])} on {ffm['n_videos']} videos against "
            f"{fmt(ffm['native_auc'])} on {ffm['native_n_videos']} in results.json, so the "
            "weights, network and normalisation are loaded as Ips-Hsk used them."
        )
    stand = [
        (m, s, a[m][s].get("drop_vs_native"))
        for m in MODELS
        for s in CHECK_SETS
        if s != "ffpp_large" and a[m][s].get("drop_vs_native") is not None
    ]
    if stand:
        worst = max(stand, key=lambda t: t[2])
        within = all(d <= AUC_DROP for _, _, d in stand)
        out.append(
            f"- Stand-in drops are {'all within' if within else 'NOT all within'} the {AUC_DROP} "
            f"allowance too (largest: {signed(worst[2])}, `{worst[0]}` on {SET_NAMES[worst[1]]}); "
            "the spec applies the rule to FF++ only."
        )
    out += [
        "- The stand-in numbers run YuNet on crops that are already tight faces, so they test "
        "the re-crop (scale, centring, resampling) rather than face finding in a full frame. "
        "They are reported and do not decide.",
        "- The raw FF++ copy (KoreaPeter/faceforensics-c23) has its own train/test split; Ips-Hsk "
        "test videos were looked up in both of its folders. Its decoded frames are not the frames "
        "DeepfakeBench sampled, so the YuNet test also changes which 8 frames are seen.",
        '- `build("resnet101")` downloads ImageNet weights first; the script builds the same '
        '`ResNetDetector("resnet101")` without them, since the fine-tuned state dict (loaded '
        "strictly) replaces every weight.",
        "",
    ]
    return out


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ips-hsk", type=Path, default=IPS_HSK, help="Ips-Hsk folder")
    ap.add_argument("--data", type=Path, default=DATA, help="deepfake-data root")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--score", action="store_true", help="score uncached videos first")
    ap.add_argument("--limit", type=int, default=0, help="score at most this many units (smoke)")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.log, "a", "utf-8")],
    )
    native = native_aucs(args.ips_hsk)
    ff = read_meta(args.data, "ffpp_large")
    test_videos = sorted({r["video"] for r in ff if r["split"] == "test"})
    found = locate_ffpp(args.data, test_videos)
    missing = sorted(v for v, loc in found.items() if loc is None)
    log.info(
        "FF++ test videos: %d, found %d, missing %d",
        len(test_videos),
        len(test_videos) - len(missing),
        len(missing),
    )
    if args.score:
        score(args, found)

    cache = read_cache(args.cache)
    errors = sorted(f"{k[0]}/{k[1]}/{k[2]}: {r['error']}" for k, r in cache.items() if "error" in r)
    aucs = evaluate(cache, native)
    in_split: dict[str, int] = defaultdict(int)
    for loc in found.values():
        if loc is not None:
            in_split[loc[0].split("/")[-2]] += 1
    result: dict[str, Any] = {
        "chosen": None,
        "crop": {"margin": MARGIN, "size": SIZE},
        "auc": aucs,
        "decision": decide(aucs),
        "native": native,
        "n_frames": N_FRAMES,
        "auc_drop_allowed": AUC_DROP,
        "ffpp_videos": {
            "test_videos": len(test_videos),
            "found": len(test_videos) - len(missing),
            "missing": len(missing),
            "found_in_raw_split": dict(sorted(in_split.items())),
            "missing_ids": missing,
        },
        "errors": errors,
        "sources": {
            "models": f"Ips-Hsk/{RUNS}/<model>/model.pt and results.json",
            "ffpp_meta": "D:/deepfake-data/prepared/ffpp_large/meta.csv",
            "ffpp_raw": f"D:/deepfake-data/{FFPP_RAW}/videos/{{train,test}}/<method>.zip",
            "stand_in": "D:/deepfake-data/prepared/{celebdf_v1,dfdcp}/images.npy",
            "score_cache": "D:/deepfake-data/features/merge/faceswap_scores.jsonl",
        },
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    result["chosen"] = result["decision"]["chosen"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "faceswap.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    write_markdown(result, args.out_dir / "faceswap.md")
    log.info("chosen = %s (%s)", result["chosen"], json.dumps(result["decision"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
