"""Face-manipulation probe: cache face-crop features, train, evaluate.

Data (see :mod:`mediaforensics.video.data.faces`): TalkingHeadBench
talking-head and lip-sync deepfakes against real CelebV-HQ clips, with
TalkingHeadBench's identity-disjoint split. Four animation methods train the
probe; Hallo2, EmoPortrait, MAGI-1 and Hallo3 are held out.

For each clip, 16 frames are decoded, faces are detected and tracked, and up
to 8 aligned crops of the main track are embedded. The ``train`` view first
degrades the whole clip (one random draw per clip): with p=0.6 the frame is
shrunk to 30-100% so faces cover a realistic range of sizes, then the image
augmentation (downscale, blur, JPEG) is applied.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mediaforensics.augment import random_degrade
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig
from mediaforensics.training.metrics import best_threshold, binary_metrics
from mediaforensics.video.data.fetch import ClipRecord, read_manifest
from mediaforensics.video.data.sources import (
    CELEBV_LICENSE,
    THB_HELD_OUT_METHODS,
    THB_LICENSE,
    THB_TRAIN_METHODS,
    stable_unit,
)
from mediaforensics.video.faces import FaceDetector, aggregate_track, align, detect_tracks
from mediaforensics.video.frames import to_batch
from mediaforensics.video.ingest import decode_frames, load_video, sample_times
from mediaforensics.video.training.extract import TRAINING_LIMITS

logger = logging.getLogger(__name__)

C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
BAND_QUANTILE = 0.02
PLATT_C = 1.0
MAX_CROPS = 8


@dataclass
class FaceExtractConfig:
    manifests: list[Path]
    raw_dir: Path
    out_dir: Path
    view: str  # "clean" or "train"
    splits: tuple[str, ...]
    labels: tuple[int, ...] = (0, 1)
    sources: tuple[str, ...] | None = None
    n_frames: int = 16
    max_crops: int = MAX_CROPS
    max_side: int = 1024
    batch_size: int = 16
    prep_workers: int = 4
    part_size: int = 128
    seed: int = 0
    max_minutes: float = 40.0
    limit: int | None = None


def face_augment(frames: list[Image.Image], seed: int) -> list[Image.Image]:
    rng = np.random.default_rng(seed)
    shrink = float(rng.uniform(0.3, 1.0)) if rng.random() < 0.6 else 1.0
    degrade_seed = int(rng.integers(0, 2**31))
    out = []
    for frame in frames:
        img = frame
        if shrink < 1.0:
            size = (max(16, round(img.width * shrink)), max(16, round(img.height * shrink)))
            img = img.resize(size)
        out.append(random_degrade(img, np.random.default_rng(degrade_seed)))
    return out


def _parts(out_dir: Path, view: str) -> Path:
    return out_dir / view / "parts"


def _done(out_dir: Path, view: str) -> set[str]:
    done: set[str] = set()
    for part in sorted(_parts(out_dir, view).glob("part-*.npz")):
        with np.load(part) as z:
            done.update(str(c) for c in z["clip_id"])
    skipped = out_dir / view / "skipped.json"
    if skipped.is_file():
        done.update(json.loads(skipped.read_text(encoding="utf-8")))
    return done


def prepare_faces(
    rec: ClipRecord, cfg: FaceExtractConfig, detector: FaceDetector
) -> tuple[list[Image.Image], dict[str, Any]] | None:
    try:
        loaded = load_video((cfg.raw_dir / rec.path).read_bytes(), rec.path, TRAINING_LIMITS)
        times = sample_times(loaded.probe.duration_s, cfg.n_frames)
        frames = decode_frames(loaded, times, max_side=cfg.max_side, limits=TRAINING_LIMITS)
    except Exception as exc:
        logger.warning("skipping %s: %s", rec.clip_id, exc)
        return None
    images = [f.image for f in frames]
    if cfg.view == "train":
        images = face_augment(images, int(stable_unit(f"face:{cfg.seed}:{rec.clip_id}") * 2**31))
    tracks = detect_tracks(detector, images, [f.time_s for f in frames])
    if not tracks:
        return None
    main = tracks[0]
    n = len(main.boxes)
    pick = [main.boxes[int((i + 0.5) * n / cfg.max_crops)] for i in range(min(n, cfg.max_crops))]
    crops = [align(images[b.frame], b.landmarks) for b in pick]
    facts = {
        "face_px": main.mean_size,
        "n_tracks": len(tracks),
        "width": images[0].width,
        "height": images[0].height,
    }
    return crops, facts


def run_face_extraction(
    cfg: FaceExtractConfig, backbone: Any, detector: FaceDetector
) -> dict[str, int]:
    recs: list[ClipRecord] = []
    for m in cfg.manifests:
        recs.extend(read_manifest(m))
    done = _done(cfg.out_dir, cfg.view)
    todo = [
        r
        for r in recs
        if r.split in cfg.splits
        and r.label in cfg.labels
        and (cfg.sources is None or r.source in cfg.sources)
        and r.clip_id not in done
        and (cfg.raw_dir / r.path).is_file()
    ]
    todo.sort(key=lambda r: stable_unit(f"order:{r.clip_id}"))
    if cfg.limit is not None:
        todo = todo[: cfg.limit]
    logger.info("faces/%s: %d clips to extract", cfg.view, len(todo))
    parts = _parts(cfg.out_dir, cfg.view)
    parts.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "runtime.json").write_text(
        json.dumps(
            {
                "runtime": backbone.runtime,
                "backbone": backbone.model_id,
                "layers": list(backbone.layers),
                "max_crops": cfg.max_crops,
            }
        ),
        encoding="utf-8",
    )
    start = time.perf_counter()
    rows: list[tuple[ClipRecord, np.ndarray, dict[str, Any]]] = []
    skipped: list[str] = []
    n_done = 0

    def stream(pool: ThreadPoolExecutor) -> Iterator[tuple[ClipRecord, Any]]:
        window = cfg.prep_workers * 3
        futs = [(r, pool.submit(prepare_faces, r, cfg, detector)) for r in todo[:window]]
        nxt = window
        while futs:
            rec, fut = futs.pop(0)
            if nxt < len(todo):
                futs.append((todo[nxt], pool.submit(prepare_faces, todo[nxt], cfg, detector)))
                nxt += 1
            yield rec, fut.result()

    def write() -> None:
        nonlocal rows, n_done
        if not rows:
            return
        d = rows[0][1].shape[1]
        feats = np.zeros((len(rows), cfg.max_crops, d), np.float16)
        counts = np.zeros(len(rows), np.int32)
        for i, (_, f, _) in enumerate(rows):
            feats[i, : len(f)] = f
            counts[i] = len(f)
        index = len(list(parts.glob("part-*.npz")))
        arrays: dict[str, np.ndarray] = {
            "feats": feats,
            "n_crops": counts,
            "clip_id": np.array([r.clip_id for r, _, _ in rows], dtype=str),
            "label": np.array([r.label for r, _, _ in rows], dtype=np.int8),
            "generator": np.array([r.generator for r, _, _ in rows], dtype=str),
            "split": np.array([r.split for r, _, _ in rows], dtype=str),
            "source": np.array([r.source for r, _, _ in rows], dtype=str),
            "face_px": np.array([f["face_px"] for _, _, f in rows], dtype=np.float32),
            "n_tracks": np.array([f["n_tracks"] for _, _, f in rows], dtype=np.int32),
        }
        tmp = parts / f"part-{index:04d}.tmp.npz"
        np.savez(tmp, **arrays)  # type: ignore[arg-type]
        tmp.replace(parts / f"part-{index:04d}.npz")
        n_done += len(rows)
        rows = []

    with ThreadPoolExecutor(cfg.prep_workers) as pool:
        batch: list[tuple[ClipRecord, list[Image.Image], dict[str, Any]]] = []
        for rec, prepared in stream(pool):
            if prepared is None:
                skipped.append(rec.clip_id)
                continue
            batch.append((rec, prepared[0], prepared[1]))
            if sum(len(b[1]) for b in batch) >= cfg.batch_size * 4:
                feats = backbone.features(to_batch([c for b in batch for c in b[1]]))
                off = 0
                for r, crops, facts in batch:
                    rows.append((r, feats[off : off + len(crops)], facts))
                    off += len(crops)
                batch = []
            if len(rows) >= cfg.part_size:
                write()
                logger.info("faces/%s: %d/%d clips", cfg.view, n_done, len(todo))
                if time.perf_counter() - start > cfg.max_minutes * 60:
                    logger.info("time budget used; stopping (resumable)")
                    break
        if batch:
            feats = backbone.features(to_batch([c for b in batch for c in b[1]]))
            off = 0
            for r, crops, facts in batch:
                rows.append((r, feats[off : off + len(crops)], facts))
                off += len(crops)
        write()
    if skipped:
        path = cfg.out_dir / cfg.view / "skipped.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        path.write_text(json.dumps(sorted(set(old) | set(skipped))), encoding="utf-8")
    return {"extracted": n_done, "no_face_or_failed": len(skipped)}


@dataclass
class FaceFeatures:
    vectors: np.ndarray  # (N, 2D): mean and std of each track's crops
    labels: np.ndarray
    clip_ids: np.ndarray
    generators: np.ndarray
    splits: np.ndarray
    sources: np.ndarray
    face_px: np.ndarray
    n_crops: np.ndarray

    def subset(self, mask: np.ndarray) -> FaceFeatures:
        return FaceFeatures(**{k: getattr(self, k)[mask] for k in self.__dataclass_fields__})

    def __len__(self) -> int:
        return len(self.labels)


def load_face_features(out_dir: Path, view: str) -> FaceFeatures:
    parts = sorted(p for p in _parts(out_dir, view).glob("part-*.npz") if ".tmp" not in p.name)
    if not parts:
        raise FileNotFoundError(f"no face features in {_parts(out_dir, view)}")
    cols: dict[str, list[Any]] = {k: [] for k in FaceFeatures.__dataclass_fields__}
    for part in parts:
        with np.load(part) as z:
            feats, counts = z["feats"].astype(np.float32), z["n_crops"]
            cols["vectors"].append(
                np.stack([aggregate_track(f[:c]) for f, c in zip(feats, counts, strict=True)])
            )
            cols["n_crops"].append(counts)
            cols["labels"].append(z["label"].astype(np.int64))
            cols["clip_ids"].append(z["clip_id"])
            cols["generators"].append(z["generator"])
            cols["splits"].append(z["split"])
            cols["sources"].append(z["source"])
            cols["face_px"].append(z["face_px"])
    merged = {k: np.concatenate(v) for k, v in cols.items()}
    _, first = np.unique(merged["clip_ids"], return_index=True)
    keep = np.sort(first)
    return FaceFeatures(**{k: v[keep] for k, v in merged.items()})


def _thb_mask(f: FaceFeatures, methods: tuple[str, ...]) -> np.ndarray:
    real = (f.labels == 0) & (f.sources == "celebv")
    return np.asarray(real | np.isin(f.generators, list(methods)), dtype=bool)


def separable_bands(p: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    """Decision bands at the 2% validation tails, also when the classes separate.

    Overlapping classes: "likely manipulated" starts where at most 2% of real
    faces score higher, "no indicators" ends where at most 2% of fakes score
    lower (as for the other probes). Separated classes (those two points cross):
    the gap between the top of the real scores and the bottom of the fake
    scores is the inconclusive band, instead of collapsing to one point.
    """
    real_top = float(np.quantile(p[labels == 0], 1 - BAND_QUANTILE))
    fake_bottom = float(np.quantile(p[labels == 1], BAND_QUANTILE))
    low, high = (fake_bottom, real_top) if fake_bottom <= real_top else (real_top, fake_bottom)
    return min(low, threshold), max(high, threshold)


def _wild_real(f: FaceFeatures) -> np.ndarray:
    return np.asarray((f.sources == "aigvd-real") & (f.labels == 0), dtype=bool)


def train_face_probe(
    features_dir: Path, out_dir: Path, version: str = "1.0.0", wild_real: bool = False
) -> LinearProbe:
    """Fit the face probe on TalkingHeadBench fakes against real faces.

    With ``wild_real`` the real side also gets faces from AIGVDBench real
    clips (YouTube scenes) of the train split, and validation (model choice,
    calibration, bands) gets those of the val split; without it, CelebV-HQ is
    the only real source and the probe can learn "not CelebV" as "fake".
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    train = load_face_features(features_dir, "train")
    clean = load_face_features(features_dir, "clean")
    keep_tr = _thb_mask(train, THB_TRAIN_METHODS)
    keep_va = _thb_mask(clean, THB_TRAIN_METHODS)
    if wild_real:
        keep_tr |= _wild_real(train)
        keep_va |= _wild_real(clean)
    train = train.subset((train.splits == "train") & keep_tr)
    val = clean.subset((clean.splits == "val") & keep_va)
    mean = train.vectors.mean(axis=0)
    scale = np.where(train.vectors.std(axis=0) < 1e-6, 1.0, train.vectors.std(axis=0))
    ztr, zva = (train.vectors - mean) / scale, (val.vectors - mean) / scale
    best: tuple[float, float, Any] | None = None
    auc_by_c: dict[str, float] = {}
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
        clf.fit(ztr, train.labels)
        auc = float(roc_auc_score(val.labels, clf.decision_function(zva)))
        auc_by_c[str(c)] = round(auc, 5)
        if best is None or auc > best[0] + 1e-4:
            best = (auc, c, clf)
    assert best is not None
    val_auc, c_best, clf = best
    z = clf.decision_function(zva)
    # Mild regularisation: on separable validation data an unregularised Platt
    # fit has an unbounded slope and every score becomes 0.0000 or 1.0000.
    platt = LogisticRegression(C=PLATT_C, max_iter=1000).fit(z.reshape(-1, 1), val.labels)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p = 1.0 / (1.0 + np.exp(-(a * z + b)))
    threshold = best_threshold(val.labels, p)
    band_low, band_high = separable_bands(p, val.labels, threshold)
    meta = json.loads((features_dir / "runtime.json").read_text(encoding="utf-8"))
    config = ProbeConfig(
        backbone=str(meta["backbone"]),
        layers=[int(i) for i in meta["layers"]],
        feature_dim=int(train.vectors.shape[1]),
        version=version,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platt_a=a,
        platt_b=b,
        threshold=threshold,
        band_low=band_low,
        band_high=band_high,
        input="face-track-mean-std",
        training={
            "fake": THB_LICENSE,
            "real": CELEBV_LICENSE + ("; AIGVDBench real clips (CC BY 4.0)" if wild_real else ""),
            "wild_real": wild_real,
            "n_train_wild_real": int(_wild_real(train).sum()),
            "n_val_real": int((val.labels == 0).sum()),
            "n_val_wild_real": int(_wild_real(val).sum()),
            "train_methods": list(THB_TRAIN_METHODS),
            "held_out_methods": list(THB_HELD_OUT_METHODS),
            "n_train": len(train),
            "n_train_fake": int(train.labels.sum()),
            "n_train_real": int((train.labels == 0).sum()),
            "n_val": len(val),
            "max_crops": MAX_CROPS,
            "classifier": f"logistic regression, C={c_best}, class_weight=balanced",
            "val_auc_by_c": auc_by_c,
            "face_detector": "OpenCV YuNet 2023mar (MIT)",
            "alignment": "5-point similarity transform to the ArcFace template, 62% face, 224 px",
        },
        validation_metrics=binary_metrics(val.labels, p, threshold, band_low, band_high),
    )
    probe = LinearProbe(
        mean.astype(np.float32),
        scale.astype(np.float32),
        clf.coef_[0].astype(np.float32),
        float(clf.intercept_[0]),
        config,
    )
    probe.save(out_dir)
    logger.info("saved face probe (val AUC %.4f) to %s", val_auc, out_dir)
    return probe


def evaluate_face_probe(features_dir: Path, weights_dir: Path, out_dir: Path) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    probe = LinearProbe.load(weights_dir)
    cfg = probe.config
    clean = load_face_features(features_dir, "clean")
    p_all = np.asarray(probe.predict_proba(clean.vectors))
    real = (clean.splits == "test") & (clean.sources == "celebv")
    p_real = p_all[real]
    out: dict[str, Any] = {
        "bands": {"threshold": cfg.threshold, "low": cfg.band_low, "high": cfg.band_high},
        "validation": cfg.validation_metrics,
    }

    def block(mask: np.ndarray) -> dict[str, Any]:
        pf = p_all[mask]
        y = np.r_[np.ones(len(pf)), np.zeros(len(p_real))].astype(int)
        m = binary_metrics(y, np.r_[pf, p_real], cfg.threshold, cfg.band_low, cfg.band_high)
        return {
            k: m[k]
            for k in (
                "n_ai",
                "n_real",
                "roc_auc",
                "tpr",
                "fpr",
                "tpr_at_fpr_5pct",
                "share_likely_ai",
            )
        }

    test = clean.splits == "test"
    out["seen_methods_unseen_identities"] = block(
        test & np.isin(clean.generators, list(THB_TRAIN_METHODS))
    )
    out["held_out_methods"] = block(test & np.isin(clean.generators, list(THB_HELD_OUT_METHODS)))
    out["by_method"] = {}
    for g in sorted(set(clean.generators[test & (clean.labels == 1)].tolist())):
        mask = test & (clean.generators == g)
        pf = p_all[mask]
        y = np.r_[np.ones(len(pf)), np.zeros(len(p_real))]
        out["by_method"][g] = {
            "n": int(mask.sum()),
            "auc_vs_real": float(roc_auc_score(y, np.r_[pf, p_real])),
            "share_likely_manipulated": float((pf >= cfg.band_high).mean()),
        }
    wild = _wild_real(clean) & test
    if wild.any():
        pw = p_all[wild]
        held = test & np.isin(clean.generators, list(THB_HELD_OUT_METHODS))
        ph = p_all[held]
        out["in_the_wild_real_faces"] = {
            "n": int(wild.sum()),
            "share_likely_manipulated": float((pw >= cfg.band_high).mean()),
            "share_above_threshold": float((pw >= cfg.threshold).mean()),
            "median": float(np.median(pw)),
            "auc_held_out_methods_vs_these": float(
                roc_auc_score(np.r_[np.ones(len(ph)), np.zeros(len(pw))], np.r_[ph, pw])
            )
            if len(ph)
            else None,
            "note": "faces in AIGVDBench real test clips (YouTube scenes); all should be real",
        }
    synth = np.char.startswith(clean.sources.astype(str), "nfi-")
    if synth.any():
        ps = p_all[synth]
        out["fully_generated_portraits"] = {
            "n": int(synth.sum()),
            "share_likely_manipulated": float((ps >= cfg.band_high).mean()),
            "median": float(np.median(ps)),
            "note": "NFI text-to-video portraits: not face swaps; shown for information",
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "face_metrics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
