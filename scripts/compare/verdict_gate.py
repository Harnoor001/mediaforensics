"""Verdict gate: may the face-swap and soundtrack scores feed the verdict?

Rule, fixed before scoring: a new score feeds the overall verdict only if, on every existing real
set, it raises the share of real files the combined verdict flags ("likely AI / manipulated") by at
most ``MAX_RISE_PP`` percentage points.

1. Score every real file once with the whole pipeline as it ships (``Analyzer`` for photos,
   ``VideoAnalyzer`` for videos; face-swap weights from ``MF_FACESWAP_WEIGHTS_DIR``), with both
   ``*_in_verdict`` settings off. Each file's detector scores, file evidence, face-swap scores and
   soundtrack score are cached one JSON line per file, so an interrupted run resumes.
2. Re-run the fusion from the cache: once as analysed (flags off; it must reproduce the cached
   verdict exactly) and once per flag with that score as a gated input
   (``mediaforensics.fusion.face_swap_gated`` / ``mediaforensics.video.fusion.soundtrack_gated``),
   the same calls the analyzers make when the setting is on. ``--verify N`` re-analyses the first
   N files of each set with the settings on and checks they match the re-fused verdicts.
3. Decide each flag: on only if every set it is gated on rises by at most ``MAX_RISE_PP``.

Flagged = ``ai_generated``, ``ai_edited``, ``likely_ai_generated`` or ``likely_ai_edited``.

Usage::

    PYTHONPATH=src python scripts/compare/verdict_gate.py --score image   # score uncached photos
    PYTHONPATH=src python scripts/compare/verdict_gate.py --score video   # score uncached videos
    PYTHONPATH=src python scripts/compare/verdict_gate.py --verify 5      # report (+ spot check)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("D:/deepfake-data")
CACHE_DIR = DATA / "features/merge-faceswap-v3"
OUT_DIR = ROOT / "docs/evaluation/merge"
LOG = ROOT / "logs/verdict_gate-scoring.log"
FACESWAP_WEIGHTS = DATA / "mf-weights/faceswap-ffpp-r101-v3"
MAX_RISE_PP = 1.0
FLAGGED = {"ai_generated", "ai_edited", "likely_ai_generated", "likely_ai_edited"}

# Set name -> (media, shown name). Paths are resolved under $MF_DATA_DIR by ``set_files``.
SETS: dict[str, tuple[str, str]] = {
    "openfake_test_real": (
        "image",
        "OpenFake test, real photos (ImageNet + DOCCI; the 400 kept as original files)",
    ),
    "reddit_real": ("image", "OpenFake Reddit, real photos"),
    "portraits_test": ("image", "Real close-up photos of people (Open Images, held out)"),
    "video_val_real": ("video", "Real validation clips (AIGVDBench real, val split, 1080p)"),
    "celebv_test": ("video", "CelebV-HQ real (test split)"),
    "youtube_faces": ("video", "YouTube faces (AIGVDBench real test clips with a face)"),
}
# The flag -> the sets it is gated on (controller ruling 2: face swap on image and video real
# sets, soundtrack on video real sets; no audio score was adopted, so audio sets get no gate).
GATES: dict[str, tuple[str, ...]] = {
    "MF_FACESWAP_IN_VERDICT": (
        "openfake_test_real",
        "reddit_real",
        "portraits_test",
        "video_val_real",
        "celebv_test",
        "youtube_faces",
    ),
    "MF_SOUNDTRACK_IN_VERDICT": ("video_val_real", "celebv_test", "youtube_faces"),
}
# Why a set cannot be scored, when its files are not on disk.
MISSING_WHY = {
    "reddit_real": "only CLIP features were cached (`features/reddit`); the image files were "
    "streamed and never saved, so the face-swap detector has no pixels to score",
}

log = logging.getLogger("gate")


# ---------------------------------------------------------------- inputs
def data_dir() -> Path:
    from mediaforensics.config import Settings

    return Settings.from_env().data_dir


def _manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def set_files(name: str, root: Path) -> list[Path]:
    """The real files of one set, sorted (empty when the set is not on disk)."""
    if name == "openfake_test_real":
        folder = root / "raw/openfake-test"
        return sorted(folder.glob("real-*")) if folder.is_dir() else []
    if name == "reddit_real":
        return []
    if name == "portraits_test":
        from mediaforensics.training.portraits import PORTRAITS_DIR, portrait_split

        folder = root / PORTRAITS_DIR
        recs = _manifest(folder / "records.jsonl")
        files = [folder / r["file"] for r in recs if portrait_split(r["image_id"]) == "test"]
        return sorted(p for p in files if p.is_file())
    video = root / "video"
    if name == "video_val_real":
        recs, source, split = _manifest(video / "manifest.jsonl"), "aigvd-real", "val"
    elif name == "celebv_test":
        recs, source, split = _manifest(video / "manifest_faces.jsonl"), "celebv", "test"
    elif name == "youtube_faces":
        recs, source, split = _manifest(video / "manifest.jsonl"), "aigvd-real", "test"
    else:
        raise KeyError(name)
    files = [
        video / "raw" / r["path"]
        for r in recs
        if r.get("label") == 0 and r.get("source") == source and r.get("split") == split
    ]
    return sorted(p for p in files if p.is_file())


def cache_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / f"gate_{name}.jsonl"


def read_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


# ---------------------------------------------------------------- scoring
def _settings(faceswap_in: bool = False, soundtrack_in: bool = False) -> Any:
    from mediaforensics.config import Settings
    from mediaforensics.video.config import VideoSettings

    base = Settings.from_env()
    if not os.environ.get("MF_FACESWAP_WEIGHTS_DIR"):
        base = replace(base, faceswap_weights_dir=FACESWAP_WEIGHTS)
    base = replace(base, faceswap_in_verdict=faceswap_in)
    video = replace(VideoSettings.from_env(base), soundtrack_in_verdict=soundtrack_in)
    return base, video


def image_record(result: Any, threshold: float) -> dict[str, Any]:
    return {
        "verdict": result.verdict.value,
        "score": result.score,
        "model": result.model.model_dump(mode="json") if result.model else None,
        "edit_model": result.edit_model.model_dump(mode="json") if result.edit_model else None,
        "evidence": [e.model_dump(mode="json") for e in result.evidence],
        "face_swap": [f.probability_face_swap for f in result.faces],
        "swap_threshold": threshold,
    }


def video_record(result: Any, threshold: float) -> dict[str, Any]:
    return {
        "verdict": result.verdict.value,
        "score": result.score,
        "model": result.model.model_dump(mode="json") if result.model else None,
        "face_model": result.face_model.model_dump(mode="json") if result.face_model else None,
        "evidence": [e.model_dump(mode="json") for e in result.evidence],
        "face_swap": [
            t.probability_face_swap for t in result.faces if t.probability_face_swap is not None
        ],
        "face_tracks": len(result.faces),
        "swap_threshold": threshold,
        "soundtrack": result.soundtrack.model_dump(mode="json") if result.soundtrack else None,
        "soundtrack_note": result.soundtrack_note,
    }


def make_analyzer(media: str, faceswap_in: bool = False, soundtrack_in: bool = False) -> Any:
    base, video = _settings(faceswap_in, soundtrack_in)
    if media == "image":
        from mediaforensics.analyzer import Analyzer

        analyzer: Any = Analyzer.from_settings(base)
    else:
        from mediaforensics.video.analyzer import VideoAnalyzer

        analyzer = VideoAnalyzer.from_settings(video)
    if analyzer.face_swap is None:
        raise SystemExit(f"face-swap weights not loaded from {base.faceswap_weights_dir}")
    return analyzer


def analyze(media: str, analyzer: Any, path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    threshold = float(analyzer.face_swap.threshold)
    if media == "image":
        return image_record(analyzer.analyze(data, path.name), threshold)
    return video_record(analyzer.analyze(data, path.name).result, threshold)


def score_media(media: str, root: Path, cache_dir: Path, limit: int) -> None:
    names = [n for n, (m, _) in SETS.items() if m == media]
    analyzer = make_analyzer(media)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        files = set_files(name, root)
        path = cache_path(cache_dir, name)
        done = read_cache(path)
        todo = [p for p in files if str(p.relative_to(root)) not in done]
        if limit:
            todo = todo[:limit]
        log.info("%s: %d files, %d cached, scoring %d", name, len(files), len(done), len(todo))
        t0 = time.perf_counter()
        with path.open("a", encoding="utf-8") as out:
            for i, p in enumerate(todo, 1):
                rid = str(p.relative_to(root))
                try:
                    rec = {"id": rid, **analyze(media, analyzer, p)}
                except Exception as exc:  # recorded, never silently dropped
                    log.warning("%s: %s failed: %s", name, rid, exc)
                    rec = {"id": rid, "error": f"{type(exc).__name__}: {exc}"}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                if i % 25 == 0 or i == len(todo):
                    rate = (time.perf_counter() - t0) / i
                    log.info("%s: %d/%d (%.1f s/file)", name, i, len(todo), rate)


# ---------------------------------------------------------------- re-fusion
def refuse(media: str, rec: dict[str, Any], gates: tuple[str, ...] = ()) -> str:
    """The verdict of one cached file with the settings in ``gates`` on (none: as analysed)."""
    from mediaforensics.fusion import GatedScore, face_swap_gated, fuse
    from mediaforensics.schemas import Evidence, ModelScore

    evidence = [Evidence.model_validate(e) for e in rec["evidence"]]
    gated: list[GatedScore] = []
    if "MF_FACESWAP_IN_VERDICT" in gates and rec["face_swap"]:
        gated.append(face_swap_gated(max(rec["face_swap"]), rec["swap_threshold"]))
    if media == "image":
        model = ModelScore.model_validate(rec["model"]) if rec["model"] else None
        edit = ModelScore.model_validate(rec["edit_model"]) if rec["edit_model"] else None
        return fuse(model, evidence, edit, gated).verdict.value

    from mediaforensics.audio.schemas import AudioModelScore
    from mediaforensics.video.fusion import fuse_video, soundtrack_gated
    from mediaforensics.video.schemas import VideoModelScore

    if "MF_SOUNDTRACK_IN_VERDICT" in gates and rec["soundtrack"]:
        gated.append(soundtrack_gated(AudioModelScore.model_validate(rec["soundtrack"])))
    vmodel = VideoModelScore.model_validate(rec["model"]) if rec["model"] else None
    fmodel = VideoModelScore.model_validate(rec["face_model"]) if rec["face_model"] else None
    return fuse_video(vmodel, evidence, fmodel, gated).verdict.value


def evaluate(root: Path, cache_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (media, shown) in SETS.items():
        files = set_files(name, root)
        if not files:
            out[name] = {"media": media, "name": shown, "missing": MISSING_WHY.get(name, "")}
            continue
        cache = read_cache(cache_path(cache_dir, name))
        recs = [cache[str(p.relative_to(root))] for p in files if str(p.relative_to(root)) in cache]
        errors = [r for r in recs if "error" in r]
        recs = [r for r in recs if "error" not in r]
        if name == "youtube_faces":  # the set is the clips in which a face was tracked
            all_clips = len(recs)
            recs = [r for r in recs if r["face_tracks"] > 0]
        mismatch = [r["id"] for r in recs if refuse(media, r) != r["verdict"]]
        n = len(recs)
        row: dict[str, Any] = {
            "media": media,
            "name": shown,
            "files_on_disk": len(files),
            "n": n,
            "errors": [r["id"] for r in errors],
            "refusion_mismatches": mismatch,
            "with_face_swap_score": sum(1 for r in recs if r["face_swap"]),
            "face_swap_at_threshold": sum(
                1 for r in recs if r["face_swap"] and max(r["face_swap"]) >= r["swap_threshold"]
            ),
            "off": _share([r["verdict"] for r in recs]),
            "verdicts_off": _counts([r["verdict"] for r in recs]),
            "gates": {},
        }
        if name == "youtube_faces":
            row["clips_scored"] = all_clips
        if media == "video":
            row["with_soundtrack_score"] = sum(1 for r in recs if r["soundtrack"])
            row["soundtrack_notes"] = _counts([r["soundtrack_note"] or "scored" for r in recs])
        for gate, sets in GATES.items():
            if name not in sets:
                continue
            on = [refuse(media, r, (gate,)) for r in recs]
            share = _share(on)
            row["gates"][gate] = {
                "on": share,
                "rise_pp": round(share["pct"] - row["off"]["pct"], 3),
                "verdicts_on": _counts(on),
                "newly_flagged": [
                    r["id"]
                    for r, v in zip(recs, on, strict=True)
                    if v in FLAGGED and r["verdict"] not in FLAGGED
                ],
            }
        out[name] = row
    return out


def _share(verdicts: list[str]) -> dict[str, Any]:
    k = sum(1 for v in verdicts if v in FLAGGED)
    n = len(verdicts)
    return {"flagged": k, "n": n, "pct": round(100.0 * k / n, 3) if n else 0.0}


def _counts(values: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def decide(sets: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for gate, names in GATES.items():
        gated = [n for n in names if "missing" not in sets[n]]
        rises = {n: sets[n]["gates"][gate]["rise_pp"] for n in gated}
        worst = max(rises, key=lambda n: rises[n]) if rises else None
        on = bool(rises) and all(r <= MAX_RISE_PP for r in rises.values())
        out[gate] = {
            "default": on,
            "sets": gated,
            "missing_sets": [n for n in names if "missing" in sets[n]],
            "largest_rise_pp": rises[worst] if worst else None,
            "largest_rise_set": worst,
            "rule": f"on only if every set rises <= {MAX_RISE_PP} percentage point",
        }
    return out


def verify(root: Path, cache_dir: Path, per_set: int) -> dict[str, Any]:
    """Re-analyse a few cached files with the settings on; compare with the re-fused verdicts."""
    checked: dict[str, Any] = {}
    analyzers: dict[str, Any] = {}
    for name, (media, _) in SETS.items():
        files = set_files(name, root)
        cache = read_cache(cache_path(cache_dir, name))
        recs = [cache[str(p.relative_to(root))] for p in files if str(p.relative_to(root)) in cache]
        recs = [r for r in recs if "error" not in r and r["face_swap"]][:per_set]
        if not recs:
            continue
        if media not in analyzers:
            analyzers[media] = make_analyzer(media, faceswap_in=True, soundtrack_in=True)
        rows = []
        for r in recs:
            live = analyze(media, analyzers[media], root / r["id"])["verdict"]
            rows.append({"id": r["id"], "live": live, "refused": refuse(media, r, tuple(GATES))})
        checked[name] = {"n": len(rows), "agree": sum(x["live"] == x["refused"] for x in rows)}
        checked[name]["disagree"] = [x for x in rows if x["live"] != x["refused"]]
    return checked


# ---------------------------------------------------------------- report
NOTES = [
    "Edit ResNet: no `MF_EDIT_RESNET_IN_VERDICT` setting; Task 8 decided not to port the edit "
    "ResNet (`edit.md`), so there is no such score to gate.",
    "Audio (LibriSpeech, People's Speech, realmix test): no gate; Task 2 kept the existing audio "
    "probe (`audio.md`), so no new audio score exists.",
    "Off and on are the same files with the same detector outputs: the on verdict re-runs the "
    "fusion with the score as a gated input, exactly as the analyzers do when the setting is on. "
    "The off column re-fuses to the cached verdict on every file (see 'refusion mismatches').",
    "A gated score flags a file when, shifted by the file evidence, it reaches its 'likely' "
    "threshold: 0.5 for the face-swap detector (its only threshold), the probe's upper band for "
    "the soundtrack. Flagged files are then 'Likely AI-edited'.",
    "YouTube faces is the AIGVDBench real test set (real clips cut from YouTube) restricted to the "
    "clips in which YuNet tracked a face; the face-swap score only exists for those clips.",
    "OpenFake test reals: the evaluation of the content detector used 1,555 test reals as cached "
    "CLIP features; only the 400 saved as original files (`raw/openfake-test`, kept out of every "
    "training set) have pixels to run the face-swap detector on, so the gate uses those 400.",
    "Real validation clips: the 200 AIGVDBench real val clips at their original resolution; the "
    "320-720 px re-encodes of the same clips used in validation are not files on disk.",
]


def write_report(out_dir: Path, sets: dict[str, Any], dec: dict[str, Any], checked: Any) -> None:
    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": f"a flag is on by default only if every gated set rises <= {MAX_RISE_PP} pp",
        "flagged_verdicts": sorted(FLAGGED),
        "decision": dec,
        "sets": sets,
        "verify": checked,
        "notes": NOTES,
    }
    (out_dir / "gate.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")

    lines = [
        "# Verdict gate: face swap and soundtrack",
        "",
        "Generated by `scripts/compare/verdict_gate.py`; every number below is read from "
        "`gate.json`.",
        "",
        "## Question",
        "",
        "The face-swap score (photos and video face tracks) and the video soundtrack's audio score "
        "are shown as information. Should either feed the verdict? Rule: only if, "
        "on every existing real set, the share of real files the combined verdict flags as "
        f"likely AI / manipulated rises by at most {MAX_RISE_PP} percentage point.",
        "",
        "## Result",
        "",
        "| Setting | Set | Real files | Flagged, off | Flagged, on | Difference (pp) | Within "
        f"{MAX_RISE_PP} pp |",
        "|---|---|---|---|---|---|---|",
    ]
    for gate, names in GATES.items():
        for n in names:
            row = sets[n]
            if "missing" in row:
                lines.append(f"| `{gate}` | {row['name']} | not on disk | - | - | - | - |")
                continue
            g = row["gates"][gate]
            off, on = row["off"], g["on"]
            ok = "yes" if g["rise_pp"] <= MAX_RISE_PP else "**no**"
            lines.append(
                f"| `{gate}` | {row['name']} | {row['n']} | {off['pct']:.1f}% ({off['flagged']}) "
                f"| {on['pct']:.1f}% ({on['flagged']}) | {g['rise_pp']:+.1f} | {ok} |"
            )
    lines += ["", "## Decision", ""]
    for gate, d in dec.items():
        state = "**on**" if d["default"] else "**off**"
        missing = (
            f" Not gated (no files on disk): {', '.join(d['missing_sets'])}"
            + (
                "; the sets that were scored already keep it off, so these cannot change it."
                if not d["default"]
                else "; on is decided without them."
            )
            if d["missing_sets"]
            else ""
        )
        lines.append(
            f"- `{gate}` default {state}: largest rise {d['largest_rise_pp']:+.1f} pp on "
            f"{SETS[d['largest_rise_set']][1]}.{missing}"
        )
    lines += [
        "- `MF_EDIT_RESNET_IN_VERDICT`: not added; the edit ResNet was not ported (Task 8).",
        "- Either way every score stays visible in the JSON result and the PDF report; with the "
        "setting off its evidence item is `info`, with it on `moderate`.",
        "",
        "## Detail per set",
        "",
        "| Set | Files on disk | Scored | Errors | Face-swap scored | Face swap >= threshold "
        "| Soundtrack scored | Re-fusion mismatches |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _n, row in sets.items():
        if "missing" in row:
            lines.append(f"| {row['name']} | 0 ({row['missing']}) | - | - | - | - | - | - |")
            continue
        sound = row.get("with_soundtrack_score", "-")
        scored = row["n"]
        if "clips_scored" in row:
            scored = f"{row['n']} with a face, of {row['clips_scored']} clips"
        lines.append(
            f"| {row['name']} | {row['files_on_disk']} | {scored} | {len(row['errors'])} | "
            f"{row['with_face_swap_score']} | {row['face_swap_at_threshold']} | {sound} | "
            f"{len(row['refusion_mismatches'])} |"
        )
    if checked:
        lines += [
            "",
            "Live check: files re-analysed with both settings on, against the re-fused verdict: "
            + "; ".join(f"{SETS[n][1]} {c['agree']}/{c['n']}" for n, c in checked.items())
            + ".",
        ]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in NOTES]
    (out_dir / "gate.md").write_text("\n".join(lines) + "\n", "utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument(
        "--score",
        choices=["image", "video"],
        action="append",
        default=[],
        help="score uncached files of this media first (repeatable)",
    )
    ap.add_argument("--limit", type=int, default=0, help="score at most this many files per set")
    ap.add_argument("--verify", type=int, default=0, help="live-check this many files per set")
    ap.add_argument("--no-report", action="store_true", help="score only")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.log, "a", "utf-8")],
    )
    root = data_dir()
    for media in args.score:
        score_media(media, root, args.cache_dir, args.limit)
    if args.no_report:
        return 0
    sets = evaluate(root, args.cache_dir)
    dec = decide(sets)
    checked = verify(root, args.cache_dir, args.verify) if args.verify else {}
    write_report(args.out_dir, sets, dec, checked)
    for gate, d in dec.items():
        log.info("%s default %s (largest rise %s pp)", gate, d["default"], d["largest_rise_pp"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
