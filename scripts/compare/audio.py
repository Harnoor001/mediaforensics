"""Audio head-to-head: the XLS-R speech probe against Ips-Hsk audio v6 on identical clips.

v6 is not run here: its per-clip scores come from the Ips-Hsk scores CSV. The probe scores the
same prepared clips (``<data-root>/<set>/wave.npy``, int16 N x 96000 at 16 kHz, already
silence-trimmed and looped to 6 s) through ``AudioAnalyzer.score_samples``. Probe scores are
cached per (set, idx) in a parquet file, so an interrupted run resumes where it stopped.

Steps (see docs/evaluation/merge/audio.md for the outcome):

1. Exclusions. Fakes of ASVspoof 2019 systems the probe trained on (names read from its
   ``config.json``) or v6 trained on (A01-A06); Modern TTS Kokoro; the realmix train split; the
   sets both models trained on (asvspoof_train, asvspoof5, mlaad). On top of the brief, clips whose
   exact utterance ID the probe used for training or validation (read from its feature cache) are
   dropped from the primary analysis, so only clips neither model saw are compared. A sensitivity
   run without that extra rule is reported as well.
2. Halves. Each set is split 50/50 with seed 0 (by speaker for in_the_wild and asvspoof_eval, by
   label otherwise): the decision is made on the "decision" half, the "report" half is reported.
3. Scoring (``--score``): probe on every kept clip, resumable, progress written to ``--log``.
4. Metrics: AUC and EER on sets with fakes; on real-only sets the share of real clips flagged at
   each model's own threshold (probe 0.351, v6 0.5, combined: the mean of the two thresholds'
   log-odds). Combined score = mean of the probe's calibrated log-odds and logit(v6 score).
5. Decision: ``keep_probe`` / ``adopt_combined`` / ``adopt_v6`` (rules in ``decide``).

Usage::

    PYTHONPATH=src python scripts/compare/audio.py --score      # score missing clips, then report
    PYTHONPATH=src python scripts/compare/audio.py              # report from the cache only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("D:/deepfake-data/prepared_audio")
V6_SCORES = (
    Path.home()
    / "OneDrive/Desktop/Ips-Hsk/runs_gpu/20261210-042347_kaggle-t4_audio_v6_scores"
    / "runs/audio-wav2vec2-ft-mlaad-real/scores.csv.gz"
)
CACHE = Path("D:/deepfake-data/features/merge/probe_audio.parquet")
PROBE_CONFIG = ROOT / "src/mediaforensics/weights/xlsr300m-speech-probe-v1/config.json"
PROBE_FEATURES = Path.home() / ".cache/mediaforensics/audio/features/wav2vec2-xls-r-300m"
ASV19_RAW = Path(
    "D:/deepfake-data/raw/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA/data/"
    "test-00000-of-00009.parquet"
)
ASV19_REPO = "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA"
ASV19_PROTOCOL = "protocols/ASVspoof2019.LA.cm.eval.trl.txt"
OUT_DIR = ROOT / "docs/evaluation/merge"
LOG = ROOT / "logs/audio-scoring.log"

SEED = 0


def _home_relative(path: Path) -> str:
    """Show a path under the home folder as ~/..., so reports carry no user name."""
    try:
        return "~/" + path.resolve().relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return str(path)


PROBE_THRESHOLD = 0.351
V6_THRESHOLD = 0.5
AUC_MARGIN = 0.01
V6_SYSTEMS = frozenset(f"A{i:02d}" for i in range(1, 7))  # ASVspoof 2019 train A01-A06

# Evaluation sets in scoring order (small first, so partial results arrive early).
SETS = ("asvspoof_eval", "realmix", "modern_tts", "for_norm", "in_the_wild")
DISPLAY = ("in_the_wild", "modern_tts", "for_norm", "asvspoof_eval", "realmix")  # report order
SET_NAMES = {
    "in_the_wild": "In-the-Wild",
    "modern_tts": "Modern TTS",
    "for_norm": "Fake-or-Real (norm)",
    "asvspoof_eval": "ASVspoof 2019 LA eval",
    "realmix": "Real speech mix (test)",
}
GROUPED = frozenset({"in_the_wild", "asvspoof_eval"})  # halves keep a speaker together
TRAINING_SETS = ("asvspoof_train", "asvspoof5", "mlaad")  # both models trained on these
REAL_ONLY_ABSENT = ("LibriSpeech", "People's Speech")
MODERN_TTS_KOKORO = "hg"  # file prefix of Kokoro in the Modern TTS set (Ips-Hsk TTS_NAMES)

log = logging.getLogger("compare.audio")


# ---------------------------------------------------------------- clip table and exclusions


def probe_train_systems(config_path: Path) -> list[str]:
    """Spoof system names the probe trained on, as listed in its config."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    return sorted(cfg["training"]["train_systems"])


def asv19_protocol() -> dict[str, str]:
    """utterance ID -> system (``bonafide`` for real) from the ASVspoof 2019 LA eval protocol."""
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(
            ASV19_REPO, ASV19_PROTOCOL, repo_type="dataset", local_files_only=True
        )
    except Exception:  # not cached yet
        path = hf_hub_download(ASV19_REPO, ASV19_PROTOCOL, repo_type="dataset")
    systems: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            systems[parts[1]] = "bonafide" if parts[4] == "bonafide" else parts[3]
    return systems


def asvspoof_eval_ids(meta: list[dict[str, str]]) -> list[str]:
    """Rebuild the utterance IDs behind Ips-Hsk's asvspoof_eval rows.

    Ips-Hsk's prepare_audio.py keeps every real clip of the raw shard in file order, then
    ``df[label == 1].sample(n_real, random_state=0)`` fakes. pandas' sample draws
    ``RandomState(0).choice(n, size, replace=False)``, replayed here; the speaker of every row
    is checked against meta.csv (the waveforms were also checked to match bit for bit).
    """
    import pyarrow.parquet as pq

    table = pq.read_table(ASV19_RAW, columns=["label", "notes"])
    label = np.asarray(table.column("label").to_pylist())
    notes = [json.loads(s) for s in table.column("notes").to_pylist()]
    real, fake = np.flatnonzero(label == 0), np.flatnonzero(label == 1)
    pick = np.random.RandomState(0).choice(len(fake), size=len(real), replace=False)
    order = np.concatenate([real, fake[pick]])
    if len(order) != len(meta):
        raise RuntimeError("asvspoof_eval: rebuilt row count does not match meta.csv")
    for i, row in enumerate(meta):
        if notes[order[i]]["speaker_id"] != row["group"] or int(label[order[i]]) != int(
            row["label"]
        ):
            raise RuntimeError(f"asvspoof_eval: rebuilt row {i} does not match meta.csv")
    return [notes[j]["utterance_id"] for j in order]


def probe_seen_clips(features_dir: Path, source: str) -> dict[str, set[str]]:
    """Clip IDs of ``source`` the probe used for training and for validation (calibration)."""
    seen: dict[str, set[str]] = {}
    for split in ("train-train", "val-clean"):
        ids: set[str] = set()
        for f in sorted((features_dir / split / "parts").glob(f"{source}--*.npz")):
            with np.load(f) as part:
                if "clip_id" in part.files:
                    ids.update(str(c) for c in part["clip_id"].tolist())
        seen[split] = ids
    return seen


def load_clips(data_root: Path, probe_systems: list[str], features_dir: Path) -> list[dict]:
    """One row per clip of every evaluation set, with its exclusion reason (or None)."""
    asv_names = {s for s in probe_systems if re.fullmatch(r"A\d\d", s)}
    asv_excluded = asv_names | V6_SYSTEMS
    probe_asv = probe_seen_clips(features_dir, "asv19")
    probe_peoples = probe_seen_clips(features_dir, "peoples")
    peoples_recordings = {c.rsplit("_", 1)[0] for ids in probe_peoples.values() for c in ids}
    if not probe_asv["train-train"]:
        log.warning(
            "probe feature cache not found in %s: clip-ID overlap not checked", features_dir
        )
    protocol = asv19_protocol()
    clips: list[dict] = []
    for name in SETS:
        with (data_root / name / "meta.csv").open(encoding="utf-8", newline="") as fh:
            meta = list(csv.DictReader(fh))
        utt = asvspoof_eval_ids(meta) if name == "asvspoof_eval" else [""] * len(meta)
        for idx, row in enumerate(meta):
            label = int(row["label"])
            system = protocol[utt[idx]] if name == "asvspoof_eval" else row["method"]
            reason = None  # brief exclusions
            overlap = None  # extra: the probe saw this exact clip
            if name == "asvspoof_eval":
                if label == 1 and system in asv_excluded:
                    reason = "asv19 system trained on by " + (
                        "both"
                        if system in asv_names and system in V6_SYSTEMS
                        else "probe"
                        if system in asv_names
                        else "v6"
                    )
                elif utt[idx] in probe_asv["train-train"]:
                    overlap = "probe training clip"
                elif utt[idx] in probe_asv["val-clean"]:
                    overlap = "probe validation clip"
            elif name == "modern_tts" and row["method"] == MODERN_TTS_KOKORO:
                reason = "Kokoro (probe trained on it)"
            elif name == "realmix":
                if row["split"] != "test":
                    reason = "realmix train split (v6 trained on it)"
                elif row["method"] == "peoples_speech" and (
                    row["group"].split(":", 1)[1] in peoples_recordings
                ):
                    overlap = "People's Speech recording in probe training/validation"
            clips.append(
                {
                    "set": name,
                    "idx": idx,
                    "label": label,
                    "method": row["method"],
                    "system": system,
                    "group": row["group"],
                    "utterance_id": utt[idx],
                    "excluded": reason,
                    "overlap": overlap,
                }
            )
    return clips


def assign_halves(clips: list[dict]) -> None:
    """Split each set 50/50 with seed 0 (by speaker where known, else stratified by label)."""
    for name in SETS:
        rows = [c for c in clips if c["set"] == name and c["excluded"] is None]
        rng = np.random.default_rng(SEED)
        if name in GROUPED:
            groups = sorted({c["group"] for c in rows})
            size = {g: 0 for g in groups}
            for c in rows:
                size[c["group"]] += 1
            first: set[str] = set()
            filled = 0
            for g in (groups[i] for i in rng.permutation(len(groups))):
                if filled < len(rows) / 2:
                    first.add(g)
                    filled += size[g]
            for c in rows:
                c["half"] = "decision" if c["group"] in first else "report"
        else:
            for label in (0, 1):
                part = [c for c in rows if c["label"] == label]
                perm = rng.permutation(len(part))
                for rank, i in enumerate(perm):
                    part[i]["half"] = "decision" if rank < len(part) / 2 else "report"


# ---------------------------------------------------------------- probe scoring (resumable)


def read_cache(path: Path) -> dict[tuple[str, int], dict]:
    if not path.is_file():
        return {}
    import pyarrow.parquet as pq

    return {(r["set"], int(r["idx"])): r for r in pq.read_table(path).to_pylist()}


def write_cache(path: Path, rows: dict[tuple[str, int], dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    ordered = [rows[k] for k in sorted(rows)]
    pq.write_table(pa.Table.from_pylist(ordered), tmp)
    tmp.replace(path)


def score_probe(clips: list[dict], data_root: Path, cache_path: Path, flush_every: int) -> None:
    from mediaforensics.audio.analyzer import AudioAnalyzer

    cache = read_cache(cache_path)
    todo = [c for c in clips if c["excluded"] is None and (c["set"], c["idx"]) not in cache]
    log.info("probe scoring: %d cached, %d to score", len(cache), len(todo))
    if not todo:
        return
    analyzer = AudioAnalyzer.from_settings()
    runtime = analyzer.detector.runtime if analyzer.detector else "none"
    log.info("probe loaded (runtime=%s)", runtime)
    waves: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    for n, c in enumerate(todo, 1):
        if c["set"] not in waves:
            waves[c["set"]] = np.load(data_root / c["set"] / "wave.npy", mmap_mode="r")
        x = np.asarray(waves[c["set"]][c["idx"]], dtype=np.float32) / 32768
        row: dict[str, Any] = {"set": c["set"], "idx": c["idx"], "runtime": runtime, "error": None}
        try:
            s = analyzer.score_samples(x, 16000)
            row.update(
                logit=float(s.model.logit),
                probability_ai=float(s.model.probability_ai),
                windows=int(s.model.windows),
                windows_used=int(s.model.windows_used),
            )
        except ValueError as err:  # too little audio after trimming silence
            row.update(logit=None, probability_ai=None, windows=0, windows_used=0, error=str(err))
        row["scored_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cache[(c["set"], c["idx"])] = row
        if n % flush_every == 0 or n == len(todo):
            write_cache(cache_path, cache)
            rate = n / (time.perf_counter() - t0)
            log.info(
                "scored %d/%d (%s idx %d); %.2f clips/s, about %.0f min left",
                n,
                len(todo),
                c["set"],
                c["idx"],
                rate,
                (len(todo) - n) / rate / 60,
            )


# ---------------------------------------------------------------- metrics and decision


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def auc_eer(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(roc_auc_score(y, s)), float((fpr[i] + fnr[i]) / 2)


COMBINED_THRESHOLD_LOGIT = float(
    (logit(np.array(PROBE_THRESHOLD)) + logit(np.array(V6_THRESHOLD))) / 2
)


def set_metrics(rows: list[dict]) -> dict[str, Any]:
    y = np.array([r["label"] for r in rows])
    scores = {
        "probe": np.array([r["probe_logit"] for r in rows]),
        "v6": logit(np.array([r["v6_score"] for r in rows])),
    }
    scores["combined"] = (scores["probe"] + scores["v6"]) / 2
    thresholds = {
        "probe": float(logit(np.array(PROBE_THRESHOLD))),
        "v6": float(logit(np.array(V6_THRESHOLD))),
        "combined": COMBINED_THRESHOLD_LOGIT,
    }
    out: dict[str, Any] = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}
    for model, s in scores.items():
        m: dict[str, Any] = {}
        if out["n_fake"] and out["n_real"]:
            m["auc"], m["eer"] = auc_eer(y, s)
        if out["n_real"]:
            m["false_alarm"] = float((s[y == 0] >= thresholds[model]).mean())
        if out["n_fake"]:
            m["detected"] = float((s[y == 1] >= thresholds[model]).mean())
        out[model] = m
    return out


def evaluate(clips: list[dict], use_overlap_rule: bool) -> dict[str, Any]:
    sets: dict[str, Any] = {}
    for name in DISPLAY:
        kept = [
            c
            for c in clips
            if c["set"] == name
            and c["excluded"] is None
            and not (use_overlap_rule and c["overlap"])
            and c.get("probe_logit") is not None
            and c.get("v6_score") is not None
        ]
        sets[name] = {
            "name": SET_NAMES[name],
            "kind": "fakes" if any(c["label"] == 1 for c in kept) else "real_only",
            **{h: set_metrics([c for c in kept if c["half"] == h]) for h in ("decision", "report")},
            "all": set_metrics(kept),
        }
    return sets


def decide(sets: dict[str, Any]) -> dict[str, Any]:
    """Apply the brief's rules on the decision half; check the report half.

    Per set, a model "wins" by higher AUC (sets with fakes) or a lower false-alarm share at its
    own threshold (real-only sets). "Beats both" is read per set, following the design spec's
    anti-goal ("the merged system scores worse on any test set than the best of its parts").
    Order, following the design spec:

    - ``adopt_v6`` if v6 beats the probe on every set (decision half).
    - Otherwise, if each wins somewhere, the combined score is tested: ``adopt_combined`` if its
      AUC beats both models on every decision-half set with fakes, and on the report half no
      set's AUC is more than 0.01 below the better of the two models.
    - Otherwise ``keep_probe`` (also when the probe is as good or better everywhere).

    The mean AUC over sets is kept as an informational figure only; it is not part of the rule.
    """
    fake_sets = [k for k, v in sets.items() if v["kind"] == "fakes"]
    real_sets = [k for k, v in sets.items() if v["kind"] == "real_only"]
    wins: dict[str, str] = {}
    for k in fake_sets:
        d = sets[k]["decision"]
        wins[k] = "v6" if d["v6"]["auc"] > d["probe"]["auc"] else "probe"
    for k in real_sets:
        d = sets[k]["decision"]
        wins[k] = "v6" if d["v6"]["false_alarm"] < d["probe"]["false_alarm"] else "probe"
    beats_both = {
        k: sets[k]["decision"]["combined"]["auc"]
        > max(sets[k]["decision"]["probe"]["auc"], sets[k]["decision"]["v6"]["auc"])
        for k in fake_sets
    }
    report_gap = {
        k: sets[k]["report"]["combined"]["auc"]
        - max(sets[k]["report"]["probe"]["auc"], sets[k]["report"]["v6"]["auc"])
        for k in fake_sets
    }
    report_ok = all(g >= -AUC_MARGIN for g in report_gap.values())
    v6_everywhere = all(w == "v6" for w in wins.values())
    probe_everywhere = all(w == "probe" for w in wins.values())
    if v6_everywhere:
        decision = "adopt_v6"
    elif not probe_everywhere and all(beats_both.values()) and report_ok:
        decision = "adopt_combined"
    else:
        decision = "keep_probe"
    mean_auc = {
        m: float(np.mean([sets[k]["decision"][m]["auc"] for k in fake_sets]))
        for m in ("probe", "v6", "combined")
    }
    return {
        "decision": decision,
        "rule": "combined must beat both models on every decision-half set with fakes (per set)",
        "winner_per_set_decision_half": wins,
        "v6_beats_probe_on_every_set": v6_everywhere,
        "probe_as_good_or_better_on_every_set": probe_everywhere,
        "combined_beats_both_per_set_decision_half": beats_both,
        "combined_beats_both_on_every_set_decision_half": all(beats_both.values()),
        "combined_auc_minus_best_single_report_half": report_gap,
        "combined_within_0_01_on_report_half": report_ok,
        "informational_not_the_rule": {
            "mean_auc_decision_half": mean_auc,
            "combined_mean_auc_beats_both": mean_auc["combined"]
            > max(mean_auc["probe"], mean_auc["v6"]),
        },
    }


def attach_v6(clips: list[dict], v6_path: Path) -> dict[str, int]:
    import pyarrow.csv as pacsv

    table = pacsv.read_csv(v6_path).to_pydict()
    v6: dict[tuple[str, int], tuple[float, int, str]] = {}
    for role, s, idx, label, score in zip(
        table["role"], table["set"], table["idx"], table["label"], table["score"], strict=True
    ):
        v6[(s, int(idx))] = (float(score), int(label), role)
    missing = 0
    for c in clips:
        hit = v6.get((c["set"], c["idx"]))
        if hit is None:
            missing += c["excluded"] is None
            continue
        if hit[1] != c["label"]:
            raise RuntimeError(f"label mismatch between v6 scores and meta.csv at {c['set']}")
        c["v6_score"], c["v6_role"] = hit[0], hit[2]
    return {"kept_clips_without_v6_score": missing}


def attach_probe(clips: list[dict], cache_path: Path) -> dict[str, int]:
    cache = read_cache(cache_path)
    missing = errors = 0
    for c in clips:
        r = cache.get((c["set"], c["idx"]))
        if r is None:
            missing += c["excluded"] is None
        elif r.get("logit") is None:
            errors += 1
        else:
            c["probe_logit"], c["probe_prob"] = r["logit"], r["probability_ai"]
    return {"kept_clips_without_probe_score": missing, "probe_errors": errors}


def exclusion_summary(clips: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in DISPLAY:
        rows = [c for c in clips if c["set"] == name]
        reasons: dict[str, int] = {}
        overlaps: dict[str, int] = {}
        for c in rows:
            if c["excluded"]:
                reasons[c["excluded"]] = reasons.get(c["excluded"], 0) + 1
            elif c["overlap"]:
                overlaps[c["overlap"]] = overlaps.get(c["overlap"], 0) + 1
        kept = [c for c in rows if c["excluded"] is None and not c["overlap"]]
        out[name] = {
            "total": len(rows),
            "excluded_by_brief": reasons,
            "excluded_probe_saw_clip": overlaps,
            "kept": len(kept),
            "kept_real": sum(c["label"] == 0 for c in kept),
            "kept_fake": sum(c["label"] == 1 for c in kept),
            "kept_by_half": {
                h: sum(c.get("half") == h for c in kept) for h in ("decision", "report")
            },
        }
        if name == "asvspoof_eval":
            systems: dict[str, int] = {}
            for c in kept:
                if c["label"] == 1:
                    systems[c["system"]] = systems.get(c["system"], 0) + 1
            out[name]["kept_fake_systems"] = dict(sorted(systems.items()))
    return out


# ---------------------------------------------------------------- report


def fmt(x: float | None, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def table(sets: dict[str, Any], half: str) -> list[str]:
    lines = [
        "| Set | Real / fake | Probe AUC | v6 AUC | Combined AUC | Probe EER | v6 EER | "
        "Combined EER |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in sets.values():
        if v["kind"] != "fakes":
            continue
        h = v[half]
        lines.append(
            f"| {v['name']} | {h['n_real']} / {h['n_fake']} | {fmt(h['probe'].get('auc'))} | "
            f"{fmt(h['v6'].get('auc'))} | {fmt(h['combined'].get('auc'))} | "
            f"{fmt(h['probe'].get('eer'), True)} | {fmt(h['v6'].get('eer'), True)} | "
            f"{fmt(h['combined'].get('eer'), True)} |"
        )
    lines += [
        "",
        "| Real-only set | Real clips | Probe flagged (at 0.351) | v6 flagged (at 0.5) | "
        "Combined flagged |",
        "|---|---|---|---|---|",
    ]
    for v in sets.values():
        if v["kind"] != "real_only":
            continue
        h = v[half]
        lines.append(
            f"| {v['name']} | {h['n_real']} | {fmt(h['probe']['false_alarm'], True)} | "
            f"{fmt(h['v6']['false_alarm'], True)} | {fmt(h['combined']['false_alarm'], True)} |"
        )
    return lines


def false_alarm_table(sets: dict[str, Any], half: str) -> list[str]:
    lines = [
        "| Set | Probe flagged real (0.351) | v6 flagged real (0.5) | Probe caught fakes | "
        "v6 caught fakes |",
        "|---|---|---|---|---|",
    ]
    for v in sets.values():
        if v["kind"] != "fakes":
            continue
        h = v[half]
        lines.append(
            f"| {v['name']} | {fmt(h['probe']['false_alarm'], True)} | "
            f"{fmt(h['v6']['false_alarm'], True)} | {fmt(h['probe']['detected'], True)} | "
            f"{fmt(h['v6']['detected'], True)} |"
        )
    return lines


def reasoning(result: dict[str, Any]) -> str:
    d = result["decision_detail"]
    sets = result["sets"]
    wins = d["winner_per_set_decision_half"]
    v6_sets = [sets[k]["name"] for k, w in wins.items() if w == "v6"]
    probe_sets = [sets[k]["name"] for k, w in wins.items() if w == "probe"]
    text = (
        f"On the decision half the probe wins on {len(probe_sets)} of {len(wins)} sets"
        f" ({', '.join(probe_sets) or 'none'}) and v6 on {len(v6_sets)}"
        f" ({', '.join(v6_sets) or 'none'}). "
    )
    if result["decision"] == "adopt_v6":
        text += "v6 beats the probe on every set, so v6 replaces it."
    elif d["probe_as_good_or_better_on_every_set"]:
        text += (
            "The probe is as good or better on every set, so, as the design says, the "
            "combined score is not considered and v6 is not ported."
        )
    elif result["decision"] == "adopt_combined":
        text += (
            "Each model wins somewhere; the combined score beats both models on every "
            "decision-half set with fakes and stays within 0.01 AUC of the better model on "
            "every set of the report half, so it is adopted."
        )
    else:
        behind = [
            f"{sets[k]['name']} (combined {sets[k]['decision']['combined']['auc']:.3f}, probe "
            f"{sets[k]['decision']['probe']['auc']:.3f}, v6 {sets[k]['decision']['v6']['auc']:.3f})"
            for k, ok in d["combined_beats_both_per_set_decision_half"].items()
            if not ok
        ]
        worst = min(d["combined_auc_minus_best_single_report_half"].items(), key=lambda kv: kv[1])
        text += "Each model wins somewhere, so the combined score was tested, but it " + (
            f"does not beat both models on {', '.join(behind)} in the decision half"
            if behind
            else f"loses {-worst[1]:.3f} AUC on {sets[worst[0]]['name']} in the report half "
            "(more than 0.01)"
        )
        text += (
            ". Adopting it would make the system score worse on that set than the best of its "
            "parts, which the design lists as an anti-goal, so the probe is kept and v6 is not "
            "ported."
        )
    mean = d["informational_not_the_rule"]["mean_auc_decision_half"]
    text += (
        f" (For information only, not the rule: mean AUC over the sets with fakes on the "
        f"decision half is probe {mean['probe']:.3f}, v6 {mean['v6']:.3f}, combined "
        f"{mean['combined']:.3f}.)"
    )
    return text


def write_markdown(result: dict[str, Any], path: Path) -> None:
    ex = result["exclusions"]
    sets = result["sets"]
    lines = [
        "# Audio head-to-head: XLS-R probe vs Ips-Hsk audio v6",
        "",
        f"Decision: **`{result['decision']}`**",
        "",
        "- **Probe:** frozen XLS-R 300M + logistic probe (`xlsr300m-speech-probe-v1`), scored "
        f"here through `AudioAnalyzer.score_samples` (runtime {result['probe_runtime']}).",
        "- **v6:** Ips-Hsk audio v6, a fine-tuned wav2vec2-base; per-clip scores taken from "
        "its scores CSV (`audio-wav2vec2-ft-mlaad-real`), not re-run.",
        "- **Combined:** the mean of the probe's calibrated log-odds and v6's `logit(score)`; "
        "nothing fitted. Its threshold for false alarms is the mean of the two thresholds' "
        "log-odds (probability "
        + f"{1 / (1 + math.exp(-COMBINED_THRESHOLD_LOGIT)):.3f}); the brief defines none, and "
        "it is used only for the false-alarm figures (the real speech mix), not in the AUC rule.",
        "- **Clips:** the Ips-Hsk prepared clips (16 kHz, silence-trimmed, 6 s); both models "
        "see the same samples. Script: `scripts/compare/audio.py`.",
        "",
        "## Exclusions",
        "",
        "Only clips neither model trained on are compared. Sets dropped whole: "
        + ", ".join(f"`{s}`" for s in TRAINING_SETS)
        + " (both models trained on them).",
        "",
        "| Set | Clips | Excluded (brief rules) | Excluded (probe saw the clip) | "
        "Kept (real / fake) "
        "| Decision / report half |",
        "|---|---|---|---|---|---|",
    ]
    for name, e in ex.items():
        brief = "; ".join(f"{k}: {v}" for k, v in e["excluded_by_brief"].items()) or "0"
        seen = "; ".join(f"{k}: {v}" for k, v in e["excluded_probe_saw_clip"].items()) or "0"
        lines.append(
            f"| {SET_NAMES[name]} | {e['total']} | {brief} | {seen} | "
            f"{e['kept']} ({e['kept_real']} / {e['kept_fake']}) | "
            f"{e['kept_by_half']['decision']} / {e['kept_by_half']['report']} |"
        )
    asv = ex["asvspoof_eval"]
    lines += [
        "",
        "- **ASVspoof 2019 systems.** The probe's `config.json` lists spoof systems "
        f"{', '.join(result['probe_asv_names'])} under `training.train_systems`; with v6's "
        "A01-A06 these fakes are excluded. Kept fake systems: "
        + ", ".join(f"{k} ({v})" for k, v in asv["kept_fake_systems"].items())
        + ".",
        "- **Disagreement with the model card.** `docs/MODEL_CARD_AUDIO.md` reports ASVspoof "
        "2019 A10 and A17-A19 as held out. The config is the authority here, so A17-A19 are "
        "excluded. The config merges ASVspoof 2019 and ASVspoof 5 attack names in one list, "
        "and its counts show the A17-A22 entries are ASVspoof 5 attacks: A07-A09, A11, A12, "
        "A14-A16 add up to `asv19:spoof` = 799 and A17-A22 to `asv5:spoof` = 441. So excluding "
        "ASVspoof 2019 A17 and A18 is conservative (the probe never trained on them); A19 is "
        "the same algorithm as A06, which v6 trained on, so it would be excluded anyway. The "
        "fake side of this set is therefore A10 and A13 only.",
        "- **Clips the probe saw (beyond the brief).** The asvspoof_eval rows were mapped back "
        "to ASVspoof utterance IDs (rebuilding Ips-Hsk's seeded sampling; every waveform "
        "matched bit for bit) and compared with the probe's own training and validation clips "
        "(its feature cache). The probe trained on part of the same ASVspoof 2019 eval shard, "
        "so those exact clips are dropped from the primary analysis. "
        "The realmix test People's Speech recordings were checked the same way.",
        "- **Modern TTS:** Kokoro (file prefix `hg`) dropped; the probe trained on MLAAD's Kokoro.",
        "- **Real speech mix:** only the `test` split (v6 trained on the rest); it is real-only, "
        "so it is compared on false alarms, not AUC. Its People's Speech part comes from "
        "recordings the probe never trained on, but the probe did train on other People's "
        "Speech recordings (and v6 on other realmix recordings).",
        "- **LibriSpeech and People's Speech as their own real-only sets:** absent. They are not "
        "in the prepared clip sets and v6 has no scores for them (and the probe trained on both "
        "corpora).",
        "",
        "## Results: decision half",
        "",
        *table(sets, "decision"),
        "",
        "## Results: report half",
        "",
        *table(sets, "report"),
        "",
        "Real clips flagged and fakes caught at each model's own threshold, report half:",
        "",
        *false_alarm_table(sets, "report"),
        "",
        "## Decision",
        "",
        f"**`{result['decision']}`.** " + reasoning(result),
        "",
        "Rules (applied on the decision half, checked on the report half): `adopt_v6` only if "
        "v6 beats the probe on every set (higher AUC; on real-only sets fewer false alarms). "
        "If each model wins somewhere, `adopt_combined` only if the combined score's AUC beats "
        "both models on **every** decision-half set with fakes (read per set, not on the mean) "
        "and on the report half it is never more than 0.01 AUC below the better model of a "
        "set. Otherwise `keep_probe`. The per-set reading follows the design's anti-goal: "
        '"The merged system scores worse on any test set than the best of its parts" is a '
        "failure even if it runs.",
        "",
        "Sensitivity: with only the brief's exclusions (keeping the ASVspoof 2019 clips the "
        f"probe saw), the decision is `{result['sensitivity_brief_exclusions_only']['decision']}`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--v6-scores", type=Path, default=V6_SCORES)
    ap.add_argument("--cache", type=Path, default=CACHE, help="probe score cache (parquet)")
    ap.add_argument("--probe-config", type=Path, default=PROBE_CONFIG)
    ap.add_argument(
        "--probe-features",
        type=Path,
        default=PROBE_FEATURES,
        help="the probe's feature cache, to find clips it trained on",
    )
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--score", action="store_true", help="score clips missing from the cache")
    ap.add_argument("--score-only", action="store_true", help="score, then stop (no report)")
    ap.add_argument("--flush-every", type=int, default=100)
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.log, "a", "utf-8")],
    )
    systems = probe_train_systems(args.probe_config)
    clips = load_clips(args.data_root, systems, args.probe_features)
    assign_halves(clips)
    if args.score or args.score_only:
        score_probe(clips, args.data_root, args.cache, args.flush_every)
        if args.score_only:
            return 0
    coverage = {**attach_probe(clips, args.cache), **attach_v6(clips, args.v6_scores)}
    if coverage["kept_clips_without_probe_score"] or coverage["kept_clips_without_v6_score"]:
        log.error("missing scores: %s (run with --score)", coverage)
        return 1
    runtime = {r.get("runtime") for r in read_cache(args.cache).values()}

    sets = evaluate(clips, use_overlap_rule=True)
    detail = decide(sets)
    sens_sets = evaluate(clips, use_overlap_rule=False)
    sens = decide(sens_sets)
    result: dict[str, Any] = {
        "decision": detail["decision"],
        "decision_detail": detail,
        "sets": sets,
        "exclusions": exclusion_summary(clips),
        "excluded_sets": list(TRAINING_SETS),
        "real_only_sets_absent": list(REAL_ONLY_ABSENT),
        "probe_asv_names": sorted(s for s in systems if re.fullmatch(r"A\d\d", s)),
        "v6_asv_systems": sorted(V6_SYSTEMS),
        "thresholds": {
            "probe": PROBE_THRESHOLD,
            "v6": V6_THRESHOLD,
            "combined_logit": COMBINED_THRESHOLD_LOGIT,
        },
        "seed": SEED,
        "probe_runtime": ", ".join(sorted(str(r) for r in runtime)),
        "coverage": coverage,
        "sensitivity_brief_exclusions_only": {
            "decision": sens["decision"],
            "decision_detail": sens,
            "sets": sens_sets,
        },
        "sources": {
            "v6_scores": _home_relative(args.v6_scores),
            "clips": str(args.data_root),
            "probe_cache": str(args.cache),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "audio.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    write_markdown(result, args.out_dir / "audio.md")
    log.info("decision: %s (sensitivity: %s)", result["decision"], sens["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
