"""Dataset sampling, feature loading, probe training and evaluation (no network)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from mediaforensics.data.openfake import RowGroupRef, plan_row_groups, read_row_group
from mediaforensics.training.features import load_view
from mediaforensics.training.metrics import best_threshold, binary_metrics

from .helpers import noise_image


def test_plan_is_deterministic_and_spreads_over_shards() -> None:
    shards = [f"s{i}" for i in range(20)]

    def sizes_for(paths: list[str]) -> list[list[int]]:
        return [[50, 50, 50] for _ in paths]

    a = plan_row_groups(shards, 400, sizes_for, seed=3)
    b = plan_row_groups(shards, 400, sizes_for, seed=3)
    assert a == b
    assert sum(r.num_rows for r in a) >= 400
    assert len({r.path for r in a}) == len(a)  # one row group per shard on the first pass
    c = plan_row_groups(shards[:2], 10_000, sizes_for, seed=0)
    assert len(c) == 6  # exhausts both shards, no duplicates
    assert len(set(c)) == 6


def test_read_row_group_from_local_parquet(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    fsspec = pytest.importorskip("fsspec")
    buf = io.BytesIO()
    noise_image(16, 16).save(buf, format="PNG")
    table = pa.table(
        {
            "image": [{"bytes": buf.getvalue(), "path": None}, {"bytes": None, "path": None}],
            "label": ["fake", "real"],
            "model": ["flux.1-dev", "laion"],
            "type": ["base", "real"],
            "row_id": ["a", "b"],
        }
    )
    path = tmp_path / "x.parquet"
    pq.write_table(table, path, row_group_size=2)
    samples = read_row_group(fsspec.filesystem("file"), RowGroupRef(str(path), 0, 2))
    assert len(samples) == 1  # the row without bytes is skipped
    assert samples[0].label == 1
    assert samples[0].generator == "flux.1-dev"


def _write_part(directory: Path, view: str, n: int, seed: int, shift: float = 2.0) -> None:
    rng = np.random.default_rng(seed)
    labels = (np.arange(n) % 2).astype(np.int8)
    feats = rng.normal(size=(n, 16)) + labels[:, None] * shift
    gens = np.where(labels == 1, np.where(np.arange(n) % 4 == 1, "gen-a", "gen-b"), "real-src")
    arrays = {
        "label": labels,
        "generator": gens.astype(str),
        "kind": np.array(["image"] * n),
        "row_id": np.array([f"r{seed}-{i}" for i in range(n)]),
        "format": np.array(["PNG"] * n),
        "width": np.full(n, 512, np.int32),
        "height": np.full(n, 512, np.int32),
        f"feat_{view}": feats.astype(np.float16),
        f"idx_{view}": np.arange(n, dtype=np.int32),
    }
    if view == "clean":
        for extra in ("social", "heavy"):
            arrays[f"feat_{extra}"] = (feats[: n // 2] * 0.8).astype(np.float16)
            arrays[f"idx_{extra}"] = np.arange(n // 2, dtype=np.int32)
    (directory / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(directory / "parts" / f"part{seed}.npz", **arrays)


def test_load_view_concatenates_parts(tmp_path: Path) -> None:
    _write_part(tmp_path, "clean", 40, seed=1)
    _write_part(tmp_path, "clean", 30, seed=2)
    fs = load_view(tmp_path, "clean")
    assert fs.features.shape == (70, 16)
    assert load_view(tmp_path, "social").features.shape == (35, 16)
    with pytest.raises(FileNotFoundError):
        load_view(tmp_path, "train")


def test_metrics_on_separable_scores() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = binary_metrics(y, p, threshold=0.5, band_low=0.25, band_high=0.75)
    assert m["roc_auc"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["tpr_at_fpr_1pct"] == 1.0
    assert m["share_likely_ai"] == pytest.approx(2 / 6)
    assert m["precision_likely_ai"] == 1.0
    assert 0.3 <= best_threshold(y, p) <= 0.7


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    from mediaforensics.training import train as train_mod
    from mediaforensics.training.evaluate import evaluate_all

    features = tmp_path / "features"
    _write_part(features / "train", "train", 400, seed=1)
    _write_part(features / "validation", "clean", 200, seed=2)
    _write_part(features / "test", "clean", 200, seed=3, shift=1.5)
    _write_part(features / "reddit", "clean", 100, seed=4, shift=1.0)
    weights = tmp_path / "weights"
    # The synthetic features are 16-dimensional, not CLIP's 4864.
    probe = train_mod.train_probe(features, weights, version="9.9.9", portraits=False)
    assert probe.config.feature_dim == 16
    assert probe.config.validation_metrics["roc_auc"] > 0.9
    assert probe.config.band_low <= probe.config.threshold <= probe.config.band_high
    out = tmp_path / "eval"
    summary = evaluate_all(features, weights, out)
    assert set(summary) == {
        "validation",
        "test",
        "test_subset",
        "test_social",
        "test_heavy",
        "reddit",
    }
    subset_n = json.loads((out / "metrics.json").read_text())["sets"]["test_subset"]["metrics"]["n"]
    assert subset_n == 100  # the rows that also have recompressed views
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["sets"]["test"]["groups"]
    # The default recipe also trains on validation, so its row must be out-of-fold:
    # the same calibrated scores the training step used, not in-sample ones.
    assert probe.config.training["pooled_validation"] is True
    # Asymmetric bands: stricter (1%) real-image tail for the "likely AI" edge.
    assert probe.config.training["band_rule"] == {
        "likely_ai_edge_real_tail": 0.01,
        "no_indicators_edge_ai_tail": 0.02,
    }
    assert metrics["sets"]["validation"]["title"].endswith(", out-of-fold")
    assert metrics["sets"]["validation"]["metrics"]["roc_auc"] == pytest.approx(
        probe.config.validation_metrics["roc_auc"]
    )
    for name in ("roc.png", "scores_test.png", "generators_test.png", "README.md"):
        assert (out / name).is_file()

    from mediaforensics.training.evaluate import headline_markdown, inject_between_markers

    readme = tmp_path / "README.md"
    readme.write_text("# T\n<!-- RESULTS:START -->\nSTALE-BLOCK\n<!-- RESULTS:END -->\nrest\n")
    assert inject_between_markers(readme, "RESULTS", headline_markdown(metrics, "eval/"))
    text = readme.read_text()
    assert "STALE-BLOCK" not in text
    assert "| OpenFake test (unseen generators) |" in text
    assert text.endswith("rest\n")
    assert not inject_between_markers(tmp_path / "missing.md", "RESULTS", "x")


def test_group_table_splits_sources_that_hold_both_classes() -> None:
    from mediaforensics.training.evaluate import MIN_GROUP, group_table
    from mediaforensics.training.features import FeatureSet

    n = max(MIN_GROUP, 10)
    labels = np.array([1] * n + [0] * n + [0] * n)
    gens = np.array(["reddit"] * (2 * n) + ["imagenet"] * n)
    fs = FeatureSet(
        features=np.zeros((3 * n, 2), dtype=np.float32),
        labels=labels,
        generators=gens,
        kinds=np.array(["image"] * (3 * n)),
        row_ids=np.array([str(i) for i in range(3 * n)]),
        formats=np.array(["JPEG"] * (3 * n)),
        widths=np.full(3 * n, 512),
        heights=np.full(3 * n, 512),
    )
    p = np.where(labels == 1, 0.9, 0.1)
    rows = {(r["group"], r["kind"]): r for r in group_table(fs, p, threshold=0.5)}
    assert rows[("reddit", "ai")]["n"] == n
    assert rows[("reddit", "ai")]["detection_rate"] == 1.0
    assert rows[("reddit", "ai")]["auc_vs_real"] == 1.0
    assert rows[("reddit", "real")]["false_positive_rate"] == 0.0
    assert rows[("imagenet", "real")]["n"] == n


def test_source_weights_balance_sources_and_classes() -> None:
    from mediaforensics.training.train import source_weights

    labels = np.array([1] * 90 + [1] * 10 + [0] * 50)
    sources = np.array(["big"] * 90 + ["small"] * 10 + ["real"] * 50)
    w = source_weights(labels, sources)
    assert w[labels == 1].sum() == pytest.approx(w[labels == 0].sum())
    assert w.sum() == pytest.approx(len(labels))
    # 1/sqrt(count): a source 9x larger gets 3x the total weight, not 9x.
    assert w[sources == "big"].sum() / w[sources == "small"].sum() == pytest.approx(3.0)


def test_v1_recipe_is_still_reproducible(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from mediaforensics.training import train as train_mod

    features = tmp_path / "features"
    _write_part(features / "train", "train", 300, seed=1)
    _write_part(features / "validation", "clean", 120, seed=2)
    probe = train_mod.train_probe(
        features, tmp_path / "w", version="1.0.0", balance_sources=False, pool_validation=False
    )
    t = probe.config.training
    assert t["pooled_validation"] is False and t["cv_folds"] is None
    assert t["n_train"] == 300
    assert t["sample_weighting"] == "class_weight=balanced"
