from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from mediaforensics.detectors.linear_head import LinearHead, fit_temperature
from mediaforensics.licensing import LicenseError
from mediaforensics.training.evaluate import evaluate, to_markdown, write_report
from mediaforensics.training.features import FeatureSet
from mediaforensics.training.train import train_head
from tests.conftest import REGISTRY
from tests.helpers import BACKBONE, synthetic_features


@pytest.fixture(scope="module")
def head() -> LinearHead:
    return train_head(
        synthetic_features(seed=0),
        synthetic_features(seed=1),
        policy="commercial",
        registry_path=REGISTRY,
    )


def test_trained_head_separates_and_records_metadata(head: LinearHead) -> None:
    m = head.meta["val_metrics"]
    assert m["auc"] > 0.85
    assert head.meta["backbone"] == BACKBONE
    assert head.meta["license_policy"] == "commercial"
    assert head.meta["datasets"] == ["open_images_v7", "self_generated"]
    assert head.temperature > 0
    thr = head.thresholds
    assert 0.5 <= thr["ai_threshold"] <= 1.0
    assert thr["real_threshold"] <= thr["ai_threshold"]


def test_head_save_load_roundtrip(head: LinearHead, tmp_path: Path) -> None:
    path = head.save(tmp_path / "head")
    assert path.suffix == ".npz" and path.with_suffix(".json").exists()
    loaded = LinearHead.load(path)
    x = synthetic_features(seed=5).X
    np.testing.assert_allclose(loaded.predict_proba(x), head.predict_proba(x))
    assert loaded.meta["head_id"] == head.meta["head_id"]
    assert loaded.version.startswith(head.meta["head_id"])


def test_head_rejects_wrong_dimension(head: LinearHead) -> None:
    with pytest.raises(ValueError, match="expected 16-d"):
        head.logits(np.zeros((1, 8)))


def test_temperature_recovers_overconfidence() -> None:
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, 20000)
    labels = (rng.random(20000) < expit(true_logits)).astype(int)
    t = fit_temperature(5.0 * true_logits, labels)
    assert 4.0 < t < 6.0


def test_commercial_policy_blocks_research_data() -> None:
    research = synthetic_features(real_dataset="genimage", fake_dataset="genimage")
    with pytest.raises(LicenseError, match="genimage"):
        train_head(research, research, policy="commercial", registry_path=REGISTRY)


def test_research_policy_records_warnings() -> None:
    research = synthetic_features(real_dataset="genimage", fake_dataset="genimage")
    head = train_head(research, research, policy="research", registry_path=REGISTRY)
    assert head.meta["licence_warnings"] == ["dataset 'genimage' is not cleared for commercial use"]


def test_mismatched_backbones_rejected() -> None:
    train = synthetic_features()
    val = synthetic_features(seed=1)
    val.meta["backbone"] = "other/backbone"
    with pytest.raises(ValueError, match="backbone"):
        train_head(train, val, policy="research", registry_path=REGISTRY)


def test_single_class_training_rejected() -> None:
    fs = synthetic_features()
    real_only = fs.subset(fs.y == 0)
    with pytest.raises(ValueError, match="both real and AI"):
        train_head(real_only, fs, policy="research", registry_path=REGISTRY)


def test_evaluate_reports_unseen_generators(head: LinearHead, tmp_path: Path) -> None:
    test = synthetic_features(seed=7, generators=("sdxl_base_1_0", "brand_new_model"))
    result = evaluate(head, test)
    assert result["per_generator"]["brand_new_model"]["seen_in_training"] is False
    assert result["unseen_generators"]["generators"] == ["brand_new_model"]
    assert "(unseen)" in to_markdown(result, "t")
    json_path, md_path = write_report(result, tmp_path, "test")
    assert json_path.exists() and md_path.exists()


def test_feature_set_roundtrip(tmp_path: Path) -> None:
    fs = synthetic_features(n_per_class=10)
    fs.save(tmp_path / "f.npz")
    loaded = FeatureSet.load(tmp_path / "f.npz")
    np.testing.assert_array_equal(loaded.X, fs.X)
    assert list(loaded.generator) == list(fs.generator)
    assert loaded.meta == fs.meta
