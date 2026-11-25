"""Pixel-level edit detector: geometry, detector, fusion, data and training (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mediaforensics.analyzer import Analyzer
from mediaforensics.api.app import create_app
from mediaforensics.augment import random_patch_degrade, screenshot
from mediaforensics.config import Settings
from mediaforensics.data import picobanana
from mediaforensics.detectors.edit import PatchProbeDetector, patch_map
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.fusion import DECLARED_SCORE_FLOOR, edit_evidence, fuse, model_evidence
from mediaforensics.imaging import cap_long_side, patch_boxes, patch_grid, patch_views
from mediaforensics.report.pdf import build_pdf
from mediaforensics.schemas import Evidence, ModelScore, Verdict
from mediaforensics.training.evaluate_edit import evaluate_edit_detector
from mediaforensics.training.patches import (
    collect_items,
    extract_patch_features,
    image_scores,
    load_patch_features,
)
from mediaforensics.training.train_edit import train_edit_probe

from .helpers import FakeBackbone, StubDetector, StubEditDetector, jpeg_bytes, make_probe, png_bytes

# --- geometry -----------------------------------------------------------------


def test_patch_grid_scales_with_size_and_is_capped() -> None:
    assert patch_grid(300, 300, max_per_side=3) == (2, 2)
    assert patch_grid(1536, 1024, max_per_side=3) == (2, 3)
    assert patch_grid(4000, 4000, max_per_side=3) == (3, 3)


def test_patch_boxes_cover_edges_and_stay_inside() -> None:
    boxes = patch_boxes(1000, 600, rows=2, cols=3)
    assert len(boxes) == 6
    assert min(b[0] for b in boxes) == 0 and max(b[2] for b in boxes) == 1000
    assert min(b[1] for b in boxes) == 0 and max(b[3] for b in boxes) == 600
    assert all(b[2] - b[0] == 224 and b[3] - b[1] == 224 for b in boxes)


def test_patch_views_cap_native_resolution_and_handle_tiny_images() -> None:
    big = Image.new("RGB", (3000, 2000), "gray")
    frame, boxes, crops = patch_views(big, max_side=1536, max_per_side=3)
    assert max(frame.size) == 1536
    assert len(crops) == len(boxes) == 6
    assert all(c.size == (224, 224) for c in crops)
    tiny = Image.new("RGB", (120, 90), "gray")
    frame, boxes, crops = patch_views(tiny, max_side=1536, max_per_side=3)
    assert min(frame.size) == 224
    assert len(crops) == len(set(boxes)) >= 1
    exact = Image.new("RGB", (224, 224), "gray")
    assert len(patch_views(exact, max_side=1536, max_per_side=3)[2]) == 1


def test_cap_long_side_never_upscales() -> None:
    img = Image.new("RGB", (400, 300))
    assert cap_long_side(img, 1000) is img
    assert cap_long_side(img, 200).size == (200, 150)


def test_patch_augmentation_is_deterministic_and_bounded() -> None:
    img = Image.new("RGB", (3000, 1500), "white")
    a = random_patch_degrade(img, np.random.default_rng(1))
    b = random_patch_degrade(img, np.random.default_rng(1))
    assert a.size == b.size
    assert max(a.size) <= 2048
    shot = screenshot(Image.new("RGB", (1000, 800)))
    assert shot.size[0] < 1000 and shot.mode == "RGB"


def test_patch_map_keeps_probabilities() -> None:
    boxes = patch_boxes(600, 400, 2, 3)
    flat = patch_map([0.3] * len(boxes), boxes, (600, 400))
    assert np.allclose(flat, 0.3, atol=1e-5)
    hot = patch_map([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], boxes, (600, 400))
    assert hot.max() > 0.5 and hot.min() < 0.1
    assert hot[:, -10:].mean() > hot[:, :10].mean()  # the hot patch is top-right


# --- detector -----------------------------------------------------------------


def test_patch_probe_detector_scores_mean_patch_logit() -> None:
    probe = make_probe(input="native-patches", max_side=512, max_per_side=3)
    det = PatchProbeDetector(probe, FakeBackbone())  # type: ignore[arg-type]
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (400, 600, 3), np.uint8))
    out = det.predict(img, explain=True)
    assert out.patches == 4
    assert 0.0 <= out.probability <= 1.0
    # 600x400 is capped to 512x341 first; the map has one cell per 8 px.
    assert out.frame_size == (512, 341)
    assert out.heatmap is not None and out.heatmap.shape == (43, 64)
    assert len(out.patch_probabilities) == out.patches
    assert out.probability == pytest.approx(float(probe.calibrate(out.logit)))


def test_patch_probe_detector_rejects_global_probe() -> None:
    with pytest.raises(ValueError, match="native-patches"):
        PatchProbeDetector(make_probe(), FakeBackbone())  # type: ignore[arg-type]


def test_probe_config_round_trip_and_ignores_unknown_keys(tmp_path: Path) -> None:
    probe = make_probe(input="native-patches", max_side=1536, max_per_side=3)
    probe.save(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["added_in_a_future_version"] = True
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    loaded = LinearProbe.load(tmp_path)
    assert loaded.config.input == "native-patches"
    assert loaded.config.max_side == 1536


# --- fusion -------------------------------------------------------------------


def _score(p: float, name: str = "m") -> ModelScore:
    return ModelScore(
        name=name,
        version="1",
        backbone="b",
        runtime="r",
        probability_ai=p,
        logit=0.0,
        threshold=0.5,
        band_low=0.2,
        band_high=0.75,
        crops=4,
    )


def _ev(code: str, direction: str, strength: str, source: str = "c2pa") -> Evidence:
    return Evidence(
        source=source,  # type: ignore[arg-type]
        code=code,
        title=code,
        detail="",
        direction=direction,  # type: ignore[arg-type]
        strength=strength,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("content", "edit", "verdict"),
    [
        (0.05, 0.95, Verdict.LIKELY_AI_EDITED),
        (0.95, 0.95, Verdict.LIKELY_AI_GENERATED),
        (0.95, 0.05, Verdict.LIKELY_AI_GENERATED),
        (0.05, 0.05, Verdict.NO_AI_INDICATORS),
        (0.05, 0.5, Verdict.INCONCLUSIVE),
        (0.5, 0.05, Verdict.INCONCLUSIVE),
    ],
)
def test_fusion_combines_both_detectors(content: float, edit: float, verdict: Verdict) -> None:
    result = fuse(_score(content), [], _score(edit))
    assert result.verdict is verdict
    assert result.score == pytest.approx(max(content, edit), abs=1e-6)


def test_fusion_edit_verdict_explains_the_pattern() -> None:
    result = fuse(_score(0.04), [], _score(0.97))
    assert "photo editor" in result.summary
    assert "4%" in result.summary and "97%" in result.summary


def test_declared_ai_sets_score_floor() -> None:
    declared = _ev("c2pa.ai_generated", "ai", "strong")
    result = fuse(_score(0.01), [declared], _score(0.01))
    assert result.verdict is Verdict.AI_GENERATED
    assert result.score >= DECLARED_SCORE_FLOOR
    assert "Screenshots" in result.summary


def test_edit_evidence_strengths() -> None:
    assert edit_evidence(_score(0.97)).strength == "strong"
    assert edit_evidence(_score(0.8)).direction == "ai"
    assert edit_evidence(_score(0.1)).direction == "authentic"
    assert edit_evidence(_score(0.1)).strength == "weak"
    assert edit_evidence(_score(0.5)).direction == "neutral"
    assert edit_evidence(_score(0.5)).code == "model.edit_score"
    assert model_evidence(_score(0.5)).code == "model.score"


# --- analyzer, API and report -------------------------------------------------


@pytest.fixture
def edit_analyzer(settings: Settings) -> Analyzer:
    return Analyzer(
        settings,
        detector=StubDetector(probability=0.05),
        edit_detector=StubEditDetector(probability=0.95),
    )


def test_analyzer_reports_edit_detector(edit_analyzer: Analyzer) -> None:
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (240, 320, 3), np.uint8))
    result = edit_analyzer.analyze(jpeg_bytes(img), "photo.jpg", explain=True)
    assert result.verdict is Verdict.LIKELY_AI_EDITED
    assert result.edit_model is not None and result.edit_model.crops == 4
    assert result.edit_model.patch_probabilities is not None
    assert [e.code for e in result.evidence[:2]] == ["model.score", "model.edit_score"]
    assert result.edit_heatmap_png and result.edit_heatmap_png.startswith("data:image/png")
    assert "edit_detector" in result.timings_ms
    pdf = build_pdf(result, img)
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000


def test_api_exposes_edit_detector(settings: Settings, edit_analyzer: Analyzer) -> None:
    app = create_app(settings, analyzer=edit_analyzer)
    with TestClient(app) as client:
        assert client.head("/").status_code == 200
        health = client.get("/api/health").json()
        assert health["edit_detector_loaded"] is True
        model = client.get("/api/v1/model").json()
        assert model["edit_detector"]["input"] == "native-patches"
        img = Image.new("RGB", (300, 240), "teal")
        res = client.post(
            "/api/v1/analyze?explain=false",
            files={"file": ("x.png", png_bytes(img), "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["verdict"] == "likely_ai_edited"
        assert body["edit_model"]["probability_ai"] == pytest.approx(0.95)
        assert body["edit_heatmap_png"] is None


def test_analyzer_without_edit_detector_keeps_old_behaviour(settings: Settings) -> None:
    analyzer = Analyzer(settings, detector=StubDetector(probability=0.05))
    img = Image.new("RGB", (300, 240), "teal")
    result = analyzer.analyze(png_bytes(img), "x.png")
    assert result.edit_model is None
    assert result.verdict is Verdict.NO_AI_INDICATORS


# --- data ---------------------------------------------------------------------


def test_picobanana_record_selection() -> None:
    assert picobanana.is_stylized("Convert person to 2D anime/manga style (identity-preserving)")
    assert picobanana.is_human("Clothing edit (change color/outfit)")
    assert not picobanana.is_human("Remove an existing object")
    assert picobanana.flickr_id("https://farm4.staticflickr.com/1328/570597649_073_o.jpg") == (
        "570597649"
    )
    records = [
        {"output_image": f"images/positive-edit/{i}.png", "edit_type": t}
        for i, t in enumerate(
            ["Pose tweak (minor plausible change)"] * 5
            + ["Remove an existing object"] * 20
            + ["Photo to cartoon/sketch/comic"] * 5
        )
    ]
    chosen = picobanana.select_records(records, 10, human_share=0.4, seed=0)
    assert len(chosen) == 10
    assert sum(picobanana.is_human(r["edit_type"]) for r in chosen) == 4
    assert not any(picobanana.is_stylized(r["edit_type"]) for r in chosen)


def test_download_pair_writes_files_and_manifest_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = Image.new("RGB", (64, 48), "red")

    def fake_fetch(url: str, *args: Any, **kwargs: Any) -> bytes:
        return png_bytes(img) if url.endswith(".png") else jpeg_bytes(img)

    monkeypatch.setattr(picobanana, "_fetch", fake_fetch)
    rec = {
        "output_image": "images/positive-edit/7.png",
        "edit_type": "Clothing edit (change color/outfit)",
        "image_id": "abc",
        "summarized_text": "red shirt",
    }
    entry = picobanana.download_pair(rec, tmp_path)
    assert entry is not None and entry["id"] == "7" and entry["human"] is True
    assert (tmp_path / "7_edit.png").is_file() and (tmp_path / "7_src.jpg").is_file()

    def broken_fetch(url: str, *args: Any, **kwargs: Any) -> bytes:
        return b"not an image"

    monkeypatch.setattr(picobanana, "_fetch", broken_fetch)
    rec2 = dict(rec, output_image="images/positive-edit/8.png")
    assert picobanana.download_pair(rec2, tmp_path) is None
    assert not (tmp_path / "8_edit.png").exists()


# --- training pipeline --------------------------------------------------------


def _make_dataset(root: Path, pairs: int = 40, raw: int = 30) -> None:
    """Edits are brighter and noisier than their sources; raw AI files likewise."""
    rng = np.random.default_rng(0)
    edits = root / "edits" / "picobanana"
    edits.mkdir(parents=True)
    with (edits / "records.jsonl").open("w") as f:
        for i in range(pairs):
            base = rng.integers(20, 120, (260, 300, 3)).astype(np.uint8)
            Image.fromarray(base).save(edits / f"{i}_src.jpg", quality=95)
            edited = np.clip(base.astype(int) + 90 + rng.integers(0, 60, base.shape), 0, 255)
            Image.fromarray(edited.astype(np.uint8)).save(edits / f"{i}_edit.png")
            kind = "Pose tweak (minor plausible change)" if i % 3 == 0 else "Add a new object"
            f.write(json.dumps({"id": str(i), "edit_type": kind}) + "\n")
    for folder in ("openfake-train", "openfake-test"):
        d = root / "raw" / folder
        d.mkdir(parents=True)
        for i in range(raw):
            if i % 2:
                arr = rng.integers(150, 256, (240, 260, 3)).astype(np.uint8)
                Image.fromarray(arr).save(d / f"ai-flux-{i}.png")
            else:
                arr = rng.integers(0, 110, (240, 260, 3)).astype(np.uint8)
                Image.fromarray(arr).save(d / f"real-laion-{i}.jpg", quality=92)


def test_collect_items_splits_pairs_together(tmp_path: Path) -> None:
    _make_dataset(tmp_path, pairs=30, raw=10)
    items = collect_items(tmp_path)
    by_group: dict[str, set[str]] = {}
    for it in items:
        if it.source == "edits":
            by_group.setdefault(it.group, set()).add(it.split)
    assert all(len(splits) == 1 for splits in by_group.values())
    assert {it.split for it in items if it.source == "openfake-test"} == {"outside"}
    assert {it.label for it in items} == {0, 1}
    assert any(it.human for it in items)


def test_patch_pipeline_trains_and_evaluates(tmp_path: Path) -> None:
    _make_dataset(tmp_path)
    features = tmp_path / "edit-features"
    extract_patch_features(
        tmp_path, features, FakeBackbone(), max_side=512, max_per_side=2, part_size=50
    )  # type: ignore[arg-type]
    parts = sorted(features.glob("part-*.npz"))
    assert parts
    # A second run finds nothing left to do.
    extract_patch_features(tmp_path, features, FakeBackbone(), max_side=512, max_per_side=2)  # type: ignore[arg-type]
    assert sorted(features.glob("part-*.npz")) == parts

    pf = load_patch_features(features)
    assert set(np.unique(pf.view)) >= {"train", "clean"}
    clean = pf.view == "clean"
    scores = image_scores(pf, np.ones(len(pf)), clean)
    assert np.allclose(scores.score, 1.0)
    assert len(scores.key) == len(set(pf.key[clean]))

    weights = tmp_path / "weights"
    probe = train_edit_probe(features, weights)
    assert probe.config.input == "native-patches"
    assert probe.config.max_side == 512
    assert probe.config.validation_metrics["roc_auc"] > 0.9
    assert probe.config.band_low <= probe.config.threshold <= probe.config.band_high

    out = tmp_path / "eval"
    summary = evaluate_edit_detector(features, weights, out, with_content=False)
    assert (out / "metrics.json").is_file() and (out / "README.md").is_file()
    assert summary["sets"]["edits"]["views"]["clean"]["roc_auc"] > 0.9
    assert summary["edit_types"]
