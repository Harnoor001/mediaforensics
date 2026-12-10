"""Audio detector, fusion, analyzer, report, API, CLI, splits, training and extraction."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("soundfile")
pytest.importorskip("av")

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mediaforensics.analyzer import Analyzer
from mediaforensics.api.app import create_app
from mediaforensics.audio import api as audio_api
from mediaforensics.audio.analyzer import AudioAnalyzer, score_waveform
from mediaforensics.audio.config import AudioSettings
from mediaforensics.audio.datasets import (
    ASV5_HELDOUT,
    ASV19_HELDOUT,
    assign,
    mlaad_system_role,
)
from mediaforensics.audio.detector import FeatureSpec, flatten
from mediaforensics.audio.fusion import flagged_spans, fuse
from mediaforensics.audio.report import build_audio_pdf
from mediaforensics.audio.schemas import AudioAnalysisResult, WindowScore
from mediaforensics.audio.train import AudioFeatureSet, calibrate, train_probe
from mediaforensics.config import Settings
from mediaforensics.detectors.probe import LinearProbe
from mediaforensics.schemas import Evidence, Verdict

from .audio_helpers import (
    add_riff_info,
    speechlike,
    stub_detector,
    wav_bytes,
    with_silence,
)


@pytest.fixture
def audio_settings(tmp_path: Path) -> AudioSettings:
    return AudioSettings(weights_dir=tmp_path / "w", max_upload_mb=2, data_dir=tmp_path / "a")


@pytest.fixture
def analyzer(audio_settings: AudioSettings) -> AudioAnalyzer:
    return AudioAnalyzer(audio_settings, stub_detector())


def test_flatten_orders_layer_stat_dim() -> None:
    pooled = np.arange(2 * 2 * 2 * 3, dtype=np.float32).reshape(2, 2, 2, 3)
    assert flatten(pooled, "mean+std").shape == (2, 12)
    assert flatten(pooled, "mean")[0].tolist() == [0, 1, 2, 6, 7, 8]
    assert flatten(pooled, "std")[0].tolist() == [3, 4, 5, 9, 10, 11]
    with pytest.raises(ValueError):
        flatten(pooled, "max")


def test_detector_timeline_and_clip_score() -> None:
    det = stub_detector()
    x = with_silence(speechlike(9.0), 0.5, 1.0)
    out = det.score(x)
    m = out.model
    assert m.windows == len(out.timeline) == 4  # 9 s of speech, 4 s windows, 2 s hop
    assert m.trimmed_lead_s == pytest.approx(0.4, abs=0.11)
    assert out.timeline[0].start_s == pytest.approx(m.trimmed_lead_s)
    assert all(w.used for w in out.timeline)
    raw_mean = np.mean([det.probe.config.platt_a * 0 + w.logit for w in out.timeline])
    assert m.logit == pytest.approx(raw_mean, abs=1e-3)  # identity Platt in the stub
    assert m.max_window_probability >= m.probability_ai - 1e-9
    with pytest.raises(ValueError):
        det.score(np.zeros(4_000, np.float32) + 0.1)


def test_score_samples_accepts_any_rate_and_channels(analyzer: AudioAnalyzer) -> None:
    rate = 44_100
    x = speechlike(3.0, rate=rate)
    mono = analyzer.score_samples(x, rate)
    stereo = analyzer.score_samples(np.stack([x, x], axis=1), rate)
    assert mono.model.probability_ai == pytest.approx(stereo.model.probability_ai, abs=1e-5)
    ws = score_waveform(x, rate, analyzer)
    assert ws.probability_ai == pytest.approx(mono.model.probability_ai)


def _ev(code: str, direction: str = "ai", strength: str = "strong") -> Evidence:
    return Evidence(
        source="container",
        code=code,
        title=code,
        detail="",
        direction=direction,  # type: ignore[arg-type]
        strength=strength,  # type: ignore[arg-type]
    )


def test_fusion_bands_and_declarations() -> None:
    det = stub_detector()
    model = det.score(speechlike(5.0)).model
    for p, verdict in ((0.9, Verdict.LIKELY_AI_GENERATED), (0.1, Verdict.NO_AI_INDICATORS)):
        res = fuse(model.model_copy(update={"probability_ai": p}), [])
        assert res.verdict is verdict
    mid = fuse(model.model_copy(update={"probability_ai": 0.5}), [])
    assert mid.verdict is Verdict.INCONCLUSIVE
    declared = fuse(model.model_copy(update={"probability_ai": 0.1}), [_ev("meta.ai_tool")])
    assert declared.verdict is Verdict.AI_GENERATED
    assert declared.score >= 0.99
    no_model = fuse(None, [])
    assert no_model.verdict is Verdict.INCONCLUSIVE


def test_flagged_spans_merge_overlapping_windows() -> None:
    def w(a: float, b: float, p: float) -> WindowScore:
        return WindowScore(start_s=a, end_s=b, probability_ai=p, logit=0, speech_ratio=1, used=True)

    tl = [w(0, 4, 0.1), w(2, 6, 0.9), w(4, 8, 0.95), w(6, 10, 0.1), w(8, 12, 0.1)]
    tl.append(w(10, 14, 0.85))
    assert flagged_spans(tl, 0.8) == [(2, 8), (10, 14)]


def test_analyze_end_to_end_and_pdf(analyzer: AudioAnalyzer) -> None:
    data = add_riff_info(wav_bytes(with_silence(speechlike(6.0), 1.0, 0.5)), {"ICMT": "hi"})
    result = analyzer.analyze(data, "clip.wav")
    assert isinstance(result, AudioAnalysisResult)
    assert result.media_type == "audio"
    assert result.file.duration_s == pytest.approx(7.5, abs=0.01)
    assert result.file.sample_rate == 16_000
    assert result.model is not None and result.timeline
    assert result.evidence[0].code == "model.speech_score"
    assert {"decode", "forensics", "detector", "total"} <= set(result.timings_ms)
    AudioAnalysisResult.model_validate_json(result.model_dump_json())
    pdf = build_audio_pdf(result)
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000


def test_analyze_short_clip_reports_limitation(analyzer: AudioAnalyzer) -> None:
    result = analyzer.analyze(wav_bytes(speechlike(0.3)), "short.wav")
    assert result.model is None
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "not run" in result.limitations[0]


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, audio_settings: AudioSettings
) -> Iterator[TestClient]:
    monkeypatch.setenv("MF_AUDIO_MAX_UPLOAD_MB", "2")
    monkeypatch.setenv("MF_AUDIO_WEIGHTS_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(audio_api, "analyzer_factory", lambda s: AudioAnalyzer(s, stub_detector()))
    settings = Settings(weights_dir=tmp_path / "w", max_upload_mb=2, data_dir=tmp_path)
    from tests.helpers import StubDetector

    with TestClient(create_app(settings, Analyzer(settings, StubDetector(0.5)))) as c:
        yield c


def test_api_analyze_fetch_and_report(client: TestClient) -> None:
    health = client.get("/api/health").json()
    assert health["media"]["audio"]["loaded"] is False  # loads on first request
    r = client.post(
        "/api/v1/audio/analyze", files={"file": ("a.wav", wav_bytes(speechlike(5.0)), "audio/wav")}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["media_type"] == "audio" and body["timeline"]
    assert client.get("/api/health").json()["media"]["audio"]["loaded"] is True
    assert client.get(f"/api/v1/audio/analyses/{body['id']}").json()["id"] == body["id"]
    pdf = client.get(f"/api/v1/audio/analyses/{body['id']}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    # Audio ids are not image analyses, and vice versa.
    assert client.get(f"/api/v1/analyses/{body['id']}").status_code == 404
    assert client.get("/api/v1/audio/analyses/nope").status_code == 404


def test_api_rejects_bad_uploads(client: TestClient) -> None:
    r = client.post("/api/v1/audio/analyze", files={"file": ("a.txt", b"not audio" * 10)})
    assert r.status_code == 415
    big = b"RIFF" + b"\0" * (2 * 1024 * 1024 + 10)
    assert client.post("/api/v1/audio/analyze", files={"file": ("b.wav", big)}).status_code == 413


def test_api_serves_audio_page(client: TestClient) -> None:
    page = client.get("/api/v1/audio/app")
    assert page.status_code == 200
    assert "/api/v1/audio/analyze" in page.text


def test_api_model_info_without_weights(client: TestClient) -> None:
    assert client.get("/api/v1/audio/model").json() == {"available": False, "weights": "none"}


def test_api_falls_back_to_forensics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def broken(_: AudioSettings) -> AudioAnalyzer:
        raise RuntimeError("no weights")

    monkeypatch.setattr(audio_api, "analyzer_factory", broken)
    settings = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path)
    from tests.helpers import StubDetector

    with TestClient(create_app(settings, Analyzer(settings, StubDetector(0.5)))) as c:
        r = c.post("/api/v1/audio/analyze", files={"file": ("a.wav", wav_bytes(speechlike(2.0)))})
        assert r.status_code == 200
        assert r.json()["model"] is None
        assert c.get("/api/health").json()["media"]["audio"]["model_error"] == "no weights"


def test_cli_analyze_without_model(tmp_path: Path) -> None:
    from mediaforensics.audio.cli import app

    path = tmp_path / "x.wav"
    path.write_bytes(wav_bytes(speechlike(2.0)))
    result = CliRunner().invoke(app, ["analyze", str(path), "--no-model", "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.output)
    assert body["verdict"] == "inconclusive"
    bad = tmp_path / "x.txt"
    bad.write_bytes(b"plain text, not audio")
    assert CliRunner().invoke(app, ["analyze", str(bad), "--no-model"]).exit_code == 2


def test_split_rules_keep_speakers_and_heldout_systems_apart() -> None:
    seen: dict[str, set[str]] = {}
    for spk in range(300):
        group = f"spk{spk}"
        a = assign("asv19", 0, "bonafide", group, "en", {})
        assert a is not None
        seen.setdefault(group, set()).add(a.split)
        for system in ASV19_HELDOUT:
            h = assign("asv19", 1, system, group, "en", {})
            assert h is None or (h.split == "test" and h.split == a.split)
        for system in ASV5_HELDOUT:
            h = assign("asv5", 1, system, group, "en", {})
            assert h is None or h.subset == "heldout"
    assert all(len(v) == 1 for v in seen.values())
    splits = [next(iter(v)) for v in seen.values()]
    assert 0.45 < splits.count("train") / len(splits) < 0.65
    assert assign("itw", 1, "x", "y", "en", {}).split == "test"  # type: ignore[union-attr]
    assert assign("mlaad", 1, "x", "b", "de", {}).subset == "de"  # type: ignore[union-attr]
    roles = {mlaad_system_role(f"sys{i}") for i in range(50)}
    assert roles == {"seen", "valsys", "heldout"}


def _synthetic_set(n: int, seed: int, shift: float) -> AudioFeatureSet:
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    x = rng.standard_normal((2 * n, 8)).astype(np.float32)
    win_clip = np.repeat(np.arange(n), 2)
    x[:, 0] += shift * y[win_clip]
    clips = {
        "label": y,
        "source": np.array(["asv19"] * n),
        "system": np.where(y == 1, "A07", "bonafide"),
        "subset": np.where(y == 1, "seen", "bonafide"),
        "clip_id": np.array([f"c{i}" for i in range(n)]),
    }
    for col in ("speaker", "language", "codec"):
        clips[col] = np.array(["x"] * n)
    for col in ("duration_s", "speech_s", "lead_s", "trail_s", "native_sr", "level_db"):
        clips[col] = rng.random(n)
    return AudioFeatureSet(x, win_clip, np.ones(2 * n, np.float32), np.array(["none"] * n), clips)


def test_clip_logits_ignore_quiet_windows() -> None:
    fs = _synthetic_set(4, 0, 1.0)
    fs.win_speech[:] = [1, 0, 1, 1, 0, 0, 1, 0]
    z = np.array([1.0, 100.0, 2.0, 4.0, 7.0, 9.0, 5.0, 50.0])
    assert fs.clip_logits(z).tolist() == [1.0, 3.0, 8.0, 5.0]
    sub = fs.subset(np.array([False, True, False, True]))
    assert len(sub) == 2 and len(sub.x) == 4


def test_train_probe_round_trip(tmp_path: Path) -> None:
    train, val = _synthetic_set(200, 1, 2.0), _synthetic_set(120, 2, 2.0)
    spec = FeatureSpec(backbone="stub/speech", layers=[0, 1])
    probe = train_probe(train, val, spec, tmp_path, c_grid=(0.01, 0.1))
    cfg = probe.config
    assert cfg.validation_metrics["roc_auc"] > 0.9
    assert cfg.band_low <= cfg.threshold <= cfg.band_high
    loaded = LinearProbe.load(tmp_path)
    assert np.allclose(loaded.decision(val.x), probe.decision(val.x))
    assert FeatureSpec.load(tmp_path).layers == [0, 1]
    assert "train_systems" in cfg.training


def test_calibrate_bands_are_ordered() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(300), np.ones(300)].astype(int)
    z = np.r_[rng.normal(-2, 1, 300), rng.normal(2, 1, 300)]
    a, _b, t, low, high, p = calibrate(z, y)
    assert a > 0 and low <= t <= high
    assert (p[y == 0] >= high).mean() <= 0.021


def test_extract_writes_resumable_parts(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from mediaforensics.audio.extract import ExtractConfig, extract
    from mediaforensics.audio.train import load_features

    from .audio_helpers import StubBackbone

    raw = tmp_path / "raw" / "itw"
    raw.mkdir(parents=True)
    clips = [wav_bytes(speechlike(s, seed=i)) for i, s in enumerate((2.0, 5.0, 9.0, 0.2))]
    pq.write_table(
        pa.table(
            {
                "clip_id": [f"c{i}" for i in range(4)],
                "label": pa.array([0, 1, 1, 0], pa.int8()),
                "system": ["bonafide", "f", "f", "bonafide"],
                "speaker": ["s"] * 4,
                "group": ["s"] * 4,
                "language": ["en"] * 4,
                "extra": ["{}"] * 4,
                "audio": pa.array(clips, pa.binary()),
            }
        ),
        raw / "p0.parquet",
    )
    out = tmp_path / "feat"
    cfg = ExtractConfig("test", "clean", out, tmp_path, ("itw",), eval_windows=3, workers=2)
    backbone = StubBackbone()
    stats = extract(cfg, backbone)
    assert stats == {"parts": 1, "skipped": 0, "clips": 3, "windows": 1 + 2 + 3, "remaining": 0}
    assert extract(cfg, backbone)["skipped"] == 1  # resumes
    fs = load_features(out, [0, 1], "mean+std")
    assert len(fs) == 3 and fs.x.shape == (6, 16)
    assert set(fs.clips["subset"].tolist()) == {"wild"}
    train_cfg = ExtractConfig("test", "train", tmp_path / "f2", tmp_path, ("itw",), workers=2)
    assert extract(train_cfg, backbone)["windows"] == 1 + 1 + 2


def test_pooled_std_is_exact_and_fp16_safe() -> None:
    import torch

    from mediaforensics.audio.backbone import _PooledNet

    class Fake(torch.nn.Module):
        def forward(self, input_values: torch.Tensor, output_hidden_states: bool) -> object:
            h = input_values.reshape(1, -1, 4)
            return type("Out", (), {"hidden_states": (h, h * 3)})()

    x = torch.randn(1, 400)
    x[0, 0::4] *= 2000.0  # one "massive activation" dimension
    out = _PooledNet(Fake(), (0, 1))(x)
    h = x.reshape(1, -1, 4)
    assert torch.allclose(out[0, 0, 0], h.mean(dim=1)[0])
    assert torch.allclose(out[0, 0, 1], h.std(dim=1, unbiased=False)[0], rtol=1e-4)
    half = _PooledNet(Fake(), (0,))(x.half())
    assert torch.isfinite(half).all()
