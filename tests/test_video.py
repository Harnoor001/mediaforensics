"""Video package: ingest, container forensics, aggregation, fusion, analyzer, API and CLI."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from mediaforensics.config import Settings
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig
from mediaforensics.errors import FileTooLargeError, UnsupportedFormatError
from mediaforensics.schemas import Evidence, Verdict
from mediaforensics.video.aggregate import (
    DEFAULT_BLOCKS,
    aggregate,
    aggregate_many,
    block_dims,
    frame_logits,
)
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.container import inspect_container, tool_matches
from mediaforensics.video.data.remote_zip import ZipMember, extract_member
from mediaforensics.video.data.sources import HELD_OUT_FAMILIES, prompt_bucket
from mediaforensics.video.detector import FaceScorer, VideoDetector
from mediaforensics.video.faces import FaceBox, FaceDetector, align, main_tracks, track_faces
from mediaforensics.video.frames import augmented_crops, model_crops
from mediaforensics.video.fusion import fuse_video
from mediaforensics.video.ingest import (
    InvalidVideoError,
    VideoLimits,
    VideoTooLongError,
    decode_frames,
    letterbox_box,
    load_video,
    sample_times,
    sniff_container,
)
from mediaforensics.video.schemas import VideoModelScore
from mediaforensics.video.transforms import reencode, synthetic_clip

D = 24  # stub backbone feature size


class StubBackbone:
    """Deterministic 'features' from coarse colour statistics of each crop."""

    model_id = "stub/clip"
    runtime = "stub"
    layers = (12, 16, 20, 24)
    feature_dim = D

    def __init__(self) -> None:
        self.w = np.random.default_rng(0).standard_normal((12, D)).astype(np.float32)

    def features(self, pixel_values: np.ndarray, batch_size: int = 16) -> np.ndarray:
        x = pixel_values.reshape(len(pixel_values), 3, 2, 112, 2, 112).mean(axis=(3, 5))
        return np.asarray(x.reshape(len(pixel_values), 12) @ self.w, dtype=np.float32)


def stub_probe(dim: int, *, bias: float = 0.0, training: dict | None = None) -> LinearProbe:
    rng = np.random.default_rng(1)
    cfg = ProbeConfig(
        backbone="stub/clip",
        layers=[12, 16, 20, 24],
        feature_dim=dim,
        version="0.1",
        created_utc="2026-01-01T00:00:00+00:00",
        threshold=0.5,
        band_low=0.2,
        band_high=0.8,
        training=training or {},
    )
    return LinearProbe(
        np.zeros(dim, np.float32),
        np.ones(dim, np.float32),
        (rng.standard_normal(dim) * 0.01).astype(np.float32),
        bias,
        cfg,
    )


def video_probe(bias: float = 0.0) -> LinearProbe:
    dim = sum(block_dims(D)[b] for b in DEFAULT_BLOCKS)
    return stub_probe(dim, bias=bias, training={"blocks": list(DEFAULT_BLOCKS), "n_frames": 16})


@pytest.fixture(scope="module")
def clip() -> bytes:
    return synthetic_clip(seconds=2.0, fps=24, size=(320, 240))


def vsettings(tmp_path: Path, **kw: object) -> VideoSettings:
    base = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "data", load_model=False)
    return VideoSettings(base=base, video_weights_dir=tmp_path / "vw", **kw)  # type: ignore[arg-type]


# ------------------------------------------------------------------ ingest


def test_sniff_container() -> None:
    assert sniff_container(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 8).label == "mp4"  # type: ignore[union-attr]
    assert sniff_container(b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 8).label == "mov"  # type: ignore[union-attr]
    assert sniff_container(b"\x1a\x45\xdf\xa3" + b"\x00" * 20 + b"webm").label == "webm"  # type: ignore[union-attr]
    assert sniff_container(b"\x1a\x45\xdf\xa3" + b"\x00" * 30).label == "mkv"  # type: ignore[union-attr]
    assert sniff_container(b"RIFF\x00\x00\x00\x00AVI LIST").label == "avi"  # type: ignore[union-attr]
    # Playlists and other FFmpeg inputs that can reference files are never opened.
    assert sniff_container(b"#EXTM3U\n#EXT-X-VERSION:3\n") is None
    assert sniff_container(b"ffconcat version 1.0\nfile /etc/passwd") is None


def test_probe_facts(clip: bytes) -> None:
    loaded = load_video(clip, "a.mp4")
    p = loaded.probe
    assert (p.width, p.height) == (320, 240)
    assert p.fps == pytest.approx(24.0)
    assert p.duration_s == pytest.approx(2.0, abs=0.1)
    assert p.codec == "h264"
    assert not p.has_audio
    assert len(loaded.sha256) == 64


def test_limits_and_bad_input(clip: bytes) -> None:
    with pytest.raises(FileTooLargeError):
        load_video(clip, "a.mp4", VideoLimits(max_bytes=1000))
    with pytest.raises(VideoTooLongError):
        load_video(clip, "a.mp4", VideoLimits(max_duration_s=1.0))
    with pytest.raises(FileTooLargeError):
        load_video(clip, "a.mp4", VideoLimits(max_pixels=1000))
    with pytest.raises(UnsupportedFormatError):
        load_video(b"not a video at all", "a.txt")
    with pytest.raises(InvalidVideoError):
        load_video(b"", "a.mp4")
    with pytest.raises(InvalidVideoError):
        load_video(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200, "broken.mp4")


def test_decode_frames_and_rotation() -> None:
    data = synthetic_clip(seconds=1.0, fps=12, size=(320, 240), rotation=90)
    loaded = load_video(data, "r.mp4")
    assert loaded.probe.rotation == 90
    assert (loaded.probe.width, loaded.probe.height) == (240, 320)
    frames = decode_frames(loaded, sample_times(loaded.probe.duration_s, 6))
    assert len(frames) == 6
    assert all(f.image.size == (240, 320) for f in frames)
    times = [f.time_s for f in frames]
    assert times == sorted(times)


def test_webm_and_frame_cap() -> None:
    data = synthetic_clip(
        seconds=1.0, fps=10, size=(160, 120), codec="libvpx-vp9", container="webm"
    )
    loaded = load_video(data, "a.webm")
    assert loaded.probe.container.label == "webm"
    with pytest.raises(InvalidVideoError):
        decode_frames(loaded, [0.95], limits=VideoLimits(max_decoded_frames=3))
    big = decode_frames(loaded, [0.5], max_side=64)
    assert max(big[0].image.size) == 64


def test_letterbox_trim() -> None:
    frames = []
    for i in range(4):
        arr = np.zeros((180, 320, 3), np.uint8)
        arr[:, 40:280] = 100 + i * 20
        frames.append(Image.fromarray(arr))
    left, top, right, bottom = letterbox_box(frames)
    assert 36 <= left <= 44 and 276 <= right <= 284
    assert (top, bottom) == (0, 180)
    crops = model_crops(frames)
    assert all(c.size == (224, 224) for c in crops)
    # The bars are gone: no black column at the crop edges.
    assert np.asarray(crops[0])[:, 0].mean() > 50


def test_augmented_crops_same_draw_for_every_frame() -> None:
    rng = np.random.default_rng(0)
    frames = [Image.fromarray(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8))] * 3
    crops = augmented_crops(frames, seed=7)
    assert len(crops) == 3 and all(c.size == (224, 224) for c in crops)
    a, b = (np.asarray(c, dtype=np.int16) for c in crops[:2])
    assert np.abs(a - b).mean() < 1.0  # identical frames, identical augmentation


# --------------------------------------------------------------- container


def test_tool_patterns() -> None:
    assert tool_matches(["OpenAI Sora"]) == ["OpenAI Sora"]
    assert "Google Veo" in tool_matches(["Created with Veo 3"])
    assert "Kling" in tool_matches(["Kuaishou Kling"])
    assert tool_matches(["Lavf62.12.103", "Core Media Video"]) == []
    assert tool_matches(["Wanda's holiday"]) == []


def test_container_evidence_from_tags() -> None:
    data = synthetic_clip(seconds=0.5, fps=10, tags={"artist": "OpenAI Sora"})
    loaded = load_video(data, "a.mp4")
    codes = {e.code: e for e in inspect_container(data, loaded.probe).evidence}
    assert codes["container.ai_tool"].strength == "strong"
    assert "container.reencoded" not in codes or codes["container.reencoded"].strength == "info"

    data = synthetic_clip(seconds=0.5, fps=10, tags={"comment": "made with Runway Gen-3"})
    loaded = load_video(data, "a.mp4")
    found = inspect_container(data, loaded.probe)
    assert {e.code for e in found.evidence} >= {"container.ai_mention", "container.reencoded"}
    assert found.fields["c2pa"]["present"] is False


@pytest.mark.parametrize(
    ("tags", "code"),
    [
        # People and studios that share a tool's name say nothing about AI.
        ({"artist": "Sora Tanaka"}, None),
        ({"artist": "Sora"}, None),
        ({"author": "Edited by Sora Tanaka"}, None),
        ({"copyright": "(c) 2026 Runway Fashion Week"}, None),
        ({"publisher": "Gemini Photo Studio"}, None),
        ({"title": "Interview with Sora Tanaka"}, None),
        ({"artist": "Not AI-generated"}, None),
        # A hint, not a declaration.
        ({"copyright": "Luma AI Films"}, "container.ai_mention"),
        ({"artist": "Made with Sora"}, "container.ai_mention"),
        ({"title": "Made with Sora"}, "container.ai_mention"),
        # The credit names only the tool, or says AI was used.
        ({"artist": "OpenAI Sora"}, "container.ai_tool"),
        ({"copyright": "(c) 2026 Pika Labs"}, "container.ai_tool"),
        ({"artist": "Generated with Kling AI"}, "container.ai_tool"),
        # Software tags hold no people's names, so they still count as they are.
        ({"encoder": "Sora"}, "container.ai_tool"),
    ],
)
def test_names_in_credits_are_not_declarations(
    clip: bytes, tags: dict[str, str], code: str | None
) -> None:
    probe = load_video(clip, "a.mp4").probe
    probe.format_tags = tags
    evidence = inspect_container(clip, probe).evidence
    assert [e.code for e in evidence if e.direction == "ai"] == ([code] if code else [])
    verdict = fuse_video(score(0.02), evidence).verdict
    declared = code == "container.ai_tool"
    assert verdict is (Verdict.AI_GENERATED if declared else Verdict.NO_AI_INDICATORS)


def test_camera_tags_are_weak_authentic(clip: bytes) -> None:
    loaded = load_video(clip, "a.mp4")
    probe = loaded.probe
    probe.format_tags = {
        "com.apple.quicktime.make": "Apple",
        "com.apple.quicktime.model": "iPhone 15 Pro",
        "com.apple.quicktime.location.ISO6709": "+52.37+004.89/",
    }
    ev = {e.code: e for e in inspect_container(clip, probe).evidence}
    assert ev["container.camera"].direction == "authentic"
    assert ev["container.camera"].strength == "weak"
    assert "GPS" in ev["container.camera"].detail


def test_xmp_source_type_in_mp4(clip: bytes) -> None:
    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description '
        b'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/'
        b'trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>'
    )
    raw = clip + xmp
    loaded = load_video(clip, "a.mp4")
    codes = {e.code for e in inspect_container(raw, loaded.probe).evidence}
    assert "xmp.ai_generated" in codes


# ------------------------------------------------------------- aggregation


def test_aggregate_shapes_and_frame_decomposition() -> None:
    rng = np.random.default_rng(0)
    f = rng.standard_normal((16, 4 * 1024 + 768)).astype(np.float32)
    dims = block_dims(f.shape[1])
    for blocks in (("mean",), ("mean", "std"), ("mean", "std", "max", "temporal")):
        assert aggregate(f, blocks).shape == (sum(dims[b] for b in blocks),)
    assert dims["temporal"] == 5 * 4 + 768
    vec = aggregate(f, DEFAULT_BLOCKS)
    dim = len(vec)
    mean, scale = rng.standard_normal(dim).astype(np.float32), np.full(dim, 2.0, np.float32)
    coef = rng.standard_normal(dim).astype(np.float32) * 0.01
    video_logit = float(((vec - mean) / scale) @ coef + 0.3)
    per_frame = frame_logits(f, vec, mean, scale, coef, 0.3, DEFAULT_BLOCKS)
    assert per_frame.shape == (16,)
    assert per_frame.mean() == pytest.approx(video_logit, abs=1e-3)
    assert aggregate_many(f[None], DEFAULT_BLOCKS).shape == (1, dim)


def test_single_frame_clip_aggregates() -> None:
    vec = aggregate(np.ones((1, D), np.float32), DEFAULT_BLOCKS)
    assert np.isfinite(vec).all()
    with pytest.raises(ValueError):
        aggregate(np.ones((0, D), np.float32))


# ------------------------------------------------------------------ fusion


def score(p: float, low: float = 0.2, high: float = 0.8) -> VideoModelScore:
    return VideoModelScore(
        name="m", version="1", backbone="b", runtime="r", probability_ai=p, logit=0.0,
        threshold=0.5, band_low=low, band_high=high, frames=16, method="x",
    )  # fmt: skip


def ev(code: str, direction: str = "ai", strength: str = "strong") -> Evidence:
    return Evidence(source="container", code=code, title=code, detail="d",
                    direction=direction, strength=strength)  # type: ignore[arg-type]  # fmt: skip


def test_fusion_verdicts() -> None:
    assert fuse_video(score(0.95), []).verdict is Verdict.LIKELY_AI_GENERATED
    assert fuse_video(score(0.05), []).verdict is Verdict.NO_AI_INDICATORS
    assert fuse_video(score(0.5), []).verdict is Verdict.INCONCLUSIVE
    assert fuse_video(None, []).verdict is Verdict.INCONCLUSIVE
    declared = fuse_video(score(0.05), [ev("c2pa.ai_generated")])
    assert declared.verdict is Verdict.AI_GENERATED and declared.score >= 0.99
    assert fuse_video(score(0.05), [ev("container.ai_tool")]).verdict is Verdict.AI_GENERATED
    face = fuse_video(score(0.05), [], face_model=score(0.97))
    assert face.verdict is Verdict.LIKELY_AI_EDITED
    assert fuse_video(score(0.05), [], face_model=score(0.5)).verdict is Verdict.INCONCLUSIVE
    camera = fuse_video(score(0.9), [ev("container.camera", "authentic", "weak")])
    assert "conflicts" in camera.summary


# --------------------------------------------------------------- analyzer


@pytest.fixture
def stub_analyzer(tmp_path: Path) -> VideoAnalyzer:
    backbone = StubBackbone()
    detector = VideoDetector(video_probe(bias=3.0), backbone, stub_probe(D))
    return VideoAnalyzer(vsettings(tmp_path), detector, FaceDetector(), None)


def test_analyzer_with_stub_models(stub_analyzer: VideoAnalyzer, clip: bytes) -> None:
    analysis = stub_analyzer.analyze(clip, "a.mp4")
    r = analysis.result
    assert r.media_type == "video"
    assert r.verdict is Verdict.LIKELY_AI_GENERATED
    assert r.model is not None and r.frame_baseline is not None
    assert r.frames_analyzed == 16 and len(r.timeline) == 16
    assert len(r.suspicious_frames) == 3
    assert r.suspicious_frames[0].thumbnail_jpeg.startswith("data:image/jpeg;base64,")
    assert r.evidence[0].code == "model.video_score"
    # The timeline's log-odds average back to the clip's score.
    logits = [np.log(p.probability_ai / (1 - p.probability_ai)) for p in r.timeline]
    assert stub_analyzer.detector is not None
    cfg = stub_analyzer.detector.probe.config
    clip_logit = cfg.platt_a * r.model.logit + cfg.platt_b
    assert float(np.mean(logits)) == pytest.approx(clip_logit, abs=1e-2)
    assert r.file.codec == "h264" and r.file.duration_s == pytest.approx(2.0, abs=0.1)
    assert analysis.poster is not None
    r.model_dump_json()

    from mediaforensics.video.report import build_video_pdf

    assert build_video_pdf(r, analysis.poster).startswith(b"%PDF")


def test_long_clip_gets_a_denser_timeline(stub_analyzer: VideoAnalyzer) -> None:
    data = synthetic_clip(seconds=30.0, fps=4, size=(160, 120))
    r = stub_analyzer.analyze(data, "long.mp4").result
    assert r.model is not None and r.model.frames == 16
    assert len(r.timeline) > 16
    assert r.timeline[-1].time_s > 25


def test_analyzer_without_model(tmp_path: Path, clip: bytes) -> None:
    analyzer = VideoAnalyzer(vsettings(tmp_path), None, None)
    r = analyzer.analyze(clip, "a.mp4").result
    assert r.verdict is Verdict.INCONCLUSIVE
    assert r.model is None and r.timeline == []
    assert "container" in r.summary.lower()


def test_face_scorer_requires_matching_dims() -> None:
    backbone = StubBackbone()
    scorer = FaceScorer(stub_probe(2 * D), backbone)
    p, _ = scorer.score_track(np.ones((4, D), np.float32))
    assert 0.0 < p < 1.0
    with pytest.raises(ValueError):
        FaceScorer(stub_probe(D), backbone)
    with pytest.raises(ValueError):
        VideoDetector(stub_probe(D, training={"blocks": ["mean", "std"]}), backbone)


# -------------------------------------------------------------------- faces


def _box(frame: int, x: float, size: float = 80.0) -> FaceBox:
    lms = np.array([[x + 25, 30], [x + 55, 30], [x + 40, 45], [x + 28, 60], [x + 52, 60]], float)
    return FaceBox(frame, frame * 0.5, (x, 10.0, size, size), lms.astype(np.float32), 0.9)


def test_tracking_links_moving_faces_and_separates_people() -> None:
    per_frame = [[_box(i, 20 + 6 * i), _box(i, 400 - 4 * i)] for i in range(6)]
    tracks = main_tracks(track_faces(per_frame), n_frames=6)
    assert len(tracks) == 2
    assert all(len(t.boxes) == 6 for t in tracks)
    # A one-off detection (a false positive) does not become a track.
    per_frame[2].append(_box(2, 800, 40))
    assert len(main_tracks(track_faces(per_frame), n_frames=6)) == 2


def test_alignment_and_blank_frame() -> None:
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    crop = align(img, _box(0, 50).landmarks)
    assert crop.size == (224, 224)
    assert FaceDetector().detect(Image.new("RGB", (320, 240))) == []


# ---------------------------------------------------------------------- data


def test_remote_zip_member_extraction() -> None:
    buf = io.BytesIO()
    payload = b"video bytes " * 500
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("videos/a.mp4", payload, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("videos/b.mp4", payload[:100], compress_type=zipfile.ZIP_STORED)
    raw = buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        infos = zf.infolist()
    for info, expect in zip(infos, (payload, payload[:100]), strict=True):
        member = ZipMember(info.filename, info.header_offset, info.compress_size,
                           info.file_size, info.compress_type, info.CRC)  # fmt: skip
        assert extract_member(raw[info.header_offset :], member) == expect
        bad = ZipMember(member.name, member.header_offset, member.compress_size,
                        member.file_size, member.compress_type, member.crc ^ 1)  # fmt: skip
        with pytest.raises(ValueError):
            extract_member(raw[info.header_offset :], bad)


def test_split_rules() -> None:
    assert prompt_bucket("0001") == prompt_bucket("0001")
    buckets = [prompt_bucket(f"{i:04d}") for i in range(2000)]
    share = {b: buckets.count(b) / len(buckets) for b in ("train", "val", "test")}
    assert 0.65 < share["train"] < 0.75 and 0.12 < share["test"] < 0.18
    assert {"Sora", "Kling", "Wan"} <= HELD_OUT_FAMILIES


def test_reencode_normalises_size_and_drops_tags() -> None:
    data = synthetic_clip(seconds=1.0, fps=10, size=(640, 360), tags={"artist": "OpenAI Sora"})
    out = reencode(data, max_side=320, crf=35)
    loaded = load_video(out, "s.mp4")
    assert max(loaded.probe.width, loaded.probe.height) == 320
    assert "artist" not in loaded.probe.format_tags


# ------------------------------------------------------------------ training


def test_train_and_load_video_probe(tmp_path: Path) -> None:
    from mediaforensics.training.features import load_view
    from mediaforensics.video.training.extract import load_clip_features
    from mediaforensics.video.training.frames_for_image import export_frames_for_image
    from mediaforensics.video.training.train import train_video_probe

    rng = np.random.default_rng(0)
    feats_root = tmp_path / "features"

    def write(view: str, split: str, n: int, offset: int) -> None:
        labels = np.tile([0, 1], n // 2)
        feats = rng.standard_normal((n, 16, D)).astype(np.float32)
        feats[labels == 1] += 0.8
        fam = np.where(labels == 1, np.where(np.arange(n) % 4 == 1, "LTX", "Pika"), "real")
        part = feats_root / view / "parts"
        part.mkdir(parents=True, exist_ok=True)
        np.savez(
            part / f"part-{offset:04d}.npz",
            feats=feats.astype(np.float16),
            times=np.zeros((n, 16), np.float32),
            clip_id=np.array([f"{view}-{split}-{i}" for i in range(n)]),
            label=labels.astype(np.int8),
            generator=fam,
            family=fam,
            split=np.full(n, split),
            source=np.full(n, "s"),
            codec=np.full(n, "h264"),
            width=np.full(n, 640),
            height=np.full(n, 360),
            bit_rate=np.full(n, 10**6),
            size=np.full(n, 10**6),
            fps=np.full(n, 24.0, np.float32),
            duration=np.full(n, 4.0, np.float32),
            has_audio=np.zeros(n, bool),
        )

    write("train", "train", 120, 0)
    write("clean", "val", 80, 1)
    assert len(load_clip_features(feats_root, "clean")) == 80
    probe = train_video_probe(feats_root, tmp_path / "weights", version="t")
    cfg = LinearProbe.load(tmp_path / "weights").config
    assert cfg.band_low <= cfg.threshold <= cfg.band_high
    assert cfg.validation_metrics["roc_auc"] > 0.9
    assert cfg.training["blocks"][0] == "mean"
    VideoDetector(probe, StubBackbone())  # dimensions line up with the backbone

    stats = export_frames_for_image(feats_root, tmp_path / "ffi")
    assert stats["rows"] == 120 * 16
    view = load_view(tmp_path / "ffi" / "train", "train")
    assert view.features.shape == (120 * 16, D)
    assert set(view.kinds.tolist()) == {"video_frame"}
    assert view.generators[0].startswith("video:")


# ------------------------------------------------------------------ API, CLI


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from mediaforensics.api.app import ApiContext, ResultStore
    from mediaforensics.video.api import create_router

    monkeypatch.setenv("MF_VIDEO_MAX_UPLOAD_MB", "1")
    ctx = ApiContext(settings=Settings(load_model=False), store=ResultStore(10))
    analyzer = VideoAnalyzer(vsettings(tmp_path), None, None)
    app = FastAPI()
    from mediaforensics.errors import AnalysisError

    @app.exception_handler(AnalysisError)
    async def _err(_: object, exc: AnalysisError):  # type: ignore[no-untyped-def]
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    app.include_router(create_router(ctx, analyzer), prefix="/api/v1/video")
    return TestClient(app)


def test_video_api_roundtrip(api_client: TestClient, clip: bytes) -> None:
    res = api_client.post("/api/v1/video/analyze", files={"file": ("a.mp4", clip, "video/mp4")})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["media_type"] == "video" and body["verdict"] == "inconclusive"
    assert api_client.get(f"/api/v1/video/analyses/{body['id']}").json()["id"] == body["id"]
    pdf = api_client.get(f"/api/v1/video/analyses/{body['id']}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert api_client.get("/api/v1/video/analyses/nope").status_code == 404
    bad = api_client.post(
        "/api/v1/video/analyze", files={"file": ("a.txt", b"hello", "text/plain")}
    )
    assert bad.status_code == 415
    big = api_client.post(
        "/api/v1/video/analyze", files={"file": ("a.mp4", b"\0" * (2 * 1024 * 1024), "video/mp4")}
    )
    assert big.status_code == 413
    assert api_client.get("/api/v1/video/model").json()["loaded"] is False
    page = api_client.get("/api/v1/video/ui")
    assert page.status_code == 200 and "/api/v1/video/analyze" in page.text


def test_video_router_is_mounted_by_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    from mediaforensics.analyzer import Analyzer
    from mediaforensics.api.app import create_app

    monkeypatch.setenv("MF_VIDEO_LOAD_MODEL", "0")
    monkeypatch.setenv("MF_VIDEO_FACES", "0")
    settings = Settings(load_model=False)
    with TestClient(create_app(settings, Analyzer(settings, None))) as client:
        data = synthetic_clip(seconds=1.0, fps=8)
        res = client.post("/api/v1/video/analyze", files={"file": ("a.mp4", data, "video/mp4")})
        assert res.status_code == 200, res.text
        health = client.get("/api/health").json()
        assert health["media"]["video"]["loaded"] is False


def test_cli_video_analyze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from mediaforensics.video.cli import app

    monkeypatch.setenv("MF_VIDEO_FACES", "0")
    path = tmp_path / "a.mp4"
    path.write_bytes(synthetic_clip(seconds=1.0, fps=8))
    report = tmp_path / "r.pdf"
    res = CliRunner().invoke(app, ["analyze", str(path), "--no-model", "--report", str(report)])
    assert res.exit_code == 0, res.output
    assert "Inconclusive" in res.output
    assert report.read_bytes().startswith(b"%PDF")
    res = CliRunner().invoke(app, ["analyze", str(path), "--no-model", "--json"])
    assert '"media_type": "video"' in res.output


def test_encoded_tool_markers() -> None:
    from mediaforensics.video.container import encoded_markers

    tags = {"metadata0": "ChtzZWN1cml0eS5rbGluZy5tZXRhX2VuY3J5cHQS", "title": "holiday"}
    assert encoded_markers(tags) == ["security.kling.meta_encrypt"]
    assert encoded_markers({"x": "aGVsbG8gd29ybGQgdGhpcyBpcyBmaW5l"}) == []


NFI_SORA = Path.home() / ".cache" / "mediaforensics" / "video" / "raw" / "ext" / "nfi-sora_syn"


@pytest.mark.skipif(not (NFI_SORA / "1.mp4").is_file(), reason="NFI Sora clips not downloaded")
def test_c2pa_is_read_from_mp4() -> None:
    raw = (NFI_SORA / "1.mp4").read_bytes()
    loaded = load_video(raw, "1.mp4")
    found = inspect_container(raw, loaded.probe)
    assert found.fields["c2pa"]["issuer"] == "OpenAI"
    gen = [e for e in found.evidence if e.code == "c2pa.ai_generated"]
    assert gen and gen[0].strength == "strong"
    assert fuse_video(score(0.1), found.evidence).verdict is Verdict.AI_GENERATED


def test_debiasing_reencodes() -> None:
    from mediaforensics.video.transforms import matched_reencode, random_video_augment

    data = synthetic_clip(seconds=1.0, fps=10, size=(640, 360))
    out = random_video_augment(data, np.random.default_rng(0), p=1.0)
    probe = load_video(out, "a.mp4").probe
    assert 240 <= min(probe.width, probe.height) <= 360
    assert probe.duration_s == pytest.approx(1.0, abs=0.15)
    assert random_video_augment(data, np.random.default_rng(0), p=0.0) is data
    matched = load_video(matched_reencode(data, "clip-1"), "m.mp4").probe
    assert min(matched.width, matched.height) <= 360


def _write_part(
    root: Path, view: str, split: str, n: int, ai_family: str, rng: np.random.Generator
) -> None:
    labels = np.tile([0, 1], n // 2)
    feats = rng.standard_normal((n, 16, D)).astype(np.float32)
    feats[labels == 1] += 0.8
    fam = np.where(labels == 1, ai_family, "real")
    part = root / view / "parts"
    part.mkdir(parents=True, exist_ok=True)
    index = len(list(part.glob("*.npz")))
    np.savez(
        part / f"part-{index:04d}.npz",
        feats=feats.astype(np.float16),
        times=np.zeros((n, 16), np.float32),
        clip_id=np.array([f"{view}-{split}-{ai_family}-{i}" for i in range(n)]),
        label=labels.astype(np.int8),
        generator=fam,
        family=fam,
        split=np.full(n, split),
        source=np.full(n, "s"),
        codec=np.full(n, "h264"),
        width=np.where(labels == 1, 720, 1920),
        height=np.where(labels == 1, 480, 1080),
        bit_rate=np.full(n, 10**6),
        size=np.full(n, 10**6),
        fps=np.full(n, 24.0, np.float32),
        duration=np.full(n, 4.0, np.float32),
        has_audio=np.zeros(n, bool),
    )


def test_evaluate_video_end_to_end(tmp_path: Path) -> None:
    from mediaforensics.video.training.evaluate import evaluate_video
    from mediaforensics.video.training.train import train_video_probe

    rng = np.random.default_rng(3)
    root = tmp_path / "features"
    for fam in ("LTX", "Pika", "SVD"):
        _write_part(root, "train", "train", 60, fam, rng)
        _write_part(root, "clean", "val", 30, fam, rng)
    _write_part(root, "clean", "test", 60, "Sora", rng)
    _write_part(root, "clean", "external", 20, "Veo", rng)
    _write_part(root, "matched", "test", 20, "Sora", rng)
    _write_part(root, "matched", "train", 20, "LTX", rng)
    _write_part(root, "matched", "val", 10, "LTX", rng)
    weights = tmp_path / "w"
    probe = train_video_probe(root, weights, extra_real_views=("matched",))
    # Only the matched view's real clips are added: 3 x 30 + 10 real in training, 3 x 15 + 5 in val.
    assert probe.config.training["n_train_real"] == 100
    assert probe.config.training["n_val_real"] == 50
    assert probe.config.training["n_train_ai"] == 90
    image_dir = tmp_path / "img"
    stub_probe(D).save(image_dir)
    out = tmp_path / "eval"
    summary = evaluate_video(root, weights, image_dir, out)
    assert summary["held_out_test"]["roc_auc"] > 0.8
    assert set(summary["leave_one_family_out"]) >= {"LTX", "Pika", "SVD", "_mean"}
    assert "real_test_matched_resolution" in summary
    assert summary["shortcuts_test"]["width"] == 1.0  # the synthetic data is fully confounded
    assert (out / "summary.md").is_file() and (out / "scores.csv").is_file()
    assert (out / "roc.png").is_file() and (out / "generators.png").is_file()


def test_face_bands_open_a_gap_when_validation_separates() -> None:
    from mediaforensics.video.training.faces import separable_bands

    labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
    separated = np.r_[np.linspace(0.0, 0.3, 50), np.linspace(0.7, 1.0, 50)]
    low, high = separable_bands(separated, labels, 0.5)
    assert 0.29 < low < 0.5 < high < 0.71  # the gap between the classes is inconclusive
    overlapping = np.r_[np.linspace(0.0, 0.8, 50), np.linspace(0.2, 1.0, 50)]
    low, high = separable_bands(overlapping, labels, 0.5)
    assert low < 0.25 and high > 0.75  # 2% tails, as for the other probes
