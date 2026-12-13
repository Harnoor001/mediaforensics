"""Face-swap scorer (ResNet face-swap classifier ported from Ips-Hsk): information only.

Every test uses a randomly initialised ResNet-18 written by a fixture; the real
ResNet-101 weights are never loaded and nothing is downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mediaforensics.analyzer import Analyzer
from mediaforensics.config import Settings
from mediaforensics.faceswap import FaceSwapScorer
from mediaforensics.video.faces import FaceBox, FaceDetector

from .helpers import StubDetector, jpeg_bytes, noise_image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")


def _box(x: float, y: float, w: float, h: float, frame: int = 0, time_s: float = 0.0) -> FaceBox:
    cx, cy = x + w / 2, y + h / 2
    lms = np.array(
        [
            [cx - w / 5, cy - h / 6],
            [cx + w / 5, cy - h / 6],
            [cx, cy],
            [cx - w / 6, cy + h / 5],
            [cx + w / 6, cy + h / 5],
        ],
        np.float32,
    )
    return FaceBox(frame, time_s, (x, y, w, h), lms, 0.9)


@pytest.fixture(scope="module")
def swap_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A random ResNet-18 with the Ips-Hsk ``ResNetDetector`` layout (backbone + head)."""
    from torch import nn
    from torchvision import models

    torch.manual_seed(0)
    net = models.resnet18(weights=None)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, 1))
    state = {f"backbone.{k}": v for k, v in net.state_dict().items()}
    state.update({f"head.{k}": v for k, v in head.state_dict().items()})
    out = tmp_path_factory.mktemp("faceswap")
    torch.save(state, out / "model.pt")
    (out / "config.json").write_text(json.dumps({"arch": "resnet18"}), "utf-8")
    return out


@pytest.fixture(scope="module")
def scorer(swap_dir: Path) -> FaceSwapScorer:
    loaded = FaceSwapScorer.from_dir(swap_dir)
    assert loaded is not None
    return loaded


def test_missing_weights_none(tmp_path: Path) -> None:
    assert FaceSwapScorer.from_dir(tmp_path / "absent") is None
    (tmp_path / "config.json").write_text(json.dumps({"arch": "resnet18"}), "utf-8")
    assert FaceSwapScorer.from_dir(tmp_path) is None  # config but no weights file


def test_score_shape(scorer: FaceSwapScorer) -> None:
    assert scorer.threshold == 0.5
    assert scorer.max_faces == 8
    img = noise_image(320, 240)
    crops = [scorer.crop(img, _box(50, 40, 80, 90)), scorer.crop(img, _box(250, 200, 100, 100))]
    assert all(c.size == (224, 224) for c in crops)  # the second box is clipped by the frame
    probs = scorer.score(crops)
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert scorer.score([]).shape == (0,)


def test_image_no_face_empty(settings: Settings, scorer: FaceSwapScorer) -> None:
    data = jpeg_bytes(noise_image())
    plain = Analyzer(settings, StubDetector(0.9)).analyze(data, "a.jpg")
    with_swap = Analyzer(
        settings, StubDetector(0.9), face_detector=FaceDetector(), face_swap=scorer
    ).analyze(data, "a.jpg")
    assert with_swap.faces == []
    assert with_swap.verdict is plain.verdict
    assert not [e for e in with_swap.evidence if e.code == "model.face_swap"]

    class Broken:
        threshold = 0.5
        max_faces = 8

        def crop_array(self, rgb: np.ndarray, box: FaceBox) -> Image.Image:
            raise RuntimeError("bad crop")

    class OneFace:
        def detect(self, img: Image.Image, frame: int = 0, time_s: float = 0.0) -> list[FaceBox]:
            return [_box(10, 10, 60, 60)]

    broken = Analyzer(settings, StubDetector(0.9), face_detector=OneFace(), face_swap=Broken())  # type: ignore[arg-type]
    result = broken.analyze(data, "a.jpg")  # a failing face-swap step does not fail the analysis
    assert result.faces == [] and result.verdict is plain.verdict

    no_model = Analyzer.from_settings(settings, load_model=False)  # --no-model: no networks
    assert no_model.face_detector is None and no_model.face_swap is None


def test_image_many_faces_capped(
    settings: Settings, scorer: FaceSwapScorer, monkeypatch: pytest.MonkeyPatch
) -> None:
    sides = [30, 90, 50, 110, 40, 70, 100, 60, 80, 120]
    boxes = [_box(10 + 5 * i, 10 + 3 * i, s, s) for i, s in enumerate(sides)]
    monkeypatch.setattr(FaceDetector, "detect", lambda self, img, frame=0, time_s=0.0: boxes)
    data = jpeg_bytes(noise_image(640, 480))
    plain = Analyzer(settings, StubDetector(0.9)).analyze(data, "a.jpg")
    r = Analyzer(
        settings, StubDetector(0.9), face_detector=FaceDetector(), face_swap=scorer
    ).analyze(data, "a.jpg")
    assert len(r.faces) == 8
    assert [f.box[2] for f in r.faces] == sorted(sides, reverse=True)[:8]
    for f in r.faces:
        assert 0.0 <= f.probability_face_swap <= 1.0
        assert f.thumbnail_jpeg is not None and f.thumbnail_jpeg.startswith("data:image/jpeg")
    swap = [e for e in r.evidence if e.code == "model.face_swap"]
    assert len(swap) == 1 and swap[0].strength == "info"
    assert r.verdict is plain.verdict and r.score == plain.score  # information only
    r.model_dump_json()

    from mediaforensics.report.pdf import build_pdf

    assert build_pdf(r).startswith(b"%PDF")


def test_track_gets_face_swap_prob(
    tmp_path: Path, scorer: FaceSwapScorer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mediaforensics.video.analyzer import VideoAnalyzer
    from mediaforensics.video.config import VideoSettings
    from mediaforensics.video.transforms import synthetic_clip

    def detect(self: FaceDetector, img: Image.Image, frame: int = 0, time_s: float = 0.0):  # type: ignore[no-untyped-def]
        return [_box(100 + frame, 60, 90, 100, frame, time_s)]

    monkeypatch.setattr(FaceDetector, "detect", detect)
    base = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "data", load_model=False)
    vs = VideoSettings(base=base, video_weights_dir=tmp_path / "vw")
    clip = synthetic_clip(seconds=2.0, fps=24, size=(320, 240))

    plain = VideoAnalyzer(vs, None, FaceDetector(), None).analyze(clip, "a.mp4").result
    assert plain.faces and plain.faces[0].probability_face_swap is None

    r = VideoAnalyzer(vs, None, FaceDetector(), None, face_swap=scorer).analyze(clip, "a.mp4")
    result = r.result
    assert len(result.faces) == 1
    p = result.faces[0].probability_face_swap
    assert p is not None and 0.0 <= p <= 1.0
    swap = [e for e in result.evidence if e.code == "model.face_swap"]
    assert len(swap) == 1 and swap[0].strength == "info"
    assert result.verdict is plain.verdict and result.score == plain.score


def test_health_reports_missing_weights(tmp_path: Path) -> None:
    from mediaforensics.api.app import create_app

    settings = Settings(
        weights_dir=tmp_path / "w", faceswap_weights_dir=tmp_path / "missing", max_upload_mb=2
    )
    with TestClient(create_app(settings, Analyzer(settings, StubDetector(0.9)))) as c:
        body = c.get("/api/health").json()
    assert body["face_swap"] == {"loaded": False, "status": "missing weights"}


def test_face_detector_error_disables_photo_face_swap(
    settings: Settings, swap_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A face detector that cannot be built (e.g. cv2.error) leaves the image detector working."""
    import mediaforensics.analyzer as analyzer_mod
    import mediaforensics.video.faces as faces_mod

    from .helpers import FakeBackbone, make_probe

    def broken_detector(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cv2.error: unsupported YuNet build")

    loads: list[Path] = []

    def spy_load(path: Path) -> FaceSwapScorer | None:
        loads.append(path)
        return FaceSwapScorer.from_dir(path)

    monkeypatch.setattr(faces_mod, "FaceDetector", broken_detector)
    monkeypatch.setattr(analyzer_mod, "load_face_swap", spy_load)
    monkeypatch.setattr(analyzer_mod, "ClipBackbone", lambda **kw: FakeBackbone())
    monkeypatch.setattr(analyzer_mod.LinearProbe, "load", staticmethod(lambda d: make_probe()))
    cfg = Settings(
        weights_dir=settings.weights_dir,
        faceswap_weights_dir=swap_dir,
        edit_detector=False,
        max_upload_mb=2,
    )
    a = Analyzer.from_settings(cfg, load_model=True)
    assert a.detector is not None
    assert a.face_detector is None and a.face_swap is None
    assert loads == []  # the detector is built first, so the 170 MB scorer is never loaded
    assert a.analyze(jpeg_bytes(noise_image()), "a.jpg").faces == []


def test_load_face_swap_shares_one_model_per_folder(swap_dir: Path) -> None:
    from mediaforensics.faceswap.scorer import load_face_swap

    # The image and the video analyzer both call this; one 170 MB ResNet-101 must serve both.
    assert load_face_swap(swap_dir) is load_face_swap(swap_dir)
