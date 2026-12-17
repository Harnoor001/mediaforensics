"""The portal's model pool: one CLIP, at most one speech model, one analysis at a time."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mediaforensics.analyzer import Analyzer
from mediaforensics.audio.analyzer import AudioAnalyzer
from mediaforensics.audio.config import AudioSettings
from mediaforensics.config import Settings
from mediaforensics.errors import FileTooLargeError, ModelUnavailableError
from mediaforensics.portal.pool import ModelPool, PoolLoaders, PortalLimits
from mediaforensics.routing import UnsupportedMediaError
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.detector import VideoDetector

from .audio_helpers import speechlike, stub_detector, wav_bytes
from .helpers import StubDetector, jpeg_bytes, noise_image
from .test_video import D, StubBackbone, stub_probe, video_probe
from .test_video_soundtrack import RATE, _mp4


class Counter:
    """Pool loaders built from stubs, counting how often each model is loaded."""

    def __init__(self, tmp_path: Path) -> None:
        self.clip = self.speech = 0
        self.backbones: list[Any] = []
        base = Settings(weights_dir=tmp_path / "w", data_dir=tmp_path / "d")
        self.base = base
        self.video_settings = VideoSettings(
            base=base, video_weights_dir=tmp_path / "vw", faces=False
        )
        self.audio_settings = AudioSettings(weights_dir=tmp_path / "aw", data_dir=tmp_path / "ad")

    def load_clip(self) -> Any:
        self.clip += 1
        return StubBackbone()

    def load_image(self, backbone: Any) -> Analyzer:
        self.backbones.append(backbone)
        return Analyzer(self.base, detector=StubDetector(probability=0.9))

    def load_video(self, backbone: Any, speech: Any) -> VideoAnalyzer:
        self.backbones.append(backbone)
        detector = VideoDetector(video_probe(bias=3.0), backbone, stub_probe(D))
        return VideoAnalyzer(self.video_settings, detector, audio_analyzer=speech)

    def load_speech(self) -> AudioAnalyzer:
        self.speech += 1
        return AudioAnalyzer(self.audio_settings, stub_detector())

    def loaders(self) -> PoolLoaders:
        return PoolLoaders(
            clip=self.load_clip,
            image=self.load_image,
            video=self.load_video,
            speech=self.load_speech,
        )


@pytest.fixture
def counter(tmp_path: Path) -> Counter:
    return Counter(tmp_path)


@pytest.fixture
def pool(counter: Counter) -> ModelPool:
    return ModelPool(loaders=counter.loaders())


def _image() -> bytes:
    return jpeg_bytes(noise_image())


def _speech_video() -> bytes:
    return _mp4(speechlike(2.0, RATE))


def test_image_and_video_share_one_clip(pool: ModelPool, counter: Counter) -> None:
    image = pool.analyze(_image(), "a.jpg")
    video = pool.analyze(_mp4(None), "a.mp4")
    pool.analyze(_image(), "b.jpg")
    assert (image.media, video.media) == ("image", "video")
    assert counter.clip == 1
    assert len(counter.backbones) == 2
    assert counter.backbones[0] is counter.backbones[1]


def test_speech_model_is_not_loaded_for_silent_media(pool: ModelPool, counter: Counter) -> None:
    pool.analyze(_image(), "a.jpg")
    pool.analyze(_mp4(None), "a.mp4")
    assert counter.speech == 0


def test_speech_model_is_released_after_each_file(pool: ModelPool, counter: Counter) -> None:
    result = pool.analyze(wav_bytes(speechlike(2.0)), "a.wav").result
    assert result.media_type == "audio"
    assert result.model is not None
    assert not pool.speech_loaded
    pool.analyze(wav_bytes(speechlike(2.0)), "b.wav")
    assert counter.speech == 2


def test_soundtrack_uses_the_pools_speech_model(pool: ModelPool, counter: Counter) -> None:
    result = pool.analyze(_speech_video(), "a.mp4").result
    assert result.media_type == "video"
    assert result.soundtrack is not None
    assert counter.speech == 1
    assert not pool.speech_loaded


def test_speech_model_is_released_when_the_analysis_fails(
    pool: ModelPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("decoder exploded")

    monkeypatch.setattr(AudioAnalyzer, "analyze", boom)
    with pytest.raises(RuntimeError, match="decoder exploded"):
        pool.analyze(wav_bytes(speechlike(2.0)), "a.wav")
    assert not pool.speech_loaded


def test_each_media_type_has_its_own_size_limit(counter: Counter) -> None:
    limits = PortalLimits(image_mb=0.001, video_mb=50, audio_mb=0.001)
    pool = ModelPool(limits=limits, loaders=counter.loaders())
    with pytest.raises(FileTooLargeError, match="image"):
        pool.analyze(_image(), "a.jpg")
    with pytest.raises(FileTooLargeError, match="audio"):
        pool.analyze(wav_bytes(speechlike(2.0)), "a.wav")
    assert counter.clip == counter.speech == 0  # refused before any model is loaded


def test_unsupported_files_are_refused(pool: ModelPool) -> None:
    with pytest.raises(UnsupportedMediaError):
        pool.analyze(b"just some text", "notes.txt")


def test_analyses_run_one_at_a_time(counter: Counter, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = ModelPool(loaders=counter.loaders())
    running = 0
    most = 0
    guard = threading.Lock()
    original = Analyzer.analyze

    def tracked(self: Analyzer, *a: Any, **k: Any) -> Any:
        nonlocal running, most
        with guard:
            running += 1
            most = max(most, running)
        threading.Event().wait(0.05)
        try:
            return original(self, *a, **k)
        finally:
            with guard:
                running -= 1

    monkeypatch.setattr(Analyzer, "analyze", tracked)
    threads = [threading.Thread(target=pool.analyze, args=(_image(), f"{i}.jpg")) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1
    assert not pool.busy


def test_video_analyzer_uses_the_given_audio_analyzer(tmp_path: Path, counter: Counter) -> None:
    """Without one it falls back to the process-wide analyzer, as before."""
    speech = counter.load_speech()
    detector = VideoDetector(video_probe(bias=3.0), StubBackbone(), stub_probe(D))  # type: ignore[arg-type]
    analyzer = VideoAnalyzer(counter.video_settings, detector, audio_analyzer=lambda: speech)
    assert analyzer.analyze(_speech_video(), "a.mp4").result.soundtrack is not None


def test_missing_speech_weights_do_not_fail_the_video(counter: Counter) -> None:
    def missing() -> AudioAnalyzer:
        raise ModelUnavailableError("no weights")

    pool = ModelPool(loaders=replace(counter.loaders(), speech=missing))
    result = pool.analyze(_speech_video(), "a.mp4").result
    assert result.media_type == "video"
    assert result.soundtrack is None
    assert result.soundtrack_note == "missing weights"


def test_limits_reach_the_analyzers() -> None:
    limits = PortalLimits(video_s=42.0, audio_s=99.0, image_pixels=1234)
    image, video, audio = limits.settings(Settings())
    assert image.max_pixels == 1234
    assert video.max_duration_s == 42.0
    assert video.base is image
    assert audio.max_duration_s == 99.0


def test_from_settings_accepts_a_loaded_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bundled probes run on the backbone they are given; none is loaded."""

    def no_load(*_a: object, **_k: object) -> None:
        raise AssertionError("a second CLIP must not be loaded")

    monkeypatch.setattr("mediaforensics.analyzer.ClipBackbone", no_load)
    monkeypatch.setattr("mediaforensics.detectors.backbone.ClipBackbone", no_load)

    class Given:
        model_id = "openai/clip-vit-large-patch14"
        layers = (12, 16, 20, 24)
        feature_dim = 4864
        patch_grid = 16
        runtime = "stub"

        def features(self, x: np.ndarray, batch_size: int = 16) -> np.ndarray:
            return np.zeros((len(x), self.feature_dim), dtype=np.float32)

    given: Any = Given()
    settings = Settings(faceswap_weights_dir=Path("missing"))
    image = Analyzer.from_settings(settings, backbone=given)
    assert image.detector is not None
    assert image.detector.backbone is given  # type: ignore[attr-defined]
    video = VideoAnalyzer.from_settings(VideoSettings(base=settings, faces=False), backbone=given)
    assert video.detector is not None
    assert video.detector.backbone is given


def test_warm_up_keeps_clip_but_not_the_speech_model(pool: ModelPool, counter: Counter) -> None:
    pool.warm_up()
    assert (counter.clip, counter.speech) == (1, 1)
    assert not pool.speech_loaded
    pool.analyze(_image(), "a.jpg")
    assert counter.clip == 1


def test_portal_uses_small_batches_and_few_threads() -> None:
    """Batches of 16 crops cost about 800 MB; smaller ones give the same scores."""
    image, video, audio = PortalLimits().settings(Settings())
    assert image.batch_size == 4
    assert audio.batch_size == 2
    assert (image.num_threads, audio.num_threads) == (2, 2)
    assert video.timeline_max_frames == 24


def test_backbone_uses_its_own_batch_size() -> None:
    import torch

    from mediaforensics.detectors.backbone import ClipBackbone

    seen: list[int] = []

    class Out:
        def __init__(self, n: int) -> None:
            self.hidden_states = [torch.zeros(n, 2, 3)]
            self.image_embeds = torch.zeros(n, 3)

    def model(pixel_values: torch.Tensor, output_hidden_states: bool) -> Out:
        seen.append(len(pixel_values))
        return Out(len(pixel_values))

    backbone = ClipBackbone.__new__(ClipBackbone)
    backbone.model, backbone.layers = model, (0,)
    backbone.device, backbone._ov_model = torch.device("cpu"), None
    backbone._lock, backbone.batch_size = threading.Lock(), 4
    assert backbone.features(np.zeros((10, 3, 8, 8), dtype=np.float32)).shape == (10, 6)
    assert seen == [4, 4, 2]
