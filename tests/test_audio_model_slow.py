"""Real speech encoder and bundled probe (downloads ~1.3 GB on first run)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("soundfile")

from mediaforensics.audio.config import DEFAULT_AUDIO_WEIGHTS

from .audio_helpers import speechlike, wav_bytes, with_silence

pytestmark = pytest.mark.slow

requires_weights = pytest.mark.skipif(
    not (DEFAULT_AUDIO_WEIGHTS / "probe.safetensors").is_file(), reason="no bundled audio probe"
)


def test_backbone_layers_and_truncation() -> None:
    from mediaforensics.audio.backbone import SpeechBackbone

    full = SpeechBackbone(layers=[6, 12], runtime="torch")
    assert full.feature_shape == (2, 2, 1024)
    x = speechlike(4.0)
    a = full.features([x])
    # Layer 12 from a model truncated at 12 equals layer 12 of the full stack.
    only12 = SpeechBackbone(layers=[12], runtime="torch")
    b = only12.features([x])
    assert np.allclose(a[:, 1], b[:, 0], atol=1e-4)


@requires_weights
def test_bundled_probe_scores_a_file() -> None:
    from mediaforensics.audio.analyzer import AudioAnalyzer
    from mediaforensics.audio.config import AudioSettings

    analyzer = AudioAnalyzer.from_settings(AudioSettings(runtime="torch"))
    result = analyzer.analyze(wav_bytes(with_silence(speechlike(6.0), 0.5, 0.5)), "x.wav")
    assert result.model is not None
    assert 0.0 <= result.model.probability_ai <= 1.0
    assert len(result.timeline) == result.model.windows


@requires_weights
def test_runtimes_agree() -> None:
    pytest.importorskip("openvino")
    from mediaforensics.audio.detector import SpeechDetector

    torch_det = SpeechDetector.load(DEFAULT_AUDIO_WEIGHTS, runtime="torch")
    try:
        ov_det = SpeechDetector.load(DEFAULT_AUDIO_WEIGHTS, runtime="openvino")
    except RuntimeError as exc:  # no Intel GPU
        pytest.skip(str(exc))
    x = speechlike(8.0, seed=5)
    p_t = torch_det.score(x).model.probability_ai
    p_o = ov_det.score(x).model.probability_ai
    assert abs(p_t - p_o) < 0.05
