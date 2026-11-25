"""Audio factories and fakes shared by the audio tests."""

from __future__ import annotations

import io
import struct
from collections.abc import Sequence

import numpy as np

from mediaforensics.audio.detector import FeatureSpec, SpeechDetector
from mediaforensics.detectors.probe import LinearProbe, ProbeConfig


def speechlike(seconds: float, rate: int = 16_000, seed: int = 0, level: float = 0.3) -> np.ndarray:
    """Noise bursts through a resonant filter, with syllable-like on/off envelope."""
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    env = (np.sin(2 * np.pi * 3.0 * t) > -0.3).astype(np.float32)
    x = lfilter([1.0], [1.0, -1.6, 0.8], rng.standard_normal(n)).astype(np.float32)
    x = x / (np.abs(x).max() + 1e-9)
    return (level * x * env).astype(np.float32)


def with_silence(x: np.ndarray, lead_s: float, trail_s: float, rate: int = 16_000) -> np.ndarray:
    return np.concatenate(
        [np.zeros(int(lead_s * rate), np.float32), x, np.zeros(int(trail_s * rate), np.float32)]
    )


def wav_bytes(
    x: np.ndarray, rate: int = 16_000, subtype: str = "PCM_16", fmt: str = "WAV"
) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, x, rate, format=fmt, subtype=subtype)
    return buf.getvalue()


def add_riff_info(wav: bytes, fields: dict[str, str]) -> bytes:
    """Append a LIST/INFO chunk (e.g. {'ISFT': 'ElevenLabs'}) to a WAV file."""
    body = b"INFO"
    for key, value in fields.items():
        data = value.encode("latin-1") + b"\0"
        if len(data) % 2:
            data += b"\0"
        body += key.encode("ascii") + struct.pack("<I", len(data)) + data
    chunk = b"LIST" + struct.pack("<I", len(body)) + body
    out = wav + chunk
    return out[:4] + struct.pack("<I", len(out) - 8) + out[8:]


def add_riff_chunk(wav: bytes, cid: bytes, payload: bytes) -> bytes:
    if len(payload) % 2:
        payload += b"\0"
    out = wav + cid + struct.pack("<I", len(payload)) + payload
    return out[:4] + struct.pack("<I", len(out) - 8) + out[8:]


class StubBackbone:
    """Deterministic stand-in for the speech encoder: 2 layers x (mean, std) x 4 dims."""

    model_id = "stub/speech"
    runtime = "stub"
    hidden_size = 4

    def __init__(self, layers: Sequence[int] = (0, 1)) -> None:
        self.layers = tuple(layers)
        self.calls = 0

    @property
    def feature_shape(self) -> tuple[int, int, int]:
        return (len(self.layers), 2, self.hidden_size)

    def features(self, windows: Sequence[np.ndarray], batch_size: int = 8) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(windows), *self.feature_shape), np.float32)
        for i, w in enumerate(windows):
            rms = float(np.sqrt(np.mean(np.square(w))))
            zcr = float(np.mean(np.abs(np.diff(np.sign(w))) > 0))
            base = np.array([rms, zcr, len(w) / 64_000, float(np.abs(w).max())], np.float32)
            for li in range(len(self.layers)):
                out[i, li, 0] = base * (li + 1)
                out[i, li, 1] = base[::-1]
        return out


def stub_probe(coef_scale: float = 4.0, dim: int = 16) -> LinearProbe:
    """Probe whose logit grows with the zero-crossing rate of the window."""
    coef = np.zeros(dim, np.float32)
    coef[1] = coef_scale  # layer 0, mean, zcr
    return LinearProbe(
        mean=np.zeros(dim, np.float32),
        scale=np.ones(dim, np.float32),
        coef=coef,
        intercept=-1.0,
        config=ProbeConfig(
            backbone="stub/speech",
            layers=[0, 1],
            feature_dim=dim,
            version="0.0-test",
            created_utc="2026-01-01T00:00:00+00:00",
            threshold=0.5,
            band_low=0.2,
            band_high=0.8,
        ),
    )


def stub_detector(coef_scale: float = 4.0) -> SpeechDetector:
    return SpeechDetector(
        StubBackbone(),  # type: ignore[arg-type]
        stub_probe(coef_scale),
        FeatureSpec(backbone="stub/speech", layers=[0, 1]),
    )
