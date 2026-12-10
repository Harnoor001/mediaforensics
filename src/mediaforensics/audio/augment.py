"""Training-time degradations, applied identically to bona fide and spoofed audio.

If only one class were ever compressed, resampled or noisy, the probe could
learn the channel instead of the voice. Every transform here is drawn with the
same probabilities for both classes:

* lossy re-encoding: MP3 (32-192 kbit/s), AAC (48-160 kbit/s) or Opus
  (12-64 kbit/s), as on messaging apps and social video;
* band limiting by resampling through 8, 11.025, 22.05 or 44.1 kHz;
* synthetic room reverberation (exponentially decaying noise, RT60 0.2-0.9 s);
* additive white or pink noise at 15-40 dB SNR;
* gain changes of -20 to +6 dB with clipping (the encoder standardises each
  window, so gain matters only where it clips).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any

import numpy as np

from mediaforensics.audio import SAMPLE_RATE
from mediaforensics.audio.decode import resample

CODECS: dict[str, tuple[str, str, Sequence[int]]] = {
    # name: (container, encoder, bit rates in kbit/s)
    "mp3": ("mp3", "libmp3lame", (32, 48, 64, 96, 128, 192)),
    "aac": ("adts", "aac", (48, 64, 96, 128, 160)),
    "opus": ("ogg", "libopus", (12, 16, 24, 32, 48, 64)),
}


def encode(samples: np.ndarray, codec: str, kbps: int, rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono float samples with FFmpeg (through PyAV) and return the file bytes."""
    import av

    container, encoder, _ = CODECS[codec]
    if codec == "opus":
        # Opus runs at 48 kHz internally; FFmpeg resamples for us.
        rate_out = 48_000
    elif codec == "aac":
        rate_out = rate if rate in (16_000, 22_050, 24_000, 44_100, 48_000) else 48_000
    else:
        rate_out = rate if rate in (16_000, 22_050, 24_000, 32_000, 44_100, 48_000) else 48_000
    buf = io.BytesIO()
    out: Any
    with av.open(buf, mode="w", format=container) as out:
        stream: Any = out.add_stream(encoder, rate=rate_out)
        stream.bit_rate = kbps * 1000
        stream.layout = "mono"
        resampler = av.AudioResampler(
            format=stream.codec_context.format.name, layout="mono", rate=rate_out
        )
        pcm = np.clip(samples, -1.0, 1.0).astype(np.float32)[None, :]
        frame = av.AudioFrame.from_ndarray(pcm, format="flt", layout="mono")
        frame.sample_rate = rate
        for chunk in resampler.resample(frame):
            for packet in stream.encode(chunk):
                out.mux(packet)
        for chunk in resampler.resample(None):
            for packet in stream.encode(chunk):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def reencode(samples: np.ndarray, codec: str, kbps: int) -> np.ndarray:
    """Round-trip 16 kHz audio through a lossy codec; output keeps the input length."""
    from mediaforensics.audio.decode import decode_audio

    data = encode(samples, codec, kbps)
    out = decode_audio(data, max_bytes=1 << 30, max_duration_s=3600.0).samples
    # Encoders add priming delay that not every container removes.
    lag = codec_delay(samples, out)
    out = out[lag : lag + len(samples)]
    return np.pad(out, (0, len(samples) - len(out))) if len(out) < len(samples) else out


def codec_delay(ref: np.ndarray, out: np.ndarray, max_lag: int = 4_000) -> int:
    """Delay of ``out`` relative to ``ref`` in samples (0..max_lag), by cross-correlation."""
    from scipy.signal import correlate

    n = min(len(ref), 32_000)
    if n < 1_000 or len(out) < n // 2:
        return 0
    seg = out[: n + max_lag]
    corr = correlate(seg, ref[:n], mode="full", method="fft")
    zero = n - 1  # index of lag 0
    window = corr[zero : zero + max_lag + 1]
    return int(np.argmax(window))


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.arange(len(spectrum), dtype=np.float64)
    freqs[0] = 1.0
    noise = np.fft.irfft(spectrum / np.sqrt(freqs), n)
    return np.asarray(noise / (np.std(noise) + 1e-12), dtype=np.float32)


def add_noise(samples: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = float(np.mean(np.square(samples))) + 1e-12
    noise = (
        pink_noise(len(samples), rng) if rng.random() < 0.5 else rng.standard_normal(len(samples))
    )
    scale = np.sqrt(power / (10 ** (snr_db / 10)))
    return np.asarray(samples + scale * noise.astype(np.float32), dtype=np.float32)


def reverb(samples: np.ndarray, rt60: float, wet: float, rng: np.random.Generator) -> np.ndarray:
    """Convolve with a synthetic room impulse response and mix with the dry signal."""
    from scipy.signal import fftconvolve

    n = int(rt60 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    rir[: int(0.002 * SAMPLE_RATE)] = 0.0  # 2 ms gap after the direct path
    rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-12)
    tail = fftconvolve(samples, rir)[: len(samples)].astype(np.float32)
    mixed = (1 - wet) * samples + wet * tail
    peak = float(np.abs(mixed).max())
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return np.asarray(mixed, dtype=np.float32)


def band_limit(samples: np.ndarray, rate: int) -> np.ndarray:
    return resample(resample(samples, SAMPLE_RATE, rate), rate, SAMPLE_RATE)[: len(samples)]


def random_degrade(samples: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Apply a random chain of degradations; returns the audio and a short description."""
    x = np.asarray(samples, dtype=np.float32)
    steps: list[str] = []
    if rng.random() < 0.15:
        rate = int(rng.choice([8_000, 11_025, 22_050, 44_100]))
        x = band_limit(x, rate)
        steps.append(f"sr{rate}")
    if rng.random() < 0.15:
        rt60 = float(rng.uniform(0.2, 0.9))
        x = reverb(x, rt60, float(rng.uniform(0.2, 0.6)), rng)
        steps.append(f"rev{rt60:.1f}s")
    if rng.random() < 0.25:
        snr = float(rng.uniform(15, 40))
        x = add_noise(x, snr, rng)
        steps.append(f"noise{snr:.0f}dB")
    if rng.random() < 0.2:
        gain = float(rng.uniform(-20, 6))
        x = np.clip(x * 10 ** (gain / 20), -1.0, 1.0).astype(np.float32)
        steps.append(f"gain{gain:+.0f}dB")
    if rng.random() < 0.5:
        codec = str(rng.choice(list(CODECS)))
        kbps = int(rng.choice(list(CODECS[codec][2])))
        try:
            x = reencode(x, codec, kbps)
            steps.append(f"{codec}{kbps}k")
        except Exception:  # pragma: no cover - codec failures must not stop training
            steps.append(f"{codec}-failed")
    return x, "+".join(steps) or "none"
