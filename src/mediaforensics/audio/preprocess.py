"""Signal preparation shared by training and inference.

* **Silence trimming.** Leading and trailing silence is removed before
  scoring. In ASVspoof 2019 LA the length of that silence alone separates
  bona fide from spoofed speech (Müller et al., "Speech is Silver, Silence is
  Golden", 2021), so a detector that sees it learns a shortcut.
* **Windows.** Audio is scored in 4 s windows with a 2 s hop. A clip shorter
  than one window is repeated (tiled) to 4 s, as anti-spoofing baselines do,
  so the encoder always sees one input shape: OpenVINO then compiles a single
  graph, and no window is zero-padded.
* **Speech activity.** Each window records the share of 25 ms frames above an
  energy threshold, so near-silent windows (music beds, pauses) can be left out
  of the clip score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mediaforensics.audio import MIN_WINDOW, SAMPLE_RATE

FRAME = 400  # 25 ms
HOP = 160  # 10 ms
WINDOW_SAMPLES = 64_000  # 4 s
HOP_SAMPLES = 32_000  # 2 s
# Frames quieter than (loudest frame - TOP_DB) or than FLOOR_DBFS count as silence.
TOP_DB = 40.0
FLOOR_DBFS = -65.0
TRIM_MARGIN = 1_600  # keep 0.1 s around the speech
# Windows with less speech than this are not used for the clip score.
MIN_SPEECH_RATIO = 0.25


def frame_db(samples: np.ndarray) -> np.ndarray:
    """RMS level of each 25 ms frame (10 ms hop) in dBFS."""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(np.square(x[idx], dtype=np.float64), axis=1))
    return np.asarray(20.0 * np.log10(np.maximum(rms, 1e-10)))


def activity_threshold(levels: np.ndarray) -> float:
    return float(max(levels.max() - TOP_DB, FLOOR_DBFS)) if len(levels) else FLOOR_DBFS


@dataclass(frozen=True)
class Trim:
    start: int
    end: int
    lead_s: float
    trail_s: float
    threshold_db: float
    silent: bool


def find_trim(samples: np.ndarray) -> Trim:
    """Where speech starts and ends (sample indices into ``samples``)."""
    n = len(samples)
    levels = frame_db(samples)
    thr = activity_threshold(levels)
    active = np.flatnonzero(levels > thr)
    if len(active) == 0 or levels.max() <= FLOOR_DBFS:
        return Trim(0, n, 0.0, 0.0, thr, True)
    start = max(0, int(active[0]) * HOP - TRIM_MARGIN)
    end = min(n, int(active[-1]) * HOP + FRAME + TRIM_MARGIN)
    return Trim(start, end, start / SAMPLE_RATE, (n - end) / SAMPLE_RATE, thr, False)


def trim_silence(samples: np.ndarray) -> tuple[np.ndarray, Trim]:
    trim = find_trim(samples)
    return samples[trim.start : trim.end], trim


def speech_ratio(samples: np.ndarray, threshold_db: float) -> float:
    levels = frame_db(samples)
    return float((levels > threshold_db).mean()) if len(levels) else 0.0


def window_length(n: int) -> int:
    """Samples of the clip that one window covers (0 if the clip is too short)."""
    if n < MIN_WINDOW:
        return 0
    return min(n, WINDOW_SAMPLES)


def tile(samples: np.ndarray, n: int = WINDOW_SAMPLES) -> np.ndarray:
    """Repeat a short clip until it is ``n`` samples long (no-op if long enough)."""
    if len(samples) >= n:
        return samples[:n]
    return np.resize(samples, n).astype(np.float32)


def window_starts(n: int, hop: int = HOP_SAMPLES, max_windows: int = 0) -> list[int]:
    """Start offsets of evenly spaced windows covering ``n`` samples.

    The last window ends at the end of the clip. A clip shorter than one window
    gets a single window (tiled to 4 s later). ``max_windows`` > 0 spreads at most
    that many windows over the whole clip.
    """
    length = window_length(n)
    if length == 0:
        return []
    if n <= WINDOW_SAMPLES:
        return [0]
    last = n - length
    count = int(np.ceil(last / hop)) + 1
    if max_windows > 0:
        count = min(count, max_windows)
    if count == 1:
        return [last // 2]
    return [round(s) for s in np.linspace(0, last, count)]


@dataclass(frozen=True)
class Window:
    start_s: float
    end_s: float
    samples: np.ndarray
    speech_ratio: float


def make_windows(
    samples: np.ndarray,
    threshold_db: float,
    offset_s: float = 0.0,
    hop: int = HOP_SAMPLES,
    max_windows: int = 0,
) -> list[Window]:
    """Cut ``samples`` into scoring windows; times are shifted by ``offset_s``."""
    length = window_length(len(samples))
    out = []
    for start in window_starts(len(samples), hop, max_windows):
        chunk = samples[start : start + length]
        out.append(
            Window(
                start_s=offset_s + start / SAMPLE_RATE,
                end_s=offset_s + (start + length) / SAMPLE_RATE,
                samples=tile(chunk),
                speech_ratio=speech_ratio(chunk, threshold_db),
            )
        )
    return out


def clip_weights(windows: list[Window]) -> np.ndarray:
    """1 for windows used in the clip score, 0 for near-silent ones.

    If every window is near-silent, all are used, so a quiet clip still gets
    a score.
    """
    ratios = np.array([w.speech_ratio for w in windows])
    used = ratios >= MIN_SPEECH_RATIO
    if not used.any():
        used[:] = True
    return used.astype(np.float64)
