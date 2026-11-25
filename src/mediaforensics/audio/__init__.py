"""Audio phase: synthetic-speech and voice-clone detection.

Mirrors the image design: a frozen self-supervised speech encoder, pooled
multi-layer features over fixed windows, a calibrated linear probe, and file
forensics (container metadata, encoder tags, C2PA). The package plugs into the
service and CLI through :mod:`mediaforensics.plugins`.

Heavy dependencies (``soundfile``, ``av``, ``torch``, ``transformers``) are
imported lazily, so importing this package never fails on a base install.
"""

from __future__ import annotations

SAMPLE_RATE = 16_000
# Window lengths are multiples of this many samples (0.25 s). Windows are only
# batched with others of the same length, never padded: padding would change
# the features of encoders with group normalisation (WavLM, wav2vec 2.0 Base).
LENGTH_QUANTUM = 4_000
MIN_WINDOW = 2 * LENGTH_QUANTUM

__all__ = ["LENGTH_QUANTUM", "MIN_WINDOW", "SAMPLE_RATE"]
