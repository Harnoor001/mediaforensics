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
# Clips with less than 0.5 s of audio after trimming silence are not scored.
MIN_WINDOW = 8_000

__all__ = ["MIN_WINDOW", "SAMPLE_RATE"]
