"""Audio decoding, limits, preprocessing, augmentation and file forensics."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

pytest.importorskip("soundfile")
pytest.importorskip("av")

from mediaforensics.audio import preprocess as pp
from mediaforensics.audio.augment import encode, random_degrade, reencode
from mediaforensics.audio.decode import (
    AudioTooLongError,
    InvalidAudioError,
    decode_audio,
    sniff_format,
)
from mediaforensics.audio.forensics import inspect_audio_file, riff_text_chunks
from mediaforensics.errors import FileTooLargeError, UnsupportedFormatError

from .audio_helpers import (
    add_riff_chunk,
    add_riff_info,
    speechlike,
    wav_bytes,
    with_silence,
)


@pytest.mark.parametrize(
    ("fmt", "subtype", "expected"),
    [("WAV", "PCM_16", "wav"), ("FLAC", "PCM_16", "flac"), ("OGG", "VORBIS", "ogg")],
)
def test_sniff_soundfile_formats(fmt: str, subtype: str, expected: str) -> None:
    assert sniff_format(wav_bytes(speechlike(0.5), fmt=fmt, subtype=subtype)) == expected


@pytest.mark.parametrize(("codec", "expected"), [("mp3", "mp3"), ("aac", "aac"), ("opus", "ogg")])
def test_sniff_lossy_formats(codec: str, expected: str) -> None:
    assert sniff_format(encode(speechlike(0.5), codec, 64)) == expected


def test_sniff_rejects_other_files() -> None:
    assert sniff_format(b"%PDF-1.7 not audio at all") is None
    assert sniff_format(b"\x89PNG\r\n\x1a\n" + b"\0" * 20) is None
    with pytest.raises(UnsupportedFormatError):
        decode_audio(b"hello world, this is plain text")


def test_decode_resamples_and_downmixes() -> None:
    rate = 44_100
    x = speechlike(2.0, rate=rate)
    data = wav_bytes(np.stack([x, 0.5 * x], axis=1), rate=rate)
    d = decode_audio(data)
    assert d.info.sample_rate == rate
    assert d.info.channels == 2
    assert d.info.decoder == "soundfile"
    assert d.info.lossless
    assert d.info.bit_depth == 16
    assert abs(d.info.duration_s - 2.0) < 1e-3
    assert len(d.samples) == 32_000
    assert d.samples.dtype == np.float32
    assert d.sha256 == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("codec", ["mp3", "aac", "opus"])
def test_decode_lossy_through_pyav(codec: str) -> None:
    d = decode_audio(encode(speechlike(1.5), codec, 64))
    assert not d.info.lossless
    assert 1.3 < len(d.samples) / 16_000 < 1.7


def test_limits() -> None:
    data = wav_bytes(speechlike(3.0))
    with pytest.raises(FileTooLargeError):
        decode_audio(data, max_bytes=1000)
    with pytest.raises(AudioTooLongError):
        decode_audio(data, max_duration_s=2.0)
    with pytest.raises(AudioTooLongError):
        decode_audio(encode(speechlike(3.0), "mp3", 64), max_duration_s=2.0)
    with pytest.raises(InvalidAudioError):
        decode_audio(b"")
    with pytest.raises(InvalidAudioError):
        decode_audio(wav_bytes(np.zeros((1600, 9), np.float32)), max_channels=8)


def test_truncated_file_is_rejected_cleanly() -> None:
    data = encode(speechlike(1.0), "mp3", 64)
    with pytest.raises((InvalidAudioError, UnsupportedFormatError)):
        decode_audio(data[:20])


def test_trim_and_windows() -> None:
    x = with_silence(speechlike(5.0), 1.0, 2.0)
    trim = pp.find_trim(x)
    assert 0.8 < trim.lead_s < 1.0
    assert 1.8 < trim.trail_s < 2.0
    y = x[trim.start : trim.end]
    wins = pp.make_windows(y, trim.threshold_db, trim.lead_s)
    assert all(len(w.samples) == pp.WINDOW_SAMPLES for w in wins)
    assert wins[0].start_s == pytest.approx(trim.lead_s)
    assert wins[-1].end_s == pytest.approx(trim.lead_s + len(y) / 16_000, abs=1e-6)
    assert all(w.speech_ratio > 0.5 for w in wins)


def test_window_starts_edge_cases() -> None:
    assert pp.window_starts(4_000) == []  # under 0.5 s
    assert pp.window_starts(8_000) == [0]
    assert pp.window_starts(41_920) == [0]
    assert pp.window_length(41_920) == 41_920
    assert pp.window_starts(64_000) == [0]
    many = pp.window_starts(16_000 * 60, max_windows=5)
    assert len(many) == 5
    assert many[-1] == 16_000 * 60 - pp.WINDOW_SAMPLES


def test_short_clips_are_tiled_to_one_window_shape() -> None:
    x = speechlike(1.3)
    wins = pp.make_windows(x, pp.find_trim(x).threshold_db)
    assert len(wins) == 1
    assert len(wins[0].samples) == pp.WINDOW_SAMPLES
    assert np.allclose(wins[0].samples[: len(x)], x)
    assert np.allclose(wins[0].samples[len(x) : 2 * len(x)], x)
    assert wins[0].end_s == pytest.approx(1.3, abs=1e-3)


def test_silent_clip_and_quiet_windows() -> None:
    silent = np.zeros(48_000, np.float32)
    assert pp.find_trim(silent).silent
    x = np.concatenate([speechlike(4.0), np.full(64_000, 1e-4, np.float32)])
    wins = pp.make_windows(x, pp.find_trim(x).threshold_db)
    used = pp.clip_weights(wins)
    assert used[0] == 1 and used[-1] == 0
    quiet = pp.make_windows(np.full(64_000, 1e-4, np.float32), 0.0)
    assert pp.clip_weights(quiet).tolist() == [1.0]  # all-quiet clips still get a score


@pytest.mark.parametrize(("codec", "kbps"), [("mp3", 64), ("aac", 96), ("opus", 32)])
def test_reencode_keeps_alignment(codec: str, kbps: int) -> None:
    x = speechlike(2.0, seed=3)
    y = reencode(x, codec, kbps)
    assert len(y) == len(x)
    assert np.corrcoef(x, y)[0, 1] > 0.8


def test_random_degrade_is_seeded() -> None:
    x = speechlike(2.0)
    a, da = random_degrade(x, np.random.default_rng(7))
    b, db = random_degrade(x, np.random.default_rng(7))
    assert da == db
    assert np.allclose(a, b)
    assert len(a) == len(x)


def test_forensics_tool_tag_in_software_field() -> None:
    data = add_riff_info(wav_bytes(speechlike(1.0)), {"ISFT": "ElevenLabs v2", "INAM": "Bark"})
    assert riff_text_chunks(data)["isft"] == "ElevenLabs v2"
    found = inspect_audio_file(data, decode_audio(data).info)
    codes = {e.code: e for e in found.evidence}
    assert codes["meta.ai_tool"].strength == "strong"
    assert "ElevenLabs" in codes["meta.ai_tool"].title
    # The title "Bark" is content, not a tool declaration.
    assert not any("Bark" in e.title for e in found.evidence)


def test_forensics_generic_keyword_and_recorder() -> None:
    data = add_riff_info(wav_bytes(speechlike(1.0)), {"ICMT": "made with a text-to-speech app"})
    codes = {e.code for e in inspect_audio_file(data, decode_audio(data).info).evidence}
    assert "container.ai_keyword" in codes
    rec = add_riff_info(wav_bytes(speechlike(1.0)), {"ISFT": "Voice Memos (iPhone)"})
    ev = {e.code: e for e in inspect_audio_file(rec, decode_audio(rec).info).evidence}
    assert ev["container.recorder"].direction == "authentic"
    assert ev["container.recorder"].strength == "weak"


def test_forensics_xmp_declaration() -> None:
    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description '
        b'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/'
        b'trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>'
    )
    data = add_riff_chunk(wav_bytes(speechlike(1.0)), b"_PMX", xmp)
    ev = {e.code: e for e in inspect_audio_file(data, decode_audio(data).info).evidence}
    assert ev["xmp.ai_generated"].strength == "strong"


def test_forensics_reports_lossy_format() -> None:
    data = encode(speechlike(1.0), "mp3", 64)
    found = inspect_audio_file(data, decode_audio(data).info)
    fmt = next(e for e in found.evidence if e.code == "container.format")
    assert fmt.title == "Lossy-compressed audio"
    assert found.metadata["codec"].startswith("mp3")
