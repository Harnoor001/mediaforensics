"""Parity re-encode: encoding quality and resolution must not carry the label."""

from __future__ import annotations

import io

import av
import numpy as np

from mediaforensics.video.transforms import (
    PARITY_CODECS,
    ParityPass,
    parity_plan,
    parity_reencode,
    synthetic_clip,
)


def _probe(data: bytes) -> tuple[str, int, int]:
    with av.open(io.BytesIO(data)) as c:
        s = c.streams.video[0]
        return s.codec_context.name, s.codec_context.width, s.codec_context.height


def test_plan_is_deterministic_and_within_ranges() -> None:
    a = parity_plan(np.random.default_rng(7), src_short=480)
    b = parity_plan(np.random.default_rng(7), src_short=480)
    assert a == b
    assert 1 <= len(a) <= 2
    for p in a:
        assert isinstance(p, ParityPass)
        assert p.codec in PARITY_CODECS
        assert 12 <= p.crf <= 36
        assert 240 <= p.short_side <= 960  # never more than 2x the source


def test_plan_distribution_does_not_depend_on_source_quality() -> None:
    # Same seeds, different sources: identical codec / CRF draws, so encoding
    # quality cannot differ between classes.
    for seed in range(50):
        lo = parity_plan(np.random.default_rng(seed), src_short=360)
        hi = parity_plan(np.random.default_rng(seed), src_short=1080)
        assert [(p.codec, p.crf) for p in lo] == [(p.codec, p.crf) for p in hi]


def test_plan_covers_clean_and_heavy_encodes() -> None:
    crfs = [p.crf for s in range(400) for p in parity_plan(np.random.default_rng(s), 1080)]
    assert min(crfs) <= 14 and max(crfs) >= 34
    shorts = [p.short_side for s in range(400) for p in parity_plan(np.random.default_rng(s), 1080)]
    assert min(shorts) <= 360 and max(shorts) >= 1440


def test_parity_reencode_outputs_requested_size_and_codec() -> None:
    clip = synthetic_clip(seconds=1.0, size=(320, 240))
    plan = [ParityPass(codec="libx265", crf=20, short_side=480, fps=None)]
    out = parity_reencode(clip, plan)
    codec, w, h = _probe(out)
    assert codec == "hevc"
    assert min(w, h) == 480  # upscaled 2x
    assert w == 640


def test_no_upscale_pass_keeps_source_size() -> None:
    clip = synthetic_clip(seconds=1.0, size=(320, 240))
    out = parity_reencode(clip, [ParityPass("libx264", 12, 4320, None, upscale=False)])
    assert _probe(out)[1:] == (320, 240)


def _clips(n: int = 60):
    from mediaforensics.video.training.extract import ClipFeatures

    rng = np.random.default_rng(0)
    labels = np.array([i % 2 for i in range(n)])
    feats = rng.normal(size=(n, 4, 8)).astype(np.float32) + labels[:, None, None] * 0.8
    # Real clip k and AI clip k share a file name (same source scene).
    ids = np.array([f"{'gen' if y else 'real'}/v{i // 2}.mp4" for i, y in enumerate(labels)])
    s = np.array(["x"] * n)
    z = np.zeros(n)
    return ClipFeatures(
        feats,
        np.zeros((n, 4)),
        labels,
        ids,
        s,
        s,
        np.array(["train"] * n),
        s,
        s,
        z,
        z,
        z,
        z,
        z,
        z,
        np.zeros(n, bool),
    )


def test_group_keys_pair_real_and_generated_versions_of_a_scene() -> None:
    from mediaforensics.video.training.train import group_keys

    keys = group_keys(_clips())
    assert keys[0] == keys[1] == "v0.mp4"


def test_crossfit_scores_give_one_out_of_fold_score_per_clip() -> None:
    from sklearn.metrics import roc_auc_score

    from mediaforensics.video.training.train import crossfit_scores

    clips = _clips()
    z = crossfit_scores(clips, ("mean",), c=1.0)
    assert z.shape == (len(clips),)
    assert roc_auc_score(clips.labels, z) > 0.8  # signal is learnable out of fold
