"""Catalogue of the open video datasets used to train and evaluate the video detector.

Each entry records where the clips live, which generator made them, which
model *family* that generator belongs to, and the dataset's licence. Held-out
evaluation splits by family, so variants of one model (for example LTX
text-to-video and LTX image-to-video, or Wan 2.1 and its distilled CausVid)
are never on both sides of the split.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

Split = Literal["train", "val", "test"]

AIGVDBENCH_REPO = "AIGVDBench/AIGVDBench"
AIGVDBENCH_LICENSE = "CC BY 4.0 (AIGVDBench, Hugging Face AIGVDBench/AIGVDBench)"
NFI_REPO = "NetherlandsForensicInstitute/synthetic-portrait-videos"
NFI_LICENSE = "CC BY-SA 4.0 (Netherlands Forensic Institute synthetic portrait videos)"


@dataclass(frozen=True)
class ZipSource:
    """One ZIP archive of clips from a single generator (or of real clips)."""

    key: str  # unique, used in file paths
    repo_id: str
    path: str
    generator: str  # display name
    family: str  # unit of the held-out split
    label: int  # 1 = AI-generated, 0 = real
    license: str
    note: str = ""


def _aigvd(rel: str, generator: str, family: str, note: str = "") -> ZipSource:
    key = "aigvd-" + rel.rsplit(".", 1)[0].replace("/", "-").lower()
    return ZipSource(
        key=key,
        repo_id=AIGVDBENCH_REPO,
        path=f"AIGVDBench/{rel}",
        generator=generator,
        family=family,
        label=1,
        license=AIGVDBENCH_LICENSE,
        note=note,
    )


AIGVDBENCH_AI: tuple[ZipSource, ...] = (
    # Commercial (closed-source) services.
    _aigvd("ClosedSource/Gen2.zip", "Runway Gen-2", "Runway"),
    _aigvd("ClosedSource/Gen3.zip", "Runway Gen-3", "Runway"),
    _aigvd("ClosedSource/Jimeng.zip", "Jimeng (Dreamina)", "Jimeng"),
    _aigvd("ClosedSource/Luma.zip", "Luma Dream Machine", "Luma"),
    _aigvd("ClosedSource/Opensora.zip", "Open-Sora (hosted)", "Open-Sora"),
    _aigvd("ClosedSource/Sora.zip", "OpenAI Sora", "Sora"),
    _aigvd("ClosedSource/causvid_24fps.zip", "CausVid", "Wan", "distilled from Wan 2.1"),
    _aigvd("ClosedSource/kling.zip", "Kling", "Kling"),
    _aigvd("ClosedSource/pika.zip", "Pika", "Pika"),
    _aigvd("ClosedSource/vidu.zip", "Vidu", "Vidu"),
    _aigvd("ClosedSource/wan.zip", "Wan (hosted)", "Wan"),
    # Open-source image-to-video.
    _aigvd("OpenSource/I2V/EasyAnimate.zip", "EasyAnimate I2V", "EasyAnimate"),
    _aigvd("OpenSource/I2V/LTX.zip", "LTX-Video I2V", "LTX"),
    _aigvd("OpenSource/I2V/Pyramid-Flow.zip", "Pyramid Flow I2V", "Pyramid-Flow"),
    _aigvd("OpenSource/I2V/SEINE.zip", "SEINE", "SEINE"),
    _aigvd("OpenSource/I2V/SVD.zip", "Stable Video Diffusion", "SVD"),
    _aigvd("OpenSource/I2V/VideoCrafter.zip", "VideoCrafter I2V", "VideoCrafter"),
    # Open-source text-to-video.
    _aigvd("OpenSource/T2V/AccVideo.zip", "AccVideo", "HunyuanVideo", "distilled HunyuanVideo"),
    _aigvd("OpenSource/T2V/AnimateDiff.zip", "AnimateDiff", "AnimateDiff"),
    _aigvd("OpenSource/T2V/Cogvideox1.5.zip", "CogVideoX 1.5 T2V", "CogVideoX"),
    _aigvd("OpenSource/T2V/EasyAnimate.zip", "EasyAnimate T2V", "EasyAnimate"),
    _aigvd("OpenSource/T2V/HunyuanVideo.zip", "HunyuanVideo", "HunyuanVideo"),
    _aigvd("OpenSource/T2V/IPOC.zip", "IPOC", "CogVideoX", "preference-tuned CogVideoX"),
    _aigvd("OpenSource/T2V/LTX.zip", "LTX-Video T2V", "LTX"),
    _aigvd("OpenSource/T2V/Open-Sora.zip", "Open-Sora", "Open-Sora"),
    _aigvd("OpenSource/T2V/Pyramid-Flow.zip", "Pyramid Flow T2V", "Pyramid-Flow"),
    _aigvd("OpenSource/T2V/RepVideo.zip", "RepVideo", "CogVideoX", "built on CogVideoX"),
    _aigvd("OpenSource/T2V/VideoCrafter.zip", "VideoCrafter T2V", "VideoCrafter"),
    _aigvd("OpenSource/T2V/Wan2.1.zip", "Wan 2.1", "Wan"),
    # Video-to-video.
    _aigvd("OpenSource/V2V/Cogvideox1.5.zip", "CogVideoX 1.5 V2V", "CogVideoX"),
    _aigvd("OpenSource/V2V/LTX.zip", "LTX-Video V2V", "LTX"),
)

AIGVDBENCH_REAL = ZipSource(
    key="aigvd-real",
    repo_id=AIGVDBENCH_REPO,
    path="AIGVDBench/Real/Real.zip",
    generator="real",
    family="real",
    label=0,
    license=AIGVDBENCH_LICENSE + "; clips cut from public YouTube videos (research use)",
)

BITMIND_LICENSE = (
    "no licence stated (BitMind subnet-34 collection on Hugging Face); used for evaluation only"
)


def _bitmind(repo: str, generator: str, family: str) -> ZipSource:
    return ZipSource(
        key="ext-" + repo.rsplit("/", maxsplit=1)[-1],
        repo_id=repo,
        path="data_001.zip",
        generator=generator,
        family=family,
        label=1,
        license=BITMIND_LICENSE,
    )


# Newer generators than AIGVDBench covers, for an external test only.
EXTERNAL_ZIPS: tuple[ZipSource, ...] = (
    _bitmind("34data/gen-videos-sora2", "OpenAI Sora 2", "Sora"),
    _bitmind("34data/gen-videos-veo3", "Google Veo 3", "Veo"),
)

# Synthetic talking-head portraits (text-to-video), one folder per service.
NFI_FOLDERS: dict[str, tuple[str, str]] = {
    "fake/KlingAI_SYN": ("Kling (portrait)", "Kling"),
    "fake/Luma_SYN": ("Luma (portrait)", "Luma"),
    "fake/Pika_SYN": ("Pika (portrait)", "Pika"),
    "fake/PixVerse_SYN": ("PixVerse (portrait)", "PixVerse"),
    "fake/Runway_SYN": ("Runway (portrait)", "Runway"),
    "fake/Sora_SYN": ("Sora (portrait)", "Sora"),
}

# Families never seen in training: they measure generalisation to new generators.
# They include the best-known commercial models named in the project brief.
HELD_OUT_FAMILIES: frozenset[str] = frozenset(
    {"Sora", "Kling", "Wan", "HunyuanVideo", "Vidu", "Luma"}
)

# Fractions of each generator's clip numbers that go to train / val / test.
# AIGVDBench names generated clips by prompt number (0000.mp4 ...), and every
# generator uses the same prompts, so splitting by that number keeps a prompt
# from appearing in training (for a seen family) and in testing (for a held-out
# one).
BUCKETS: tuple[tuple[Split, float], ...] = (("train", 0.70), ("val", 0.85), ("test", 1.0))


def stable_unit(text: str) -> float:
    """Deterministic value in [0, 1) derived from ``text``."""
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def prompt_bucket(stem: str) -> Split:
    u = stable_unit(f"aigvd-prompt:{stem}")
    for name, upper in BUCKETS:
        if u < upper:
            return name
    return "test"


def by_key() -> dict[str, ZipSource]:
    return {s.key: s for s in (*AIGVDBENCH_AI, AIGVDBENCH_REAL, *EXTERNAL_ZIPS)}


# --------------------------------------------------------------- face manipulation

THB_REPO = "luchaoqi/TalkingHeadBench"
THB_LICENSE = (
    "MIT (TalkingHeadBench); identities from FFHQ (CC BY-NC-SA 4.0), motion from CelebV-HQ"
)
CELEBV_REPO = "saeed-5959/celebv_hq_head_talking"
CELEBV_LICENSE = (
    "CelebV-HQ (non-commercial research only; clips cut from YouTube), via an unofficial "
    "Hugging Face copy without a stated licence"
)
# Face-animation methods in TalkingHeadBench. The first four train the face
# probe; the rest are held out to measure generalisation to unseen methods.
THB_TRAIN_METHODS: tuple[str, ...] = (
    "LivePortrait",
    "AniPortraitAudio",
    "AniPortraitVideo",
    "Hallo",
)
THB_HELD_OUT_METHODS: tuple[str, ...] = ("Hallo2", "EmoPortrait", "MAGI-1", "Hallo3")
