"""Plan the face-manipulation data: TalkingHeadBench fakes and CelebV-HQ real clips.

TalkingHeadBench animates FFHQ portraits with motion (and audio) taken from
CelebV-HQ clips, using six face-animation methods: talking-head and lip-sync
deepfakes. Its authors publish an identity-disjoint train/val/test split of
real CelebV-HQ clips; the real clips here come from an unofficial copy of
CelebV-HQ on the Hub, restricted to the ids in that split.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from mediaforensics.video.data.fetch import ClipRecord
from mediaforensics.video.data.sources import (
    CELEBV_LICENSE,
    CELEBV_REPO,
    THB_HELD_OUT_METHODS,
    THB_LICENSE,
    THB_REPO,
    THB_TRAIN_METHODS,
)

SPLIT_NAMES = {"Train": "train", "Val": "val", "Test": "test"}


def build_face_plan(
    per_method_train: int = 70,
    per_method_val: int = 25,
    per_method_test: int = 40,
    seed: int = 0,
) -> list[ClipRecord]:
    from huggingface_hub import HfApi, hf_hub_download

    rng = random.Random(seed)
    api = HfApi()
    records: list[ClipRecord] = []

    thb_files = sorted(
        f
        for f in api.list_repo_files(THB_REPO, repo_type="dataset")
        if f.startswith("fake/") and f.endswith(".mp4")
    )
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for f in thb_files:
        parts = f.split("/")
        if parts[1] == "additional_dataset":
            groups[(parts[2], "test")].append(f)
        else:
            groups[(parts[1], parts[2])].append(f)
    want = {"train": per_method_train, "val": per_method_val, "test": per_method_test}
    for (method, split), files in sorted(groups.items()):
        known = method in THB_TRAIN_METHODS or method in THB_HELD_OUT_METHODS
        if not known or (method in THB_HELD_OUT_METHODS and split != "test"):
            continue
        for f in rng.sample(files, min(want[split], len(files))):
            name = f.rsplit("/", 1)[-1]
            key = f"thb-{method.lower()}"
            records.append(
                ClipRecord(
                    clip_id=f"{key}/{name}",
                    source=key,
                    generator=method,
                    family=method,
                    label=1,
                    split=split,
                    member=f,
                    path=f"faces/{key}/{name}",
                    size=0,
                    license=THB_LICENSE,
                    repo=THB_REPO,
                )
            )

    split_path = hf_hub_download(THB_REPO, "real/real_dataset_split.json", repo_type="dataset")
    thb_split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    copies: dict[str, str] = {}
    for f in api.list_repo_files(CELEBV_REPO, repo_type="dataset"):
        if f.endswith(".mp4"):
            copies.setdefault(f.rsplit("/", 1)[-1], f)
    for split_name, sources in thb_split.items():
        split = SPLIT_NAMES[split_name]
        for name in sorted(sources.get("CelebV-HQ", [])):
            if name not in copies:
                continue
            records.append(
                ClipRecord(
                    clip_id=f"celebv/{name}",
                    source="celebv",
                    generator="real",
                    family="real",
                    label=0,
                    split=split,
                    member=copies[name],
                    path=f"faces/celebv/{name}",
                    size=0,
                    license=CELEBV_LICENSE,
                    repo=CELEBV_REPO,
                )
            )
    return records
