"""Training manifests: one CSV row per image.

Columns: ``path,label,dataset,split`` plus optional ``generator``.

* ``path``: relative to the manifest file, or absolute
* ``label``: ``real`` / ``fake`` (also accepts ``0`` / ``1`` and ``ai``)
* ``dataset``: a name registered in ``configs/datasets.yaml``
* ``split``: ``train``, ``val`` or ``test``
* ``generator``: model that made a fake (``sdxl_base_1_0``, ``midjourney_v6``...); empty for
  real images. Needed for per-generator and unseen-generator evaluation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS = frozenset({"path", "label", "dataset", "split"})
_LABELS = {"real": 0, "0": 0, "fake": 1, "ai": 1, "1": 1}


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class ManifestRow:
    path: Path
    label: int
    dataset: str
    split: str
    generator: str


def read_manifest(path: Path, split: str | None = None) -> list[ManifestRow]:
    base = path.parent
    rows: list[ManifestRow] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ManifestError(f"{path}: missing columns {sorted(missing)}")
        for line_no, raw in enumerate(reader, start=2):
            label_text = (raw.get("label") or "").strip().lower()
            if label_text not in _LABELS:
                raise ManifestError(f"{path}:{line_no}: unknown label '{raw.get('label')}'")
            row_split = (raw.get("split") or "").strip()
            if split is not None and row_split != split:
                continue
            file_path = Path((raw.get("path") or "").strip())
            if not file_path.is_absolute():
                file_path = base / file_path
            label = _LABELS[label_text]
            generator = (raw.get("generator") or "").strip()
            rows.append(
                ManifestRow(
                    path=file_path,
                    label=label,
                    dataset=(raw.get("dataset") or "").strip(),
                    split=row_split,
                    generator=generator if label == 1 else "",
                )
            )
    if not rows:
        raise ManifestError(f"{path}: no rows" + (f" for split '{split}'" if split else ""))
    return rows
