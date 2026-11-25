"""File forensics: provenance and metadata evidence that needs no neural network."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from mediaforensics.forensics.c2pa_check import inspect_c2pa
from mediaforensics.forensics.metadata import inspect_metadata
from mediaforensics.schemas import Evidence

__all__ = ["ForensicsReport", "inspect_file"]


@dataclass
class ForensicsReport:
    evidence: list[Evidence] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)


def inspect_file(raw: bytes, img: Image.Image, mime_type: str) -> ForensicsReport:
    """Run C2PA and metadata checks on the exact bytes received."""
    c2pa = inspect_c2pa(raw, mime_type)
    meta = inspect_metadata(raw, img)
    fields = dict(meta.fields)
    fields["c2pa"] = c2pa.summary()
    meta_evidence = meta.evidence
    if c2pa.present:
        # The file does carry provenance, so "no descriptive metadata" would mislead.
        meta_evidence = [e for e in meta_evidence if e.code != "file.no_metadata"]
    return ForensicsReport(evidence=[*c2pa.evidence, *meta_evidence], fields=fields)
