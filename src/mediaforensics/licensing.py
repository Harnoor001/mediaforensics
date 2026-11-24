"""Licence gate: stops research-only data from reaching a model meant for commercial use.

The registry lives in ``configs/datasets.yaml``. Every dataset in a training manifest must
be registered. Under the ``commercial`` policy, training fails if any dataset (or, for
self-generated data, any generator) is not explicitly marked ``commercial_use: true``.
The policy used is written into the trained head's metadata, so a commercial deployment
can refuse to load a research-trained head.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from mediaforensics.settings import LicensePolicy

CommercialUse = Literal["true", "false", "unknown"]


class LicenseError(ValueError):
    """A dataset or generator is unregistered or not allowed under the active policy."""


@dataclass(frozen=True)
class LicenseEntry:
    name: str
    commercial_use: CommercialUse
    terms: str
    source: str
    generators_must_be_registered: bool = False


@dataclass(frozen=True)
class Registry:
    datasets: dict[str, LicenseEntry]
    generators: dict[str, LicenseEntry] = field(default_factory=dict)


def _normalise_commercial(value: Any) -> CommercialUse:
    if value is True or str(value).lower() == "true":
        return "true"
    if value is False or str(value).lower() == "false":
        return "false"
    return "unknown"


def _entries(raw: dict[str, Any] | None) -> dict[str, LicenseEntry]:
    out: dict[str, LicenseEntry] = {}
    for name, spec in (raw or {}).items():
        spec = spec or {}
        out[name] = LicenseEntry(
            name=name,
            commercial_use=_normalise_commercial(spec.get("commercial_use", "unknown")),
            terms=str(spec.get("terms", "")),
            source=str(spec.get("source", "")),
            generators_must_be_registered=bool(spec.get("generators_must_be_registered", False)),
        )
    return out


def load_registry(path: Path) -> Registry:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Registry(
        datasets=_entries(raw.get("datasets")), generators=_entries(raw.get("generators"))
    )


def check_usage(
    registry: Registry,
    rows: Iterable[tuple[str, str | None]],
    policy: LicensePolicy,
) -> list[str]:
    """Validate (dataset, generator) pairs against the registry.

    Returns a list of human-readable warnings for anything allowed but worth flagging.
    Raises ``LicenseError`` listing every violation at once, so a long manifest does not
    have to be fixed one error at a time.
    """
    errors: set[str] = set()
    warnings: set[str] = set()
    for dataset, generator in rows:
        entry = registry.datasets.get(dataset)
        if entry is None:
            errors.add(f"dataset '{dataset}' is not in the licence registry")
            continue
        if policy == "commercial" and entry.commercial_use != "true":
            errors.add(
                f"dataset '{dataset}' has commercial_use={entry.commercial_use}; "
                "not allowed under the commercial policy"
            )
        elif policy == "research" and entry.commercial_use != "true":
            warnings.add(f"dataset '{dataset}' is not cleared for commercial use")

        if entry.generators_must_be_registered and generator:
            gen = registry.generators.get(generator)
            if gen is None:
                errors.add(f"generator '{generator}' (dataset '{dataset}') is not registered")
            elif policy == "commercial" and gen.commercial_use != "true":
                errors.add(
                    f"generator '{generator}' has commercial_use={gen.commercial_use}; "
                    "not allowed under the commercial policy"
                )
    if errors:
        raise LicenseError("Licence check failed:\n  - " + "\n  - ".join(sorted(errors)))
    return sorted(warnings)


def head_allowed(head_policy: str | None, deployment_policy: LicensePolicy) -> bool:
    """A commercial deployment may only load heads trained under the commercial policy."""
    if deployment_policy == "research":
        return True
    return head_policy == "commercial"
