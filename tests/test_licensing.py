from __future__ import annotations

import pytest

from mediaforensics.licensing import LicenseError, check_usage, head_allowed, load_registry
from tests.conftest import REGISTRY


@pytest.fixture(scope="module")
def registry():  # type: ignore[no-untyped-def]
    return load_registry(REGISTRY)


def test_registry_loads(registry) -> None:  # type: ignore[no-untyped-def]
    assert registry.datasets["faceforensics_pp"].commercial_use == "false"
    assert registry.datasets["open_images_v7"].commercial_use == "true"
    assert registry.datasets["aigibench"].commercial_use == "unknown"
    assert registry.datasets["self_generated"].generators_must_be_registered


def test_commercial_rejects_research_and_unknown(registry) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(LicenseError) as err:
        check_usage(registry, [("faceforensics_pp", None), ("aigibench", None)], "commercial")
    assert "faceforensics_pp" in str(err.value) and "aigibench" in str(err.value)


def test_research_policy_allows_but_warns(registry) -> None:  # type: ignore[no-untyped-def]
    warnings = check_usage(registry, [("genimage", "midjourney")], "research")
    assert warnings == ["dataset 'genimage' is not cleared for commercial use"]


def test_unregistered_dataset_always_fails(registry) -> None:  # type: ignore[no-untyped-def]
    for policy in ("research", "commercial"):
        with pytest.raises(LicenseError, match="not in the licence registry"):
            check_usage(registry, [("scraped_from_somewhere", None)], policy)  # type: ignore[arg-type]


def test_self_generated_needs_registered_generator(registry) -> None:  # type: ignore[no-untyped-def]
    ok = [("open_images_v7", None), ("self_generated", "sdxl_base_1_0")]
    assert check_usage(registry, ok, "commercial") == []
    with pytest.raises(LicenseError, match="generator 'mystery_model'"):
        check_usage(registry, [("self_generated", "mystery_model")], "commercial")


def test_head_allowed() -> None:
    assert head_allowed("research", "research")
    assert head_allowed("commercial", "commercial")
    assert not head_allowed("research", "commercial")
    assert not head_allowed(None, "commercial")
