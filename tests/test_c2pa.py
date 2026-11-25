from __future__ import annotations

from typing import Any

from mediaforensics.forensics.c2pa_check import _has_c2pa_markers, interpret_manifest_store

IPTC = "http://cv.iptc.org/newscodes/digitalsourcetype/"


def store(
    source_type: str | None,
    action: str = "c2pa.created",
    statuses: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    act: dict[str, Any] = {"action": action, "softwareAgent": {"name": "GPT-4o"}}
    if source_type:
        act["digitalSourceType"] = IPTC + source_type
    return {
        "active_manifest": "urn:uuid:1",
        "manifests": {
            "urn:uuid:1": {
                "claim_generator_info": [{"name": "ChatGPT", "version": "1.0"}],
                "signature_info": {"issuer": "OpenAI", "time": "2026-01-01T00:00:00Z"},
                "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [act]}}],
            }
        },
        "validation_status": statuses or [],
    }


def test_ai_generated_manifest() -> None:
    f = interpret_manifest_store(store("trainedAlgorithmicMedia"))
    assert f.present and f.verified_read
    assert f.issuer == "OpenAI"
    assert f.claim_generator == "ChatGPT 1.0"
    assert f.software_agents == ["GPT-4o"]
    ev = f.evidence[0]
    assert (ev.code, ev.direction, ev.strength) == ("c2pa.ai_generated", "ai", "strong")


def test_ai_edited_manifest() -> None:
    f = interpret_manifest_store(store("compositeWithTrainedAlgorithmicMedia", "c2pa.edited"))
    assert f.evidence[0].code == "c2pa.ai_edited"


def test_camera_capture_manifest() -> None:
    f = interpret_manifest_store(store("digitalCapture"))
    ev = f.evidence[0]
    assert (ev.code, ev.direction, ev.strength) == ("c2pa.capture", "authentic", "strong")


def test_credential_problems_keep_ai_declaration_strong() -> None:
    # Seen on real OpenAI/Sora files: an expired signing certificate and an action
    # assertion written to an older spec. Neither means the image was altered.
    f = interpret_manifest_store(
        store(
            "trainedAlgorithmicMedia",
            statuses=[
                {"code": "signingCredential.expired"},
                {"code": "assertion.action.malformed"},
            ],
        )
    )
    codes = {e.code: e for e in f.evidence}
    assert codes["c2pa.ai_generated"].strength == "strong"
    assert codes["c2pa.unverified_signature"].strength == "info"
    assert "c2pa.invalid" not in codes


def test_unverified_capture_claim_is_weakened() -> None:
    f = interpret_manifest_store(
        store("digitalCapture", statuses=[{"code": "signingCredential.untrusted"}])
    )
    assert {e.code: e for e in f.evidence}["c2pa.capture"].strength == "moderate"


def test_tampered_manifest_downgrades_evidence() -> None:
    f = interpret_manifest_store(
        store("trainedAlgorithmicMedia", statuses=[{"code": "assertion.dataHash.mismatch"}])
    )
    codes = {e.code: e for e in f.evidence}
    assert "c2pa.invalid" in codes
    assert codes["c2pa.ai_generated"].strength == "moderate"


def test_manifest_without_source_type_is_informational() -> None:
    f = interpret_manifest_store(store(None))
    assert f.evidence[0].code == "c2pa.present"
    assert f.evidence[0].strength == "info"


def test_empty_store() -> None:
    f = interpret_manifest_store({"manifests": {}})
    assert f.evidence[0].code == "c2pa.empty"


def test_marker_detection() -> None:
    assert _has_c2pa_markers(b"....jumb....c2pa....")
    assert not _has_c2pa_markers(b"plain jpeg bytes")
