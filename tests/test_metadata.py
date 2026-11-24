from __future__ import annotations

import json

import pytest

from mediaforensics.forensics.c2pa_check import parse_store
from mediaforensics.forensics.metadata import analyze_metadata, estimate_jpeg_quality
from mediaforensics.schemas import MetadataReport, Signal
from tests.conftest import XMP_AI, jpeg_bytes, open_bytes, png_bytes

SOFTWARE = 0x0131
MAKE = 0x010F
MODEL = 0x0110


def run(data: bytes) -> MetadataReport:
    return analyze_metadata(data, open_bytes(data))


def codes(report: MetadataReport) -> set[str]:
    return {e.code for e in report.evidence}


def only(report: MetadataReport, code: str):  # type: ignore[no-untyped-def]
    matches = [e for e in report.evidence if e.code == code]
    assert len(matches) == 1, f"expected one {code}, got {[e.code for e in report.evidence]}"
    return matches[0]


def test_sd_webui_parameters_are_declared_ai() -> None:
    params = "a castle at dusk\nSteps: 30, Sampler: DPM++ 2M, CFG scale: 7, Seed: 42, Size: 512x512"
    report = run(png_bytes(text={"parameters": params}))
    ev = only(report, "text.sd_webui_parameters")
    assert ev.signal is Signal.AI and ev.strength == "strong"
    assert "parameters" in report.text_chunk_keys


def test_parameters_key_without_sd_fields_is_ignored() -> None:
    report = run(png_bytes(text={"parameters": "exposure +1, contrast 10"}))
    assert "text.sd_webui_parameters" not in codes(report)


def test_comfyui_workflow_detected() -> None:
    prompt = json.dumps({"3": {"class_type": "KSampler", "inputs": {"seed": 1}}})
    report = run(png_bytes(text={"prompt": prompt}))
    assert only(report, "text.comfyui_workflow").strength == "strong"


def test_invokeai_metadata_detected() -> None:
    report = run(png_bytes(text={"invokeai_metadata": "{}"}))
    assert only(report, "text.invokeai_metadata").signal is Signal.AI


def test_exif_software_naming_generator_is_strong() -> None:
    report = run(jpeg_bytes(exif={SOFTWARE: "Adobe Firefly"}))
    ev = only(report, "metadata.generator_named")
    assert ev.strength == "strong"
    assert ev.details["generator"] == "Adobe Firefly"
    assert report.exif["Software"] == "Adobe Firefly"


def test_exif_editor_is_weak_edit_signal_not_ai() -> None:
    report = run(jpeg_bytes(exif={SOFTWARE: "Adobe Photoshop 25.0 (Windows)"}))
    ev = only(report, "metadata.editor_named")
    assert ev.signal is Signal.EDITED and ev.strength == "weak"
    assert "metadata.generator_named" not in codes(report)


def test_free_text_generator_mention_is_only_moderate() -> None:
    report = run(png_bytes(text={"Comment": "made with Midjourney v6"}))
    assert only(report, "metadata.generator_named").strength == "moderate"


@pytest.mark.parametrize("comment", ["Paris fashion runway", "edited in photoshop"])
def test_free_text_does_not_produce_false_hits(comment: str) -> None:
    report = run(png_bytes(text={"Comment": comment}))
    assert not codes(report) & {"metadata.generator_named", "metadata.editor_named"}


def test_camera_exif_is_weak_capture_signal() -> None:
    report = run(jpeg_bytes(exif={MAKE: "Canon", MODEL: "Canon EOS R5"}))
    ev = only(report, "metadata.camera_exif")
    assert ev.signal is Signal.CAPTURE and ev.strength == "weak"
    assert "(Canon EOS R5)" in ev.message


def test_iptc_source_type_in_jpeg_xmp() -> None:
    report = run(jpeg_bytes(xmp=XMP_AI))
    ev = only(report, "provenance.iptc_digital_source_type")
    assert ev.signal is Signal.AI and ev.strength == "strong"
    assert ev.details == {"value": "trainedAlgorithmicMedia", "found_in": "xmp"}
    assert report.xmp_present
    assert report.iptc_digital_source_types == ["trainedAlgorithmicMedia"]


def test_iptc_source_type_in_png_itxt() -> None:
    report = run(png_bytes(itxt={"XML:com.adobe.xmp": XMP_AI.decode()}))
    assert only(report, "provenance.iptc_digital_source_type").details["found_in"] == "xmp"


def test_xmp_creator_tool_checked_for_generators() -> None:
    xmp = XMP_AI.replace(b"Example Studio 2.0", b"Midjourney")
    report = run(jpeg_bytes(xmp=xmp))
    ev = only(report, "metadata.generator_named")
    assert ev.details["field"] == "XMP CreatorTool"


def test_c2pa_marker_detected() -> None:
    jumbf = (
        b"JP\x00\x01\x00\x00\x00\x01" + b"\x00\x00\x00\x30jumb\x00\x00\x00\x28jumd" + b"\x00" * 16
    )
    report = run(jpeg_bytes(app11=jumbf + b"\x03c2pa\x00"))
    assert report.c2pa.present
    assert report.c2pa.verified is None
    assert "provenance.c2pa_unverified" in codes(report)


@pytest.mark.parametrize("quality", [30, 50, 75, 90, 95, 100])
def test_jpeg_quality_estimate_matches_encoder(quality: int) -> None:
    img = open_bytes(jpeg_bytes(quality=quality))
    assert estimate_jpeg_quality(img) == (quality, True)


def test_no_metadata_is_info_only() -> None:
    report = run(png_bytes())
    ev = only(report, "metadata.none")
    assert ev.signal is Signal.INFO
    assert all(e.signal is Signal.INFO for e in report.evidence)


def test_generator_sized_image_without_camera_exif() -> None:
    report = run(png_bytes(size=(1024, 1024)))
    assert only(report, "metadata.generator_dimensions").strength == "weak"


def test_c2pa_store_parsing() -> None:
    store = {
        "active_manifest": "urn:uuid:1",
        "manifests": {
            "urn:uuid:1": {
                "claim_generator_info": [{"name": "Example Generator", "version": "1.2"}],
                "assertions": [
                    {
                        "label": "c2pa.actions",
                        "data": {
                            "actions": [
                                {
                                    "action": "c2pa.created",
                                    "digitalSourceType": "http://cv.iptc.org/newscodes/"
                                    "digitalsourcetype/trainedAlgorithmicMedia",
                                }
                            ]
                        },
                    }
                ],
            }
        },
        "validation_status": [{"code": "assertion.dataHash.mismatch"}],
    }
    status = parse_store(store)
    assert status.claim_generator == "Example Generator 1.2"
    assert status.digital_source_types == ["trainedAlgorithmicMedia"]
    assert status.verified is False
    assert status.validation_errors == ["assertion.dataHash.mismatch"]


def test_c2pa_validation_state_wins() -> None:
    assert parse_store({"validation_state": "Valid", "validation_status": []}).verified is True
    assert parse_store({"validation_state": "Invalid"}).verified is False
