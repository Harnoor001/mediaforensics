from __future__ import annotations

import io

from PIL import Image

from mediaforensics.forensics import inspect_file
from mediaforensics.forensics.metadata import (
    estimate_jpeg_quality,
    inspect_metadata,
    parse_a1111_parameters,
    parse_comfyui,
    xmp_values,
)

from .helpers import (
    A1111_PARAMETERS,
    COMFYUI_PROMPT,
    jpeg_bytes,
    noise_image,
    png_bytes,
    xmp_packet,
)


def _inspect(data: bytes):
    img = Image.open(io.BytesIO(data))
    img.load()
    return inspect_metadata(data, img)


def _codes(findings) -> set[str]:
    return {e.code for e in findings.evidence}


def test_a1111_parameters_in_png_are_strong_ai_evidence() -> None:
    findings = _inspect(png_bytes(noise_image(), {"parameters": A1111_PARAMETERS}))
    ev = next(e for e in findings.evidence if e.code == "png.sd_parameters")
    assert ev.direction == "ai"
    assert ev.strength == "strong"
    params = findings.fields["generation_parameters"]
    assert params["Steps"] == "30"
    assert params["Seed"] == "1234567"
    assert params["Model"] == "sd_xl_base_1.0"
    assert params["prompt"].startswith("a photo of an astronaut")


def test_a1111_parameters_in_jpeg_user_comment() -> None:
    comment = b"UNICODE\x00" + A1111_PARAMETERS.encode("utf-16-be")
    data = jpeg_bytes(noise_image(), exif_ifd={0x9286: comment})
    assert "exif.sd_parameters" in _codes(_inspect(data))


def test_comfyui_workflow_detected() -> None:
    findings = _inspect(png_bytes(noise_image(), {"prompt": COMFYUI_PROMPT}))
    assert "png.comfyui_workflow" in _codes(findings)
    assert findings.fields["generation_parameters"]["Model"] == "flux1-dev.safetensors"


def test_xmp_trained_algorithmic_media() -> None:
    xmp = xmp_packet(
        "<Iptc4xmpExt:DigitalSourceType>"
        "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
        "</Iptc4xmpExt:DigitalSourceType>"
    )
    findings = _inspect(jpeg_bytes(noise_image(), xmp=xmp))
    ev = next(e for e in findings.evidence if e.code == "xmp.ai_generated")
    assert ev.strength == "strong"


def test_xmp_composite_is_ai_edited() -> None:
    xmp = xmp_packet('<Iptc4xmpExt:DigitalSourceType rdf:resource="x"/>').replace(
        'rdf:about=""',
        'rdf:about="" Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/'
        'digitalsourcetype/compositeWithTrainedAlgorithmicMedia"',
    )
    assert "xmp.ai_edited" in _codes(_inspect(jpeg_bytes(noise_image(), xmp=xmp)))


def test_camera_exif_is_weak_authentic_evidence() -> None:
    data = jpeg_bytes(
        noise_image(),
        quality=90,
        exif={0x010F: "Canon", 0x0110: "Canon EOS R6"},
        exif_ifd={0x829D: 2.8, 0x829A: 0.004, 0x8827: 200},
    )
    findings = _inspect(data)
    ev = next(e for e in findings.evidence if e.code == "exif.camera")
    assert ev.direction == "authentic"
    assert ev.strength == "weak"
    assert "Canon EOS R6" in ev.detail
    assert "1/250 s" in ev.detail
    assert findings.fields["jpeg_quality"] == 90


def test_ai_tool_in_software_field() -> None:
    data = jpeg_bytes(noise_image(), exif={0x0131: "Adobe Firefly Image 3"})
    ev = next(e for e in _inspect(data).evidence if e.code == "meta.ai_tool")
    assert "Adobe Firefly" in ev.detail


def test_editor_is_context_only() -> None:
    data = jpeg_bytes(noise_image(), exif={0x0131: "Adobe Photoshop 25.0 (Windows)"})
    findings = _inspect(data)
    ev = next(e for e in findings.evidence if e.code == "meta.editor")
    assert ev.direction == "neutral"
    assert "meta.ai_tool" not in _codes(findings)


def test_plain_png_has_no_metadata_and_generator_size_info() -> None:
    findings = _inspect(png_bytes(noise_image(1024, 1024)))
    codes = _codes(findings)
    assert "file.no_metadata" in codes
    assert "file.generator_size" in codes
    assert all(e.strength == "info" for e in findings.evidence)


def test_parse_a1111_rejects_plain_text() -> None:
    assert parse_a1111_parameters("just a caption") is None


def test_parse_comfyui_rejects_non_graph_json() -> None:
    assert parse_comfyui('{"hello": "world"}') is None
    assert parse_comfyui("not json") is None


def test_xmp_values_forms() -> None:
    xmp = (
        '<rdf:Description xmp:CreatorTool="Tool A"><dc:description><rdf:Alt>'
        '<rdf:li xml:lang="x-default">A &amp; B</rdf:li></rdf:Alt></dc:description>'
        "<xmp:Label>Plain</xmp:Label></rdf:Description>"
    )
    assert xmp_values(xmp, "xmp:CreatorTool") == ["Tool A"]
    assert xmp_values(xmp, "dc:description") == ["A & B"]
    assert xmp_values(xmp, "xmp:Label") == ["Plain"]


def test_jpeg_quality_estimate_tracks_encoder_setting() -> None:
    for q in (60, 75, 95):
        data = jpeg_bytes(noise_image(), quality=q)
        img = Image.open(io.BytesIO(data))
        est = estimate_jpeg_quality(img)
        assert est is not None
        assert abs(est[0] - q) <= 1
        assert est[1] is True


def test_inspect_file_reports_no_c2pa_for_plain_jpeg() -> None:
    data = jpeg_bytes(noise_image())
    img = Image.open(io.BytesIO(data))
    report = inspect_file(data, img, "image/jpeg")
    assert report.fields["c2pa"]["present"] is False


def _credit(text: str) -> bytes:
    return jpeg_bytes(noise_image(), xmp=xmp_packet(f'photoshop:Credit="{text}"'))


def test_a_credit_line_is_not_a_declaration() -> None:
    """A studio called Gemini must not turn a real photo into 'AI-generated'."""
    codes = _codes(_inspect(_credit("Gemini Photo Studio")))
    assert not codes & {"meta.ai_tool", "meta.ai_mention"}
    assert "meta.ai_tool" in _codes(_inspect(_credit("Made with Google AI")))
    assert "meta.ai_mention" in _codes(_inspect(_credit("Midjourney")))


def test_captions_that_deny_ai_or_use_ordinary_words_are_ignored() -> None:
    for text in (
        "Not AI-generated. Real photo.",
        "This is not an AI-generated image",
        "Shot on film, no Midjourney",
        "Gemini constellation over Shimla",
        "Firefly on a leaf",
    ):
        data = jpeg_bytes(noise_image(), exif={0x010E: text})
        assert "meta.ai_mention" not in _codes(_inspect(data)), text
    for text in ("AI-generated with Gemini", "Made with Firefly", "a Midjourney test"):
        data = jpeg_bytes(noise_image(), exif={0x010E: text})
        assert "meta.ai_mention" in _codes(_inspect(data)), text
