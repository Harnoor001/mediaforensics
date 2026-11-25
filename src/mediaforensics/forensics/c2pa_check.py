"""C2PA Content Credentials: signed provenance embedded in the file.

Adobe Firefly, OpenAI (DALL-E 3 / GPT-image), Google, Microsoft Designer and a
growing number of cameras sign images with C2PA manifests. A manifest that
records an IPTC ``trainedAlgorithmicMedia`` source is the strongest available
evidence that an image was generated; one that records ``digitalCapture`` from
a camera is strong evidence it was not.

Reading uses ``c2pa-python`` when installed. Without it we can still notice
that a manifest is present, but cannot read or verify it.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from mediaforensics.schemas import Evidence

logger = logging.getLogger(__name__)

IPTC_PREFIX = "http://cv.iptc.org/newscodes/digitalsourcetype/"
AI_GENERATED_TYPES = {"trainedAlgorithmicMedia"}
AI_EDITED_TYPES = {"compositeWithTrainedAlgorithmicMedia"}
SYNTHETIC_TYPES = {"algorithmicMedia", "compositeSynthetic", "virtualRecording"}
CAPTURE_TYPES = {"digitalCapture", "computationalCapture", "negativeFilm", "positiveFilm"}


def _is_tamper_code(code: str) -> bool:
    """Validation codes that mean the content or manifest changed after signing."""
    lowered = code.lower()
    return "mismatch" in lowered or lowered == "claimsignature.missing"


def short_source_type(value: str) -> str:
    """``http://cv.iptc.org/.../trainedAlgorithmicMedia`` -> ``trainedAlgorithmicMedia``."""
    return value.rstrip("/").rsplit("/", 1)[-1]


@dataclass
class C2paFindings:
    present: bool = False
    verified_read: bool = False
    claim_generator: str | None = None
    issuer: str | None = None
    signed_at: str | None = None
    actions: list[str] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)
    software_agents: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "read": self.verified_read,
            "claim_generator": self.claim_generator,
            "issuer": self.issuer,
            "signed_at": self.signed_at,
            "actions": self.actions,
            "digital_source_types": self.source_types,
            "software_agents": self.software_agents,
            "validation_errors": self.validation_errors,
        }


def _agent_name(agent: Any) -> str | None:
    if isinstance(agent, str):
        return agent
    if isinstance(agent, dict):
        name = agent.get("name")
        version = agent.get("version")
        if name:
            return f"{name} {version}".strip() if version else str(name)
    return None


def _claim_generator(manifest: dict[str, Any]) -> str | None:
    info = manifest.get("claim_generator_info")
    if isinstance(info, list) and info:
        names = [n for n in (_agent_name(i) for i in info) if n]
        if names:
            return ", ".join(names)
    gen = manifest.get("claim_generator")
    return str(gen) if gen else None


def interpret_manifest_store(store: dict[str, Any]) -> C2paFindings:
    """Turn a c2pa manifest-store JSON document into findings and evidence."""
    findings = C2paFindings(present=True, verified_read=True)
    manifests = store.get("manifests") or {}
    active_label = store.get("active_manifest")
    active = manifests.get(active_label) if active_label else None
    if active is None and manifests:
        active = next(iter(manifests.values()))
    if active is None:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.empty",
                title="C2PA data without a readable manifest",
                detail="The file carries C2PA data but no active manifest could be read.",
                direction="neutral",
                strength="info",
            )
        )
        return findings

    findings.claim_generator = _claim_generator(active)
    sig = active.get("signature_info") or {}
    findings.issuer = sig.get("issuer") or sig.get("common_name")
    findings.signed_at = sig.get("time")

    for manifest in manifests.values():
        for assertion in manifest.get("assertions") or []:
            label = str(assertion.get("label", ""))
            if not label.startswith("c2pa.actions"):
                continue
            for action in (assertion.get("data") or {}).get("actions") or []:
                findings.actions.append(str(action.get("action", "")))
                dst = action.get("digitalSourceType")
                if dst:
                    findings.source_types.append(short_source_type(str(dst)))
                agent = _agent_name(action.get("softwareAgent"))
                if agent:
                    findings.software_agents.append(agent)

    findings.actions = sorted(set(findings.actions))
    findings.source_types = sorted(set(findings.source_types))
    findings.software_agents = sorted(set(findings.software_agents))
    statuses = store.get("validation_status") or []
    findings.validation_errors = sorted(
        {str(s.get("code")) for s in statuses if isinstance(s, dict) and s.get("code")}
    )
    # Two kinds of validation problems mean different things:
    # * tampering: a hash or signature no longer matches, so the pixels or the
    #   manifest changed after signing;
    # * verification gaps: untrusted or expired signing credentials, or an
    #   assertion written to an older spec. The claim is still what the signer
    #   wrote; we just cannot vouch for the signer's identity.
    tampered = [e for e in findings.validation_errors if _is_tamper_code(e)]
    unverified = [e for e in findings.validation_errors if e not in tampered]
    signer = findings.issuer or "unknown signer"
    tool = findings.claim_generator or ", ".join(findings.software_agents) or "unknown tool"
    types = set(findings.source_types)

    if tampered:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.invalid",
                title="C2PA manifest no longer matches the file",
                detail=(
                    f"Signed by {signer}, but validation reported: {', '.join(tampered)}. "
                    "The image or its manifest was modified after signing."
                ),
                direction="neutral",
                strength="weak",
            )
        )
    elif unverified:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.unverified_signature",
                title="C2PA signature not fully verified",
                detail=(
                    f"Signed by {signer}; validation noted: {', '.join(unverified)}. "
                    "These concern the signing credential or manifest format, not the image "
                    "content."
                ),
                direction="neutral",
                strength="info",
            )
        )
    if types & AI_GENERATED_TYPES:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.ai_generated",
                title="Content Credentials declare AI generation",
                detail=(
                    f"C2PA manifest signed by {signer} records the source type "
                    f"'trainedAlgorithmicMedia' (created with {tool})."
                ),
                direction="ai",
                strength="moderate" if tampered else "strong",
            )
        )
    elif types & AI_EDITED_TYPES:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.ai_edited",
                title="Content Credentials declare AI editing",
                detail=(
                    f"C2PA manifest signed by {signer} records "
                    f"'compositeWithTrainedAlgorithmicMedia' (edited with {tool})."
                ),
                direction="ai",
                strength="moderate" if tampered else "strong",
            )
        )
    elif types & SYNTHETIC_TYPES:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.synthetic",
                title="Content Credentials declare synthetic media",
                detail=f"Source type(s) {', '.join(sorted(types & SYNTHETIC_TYPES))}, from {tool}.",
                direction="ai",
                strength="moderate",
            )
        )
    elif types & CAPTURE_TYPES:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.capture",
                title="Content Credentials record a camera capture",
                detail=(
                    f"Signed by {signer} with source type "
                    f"{', '.join(sorted(types & CAPTURE_TYPES))} and no AI actions."
                    + (
                        " The signer could not be verified, and anyone can self-sign a "
                        "capture claim, so this counts for less."
                        if unverified
                        else ""
                    )
                ),
                direction="authentic",
                # A capture claim argues *against* AI, so an unverifiable signer
                # weakens it far more than it weakens an AI declaration.
                strength="weak" if tampered else ("moderate" if unverified else "strong"),
            )
        )
    else:
        findings.evidence.append(
            Evidence(
                source="c2pa",
                code="c2pa.present",
                title="Content Credentials present",
                detail=f"C2PA manifest from {tool}, signed by {signer}; no source type declared.",
                direction="neutral",
                strength="info",
            )
        )
    return findings


def _has_c2pa_markers(raw: bytes) -> bool:
    return b"jumb" in raw and b"c2pa" in raw


def inspect_c2pa(raw: bytes, mime_type: str) -> C2paFindings:
    try:
        import c2pa
    except ImportError:
        if not _has_c2pa_markers(raw):
            return C2paFindings()
        return C2paFindings(
            present=True,
            evidence=[
                Evidence(
                    source="c2pa",
                    code="c2pa.unverified",
                    title="C2PA manifest detected (not read)",
                    detail="Install the 'c2pa' extra to read and validate Content Credentials.",
                    direction="neutral",
                    strength="info",
                )
            ],
        )
    try:
        reader = c2pa.Reader(mime_type, io.BytesIO(raw))
        store = json.loads(reader.json())
    except c2pa.C2paError as exc:
        name = type(exc).__name__
        if "ManifestNotFound" in name or "JumbfNotFound" in str(exc):
            return C2paFindings()
        if "NotSupported" in name:
            return C2paFindings()
        logger.info("C2PA read failed: %s", exc)
        return C2paFindings(
            present=_has_c2pa_markers(raw),
            evidence=[
                Evidence(
                    source="c2pa",
                    code="c2pa.unreadable",
                    title="C2PA data could not be read",
                    detail=f"The manifest is present but unreadable ({exc}).",
                    direction="neutral",
                    strength="info",
                )
            ]
            if _has_c2pa_markers(raw)
            else [],
        )
    return interpret_manifest_store(store)
