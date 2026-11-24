"""Read and validate C2PA Content Credentials with the optional ``c2pa-python`` library.

Without the library we can still tell that a manifest is present (see ``metadata.py``),
but not whether its signature and hashes are valid.
"""

from __future__ import annotations

import io
import json
import re
from typing import Any

from mediaforensics.schemas import C2PAStatus

_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "TIFF": "image/tiff",
    "HEIF": "image/heif",
    "AVIF": "image/avif",
}
_SOURCE_TYPE_RE = re.compile(r"digitalsourcetype/([A-Za-z]+)")


def library_available() -> bool:
    try:
        import c2pa  # noqa: F401
    except ImportError:
        return False
    return True


def _read_store(mime: str, data: bytes) -> dict[str, Any]:
    import c2pa

    reader_cls = getattr(c2pa, "Reader", None)
    if reader_cls is None:
        raise RuntimeError("installed c2pa-python is too old; need >= 0.6")
    reader = reader_cls(mime, io.BytesIO(data))
    try:
        store: dict[str, Any] = json.loads(reader.json())
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            close()
    return store


def _claim_generator(manifest: dict[str, Any]) -> str | None:
    gen = manifest.get("claim_generator")
    if isinstance(gen, str) and gen:
        return gen
    info = manifest.get("claim_generator_info")
    if isinstance(info, list) and info and isinstance(info[0], dict):
        parts = [str(info[0].get("name") or ""), str(info[0].get("version") or "")]
        joined = " ".join(p for p in parts if p)
        return joined or None
    return None


def parse_store(store: dict[str, Any]) -> C2PAStatus:
    """Turn a c2pa manifest-store JSON document into a ``C2PAStatus``."""
    status = C2PAStatus(present=True)
    manifests = store.get("manifests") or {}
    active = store.get("active_manifest")
    manifest = manifests.get(active) if isinstance(active, str) else None
    if isinstance(manifest, dict):
        status.claim_generator = _claim_generator(manifest)

    status.digital_source_types = sorted(set(_SOURCE_TYPE_RE.findall(json.dumps(store))))

    errors: list[str] = []
    for item in store.get("validation_status") or []:
        if isinstance(item, dict):
            errors.append(str(item.get("code", "unknown")))
    results = (store.get("validation_results") or {}).get("activeManifest") or {}
    for item in results.get("failure") or []:
        if isinstance(item, dict):
            errors.append(str(item.get("code", "unknown")))
    status.validation_errors = sorted(set(errors))

    state = store.get("validation_state")
    if isinstance(state, str):
        status.verified = state.lower() in {"valid", "trusted"}
    else:
        status.verified = not errors
    return status


def read(data: bytes, image_format: str | None) -> C2PAStatus:
    """Validate the manifest in ``data``. Call only when a manifest is known to be present."""
    status = C2PAStatus(present=True)
    if not library_available():
        return status
    mime = _MIME.get(image_format or "")
    if mime is None:
        status.validation_errors.append(f"C2PA reading not supported for format {image_format}")
        return status
    try:
        store = _read_store(mime, data)
    except Exception as exc:  # the library's exception types differ between versions
        status.validation_errors.append(f"could not read manifest: {exc}")
        return status
    return parse_store(store)
