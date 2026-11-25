"""Read single members out of large ZIP archives on the Hugging Face Hub.

Video datasets are often published as multi-gigabyte ZIP files. Downloading a
whole archive to use a few hundred clips is impractical on a slow connection,
so this module reads the archive's central directory once (a few hundred KB)
and then fetches each wanted member with one HTTP range request. Every member
is checked against its CRC-32 before it is written to disk.
"""

from __future__ import annotations

import json
import logging
import struct
import time
import zipfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_SIGNATURE = 0x04034B50
# Local headers repeat the file name and may carry a different extra field than
# the central directory; fetch this much slack after the name.
HEADER_SLACK = 1024


@dataclass(frozen=True)
class ZipMember:
    name: str
    header_offset: int
    compress_size: int
    file_size: int
    compress_type: int
    crc: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_index(repo_id: str, path: str, repo_type: str = "dataset") -> list[ZipMember]:
    """List the files in a remote ZIP by reading only its central directory."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    prefix = "datasets/" if repo_type == "dataset" else ""
    with fs.open(f"{prefix}{repo_id}/{path}", "rb", block_size=1 << 20) as f:
        archive = zipfile.ZipFile(f)
        return [
            ZipMember(
                name=i.filename,
                header_offset=i.header_offset,
                compress_size=i.compress_size,
                file_size=i.file_size,
                compress_type=i.compress_type,
                crc=i.CRC,
            )
            for i in archive.infolist()
            if not i.is_dir()
        ]


def cached_index(
    repo_id: str, path: str, cache_dir: Path, repo_type: str = "dataset"
) -> list[ZipMember]:
    """:func:`read_index`, cached as JSON so it is read from the Hub only once."""
    safe = f"{repo_id}/{path}".replace("/", "__")
    cache = cache_dir / f"{safe}.json"
    if cache.is_file():
        return [ZipMember(**m) for m in json.loads(cache.read_text(encoding="utf-8"))]
    members = read_index(repo_id, path, repo_type)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps([m.to_dict() for m in members]), encoding="utf-8")
    tmp.replace(cache)
    return members


def extract_member(blob: bytes, member: ZipMember) -> bytes:
    """Decode one member from bytes that start at its local header."""
    if len(blob) < LOCAL_HEADER.size:
        raise ValueError(f"{member.name}: short read")
    fields = LOCAL_HEADER.unpack_from(blob)
    if fields[0] != LOCAL_SIGNATURE:
        raise ValueError(f"{member.name}: bad local header signature")
    name_len, extra_len = fields[9], fields[10]
    start = LOCAL_HEADER.size + name_len + extra_len
    data = blob[start : start + member.compress_size]
    if len(data) != member.compress_size:
        raise ValueError(f"{member.name}: truncated ({len(data)} of {member.compress_size} bytes)")
    if member.compress_type == zipfile.ZIP_STORED:
        out = data
    elif member.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompress(data, -15)
    else:
        raise ValueError(f"{member.name}: unsupported compression {member.compress_type}")
    if len(out) != member.file_size or zlib.crc32(out) != member.crc:
        raise ValueError(f"{member.name}: CRC or size mismatch")
    return out


class RemoteZip:
    """Fetch members of one Hub-hosted ZIP with HTTP range requests."""

    def __init__(self, repo_id: str, path: str, repo_type: str = "dataset") -> None:
        from huggingface_hub import hf_hub_url

        self.url = hf_hub_url(repo_id, path, repo_type=repo_type)
        self._resolved: str | None = None
        self._resolved_at = 0.0

    def _target(self, client: Any) -> str:
        # The Hub redirects to a signed CDN URL; resolve it once and refresh it
        # every few minutes, before the signature expires.
        if self._resolved is None or time.monotonic() - self._resolved_at > 600:
            response = client.head(self.url)
            response.raise_for_status()
            self._resolved = str(response.url)
            self._resolved_at = time.monotonic()
        return self._resolved

    def fetch(self, member: ZipMember, client: Any, retries: int = 3) -> bytes:
        start = member.header_offset
        end = start + LOCAL_HEADER.size + len(member.name.encode()) + HEADER_SLACK
        end += member.compress_size
        last: Exception | None = None
        for attempt in range(retries):
            try:
                response = client.get(
                    self._target(client), headers={"Range": f"bytes={start}-{end}"}
                )
                if response.status_code in (401, 403):
                    self._resolved = None  # signature expired
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(f"server ignored the range request ({response.status_code})")
                return extract_member(response.content, member)
            except Exception as exc:
                last = exc
                logger.debug("retry %d for %s: %s", attempt + 1, member.name, exc)
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"could not fetch {member.name}: {last}")
