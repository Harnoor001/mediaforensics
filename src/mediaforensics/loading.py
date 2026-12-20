"""Safe decoding of untrusted uploads."""

from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass

from PIL import Image

import mediaforensics.heif  # noqa: F401  (lets Pillow open iPhone photos)
from mediaforensics.errors import FileTooLargeError, InvalidImageError, UnsupportedFormatError
from mediaforensics.imaging import to_rgb
from mediaforensics.schemas import FileInfo

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF", "MPO", "AVIF", "HEIF"}
# Pillow's MIME table has no entry for some formats it can decode.
_EXTRA_MIME = {"AVIF": "image/avif"}


@dataclass
class LoadedImage:
    raw: bytes
    image: Image.Image  # as decoded, before orientation is applied (for metadata)
    rgb: Image.Image  # orientation applied, alpha composited (for the model)
    info: FileInfo


def load_image(data: bytes, filename: str, max_bytes: int, max_pixels: int) -> LoadedImage:
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > max_bytes:
        raise FileTooLargeError(
            f"File is {len(data) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            fmt = img.format or ""
            if fmt not in SUPPORTED_FORMATS:
                raise UnsupportedFormatError(
                    f"Unsupported image format {fmt or 'unknown'}; "
                    f"supported: {', '.join(sorted(SUPPORTED_FORMATS))}."
                )
            if img.width * img.height > max_pixels:
                raise FileTooLargeError(
                    f"Image is {img.width}x{img.height}; the limit is {max_pixels:,} pixels."
                )
            img.load()
    except (UnsupportedFormatError, FileTooLargeError):
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise FileTooLargeError(f"Image dimensions are too large: {exc}") from exc
    except Exception as exc:
        raise InvalidImageError(f"Could not decode the file as an image: {exc}") from exc
    rgb = to_rgb(img)
    info = FileInfo(
        filename=filename,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        format=fmt,
        mime_type=Image.MIME.get(fmt) or _EXTRA_MIME.get(fmt, "application/octet-stream"),
        width=img.width,
        height=img.height,
        mode=img.mode,
        frames=int(getattr(img, "n_frames", 1)),
    )
    return LoadedImage(raw=data, image=img, rgb=rgb, info=info)
