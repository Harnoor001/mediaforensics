"""Extension points for media types beyond still images (video, audio).

A media package plugs in by existing; shared modules need no edits:

* ``mediaforensics.<media>.api`` defines ``create_router(ctx: ApiContext) ->
  fastapi.APIRouter``. The service mounts it under ``/api/v1/<media>``.
  Results subclass :class:`mediaforensics.schemas.BaseAnalysis` and go into
  ``ctx.store`` so reports can be fetched later. Models load lazily on first
  use; the package reports its state in ``ctx.status[<media>]``, which
  ``/api/health`` returns.
* ``mediaforensics.<media>.cli`` defines a Typer ``app``. It becomes the
  ``mediaforensics <media> ...`` command group.

A missing package is skipped silently. An import error *inside* a package
that exists is raised, so a broken plug-in is never hidden.

Jobs that load a neural network or download large data should run inside
:func:`heavy_job_lock`, so parallel jobs on one machine take turns on the
GPU, memory and network instead of slowing each other down.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from mediaforensics.errors import MissingExtraError

if TYPE_CHECKING:
    from filelock import FileLock

MEDIA_PACKAGES: tuple[str, ...] = ("video", "audio")

# Packages that can decode each media type. With none of them, no such file can be read.
DECODERS: dict[str, tuple[str, ...]] = {"video": ("av",), "audio": ("soundfile", "av")}
# Packages of the optional extras that a decoder may need for one file but not another.
EXTRA_PACKAGES = frozenset({"av", "soundfile", "scipy", "cv2"})


def missing_extra(media: str, package: str | None = None) -> MissingExtraError:
    """The error to show when ``media`` support, or one ``package`` of it, is not installed."""
    detail = f" (missing package '{package}')" if package else ""
    return MissingExtraError(
        f"{media.capitalize()} support is not installed{detail}: install the '{media}' extra."
    )


def require_decoder(media: str) -> None:
    """Raise :class:`MissingExtraError` if nothing installed can read ``media`` files.

    Call it before loading a model, so a basic install does not download one for nothing.
    """
    packages = DECODERS.get(media, ())
    if packages and not any(importlib.util.find_spec(name) for name in packages):
        raise missing_extra(media)


def load_media_module(media: str, submodule: str) -> ModuleType | None:
    """Import ``mediaforensics.<media>.<submodule>``, or None if it does not exist."""
    package = f"mediaforensics.{media}"
    name = f"{package}.{submodule}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name in (package, name):
            return None
        raise


def heavy_job_lock(data_dir: Path | None = None, timeout: float = -1) -> FileLock:
    """Cross-process lock for GPU-, memory- or bandwidth-heavy jobs.

    Use as ``with heavy_job_lock(): ...``. ``timeout=-1`` waits indefinitely.
    Keep each locked job resumable and reasonably short (under about 45
    minutes) so other jobs get their turn.
    """
    from filelock import FileLock

    from mediaforensics.config import Settings

    root = data_dir or Settings.from_env().data_dir
    lock_dir = root / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(str(lock_dir / "heavy-job.lock"), timeout=timeout)
