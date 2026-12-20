"""Lets Pillow open HEIC/HEIF files, the default photo format on iPhones.

Importing this module is enough. Without ``pillow-heif`` those files are refused with the
usual "unsupported format" message.
"""

from __future__ import annotations

import contextlib

with contextlib.suppress(ImportError):
    from pillow_heif import register_heif_opener

    register_heif_opener()
