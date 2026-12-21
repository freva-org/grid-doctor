"""Command-line helpers for grid-doctor conversion scripts.

The download helpers need ``requests`` (``grid-doctor[scripts]``) and
are loaded on first use.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .parser import get_parser, setup_logging_from_args

if TYPE_CHECKING:
    from .script_utils import AutoRaiseSession, download_file

_LAZY = {"AutoRaiseSession", "download_file"}


def __getattr__(name: str) -> object:
    """Load the download helpers, and with them ``requests``, on first use."""
    if name in _LAZY:
        obj = getattr(import_module(".script_utils", __name__), name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__: list[str] = [
    "AutoRaiseSession",
    "download_file",
    "get_parser",
    "setup_logging_from_args",
]
