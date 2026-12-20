"""Optional dependencies.

grid-doctor's remapping core needs only its base dependencies.  Writing
Zarr stores, S3 access and the Numba kernels come with extras
(``grid-doctor[zarr]``, ``grid-doctor[s3]``, ``grid-doctor[fast]``).
Code that needs one of them imports it through :func:`require`, so a
missing package says which extra to install.
"""

from __future__ import annotations

import importlib
import importlib.util
from functools import cache
from types import ModuleType


def require(module: str, *, extra: str, feature: str) -> ModuleType:
    """Import an optional dependency or say which extra provides it.

    Parameters
    ----------
    module:
        Name of the module to import, e.g. ``"s3fs"``.
    extra:
        The grid-doctor extra that installs it, e.g. ``"s3"``.
    feature:
        What needs the module, for the error message, e.g.
        ``"Writing to S3"``.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    ModuleNotFoundError
        If the module is not installed.  An import error raised from
        inside the module (a broken install) is passed on unchanged.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing = (error.name or "").split(".")[0]
        if missing != module.split(".")[0]:
            raise
        raise ModuleNotFoundError(
            f"{feature} needs the optional package {module!r}. Install it with: pip install 'grid-doctor[{extra}]'",
            name=module,
        ) from error


@cache
def is_available(module: str) -> bool:
    """Tell whether a module can be imported, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False
