"""Optional dependencies.

grid-doctor's remapping core needs only its base dependencies.  Writing
Zarr stores, S3 access and the Numba kernels come with extras
(``grid-doctor[zarr]``, ``grid-doctor[s3]``, ``grid-doctor[fast]``).
Code that needs one of them imports it through :func:`require`, so a
missing package says which extra to install.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import re
from functools import cache
from types import ModuleType


def require(module: str, *, extra: str, feature: str, min_version: str | None = None) -> ModuleType:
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
    min_version:
        Oldest version that works, e.g. ``"3"``.  Only the leading
        numbers of the versions are compared.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    ModuleNotFoundError
        If the module is not installed.  An import error raised from
        inside the module (a broken install) is passed on unchanged.
    ImportError
        If the installed version is older than *min_version*.
    """
    try:
        imported = importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing = (error.name or "").split(".")[0]
        if missing != module.split(".")[0]:
            raise
        raise ModuleNotFoundError(
            f"{feature} needs the optional package {module!r}. Install it with: pip install 'grid-doctor[{extra}]'",
            name=module,
        ) from error
    if min_version is not None:
        installed = _version_of(imported)
        if _numbers(installed) < _numbers(min_version):
            raise ImportError(
                f"{feature} needs {module}>={min_version}, but {module} {installed} is installed. "
                f"Upgrade it with: pip install 'grid-doctor[{extra}]'",
                name=module,
            )
    return imported


def _version_of(module: ModuleType) -> str:
    """Return the installed version of *module*, or ``"0"`` if unknown."""
    version = getattr(module, "__version__", None)
    if isinstance(version, str):
        return version
    try:
        return importlib.metadata.version(module.__name__.split(".")[0])
    except importlib.metadata.PackageNotFoundError:
        return "0"


def _numbers(version: str) -> tuple[int, ...]:
    """Return the leading numbers of a version: ``"3.1.5rc1"`` -> ``(3, 1, 5)``."""
    match = re.match(r"\d+(?:\.\d+)*", version)
    return tuple(int(part) for part in match.group().split(".")) if match else (0,)


@cache
def is_available(module: str) -> bool:
    """Tell whether a module can be imported, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False
