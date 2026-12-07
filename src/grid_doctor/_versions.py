"""Versions of grid-doctor, its dependencies and ESMF, for bug reports."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import TextIO

#: Distributions whose versions matter for bug reports, in this order.
DEPENDENCIES = (
    "xarray",
    "numpy",
    "dask",
    "zarr",
    "healpix-geo",
    "scipy",
    "numba",
    "numpy-groupies",
    "s3fs",
    "fsspec",
    "h5netcdf",
    "cupy",
)


def _distribution_version(name: str) -> str:
    """Return the installed version of distribution *name*, without importing it."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _esmf_comm(environ: dict[str, str] | None = None) -> str:
    """Return the MPI library ESMF was built with (``ESMF_COMM`` of its ``esmf.mk``).

    conda-forge's ESMF points ``ESMFMKFILE`` to the file; the fallback is
    ``<prefix>/lib/esmf.mk``.  ``mpiuni`` means a build without MPI.
    """
    environ = dict(os.environ) if environ is None else environ
    candidates = [environ.get("ESMFMKFILE", ""), str(Path(sys.prefix) / "lib" / "esmf.mk")]
    for candidate in candidates:
        path = Path(candidate)
        if candidate and path.is_file():
            for line in path.read_text(errors="replace").splitlines():
                key, _, value = line.partition("=")
                if key.strip() == "ESMF_COMM":
                    return value.strip() or "unknown"
            return "unknown"
    return "unknown (no esmf.mk found)"


def _executable(name: str) -> str:
    """Return the path of executable *name*, or ``not found``."""
    return shutil.which(name) or "not found"


def versions_info() -> dict[str, dict[str, str]]:
    """Collect what `show_versions` prints, by section."""
    from . import __version__, config
    from .remap._esmf import OfflineWeightConfig, resolve_esmf_regrid_weightgen

    weightgen = resolve_esmf_regrid_weightgen(None)
    launcher = OfflineWeightConfig().mpirun
    return {
        "grid-doctor": {
            "grid-doctor": __version__,
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
        },
        "dependencies": {name: _distribution_version(name) for name in DEPENDENCIES},
        "ESMF": {
            "esmpy": _distribution_version("esmpy"),
            "ESMF_COMM": _esmf_comm(),
            weightgen: _executable(weightgen),
            launcher: _executable(launcher),
        },
        "configuration": {
            "config files": ", ".join(str(path) for path in config.loaded_files) or "none",
        },
    }


def show_versions(file: TextIO | None = None) -> None:
    """Print the versions of grid-doctor, its dependencies and ESMF.

    Paste the output into bug reports.  Versions come from the installed
    package metadata; nothing is imported, so the report also works when
    a dependency is broken.  The ESMF part shows the MPI library ESMF was
    built with (``ESMF_COMM``; ``mpiuni`` means without MPI) and which
    ``ESMF_RegridWeightGen`` and MPI launcher grid-doctor would run.

    Parameters
    ----------
    file:
        Where to write the report; standard output by default.

    Examples
    --------
    ```python
    import grid_doctor as gd

    gd.show_versions()
    ```

    or from the shell:

    ```console
    python -c "import grid_doctor; grid_doctor.show_versions()"
    ```
    """
    stream = sys.stdout if file is None else file
    sections = versions_info()
    width = max(len(key) for section in sections.values() for key in section)
    for title, entries in sections.items():
        print(f"--- {title}", file=stream)
        for key, value in entries.items():
            print(f"{key:<{width}}  {value}", file=stream)
        print(file=stream)
