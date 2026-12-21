"""The base install works without the optional extras.

Each test runs Python in a subprocess that refuses to import some
packages, as if they were not installed.  This keeps the remapping
core from depending on zarr, s3fs, numba or requests again by accident.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_BLOCKER = """
import importlib.abc, sys

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None

sys.meta_path.insert(0, _Block())
"""

OPTIONAL = ("zarr", "s3fs", "numcodecs", "numba", "requests", "cupy")


def run_without(blocked: tuple[str, ...], code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter in which *blocked* cannot be imported."""
    script = _BLOCKER.format(blocked=set(blocked)) + textwrap.dedent(code)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        env=os.environ | {"GRID_DOCTOR_CONFIG": ""},
    )
    return result


def assert_ok(result: subprocess.CompletedProcess[str]) -> None:
    """Fail with the subprocess output when it did not exit cleanly."""
    assert result.returncode == 0, result.stdout + result.stderr


def test_core_imports_without_extras() -> None:
    """The package, its compute modules and the accessor need no extra."""
    result = run_without(
        OPTIONAL,
        """
        import sys
        import xarray as xr
        import grid_doctor as gd
        from grid_doctor import (
            bin_to_healpix, coarsen_healpix, create_healpix_pyramid,
            regrid_to_healpix, select_bbox, cached_weights,
        )
        from grid_doctor import metadata, pyramid, remap, select, swath, weights
        from grid_doctor.cli import get_parser

        assert hasattr(xr.Dataset, "gd") and hasattr(xr.DataTree, "gd")
        loaded = {name.split(".")[0] for name in sys.modules}
        assert not loaded & {"zarr", "s3fs", "numba", "requests"}, loaded
        """,
    )
    assert_ok(result)


def test_apply_falls_back_to_scipy_without_numba() -> None:
    """Weights are applied with SciPy when Numba is missing."""
    result = run_without(
        OPTIONAL,
        """
        import numpy as np
        from scipy.sparse import csr_matrix
        from grid_doctor.remap._sparse import apply_weights_nd

        matrix = csr_matrix(np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]))
        out = apply_weights_nd(np.array([1.0, 3.0, np.nan]), matrix=matrix)
        assert out[0] == 2.0 and np.isnan(out[1]), out
        """,
    )
    assert_ok(result)


@pytest.mark.parametrize(
    ("blocked", "code", "extra"),
    [
        (("zarr",), "import grid_doctor.io", "zarr"),
        (("zarr",), "import grid_doctor as gd; gd.save_pyramid", "zarr"),
        (
            ("s3fs",),
            "from grid_doctor.io._zarr import get_filesystem; get_filesystem('s3://bucket/x', None)",
            "s3",
        ),
        (
            ("numba",),
            "import numpy as np; from scipy.sparse import csr_matrix;"
            "from grid_doctor.remap._sparse import apply_weights_nd;"
            "apply_weights_nd(np.ones(2), matrix=csr_matrix(np.eye(2)), backend='numba')",
            "fast",
        ),
        (("requests",), "from grid_doctor.cli import AutoRaiseSession", "scripts"),
    ],
)
def test_missing_extra_names_the_extra(blocked: tuple[str, ...], code: str, extra: str) -> None:
    """A feature whose extra is missing says what to install."""
    result = run_without(blocked, code)
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr
    assert f"grid-doctor[{extra}]" in result.stderr, result.stderr


def test_local_store_needs_no_s3fs() -> None:
    """Paths that are not ``s3://`` never touch s3fs."""
    result = run_without(
        ("s3fs",),
        """
        from grid_doctor.io._zarr import get_filesystem
        assert get_filesystem("/tmp/store.zarr", None) is None
        """,
    )
    assert_ok(result)


def test_zarr_2_stops_before_any_write() -> None:
    """With zarr 2 installed, the store code refuses to load at all."""
    result = run_without(
        (),
        """
        import sys, types
        old = types.ModuleType("zarr")
        old.__version__ = "2.18.7"
        sys.modules["zarr"] = old
        import grid_doctor as gd
        gd.save_pyramid
        """,
    )
    assert result.returncode != 0
    assert "zarr>=3, but zarr 2.18.7 is installed" in result.stderr, result.stderr
    assert "grid-doctor[zarr]" in result.stderr
