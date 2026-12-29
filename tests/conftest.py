"""Shared test fixtures for grid-doctor."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

# Keep the tester's own config file out of the tests; set before grid_doctor
# is imported, because the config is read at import.
os.environ["GRID_DOCTOR_CONFIG"] = ""

_xdg_root = tempfile.mkdtemp(
    prefix=f"grid-doctor-xdg-{os.environ.get('PYTEST_XDIST_WORKER', 'main')}-"
)
os.environ["XDG_CONFIG_HOME"] = os.path.join(_xdg_root, "config")
os.environ["XDG_CACHE_HOME"] = os.path.join(_xdg_root, "cache")
atexit.register(shutil.rmtree, _xdg_root, ignore_errors=True)

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from .helpers import with_healpix_metadata


def _xy_to_latlon(
    x: np.ndarray,
    y: np.ndarray,
    grid: Literal["regular", "curvilinear"] = "regular",
) -> dict[str, object]:
    if grid == "regular":
        return {
            "lat": np.linspace(-90.0, 90.0, len(y)),
            "lon": np.linspace(0.0, 360.0, len(x), endpoint=False),
        }
    lon2d, lat2d = np.meshgrid(x, y)
    return {
        "lat": (("y", "x"), np.clip(lat2d + 2.0 * np.sin(np.deg2rad(lon2d)), -90.0, 90.0)),
        "lon": (("y", "x"), (lon2d + 2.0 * np.cos(np.deg2rad(lat2d))) % 360.0),
    }


def _make_structured_dataset(
    grid: Literal["regular", "curvilinear"] = "regular",
    ny: int = 12,
    nx: int = 24,
) -> xr.Dataset:
    dims = {"time": 4, "level": 2, "y": ny, "x": nx}
    shape = tuple(dims.values())
    y = np.linspace(-90.0, 90.0, ny)
    x = np.linspace(0.0, 360.0, nx, endpoint=False)

    coords: dict[str, object] = {
        "time": np.arange(dims["time"]),
        "level": np.arange(dims["level"]),
    }
    coords |= _xy_to_latlon(x, y, grid=grid)

    return xr.Dataset(
        {
            "temperature": (("time", "level", "y", "x"), np.random.default_rng(0).random(shape).astype("float32")),
            "pressure": (("time", "level", "y", "x"), (1000.0 + 50.0 * np.random.default_rng(1).random(shape)).astype("float64")),
            "static": (("level",), np.array([1.0, 2.0], dtype=np.float64)),
        },
        coords=coords,
        attrs={"source": "synthetic", "grid_type": grid},
    )


def _make_era5_dataset() -> xr.Dataset:
    time = pd.date_range("2020-01-01", periods=3, freq="6h")
    lon = np.linspace(0.0, 359.0, 16)
    lat = np.linspace(-88.0, 88.0, 8)
    shape = (len(time), len(lat), len(lon))
    return xr.Dataset(
        data_vars={
            "tas": (("time", "lat", "lon"), np.random.default_rng(2).random(shape).astype("float32")),
            "pr": (("time", "lat", "lon"), np.random.default_rng(3).random(shape).astype("float32")),
        },
        coords={"time": time, "lat": lat, "lon": lon},
        attrs={"source": "era5-synthetic"},
    )


def _make_unstructured_dataset(ncells: int = 4, cell_size: int = 10, *, radians: bool = False) -> xr.Dataset:
    lon_vertices_deg = cell_size * np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0] + np.array([0.0, 0.0, 1.0]),
            [1.0, 1.0, 0.0] + np.array([0.0, 1.0, 1.0]),
        ],
        dtype=np.float64,
    )[:ncells]
    lat_vertices_deg = cell_size * np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )[:ncells]
    clon_deg = lon_vertices_deg.mean(axis=1)
    clat_deg = lat_vertices_deg.mean(axis=1)
    scale = np.pi / 180.0 if radians else 1.0
    rng = np.random.default_rng(42)
    return xr.Dataset(
        data_vars={
            "temperature": (
                ("time", "cell"),
                rng.standard_normal((2, ncells)).astype("float32"),
                {"CDI_grid_type": "unstructured"},
            ),
            "pressure": (
                ("time", "cell"),
                (1000.0 + rng.standard_normal((2, ncells))).astype("float64"),
                {"CDI_grid_type": "unstructured"},
            ),
            "clon_vertices": (("cell", "nv"), lon_vertices_deg * scale),
            "clat_vertices": (("cell", "nv"), lat_vertices_deg * scale),
        },
        coords={
            "time": np.arange(2),
            "clon": ("cell", clon_deg * scale),
            "clat": ("cell", clat_deg * scale),
        },
        attrs={"source": "icon-synthetic"},
    )


@pytest.fixture(autouse=True)
def _isolated_weights_store(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the default weights store out of the user's cache directory.

    Returns ``$XDG_CACHE_HOME/grid-doctor``; the default store is its ``weights``.
    """
    cache = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setattr("grid_doctor.config.weights_store", None)
    return cache / "grid-doctor"


@pytest.fixture
def test_ds(request: pytest.FixtureRequest) -> xr.Dataset:
    """Resolve a fixture name to its dataset; parametrize with ``indirect=True``."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def regular_ds() -> xr.Dataset:
    return _make_structured_dataset("regular")


@pytest.fixture
def curvilinear_ds() -> xr.Dataset:
    return _make_structured_dataset("curvilinear")


@pytest.fixture
def era5_ds() -> xr.Dataset:
    return _make_era5_dataset()


@pytest.fixture
def unstructured_ds() -> xr.Dataset:
    return _make_unstructured_dataset()


@pytest.fixture
def unstructured_rad_ds() -> xr.Dataset:
    return _make_unstructured_dataset(radians=True)


@pytest.fixture
def limited_area_ds() -> xr.Dataset:
    lat = np.linspace(20.0, 40.0, 5)
    lon = np.linspace(10.0, 30.0, 6)
    data = np.random.default_rng(4).random((2, 5, 6)).astype("float32")
    return xr.Dataset(
        {"temperature": (("time", "lat", "lon"), data)},
        coords={"time": np.arange(2), "lat": lat, "lon": lon},
        attrs={"source": "limited-area"},
    )


@pytest.fixture
def cmor_ds() -> xr.Dataset:
    """Eight triangles that cover the sphere, with the names CMOR writes."""
    lon = np.array([[k * 90.0, k * 90.0 + 90, k * 90.0 + 45] for k in range(4)] * 2)
    lat = np.array([[0.0, 0.0, 90.0]] * 4 + [[0.0, 0.0, -90.0]] * 4)
    return xr.Dataset(
        {
            "tos": ("i", np.arange(8.0)),
            "vertices_longitude": (("i", "vertices"), lon),
            "vertices_latitude": (("i", "vertices"), lat),
        },
        coords={
            "longitude": ("i", lon[:, 2], {"units": "degrees_east", "bounds": "vertices_longitude"}),
            "latitude": ("i", lat.mean(axis=1), {"units": "degrees_north", "bounds": "vertices_latitude"}),
        },
    )


@pytest.fixture
def healpix_ds() -> xr.Dataset:
    level = 3
    npix = 12 * (4**level)
    lat = np.linspace(-90.0, 90.0, npix)
    lon = np.linspace(-180.0, 180.0, npix, endpoint=False)
    rng = np.random.default_rng(99)
    ds = xr.Dataset(
        {"temperature": (("time", "cell"), rng.random((2, npix)).astype("float32"))},
        coords={
            "time": np.arange(2),
            "cell": np.arange(npix),
            "latitude": ("cell", lat),
            "longitude": ("cell", lon),
        },
    )
    return with_healpix_metadata(ds, level)
