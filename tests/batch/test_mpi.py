"""End-to-end batch runs under ``mpirun``, compared with ``create_healpix_pyramid``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import grid_doctor as gd
from grid_doctor.io import check_pyramid_store, load_manifest
from grid_doctor.weights import describe_source

pytest.importorskip("yac", reason="YAC (pip install yac) is not installed")
pytest.importorskip("mpi4py", reason="mpi4py is not installed")
pytestmark = pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun is not installed")


def _regular() -> xr.Dataset:
    lat = np.arange(-87.5, 90, 5.0)
    lon = np.arange(-177.5, 180, 5.0)
    rng = np.random.default_rng(1)
    t = rng.random((5, lat.size, lon.size))
    for step in range(5):
        t[step, step * 5 : step * 5 + 6] = np.nan  # a NaN band that moves with time
    ds = xr.Dataset(
        {
            "t": (("time", "lat", "lon"), t, {"units": "K"}),
            "u": (("time", "height", "lat", "lon"), rng.random((5, 2, lat.size, lon.size))),
            "orog": (("lat", "lon"), rng.random((lat.size, lon.size))),
            "time_bnds": (("time", "bnds"), np.arange(10.0).reshape(5, 2)),
        },
        coords={"lat": lat, "lon": lon, "time": np.arange(5), "height": [2.0, 10.0]},
    )
    ds.lat.attrs["units"] = "degrees_north"
    ds.lon.attrs["units"] = "degrees_east"
    return ds


def _unstructured() -> xr.Dataset:
    """The 10-degree regular grid written as an ICON-like unstructured grid."""
    lat = np.arange(-85.0, 90, 10.0)
    lon = np.arange(-175.0, 180, 10.0)
    mesh = describe_source(xr.Dataset(coords={"lat": lat, "lon": lon})).source_mesh
    rng = np.random.default_rng(2)
    values = rng.integers(0, 4, (3, mesh.face_count)).astype(float)
    values[1, :40] = np.nan
    return xr.Dataset(
        {"cls": (("time", "ncells"), values, {"CDI_grid_type": "unstructured"})},
        coords={
            "time": np.arange(3),
            "clon": ("ncells", mesh.face_lon),
            "clat": ("ncells", mesh.face_lat),
            "clon_vertices": (("ncells", "nv"), mesh.node_lon[mesh.face_nodes]),
            "clat_vertices": (("ncells", "nv"), mesh.node_lat[mesh.face_nodes]),
        },
    )


def _run(nproc: int, source: Path, out: Path, *args: str) -> None:
    env = dict(os.environ, OMPI_MCA_rmaps_base_oversubscribe="1", GRID_DOCTOR_CONFIG="")
    cmd = ["mpirun", "-np", str(nproc), sys.executable, "-m", "grid_doctor.batch", str(source), "-o", str(out)]
    result = subprocess.run([*cmd, *args], env=env, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def _compare(ds: xr.Dataset, out: Path, level: int, method: str, names: list[str]) -> None:
    with gd.config.set(weights_backend="yac"):
        expected = gd.create_healpix_pyramid(ds, level, 0, method=method)  # type: ignore[arg-type]
    for lvl, ref in expected.items():
        with xr.open_zarr(out / f"level_{lvl}.zarr") as got:
            for name in names:
                np.testing.assert_allclose(
                    got[name].values, ref[name].transpose(*got[name].dims).values, rtol=0, atol=1e-12
                )
            assert set(ref.attrs) <= set(got.attrs)


@pytest.mark.parametrize("nproc", [1, 4])
def test_regular_matches_pyramid(nproc: int, tmp_path: Path) -> None:
    ds = _regular()
    ds.to_netcdf(tmp_path / "in.nc")
    out = tmp_path / "out"
    _run(nproc, tmp_path / "in.nc", out, "--level", "4", "--cell-chunk", "64", "--task-size", "2")
    _compare(ds, out, 4, "conservative", ["t", "u", "orog"])
    with xr.open_zarr(out / "level_2.zarr") as level2:
        np.testing.assert_array_equal(level2["time_bnds"].values, ds["time_bnds"].values)
        assert level2["t"].attrs["units"] == "K"
    assert check_pyramid_store(load_manifest(str(out))).complete


def test_unstructured_nearest_stores_weights_for_reuse(tmp_path: Path) -> None:
    ds = _unstructured()
    ds.to_netcdf(tmp_path / "in.nc")
    out = tmp_path / "out"
    _run(3, tmp_path / "in.nc", out, "--level", "3", "--method", "nearest", "--cell-chunk", "16")
    (stored,) = (Path(os.environ["XDG_CACHE_HOME"]) / "grid-doctor" / "weights").rglob("*.nc")
    written = stored.stat().st_mtime_ns
    _compare(ds, out, 3, "nearest", ["cls"])  # regrid_to_healpix finds the stored weights
    assert stored.stat().st_mtime_ns == written


def test_reads_stored_esmf_layout_weights(tmp_path: Path) -> None:
    """Weights stored by ``regrid_to_healpix`` (ESMF layout) are converted for YAC and reused."""
    ds = _regular()[["t"]]
    ds.to_netcdf(tmp_path / "in.nc")
    with gd.config.set(weights_backend="yac"):
        gd.cached_weights(ds, 3)
    (stored,) = (Path(os.environ["XDG_CACHE_HOME"]) / "grid-doctor" / "weights").rglob("*.nc")
    written = stored.stat().st_mtime_ns
    out = tmp_path / "out"
    _run(3, tmp_path / "in.nc", out, "--level", "3", "--cell-chunk", "64")
    assert stored.stat().st_mtime_ns == written
    _compare(ds, out, 3, "conservative", ["t"])


def test_resume_writes_only_missing_tasks(tmp_path: Path) -> None:
    ds = _regular()[["t"]]
    ds.to_netcdf(tmp_path / "in.nc")
    out = tmp_path / "out"
    args = ("--level", "2", "--cell-chunk", "16", "--time-chunk", "2")
    _run(5, tmp_path / "in.nc", out, *args)
    done = out / "_grid_doctor" / "done"
    marker = done / "task-000001.json"
    before = {p.name: p.stat().st_mtime_ns for p in done.iterdir()}
    marker.unlink()
    _run(2, tmp_path / "in.nc", out, *args, "--if-exists", "resume")
    after = {p.name: p.stat().st_mtime_ns for p in done.iterdir()}
    assert after["task-000000.json"] == before["task-000000.json"]
    assert marker.exists()
    _compare(ds, out, 2, "conservative", ["t"])
    _run(3, tmp_path / "in.nc", out, *args, "--if-exists", "resume")  # nothing left: no weights, no writes
    assert {p.name: p.stat().st_mtime_ns for p in done.iterdir()} == after
