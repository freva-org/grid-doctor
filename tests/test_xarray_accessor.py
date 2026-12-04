"""Tests for the ``gd`` xarray accessors."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import xarray as xr

import grid_doctor as gd
from grid_doctor import xarray_accessor
from grid_doctor.select import _DEFAULT_QUERY_DELTA
from grid_doctor.xarray_accessor import DatasetAccessor, DataTreeAccessor

from .helpers import _weight_file, with_healpix_metadata


def test_dataset_accessor_is_registered() -> None:
    ds = xr.Dataset({"t": ("cell", [1.0, 2.0])})
    assert isinstance(ds.gd, DatasetAccessor)
    assert ds.gd._ds is ds


def test_datatree_accessor_is_registered() -> None:
    dt = xr.DataTree.from_dict({"/level_0": xr.Dataset({"t": ("cell", [1.0])})})
    assert isinstance(dt.gd, DataTreeAccessor)
    assert dt.gd._dt is dt


def test_import_grid_doctor_registers_accessors() -> None:
    """``import grid_doctor`` alone is enough; no submodule needs importing."""
    src = str(Path(gd.__file__).parents[1])
    code = "import xarray as xr, grid_doctor; print(type(xr.Dataset().gd).__name__)"
    env = {"PYTHONPATH": src, "PATH": ""}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "DatasetAccessor"


def test_regrid_to_healpix_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    level = 1
    ds = xr.Dataset()
    fake_regrid = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "regrid_to_healpix", fake_regrid)

    ds.gd.regrid_to_healpix(level)

    # Confirm all the default values are passed through.
    fake_regrid.assert_called_with(
        ds,
        1,
        nest=True,
        method="conservative",
        source_units="auto",
        weights_path=None,
        missing_policy="renormalize",
        backend="auto",
        grid=None,
        source_kind="auto",
        ignore_unmapped=None,
        large_file=True,
        prefer_offline=None,
        nproc=1,
        esmf_regrid_weightgen="ESMF_RegridWeightGen",
        keep_intermediates=False,
        workdir=None,
        spectral_transform_command=None,
        cell_chunks="auto",
        ellipsoid=None,
    )


def test_create_healpix_pyramid_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    min_level = 1
    ds = xr.Dataset()
    fake_create = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "create_healpix_pyramid", fake_create)

    ds.gd.create_healpix_pyramid(
        max_level=None,
        min_level=min_level,
    )

    # Confirm all the default values are passed through.
    fake_create.assert_called_with(
        ds,
        max_level=None,
        min_level=min_level,
        coarsen_mode="auto",
        min_valid_fraction=0.5,
        valid_fraction=False,
    )


def test_compute_healpix_weights_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    level = 1
    ds = xr.Dataset()
    fake_compute = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "compute_healpix_weights", fake_compute)

    ds.gd.compute_healpix_weights(level)

    # Confirm all the default values are passed through.
    fake_compute.assert_called_with(
        ds,
        1,
        method="conservative",
        nest=True,
        source_units="auto",
        weights_path=None,
        grid=None,
        source_kind="auto",
        ignore_unmapped=None,
        large_file=True,
        prefer_offline=None,
        nproc=1,
        esmf_regrid_weightgen="ESMF_RegridWeightGen",
        keep_intermediates=False,
        workdir=None,
        spectral_transform_command=None,
        ellipsoid=None,
        source_description=None,
    )


def test_apply_weight_file_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    weights_path = "no/where"
    ds = xr.Dataset()
    fake_apply = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "apply_weight_file", fake_apply)

    ds.gd.apply_weight_file(weights_path)

    # Confirm all the default values are passed through.
    fake_apply.assert_called_with(
        ds,
        weights_path=weights_path,
        missing_policy="renormalize",
        grid=None,
        source_dims=None,
        source_units="auto",
        backend="auto",
        cell_chunks="auto",
        ellipsoid=None,
        nest=None,
    )


def test_select_cells_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = xr.Dataset()
    fake_select = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "select_cells", fake_select)
    cells = [
        42,
        137,
    ]

    ds.gd.select_cells(cells)

    # Confirm all the default values are passed through.
    fake_select.assert_called_with(ds, cells, level=None, load=True)


def test_select_bbox_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = xr.Dataset()
    fake_select = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "select_bbox", fake_select)
    lon = (8.5, 11.3)
    lat = (52.8, 54.2)

    ds.gd.select_bbox(lon=lon, lat=lat)

    # Confirm all the default values are passed through.
    fake_select.assert_called_with(ds, lon=lon, lat=lat, level=None, query_delta=_DEFAULT_QUERY_DELTA, load=True)


def test_select_cone_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = xr.Dataset()
    fake_select = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "select_cone", fake_select)
    lon = 10.0
    lat = 53.5
    radius = 0.3

    ds.gd.select_cone(lon=lon, lat=lat, radius=radius)

    # Confirm all the default values are passed through.
    fake_select.assert_called_with(
        ds, lon=lon, lat=lat, radius=radius, level=None, query_delta=_DEFAULT_QUERY_DELTA, load=True
    )


def test_attach_cell_coords_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = xr.Dataset()
    fake_attach = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "attach_cell_coords", fake_attach)
    cells = [
        42,
        137,
    ]
    level = 7

    ds.gd.attach_cell_coords(cells, level=level)

    # Confirm all the default values are passed through.
    fake_attach.assert_called_with(ds, cells, level=level, attrs=None)


def test_get_latlon_resolution_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = xr.Dataset()
    fake_get = mock.MagicMock()
    monkeypatch.setattr(xarray_accessor, "get_latlon_resolution", fake_get)

    ds.gd.get_latlon_resolution()

    # Confirm all the default values are passed through.
    fake_get.assert_called_with(ds)


@pytest.mark.parametrize("chunked", [True, False])
def test_save_store(tmp_path, chunked):

    def _create_dataset(level: int, chunked: bool) -> xr.Dataset:
        ds = with_healpix_metadata(
            xr.Dataset(
                {"t": (("cell", "time"), np.random.randn(12 * (4**level), 100))},
                coords={
                    "cell": np.arange(12 * (4**level), dtype=np.int64),
                    "time": np.arange(100, dtype=np.int64),
                },
            ),
            level,
        )
        if chunked:
            return ds.chunk({"time": 5})
        return ds

    level = 7
    ds = _create_dataset(level, chunked)
    kwargs = {
        "mode": "w",
    }

    ds.gd.save_store(path=str(tmp_path), **kwargs)

    out_path = tmp_path / "level_7.zarr"
    assert os.path.isdir(str(out_path))

    ds0 = xr.open_zarr(str(out_path))
    xr.testing.assert_equal(ds0, ds)


def test_get_healpix_level_of_healpix_data() -> None:
    ds = with_healpix_metadata(xr.Dataset({"t": ("cell", np.zeros(12 * 4**2))}), 2)
    assert ds.gd.get_healpix_level() == 2


def test_get_healpix_level_from_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xarray_accessor, "get_latlon_resolution", mock.MagicMock(return_value=0.1))
    ds = xr.Dataset({"t": (("lat", "lon"), np.zeros((2, 2)))})
    assert ds.gd.get_healpix_level() == gd.resolution_to_healpix_level(0.1)


@pytest.mark.parametrize(
    "ds",
    [
        xr.Dataset({"t": (("lat", "lon"), np.zeros((18, 36)))}),
        xr.Dataset({"t": ("cell", np.zeros(12 * 4**3))}, coords={"cell": np.arange(12 * 4**3)}),
    ],
    ids=["latlon", "healpix-without-metadata"],
)
def test_save_store_needs_metadata(tmp_path, ds: xr.Dataset) -> None:
    """Without HEALPix metadata the level is unknown, so nothing is written."""
    with pytest.raises(ValueError, match="save_store needs HEALPix data with its metadata"):
        ds.gd.save_store(path=str(tmp_path), mode="w")
    assert not any(tmp_path.iterdir())


class TestDataTreeAccessor:
    def _make_pyramid(self) -> dict[int, xr.Dataset]:
        def _create_dataset(level: int) -> xr.Dataset:
            ds = with_healpix_metadata(
                xr.Dataset(
                    {"t": (("cell", "time"), np.random.randn(12 * (4**level), 100))},
                    coords={
                        "cell": np.arange(12 * (4**level), dtype=np.int64),
                        "time": np.arange(100, dtype=np.int64),
                    },
                ),
                level,
            )
            return ds

        return {level: _create_dataset(level) for level in (0, 1)}

    def test_tree_to_pyramid(self):
        pyramid = self._make_pyramid()
        multi_dict = {f"level_{level}": ds for level, ds in pyramid.items()}
        dt = xr.DataTree.from_dict(multi_dict)

        result = dt.gd._tree_to_pyramid()

        assert len(result) == 2
        assert 0 in result
        assert 1 in result
        xr.testing.assert_equal(result[0], pyramid[0])
        xr.testing.assert_equal(result[1], pyramid[1])

    def test_tree_to_pyramid_invalid_name_skipped(self):
        pyramid = self._make_pyramid()
        multi_dict = {"level_0": pyramid[0], "wrong_name": pyramid[1]}
        dt = xr.DataTree.from_dict(multi_dict)

        result = dt.gd._tree_to_pyramid()

        assert len(result) == 1
        assert 0 in result
        assert 1 not in result
        xr.testing.assert_equal(result[0], pyramid[0])

    @pytest.mark.parametrize("name", [None, "wrong"])
    def test_tree_to_pyramid_missing_name_empty_pyramid_raises(self, name):
        pyramid = self._make_pyramid()
        # single unnamed dataset in tree, will be skipped
        dt = xr.DataTree(pyramid[0], name=name)

        with pytest.raises(ValueError, match="not a valid grid-doctor structure"):
            dt.gd._tree_to_pyramid()

    def test_save_store(self, tmp_path):
        pyramid = self._make_pyramid()
        multi_dict = {f"level_{level}": ds for level, ds in pyramid.items()}
        dt = xr.DataTree.from_dict(multi_dict)
        kwargs = {
            "mode": "w",
        }

        dt.gd.save_store(path=str(tmp_path), **kwargs)

        out_path0 = tmp_path / "level_0.zarr"
        out_path1 = tmp_path / "level_1.zarr"
        assert os.path.isdir(str(out_path0))
        assert os.path.isdir(str(out_path1))

        ds0 = xr.open_zarr(str(out_path0))
        xr.testing.assert_equal(ds0, pyramid[0])
        ds1 = xr.open_zarr(str(out_path1))
        xr.testing.assert_equal(ds1, pyramid[1])

    def test_init_store_and_write_store_task(self, tmp_path):
        """The fan-out through dt.gd gives the same stores as save_pyramid."""
        pyramid = {level: ds.chunk({"time": 25}) for level, ds in self._make_pyramid().items()}
        dt = xr.DataTree.from_dict({f"level_{level}": ds for level, ds in pyramid.items()})

        manifest = dt.gd.init_store(str(tmp_path / "fanout"), split={"time": 50})
        assert manifest is not None and len(manifest.tasks) >= 2
        for task in manifest.tasks:
            assert dt.gd.write_store_task(task) == task

        assert gd.check_pyramid_store(manifest).complete
        gd.save_pyramid(pyramid, str(tmp_path / "direct"), mode="w")
        for level in pyramid:
            xr.testing.assert_identical(
                xr.open_zarr(str(tmp_path / "fanout" / f"level_{level}.zarr")),
                xr.open_zarr(str(tmp_path / "direct" / f"level_{level}.zarr")),
            )

    def test_init_store_passes_arguments(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pyramid = self._make_pyramid()
        dt = xr.DataTree.from_dict({f"level_{level}": ds for level, ds in pyramid.items()})
        fake_init = mock.MagicMock()
        monkeypatch.setattr(xarray_accessor, "init_pyramid_store", fake_init)

        dt.gd.init_store("some/where", split={"time": 10}, if_exists="resume")

        (passed, path), kwargs = fake_init.call_args
        assert sorted(passed) == [0, 1] and path == "some/where"
        assert kwargs == {"split": {"time": 10}, "if_exists": "resume"}
