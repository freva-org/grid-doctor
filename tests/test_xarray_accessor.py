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
from grid_doctor.io import ManifestError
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
        indexing_scheme="nested",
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
        indexing_scheme="nested",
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
        indexing_scheme=None,
        target_level=None,
        ignore_unmapped=True,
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


def _hpx(level: int, ntime: int = 16) -> xr.Dataset:
    ncell = 12 * 4**level
    return with_healpix_metadata(
        xr.Dataset(
            {"t": (("cell", "time"), np.random.rand(ncell, ntime).astype("float32"))},
            coords={"cell": np.arange(ncell, dtype=np.int64), "time": np.arange(ntime, dtype=np.int64)},
        ),
        level,
    )


def test_chunk_for_store(tmp_path: Path) -> None:
    ds = _hpx(4)
    chunked, encoding = ds.gd.chunk_for_store(chunk_mib=0.02, shard_mib=0.1)
    chunks = gd.healpix_chunks(4, ntime=16, target_mib=0.02)
    shards = gd.healpix_shards(4, chunks, ntime=16, target_mib=0.1)
    # the encoding follows the variable's dimension order: (cell, time)
    assert encoding == {
        4: {"t": {"chunks": (chunks["cell"], chunks["time"]), "shards": (shards["cell"], shards["time"])}}
    }
    assert chunked["t"].data.chunksize == (shards["cell"], shards["time"])

    chunked.gd.save_store(str(tmp_path), mode="w", zarr_format=3, encoding=encoding)
    stored = xr.open_zarr(tmp_path / "level_4.zarr")
    assert stored["t"].encoding["chunks"] == encoding[4]["t"]["chunks"]
    assert stored["t"].encoding["shards"] == encoding[4]["t"]["shards"]
    xr.testing.assert_equal(stored.load(), ds)


def test_chunk_for_store_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _hpx(2)
    fake = mock.MagicMock(return_value=({2: ds}, {2: {}}))
    monkeypatch.setattr(xarray_accessor, "chunk_pyramid", fake)
    assert ds.gd.chunk_for_store(ntime=4, shard_mib=None) == (ds, {2: {}})
    fake.assert_called_once_with({2: ds}, ntime=4, shard_mib=None)


def test_chunk_for_store_needs_metadata() -> None:
    ds = xr.Dataset({"t": ("cell", np.zeros(12 * 4**3))})
    with pytest.raises(ValueError, match="chunk_for_store needs HEALPix data"):
        ds.gd.chunk_for_store()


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

    def test_chunk_for_store(self, tmp_path: Path) -> None:
        pyramid = {level: _hpx(level).drop_vars("time") for level in (2, 3)}
        root = xr.Dataset(coords={"time": np.arange(16, dtype=np.int64)})
        dt = xr.DataTree.from_dict({"/": root, **{f"level_{n}": ds for n, ds in pyramid.items()}, "extra": root})

        tree, encoding = dt.gd.chunk_for_store(chunk_mib=0.01, shard_mib=0.05)

        assert set(encoding) == {2, 3}
        assert "time" in tree.coords  # still at the root, not repeated in the levels
        for n in (2, 3):
            node = tree[f"level_{n}"]
            assert "time" not in node.to_dataset(inherit=False).variables
            assert node["t"].data.chunksize == encoding[n]["t"]["shards"]
        assert dt["level_2"]["t"].chunks is None  # the original tree is unchanged

        tree.gd.save_store(str(tmp_path), mode="w", zarr_format=3, encoding=encoding)
        for n in (2, 3):
            stored = xr.open_zarr(tmp_path / f"level_{n}.zarr")
            assert stored["t"].encoding["shards"] == encoding[n]["t"]["shards"]
            np.testing.assert_array_equal(stored["t"].values, pyramid[n]["t"].values)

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


class TestPyramidFanoutFromSource:
    """ds.gd.init_pyramid_store / write_pyramid_task on source data."""

    @staticmethod
    def _source() -> xr.Dataset:
        rng = np.random.default_rng(0)
        return xr.Dataset(
            {"t": (("time", "lat", "lon"), rng.random((100, 4, 8)))},
            coords={"time": np.arange(100), "lat": np.linspace(-60, 60, 4), "lon": np.linspace(0, 315, 8)},
        ).chunk({"time": 25})

    @staticmethod
    def _fake_pyramid(seen: list[int]):
        """A stand-in for create_healpix_pyramid that records the time steps it gets."""

        def build(ds: xr.Dataset, max_level: int | None = None, min_level: int = 0, **kwargs: object):
            seen.append(ds.sizes["time"])
            mean = ds["t"].mean(("lat", "lon"))
            return {
                level: with_healpix_metadata(
                    xr.Dataset(
                        {"t": (("time", "cell"), (mean + level).data[:, None] * np.ones((1, 12 * 4**level)))},
                        coords={"time": ds["time"], "cell": np.arange(12 * 4**level, dtype=np.int64)},
                    ),
                    level,
                )
                for level in range(min_level, (max_level or 1) + 1)
            }

        return build

    def test_fanout_matches_save_pyramid(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[int] = []
        monkeypatch.setattr(xarray_accessor, "create_healpix_pyramid", self._fake_pyramid(seen))
        source = self._source()

        manifest = source.gd.init_pyramid_store(str(tmp_path / "fanout"), max_level=1, split={"time": 50})
        assert manifest is not None and len(manifest.tasks) == 2
        for task in manifest.tasks:
            source.gd.write_pyramid_task(task, max_level=1)

        # init built the full pyramid, each task only its own 50 time steps
        assert seen == [100, 50, 50]
        assert gd.check_pyramid_store(manifest).complete
        gd.save_pyramid(self._fake_pyramid([])(source, 1), str(tmp_path / "direct"), mode="w")
        for level in (0, 1):
            xr.testing.assert_identical(
                xr.open_zarr(str(tmp_path / "fanout" / f"level_{level}.zarr")),
                xr.open_zarr(str(tmp_path / "direct" / f"level_{level}.zarr")),
            )

    def test_worker_respects_planned_min_valid_fraction(self, tmp_path: Path) -> None:
        # Identity weights map each sample to one of the 48 level-1 cells.
        ids = np.arange(1, 49)
        weights = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("n", ids), "col": ("n", ids), "S": ("n", np.ones(48))},
            attrs={
                "grid_doctor_level": 1,
                "grid_doctor_ellipsoid": "sphere",
                "grid_doctor_source_dims": '["sample"]',
            },
        ).to_netcdf(weights)
        values = np.ones((2, 48))
        values[:, 0] = np.nan  # first parent has three valid children at both times
        source = xr.Dataset({"t": (("time", "sample"), values)}, coords={"time": [0, 1]}).chunk({"time": 1})
        path = tmp_path / "pyramid"
        options = dict(max_level=1, weights_path=weights, backend="scipy")
        manifest = source.gd.init_pyramid_store(str(path), split={"time": 1}, min_valid_fraction=1.0, **options)
        assert manifest is not None
        first, second = manifest.tasks

        source.gd.write_pyramid_task(first, min_valid_fraction=1.0, **options)
        try:
            source.gd.write_pyramid_task(second, **options)
        except ManifestError:
            # Rejecting an incompatible worker before it writes is also safe.
            assert not gd.is_task_done(second)
            with xr.open_zarr(path / "level_0.zarr", chunks=None) as coarse:
                assert np.isnan(coarse.t.isel(time=1).values).all()
            source.gd.write_pyramid_task(second, min_valid_fraction=1.0, **options)

        assert gd.check_pyramid_store(manifest).complete
        with xr.open_zarr(path / "level_0.zarr", chunks=None) as coarse:
            assert coarse.attrs["grid_doctor_min_valid_fraction"] == 1.0
            np.testing.assert_equal(coarse.t.isel(cell=1).values, [1.0, 1.0])
            np.testing.assert_equal(coarse.t.isel(cell=0).values, [np.nan, np.nan])

    def test_options_go_to_the_right_function(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_build = mock.MagicMock(return_value={})
        fake_init = mock.MagicMock()
        monkeypatch.setattr(xarray_accessor, "create_healpix_pyramid", fake_build)
        monkeypatch.setattr(xarray_accessor, "init_pyramid_store", fake_init)
        source = self._source()

        source.gd.init_pyramid_store(
            "some/where", 7, method="conservative", coarsen_mode="mean", split={"time": 10}, s3_options={"anon": True}
        )

        fake_build.assert_called_once_with(source, 7, 0, method="conservative", coarsen_mode="mean")
        fake_init.assert_called_once_with({}, "some/where", split={"time": 10}, s3_options={"anon": True})

    def test_write_task_subsets_the_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_build = mock.MagicMock(return_value={})
        fake_write = mock.MagicMock(side_effect=lambda pyramid, task, s3: task)
        monkeypatch.setattr(xarray_accessor, "create_healpix_pyramid", fake_build)
        monkeypatch.setattr(xarray_accessor, "write_pyramid_task", fake_write)
        task = mock.MagicMock()
        task.isel.return_value = {"time": slice(25, 50), "level_only_dim": slice(0, 1)}
        source = self._source()

        assert source.gd.write_pyramid_task(task, 7, method="nearest", s3_options={"anon": True}) is task

        (subset, level, min_level), kwargs = fake_build.call_args
        xr.testing.assert_identical(subset, source.isel(time=slice(25, 50)))
        assert (level, min_level, kwargs) == (7, 0, {"method": "nearest"})
        fake_write.assert_called_once_with({}, task, {"anon": True})
