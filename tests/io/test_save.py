"""``save_pyramid`` and ``init_pyramid_store`` (``grid_doctor.io._save``)."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from unittest import mock

import numpy as np
import pytest
import xarray as xr
import zarr

import grid_doctor as gd
from grid_doctor.io._save import (
    check_pyramid_levels,
    init_pyramid_store,
    save_pyramid,
)
from grid_doctor.io._xarray import omit_coordinates_attribute
from grid_doctor.metadata import CRS_VAR, LAT_VAR, LON_VAR, HealpixGrid, HealpixMetadata, PyramidMetadata

from ..helpers import _weight_file, with_healpix_metadata
from .fanout_helpers import MAX_LEVEL, _source


class TestSavePyramid:
    def _make_pyramid(self, chunked: bool = False) -> dict[int, xr.Dataset]:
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

        return {level: _create_dataset(level, chunked) for level in (0, 1)}

    def _make_pyramid_chunked_coord(self) -> dict[int, xr.Dataset]:
        def _create_dataset(level: int) -> xr.Dataset:
            lat = xr.DataArray(
                np.random.randn(12 * (4**level)),
                coords=[
                    np.arange(12 * (4**level)),
                ],
                dims=[
                    "cell",
                ],
            ).chunk({"cell": 12 * (4**level)})
            static = xr.DataArray(
                [1.0, 2.0],
                coords=[
                    [0, 1],
                ],
                dims=["level"],
            ).chunk({"level": 2})

            ds = xr.Dataset(
                data_vars={
                    "temp": (
                        ["time", "level", "cell"],
                        np.random.randn(4, 2, 12 * (4**level)),
                    ),
                    "static": static,
                },
                coords={
                    "time": ("time", range(4)),
                    "level": ("level", range(2)),
                    "cell": ("cell", range(12 * (4**level))),
                    "latitude": lat,
                },
            )
            ds["temp"] = ds.temp.chunk({"time": 2})
            return ds

        return {level: _create_dataset(level) for level in (0, 1)}

    @mock.patch("s3fs.S3FileSystem")
    @mock.patch("s3fs.S3Map")
    def test_calls_to_zarr(self, mock_s3map: mock.Mock, mock_s3fs: mock.Mock) -> None:
        del mock_s3fs
        pyramid = self._make_pyramid()
        mock_s3map.return_value = mock.MagicMock()
        with mock.patch.object(xr.Dataset, "to_zarr") as mock_zarr:
            save_pyramid(pyramid, "s3://bucket/test", s3_options={}, mode="w")
            assert mock_zarr.call_count == 2

    @mock.patch("s3fs.S3FileSystem")
    @mock.patch("s3fs.S3Map")
    def test_zarr_format_3_omits_consolidated(
        self, mock_s3map: mock.Mock, mock_s3fs: mock.Mock
    ) -> None:
        del mock_s3fs
        pyramid = self._make_pyramid()
        mock_s3map.return_value = mock.MagicMock()
        with mock.patch.object(xr.Dataset, "to_zarr") as mock_zarr:
            save_pyramid(pyramid, "s3://bucket/test", s3_options={}, zarr_format=3)
            for call in mock_zarr.call_args_list:
                assert "consolidated" not in call.kwargs

    @pytest.mark.parametrize("chunked", [True, False])
    def test_save_pyramid_local(self, tmp_path, chunked):
        pyramid = self._make_pyramid(chunked)

        save_pyramid(
            pyramid=pyramid,
            path=str(tmp_path),
            mode="w",
        )
        level0_path = tmp_path / "level_0.zarr"
        assert os.path.isdir(str(level0_path))
        level1_path = tmp_path / "level_1.zarr"
        assert os.path.isdir(str(level1_path))

        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        xr.testing.assert_equal(ds0, pyramid[0])
        xr.testing.assert_equal(ds1, pyramid[1])

    @pytest.mark.parametrize("chunked", [True, False])
    def test_save_pyramid_local_region_init(self, tmp_path, chunked):
        pyramid = self._make_pyramid(chunked)

        init_pyramid_store(pyramid=pyramid, path=str(tmp_path))

        level0_path = tmp_path / "level_0.zarr"
        assert os.path.isdir(str(level0_path))
        level1_path = tmp_path / "level_1.zarr"
        assert os.path.isdir(str(level1_path))

        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        # Datasets should have the full coordinates, and data variables.
        xr.testing.assert_equal(ds0.coords, pyramid[0].coords)
        xr.testing.assert_equal(ds1.coords, pyramid[1].coords)
        assert list(ds0.data_vars) == ["t"]
        assert list(ds1.data_vars) == ["t"]

        if chunked:
            assert ds0.t.chunksizes == pyramid[0].t.chunksizes

        # Confirm that the data is nan.
        ds0t = ds0.t.data.compute()
        ds1t = ds1.t.data.compute()
        assert len(ds0t[~np.isnan(ds0t)]) == 0
        assert len(ds1t[~np.isnan(ds1t)]) == 0

    @pytest.mark.parametrize("chunked", [True, False])
    def test_save_pyramid_local_region_update(self, tmp_path, chunked):
        pyramid = self._make_pyramid(chunked)
        # Initialise zarr store
        init_pyramid_store(pyramid=pyramid, path=str(tmp_path))

        # Update region
        save_pyramid(
            pyramid=pyramid,
            path=str(tmp_path),
            mode="a",
            region={"time": slice(0, 5)},
        )

        level0_path = tmp_path / "level_0.zarr"
        level1_path = tmp_path / "level_1.zarr"
        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        # Confirm that the coordinates and data variables are unchanged in the datasets.
        xr.testing.assert_equal(ds0.coords, pyramid[0].coords)
        xr.testing.assert_equal(ds1.coords, pyramid[1].coords)
        assert list(ds0.data_vars) == ["t"]
        assert list(ds1.data_vars) == ["t"]

        ds0t = ds0.t.data.compute()
        ds1t = ds1.t.data.compute()

        # Confirm that the selected region has been written correctly.
        np.testing.assert_allclose(ds0.t.data[:, 0:5], pyramid[0].t.data[:, 0:5])
        np.testing.assert_allclose(ds1.t.data[:, 0:5], pyramid[1].t.data[:, 0:5])

        # Confirm that the rest of the data is nan.
        ds0_rest = ds0t[:, 5:]
        ds1_rest = ds1t[:, 5:]
        assert len(ds0_rest[~np.isnan(ds0_rest)]) == 0
        assert len(ds1_rest[~np.isnan(ds1_rest)]) == 0

        # Update second region
        save_pyramid(
            pyramid=pyramid,
            path=str(tmp_path),
            mode="a",
            region={"time": slice(5, 10)},
        )

        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))
        # Confirm that both regions have been written correctly.
        np.testing.assert_allclose(ds0.t.data[:, 0:10], pyramid[0].t.data[:, 0:10])
        np.testing.assert_allclose(ds1.t.data[:, 0:10], pyramid[1].t.data[:, 0:10])
        # Confirm that the rest of the data is still nan.
        ds0_rest = ds0t[:, 10:]
        ds1_rest = ds1t[:, 10:]
        assert len(ds0_rest[~np.isnan(ds0_rest)]) == 0
        assert len(ds1_rest[~np.isnan(ds1_rest)]) == 0

    def test_save_pyramid_local_region_parallel(self, tmp_path):
        # Data has to be chunked for parallel  writes, and regions have to
        # be split along chunks.
        pyramid = self._make_pyramid(chunked=True)
        # Initialise zarr store
        init_pyramid_store(pyramid=pyramid, path=str(tmp_path))
        region_limits = [(i, i + 10) for i in range(0, 100, 10)]
        regions = [{"time": slice(*lim)} for lim in region_limits]

        def _save_section(region: dict):
            save_pyramid(pyramid, str(tmp_path), region=region)

        with ThreadPoolExecutor(max_workers=len(regions)) as executor:
            for future in [executor.submit(_save_section, i) for i in regions]:
                future.result()

        level0_path = tmp_path / "level_0.zarr"
        level1_path = tmp_path / "level_1.zarr"
        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        # Confirm that the coordinates and data variables are unchanged in the datasets.
        xr.testing.assert_equal(ds0.coords, pyramid[0].coords)
        xr.testing.assert_equal(ds1.coords, pyramid[1].coords)
        assert list(ds0.data_vars) == ["t"]
        assert list(ds1.data_vars) == ["t"]

        # Confirm that all regions have been written correctly.
        np.testing.assert_allclose(ds0.t.data, pyramid[0].t.data)
        np.testing.assert_allclose(ds1.t.data, pyramid[1].t.data)

    def test_save_pyramid_local_chunked_coord(self, tmp_path):
        pyramid = self._make_pyramid_chunked_coord()

        save_pyramid(
            pyramid=pyramid,
            path=str(tmp_path),
            mode="w",
        )
        level0_path = tmp_path / "level_0.zarr"
        level1_path = tmp_path / "level_1.zarr"

        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        xr.testing.assert_equal(ds0.compute(), pyramid[0].compute())
        xr.testing.assert_equal(ds1.compute(), pyramid[1].compute())

    def test_save_pyramid_local_chunked_coord_regions(self, tmp_path):
        pyramid = self._make_pyramid_chunked_coord()
        init_pyramid_store(
            pyramid=pyramid,
            path=str(tmp_path),
            materialise=[
                "static",
            ],
        )

        level0_path = tmp_path / "level_0.zarr"
        level1_path = tmp_path / "level_1.zarr"

        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        xr.testing.assert_equal(ds0.coords, pyramid[0].coords)
        xr.testing.assert_equal(ds1.coords, pyramid[1].coords)
        assert list(ds0.data_vars) == ["static", "temp"]
        assert list(ds1.data_vars) == ["static", "temp"]

        assert ds0.static.chunksizes == pyramid[0].static.chunksizes
        assert ds0.latitude.chunksizes == pyramid[0].latitude.chunksizes
        assert ds1.static.chunksizes == pyramid[1].static.chunksizes
        assert ds1.latitude.chunksizes == pyramid[1].latitude.chunksizes

        # Confirm that the data is nan.
        ds0t = ds0.temp.data.compute()
        ds1t = ds1.temp.data.compute()
        assert len(ds0t[~np.isnan(ds0t)]) == 0
        assert len(ds1t[~np.isnan(ds1t)]) == 0

        ds0stat = ds0.static.compute()
        ds1stat = ds1.static.compute()
        xr.testing.assert_equal(ds0stat, pyramid[0].static.compute())
        xr.testing.assert_equal(ds1stat, pyramid[1].static.compute())

        regions = [
            {"time": slice(i, i + 2)} for i in range(0, pyramid[0].sizes["time"], 2)
        ]

        def _save_section(region: dict):
            save_pyramid(pyramid, str(tmp_path), region=region)

        with ThreadPoolExecutor(max_workers=len(regions)) as executor:
            for future in [executor.submit(_save_section, i) for i in regions]:
                future.result()

        ds0 = xr.open_zarr(str(level0_path))
        ds1 = xr.open_zarr(str(level1_path))

        xr.testing.assert_equal(ds0.compute(), pyramid[0].compute())
        xr.testing.assert_equal(ds1.compute(), pyramid[1].compute())


def test_save_pyramid_region_init_huge_finely_chunked(tmp_path):
    """``region='init'`` on ~70 TiB in ~573k chunks writes metadata only, in seconds.

    Its cost must not grow with the number of chunks: a metadata-only
    init takes well under 1 s here, one that builds a write graph about a minute.
    """
    ncell = 12 * 4**10
    ntime = 70 * 2**40 // (ncell * 4)  # float32 -> ~70 TiB
    shape = xr.DataArray(
        np.broadcast_to(np.float32(0), (ncell, ntime)), dims=("cell", "time")
    )
    t = xr.zeros_like(
        shape, chunks=(4**9, 128), chunked_array_type="dask"
    )  # lazy, no memory
    ds = xr.Dataset({"t": t})
    with ThreadPoolExecutor(1) as pool:
        start = os.times().elapsed
        pool.submit(init_pyramid_store, {10: ds}, str(tmp_path)).result()
        duration = os.times().elapsed - start

    assert duration < 10, (
        f"region='init' took {duration:.0f} s: its cost grows with the number of chunks"
    )
    store = tmp_path / "level_10.zarr"
    assert xr.open_zarr(store)["t"].encoding["chunks"] == (4**9, 128), (
        "init must keep the chunk layout"
    )
    assert not [f for f in os.listdir(store / "t") if not f.startswith(".")], (
        "init must not write data"
    )


class TestSavePyramidMultiscales:
    @pytest.fixture(autouse=True)
    def _skip_level_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The levels are too small for their level numbers, on purpose.

        They test the coordinate dropping at fine levels (7 keeps them, 11
        drops them), and a full level-11 grid is too big for a unit test.
        """
        monkeypatch.setattr("grid_doctor.io._save.check_pyramid_levels", lambda pyramid, **_: None)

    def _make_pyramid_chunked_coord(self) -> dict[int, xr.Dataset]:
        def _create_dataset(level: int) -> xr.Dataset:
            num_cells = 3 * (4 ** int(level / 2))
            lat = xr.DataArray(
                np.random.randn(num_cells),
                coords=[
                    np.arange(num_cells),
                ],
                dims=[
                    "cell",
                ],
            ).chunk({"cell": num_cells})
            static = xr.DataArray(
                [1.0, 2.0],
                coords=[
                    [0, 1],
                ],
                dims=["level"],
            ).chunk({"level": 2})

            ds = xr.Dataset(
                data_vars={
                    "temp": (
                        ["time", "level", "cell"],
                        np.random.randn(4, 2, num_cells),
                    ),
                    "static": static,
                },
                coords={
                    "time": ("time", range(4)),
                    "level": ("level", range(2)),
                    "cell": ("cell", range(num_cells)),
                    "latitude": lat,
                },
            )
            ds["temp"] = ds.temp.chunk({"time": 2})
            return ds

        # Pick levels so one keeps the coordinates and one drops them.
        return {level: _create_dataset(level) for level in (7, 11)}

    def test_save_pyramid_local_multiscales(self, tmp_path):
        pyramid = self._make_pyramid_chunked_coord()
        zarr_store = tmp_path / "multi.zarr"
        save_pyramid(
            pyramid=pyramid,
            path=str(zarr_store),
            structure="multiscales",
        )

        dt = xr.open_datatree(zarr_store, chunks="auto")
        ds0 = dt["/level_7"].dataset
        ds1 = dt["/level_11"].dataset

        layout = PyramidMetadata.from_attrs(dt.attrs).levels
        assert [level.asset for level in layout] == ["level_11", "level_7"]

        xr.testing.assert_allclose(ds0.compute(), pyramid[7].compute())
        xr.testing.assert_allclose(
            ds1.compute(), pyramid[11].compute().drop_vars(["cell", "latitude"])
        )

    def test_save_pyramid_local_multiscales_regions(self, tmp_path):
        pyramid = self._make_pyramid_chunked_coord()
        zarr_store = tmp_path / "multi.zarr"
        init_pyramid_store(
            pyramid=pyramid,
            path=str(zarr_store),
            materialise=[
                "static",
            ],
            structure="multiscales",
        )

        dt = xr.open_datatree(zarr_store, chunks="auto")
        ds0 = dt["/level_7"].dataset
        ds1 = dt["/level_11"].dataset

        xr.testing.assert_equal(ds0.coords, pyramid[7].coords)
        xr.testing.assert_equal(
            ds1.coords, pyramid[11].drop_vars(["cell", "latitude"]).coords
        )
        assert list(ds0.data_vars) == ["static", "temp"]
        assert list(ds1.data_vars) == ["static", "temp"]

        assert ds0.static.chunksizes == pyramid[7].static.chunksizes
        assert ds0.latitude.chunksizes == pyramid[7].latitude.chunksizes
        assert ds1.static.chunksizes == pyramid[11].static.chunksizes
        assert "latitude" not in ds1

        # Confirm that the data is nan.
        ds0t = ds0.temp.data.compute()
        ds1t = ds1.temp.data.compute()
        assert len(ds0t[~np.isnan(ds0t)]) == 0
        assert len(ds1t[~np.isnan(ds1t)]) == 0

        ds0stat = ds0.static.compute()
        ds1stat = ds1.static.compute()
        xr.testing.assert_equal(ds0stat, pyramid[7].static.compute())
        xr.testing.assert_equal(ds1stat, pyramid[11].static.compute())

        regions = [
            {"time": slice(i, i + 2)} for i in range(0, pyramid[7].sizes["time"], 2)
        ]

        def _save_section(region: dict):
            save_pyramid(
                pyramid,
                str(zarr_store),
                region=region,
                structure="multiscales",
            )

        with ThreadPoolExecutor(max_workers=len(regions)) as executor:
            for future in [executor.submit(_save_section, i) for i in regions]:
                future.result()

        dt = xr.open_datatree(zarr_store, chunks="auto")
        ds0 = dt["/level_7"].dataset
        ds1 = dt["/level_11"].dataset

        xr.testing.assert_allclose(ds0.compute(), pyramid[7].compute())
        xr.testing.assert_allclose(
            ds1.compute(), pyramid[11].compute().drop_vars(["cell", "latitude"])
        )


LEVEL = 3
NPIX = 12 * 4**LEVEL


def _values_with_nans(shape: tuple[int, ...], seed: int = 54) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=shape)
    values[..., : shape[-1] // 3] = np.nan  # a clustered "coastline"
    values[rng.random(shape) < 0.3] = np.nan
    return values


class TestSavePyramidSingleStore:
    @staticmethod
    def _pyramid() -> dict[int, xr.Dataset]:
        values = _values_with_nans((4, NPIX))
        ds = xr.Dataset(
            {"sst": (("time", "cell"), values)},
            coords={"time": np.arange(4), "cell": np.arange(NPIX)},
        )
        return {LEVEL: ds.chunk(time=1, cell=192)}

    def test_encoding_and_nan_fill(self, tmp_path: Path) -> None:
        pyramid = self._pyramid()
        save_pyramid(
            pyramid,
            str(tmp_path),
            mode="w",
            encoding={LEVEL: {"sst": {"dtype": "float32", "_FillValue": -999.0}}},
        )
        stored = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr")
        raw = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr", mask_and_scale=False)
        assert raw["sst"].dtype == np.float32
        assert (raw["sst"].values == -999.0).any()
        np.testing.assert_allclose(
            stored["sst"].values,
            pyramid[LEVEL]["sst"].values.astype(np.float32),
            equal_nan=True,
        )

    def test_region_write(self, tmp_path: Path) -> None:
        pyramid = self._pyramid()
        init_pyramid_store(pyramid, str(tmp_path))
        save_pyramid(
            pyramid,
            str(tmp_path),
            mode="r+",
            region={"time": slice(1, 3)},
        )
        stored = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr")["sst"].values
        expected = pyramid[LEVEL]["sst"].values
        np.testing.assert_allclose(stored[1:3], expected[1:3], equal_nan=True)
        assert np.isnan(stored[[0, 3]]).all()

    def test_region_write_updates_only_time_variable(self, tmp_path: Path) -> None:
        ds = xr.Dataset(
            {
                "sst": (("time", "cell"), np.ones((3, 12))),
                "forecast_hours": ("time", [0.0, 1.0, 2.0]),
            }
        ).chunk(time=1)
        ds = with_healpix_metadata(ds, 0)
        save_pyramid({0: ds}, str(tmp_path), mode="w")

        update = ds[["forecast_hours"]] + 24
        save_pyramid({0: update}, str(tmp_path), mode="r+", region={"time": slice(1, 2)})

        with xr.open_zarr(tmp_path / "level_0.zarr") as stored:
            np.testing.assert_array_equal(stored["forecast_hours"].values, [0.0, 25.0, 2.0])
            xr.testing.assert_equal(stored["sst"], ds["sst"])

    def test_region_write_keeps_stored_packing(self, tmp_path: Path) -> None:
        """Region updates are packed with the store's scale and offset."""
        ds = xr.Dataset({"sst": (("time", "cell"), np.full((2, 12), 280.0))})
        ds = ds.chunk(time=1)
        packing = {
            "dtype": "int16",
            "scale_factor": 0.1,
            "add_offset": 270.0,
            "_FillValue": -9999,
        }
        save_pyramid({0: ds}, str(tmp_path), mode="w", encoding={0: {"sst": packing}})
        update = ds.assign(sst=xr.full_like(ds["sst"], 310.0))
        save_pyramid(
            {0: update}, str(tmp_path), mode="r+", region={"time": slice(1, 2)}
        )
        stored = xr.open_zarr(tmp_path / "level_0.zarr")["sst"].values
        np.testing.assert_allclose(stored[:, 0], [280.0, 310.0])

    def test_region_write_keeps_stored_time_units(self, tmp_path: Path) -> None:
        """Datetime variables are written in the units chosen at init."""
        stamps = np.array(
            ["2000-01-01", "2000-01-02", "2000-01-03", "2000-01-04"],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {"obs_time": (("time", "cell"), np.repeat(stamps[:, None], 12, axis=1))}
        ).chunk(time=1)
        save_pyramid({0: ds}, str(tmp_path), mode="w")
        save_pyramid({0: ds}, str(tmp_path), mode="r+", region={"time": slice(2, 4)})
        stored = xr.open_zarr(tmp_path / "level_0.zarr")["obs_time"].values
        np.testing.assert_array_equal(stored[2:, 0], stamps[2:])


def _tiny_pyramid() -> dict[int, xr.Dataset]:
    """a two-level HEALPix-like pyramid for write tests."""

    def level_ds(npix: int) -> xr.Dataset:
        return xr.Dataset(
            {"tas": ("cell", np.arange(npix, dtype="float32"))},
            coords={"cell": np.arange(npix)},
        )

    return {0: level_ds(12), 1: level_ds(48)}


class TestSavePyramidToS3Local:
    def test_writes_levels_to_disk(self, tmp_path: Path) -> None:
        pyramid = _tiny_pyramid()
        out = tmp_path / "pyramid"
        save_pyramid(pyramid, str(out), mode="w")
        for level in pyramid:
            assert (out / f"level_{level}.zarr").is_dir()

    def test_round_trips_values(self, tmp_path: Path) -> None:
        pyramid = _tiny_pyramid()
        out = tmp_path / "pyramid"
        save_pyramid(pyramid, str(out), mode="w")
        for level, dataset in pyramid.items():
            reloaded = xr.open_zarr(out / f"level_{level}.zarr")
            xr.testing.assert_allclose(reloaded[["tas"]], dataset[["tas"]])

    def test_creates_missing_parent_directories(self, tmp_path: Path) -> None:
        pyramid = _tiny_pyramid()
        out = tmp_path / "nested" / "deeper" / "pyramid"
        save_pyramid(pyramid, str(out), mode="w")
        assert (out / "level_0.zarr").is_dir()

    def test_s3_options_optional_for_local(self, tmp_path: Path) -> None:
        # since no s3_options supplied a local write must
        # not construct an S3 client.
        out = tmp_path / "pyramid"
        with mock.patch("s3fs.S3FileSystem") as fs:
            save_pyramid(_tiny_pyramid(), str(out), mode="w")
        fs.assert_not_called()


class TestSavePyramidToS3Remote:
    def test_uses_s3_map_store_for_s3_path(self) -> None:
        class _FakeDataset:
            store: object = None
            variables: dict[str, object] = {}
            data_vars: dict[str, object] = {}

            def copy(self, deep: bool = True) -> _FakeDataset:
                return self

            def to_zarr(self, store: object, **kwargs: object) -> None:
                self.store = store

        dataset = _FakeDataset()
        with (
            mock.patch("grid_doctor.io._save.check_pyramid_levels"),  # not a real dataset
            mock.patch("s3fs.S3FileSystem") as fs,
            mock.patch(
                "s3fs.S3Map", return_value="s3-store"
            ) as s3_map,
        ):
            save_pyramid(
                {0: dataset},  # type: ignore[dict-item]
                "s3://bucket/pyr",
                {"key": "x", "secret": "y"},
                mode="w",
            )
        fs.assert_called_once()
        s3_map.assert_called_once()
        assert s3_map.call_args.kwargs["root"] == "s3://bucket/pyr/level_0.zarr"
        assert dataset.store == "s3-store"


def _coords_pyramid(tmp_path: Path) -> dict[int, xr.Dataset]:
    return gd.create_healpix_pyramid(
        _source(),
        max_level=MAX_LEVEL,
        min_level=0,
        weights_path=_weight_file(tmp_path / "weights.nc"),
        cell_chunks=192,
    )


def _array_attrs(store: Path) -> dict[str, dict[str, object]]:
    """Attributes of every array below *store*, keyed by relative path."""
    found: dict[str, dict[str, object]] = {}
    for meta in store.rglob("zarr.json"):
        doc = json.loads(meta.read_text())
        if doc.get("node_type") == "array":
            found[str(meta.parent.relative_to(store))] = doc.get("attributes", {})
    for meta in store.rglob(".zarray"):
        attrs = meta.with_name(".zattrs")
        found[str(meta.parent.relative_to(store))] = json.loads(attrs.read_text()) if attrs.exists() else {}
    return found


class TestCoordinatesAttribute:
    """Data variables do not list the HEALPix coordinates in ``coordinates`` (#121).

    ``latitude``, ``longitude`` and ``crs`` follow from the cell index and
    the grid mapping.  Listing them on every data variable makes CF tools
    such as CDO read them along with each variable.  They are listed once,
    in the dataset-level ``coordinates`` attribute, so xarray still reads
    them back as coordinates.
    """

    HEALPIX_COORDS = {CRS_VAR, LAT_VAR, LON_VAR}

    def _assert_no_coordinates_attribute(self, store: Path) -> None:
        arrays = _array_attrs(store)
        assert arrays, f"no arrays found below {store}"
        listed = {name: attrs["coordinates"] for name, attrs in arrays.items() if "coordinates" in attrs}
        assert not listed, f"arrays list coordinates: {listed}"
        data_vars = [attrs for name, attrs in arrays.items() if Path(name).name in {"ta", "pr", "lsm"}]
        assert data_vars and all(attrs.get("grid_mapping") == CRS_VAR for attrs in data_vars)

    def _assert_coords_round_trip(self, store: Path, structure: Literal["flat", "multiscales"]) -> None:
        if structure == "flat":
            ds = xr.open_zarr(store / "level_2.zarr")
        else:
            ds = xr.open_datatree(store, engine="zarr")["level_2"].to_dataset()
        assert self.HEALPIX_COORDS <= set(map(str, ds.coords))
        assert self.HEALPIX_COORDS.isdisjoint(map(str, ds.data_vars))

    @pytest.mark.parametrize("zarr_format", [2, 3])
    @pytest.mark.parametrize("structure", ["flat", "multiscales"])
    def test_save_pyramid(
        self, tmp_path: Path, zarr_format: Literal[2, 3], structure: Literal["flat", "multiscales"]
    ) -> None:
        """Full writes, flat and multiscales, Zarr v2 and v3."""
        store = tmp_path / "store"
        save_pyramid(
            _coords_pyramid(tmp_path),
            str(store),
            mode="w",
            zarr_format=zarr_format,
            structure=structure,
        )
        self._assert_no_coordinates_attribute(store)
        self._assert_coords_round_trip(store, structure)

    @pytest.mark.parametrize("mode", ["a", "r+"])
    @pytest.mark.parametrize("structure", ["flat", "multiscales"])
    def test_region_write(
        self, tmp_path: Path, mode: Literal["a", "r+"], structure: Literal["flat", "multiscales"]
    ) -> None:
        """In mode 'a' xarray rewrites the store attributes from the region."""
        store = tmp_path / "store"
        pyramid = _coords_pyramid(tmp_path)
        init_pyramid_store(pyramid, str(store), structure=structure)
        save_pyramid(
            pyramid,
            str(store),
            mode=mode,
            region={"time": slice(2, 4)},
            structure=structure,
        )
        self._assert_no_coordinates_attribute(store)
        self._assert_coords_round_trip(store, structure)

    @pytest.mark.parametrize("zarr_format", [2, 3])
    def test_fanout(self, tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
        """Init plus worker tasks write the same attributes as a full write."""
        store = tmp_path / "store"
        pyramid = _coords_pyramid(tmp_path)
        manifest = gd.init_pyramid_store(
            pyramid,
            str(store),
            zarr_format=zarr_format,
            split={"time": 4},
        )
        assert manifest is not None
        for task in manifest.tasks:
            gd.write_pyramid_task(pyramid, task)
        assert gd.check_pyramid_store(manifest).complete
        self._assert_no_coordinates_attribute(store)
        self._assert_coords_round_trip(store, "flat")

    def test_input_dataset_is_not_modified(self, tmp_path: Path) -> None:
        """The encoding change happens on a copy."""
        ds = _coords_pyramid(tmp_path)[1]
        before = {name: dict(var.encoding) for name, var in ds.data_vars.items()}
        out = omit_coordinates_attribute(ds)
        assert all(var.encoding.get("coordinates", "") is None for var in out.data_vars.values())
        assert {name: dict(var.encoding) for name, var in ds.data_vars.items()} == before

    def test_other_coordinates_stay_listed(self, tmp_path: Path) -> None:
        """Reviewer's example: a scalar ``height`` stays on ``tas``."""
        ds = xr.Dataset({"tas": ("cell", [280.0] * 12)}, coords={"height": ((), 2.0, {"units": "m"})})
        save_pyramid({0: ds}, str(tmp_path), mode="w")
        group = zarr.open_group(f"{tmp_path}/level_0.zarr", mode="r")
        assert group["tas"].attrs.get("coordinates") == "height"
        assert "height" not in str(group.attrs.get("coordinates", ""))
        assert "height" in xr.open_zarr(f"{tmp_path}/level_0.zarr").coords

    @pytest.mark.parametrize("where", ["attrs", "encoding"])
    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("height latitude longitude", "height"),  # explicit HEALPix names are stripped
            ("crs latitude longitude", None),  # nothing left: no attribute
            ("clat clon", None),  # source grid names that do not exist any more
            ("clat clon height", "height"),
            ("level height", "level height"),  # other names keep their order
        ],
    )
    def test_given_coordinates_are_filtered(
        self, tmp_path: Path, where: Literal["attrs", "encoding"], given: str, expected: str | None
    ) -> None:
        """An existing value keeps its names, minus HEALPix and missing ones.

        ``xr.open_dataset`` moves a source file's ``coordinates`` into
        ``encoding``, where it survives e.g. a rename.
        """
        level = _coords_pyramid(tmp_path)[2].assign_coords(height=2.0, level=0)
        getattr(level["ta"], where)["coordinates"] = given
        store = tmp_path / "store"
        save_pyramid({2: level}, str(store), mode="w")
        group = zarr.open_group(f"{store}/level_2.zarr", mode="r")
        assert group["ta"].attrs.get("coordinates") == expected
        self._assert_coords_round_trip(store, "flat")

    def test_given_coordinates_survive_region_writes(self, tmp_path: Path) -> None:
        """Region writes in mode 'a' keep the per-variable value of the init."""
        pyramid = {
            level: ds.assign_coords(height=2.0) for level, ds in _coords_pyramid(tmp_path).items()
        }
        pyramid[2]["ta"].attrs["coordinates"] = "height latitude longitude"
        store = tmp_path / "store"
        init_pyramid_store(pyramid, str(store))
        save_pyramid(pyramid, str(store), mode="a", region={"time": slice(2, 4)})
        group = zarr.open_group(f"{store}/level_2.zarr", mode="r")
        assert group["ta"].attrs.get("coordinates") == "height"
        assert group["pr"].attrs.get("coordinates") == "height"

    def test_given_attribute_is_not_removed_from_input(self, tmp_path: Path) -> None:
        """Moving ``coordinates`` from attrs to encoding happens on a copy."""
        ds = _coords_pyramid(tmp_path)[1]
        ds["ta"].attrs["coordinates"] = "latitude longitude"
        out = omit_coordinates_attribute(ds)
        assert ds["ta"].attrs["coordinates"] == "latitude longitude"
        assert "coordinates" not in out["ta"].attrs


class TestCheckPyramidLevels:
    """save_pyramid and init_pyramid_store only write HEALPix data of the right level."""

    @staticmethod
    def _healpix(level: int, *, metadata: bool = True) -> xr.Dataset:
        ds = xr.Dataset({"t": ("cell", np.zeros(12 * 4**level))}, coords={"cell": np.arange(12 * 4**level)})
        return with_healpix_metadata(ds, level) if metadata else ds

    @pytest.mark.parametrize("metadata", [True, False], ids=["metadata", "full-grid-without-metadata"])
    def test_accepts_healpix_data(self, metadata: bool) -> None:
        check_pyramid_levels({0: self._healpix(0, metadata=metadata), 2: self._healpix(2, metadata=metadata)})

    def test_accepts_subsets_with_metadata(self) -> None:
        subset = with_healpix_metadata(
            xr.Dataset({"t": ("cell", np.zeros(3))}, coords={"cell": [5, 6, 7]}), 9, sparse=True
        )
        check_pyramid_levels({9: subset})

    def test_partial_updates_may_skip_the_cell_dimension(self) -> None:
        forecast_hours = with_healpix_metadata(xr.Dataset({"forecast_hours": ("time", [0.0, 1.0])}), 2)
        with pytest.raises(ValueError, match="no 'cell' dimension"):
            check_pyramid_levels({2: forecast_hours})
        check_pyramid_levels({2: forecast_hours}, partial=True)
        check_pyramid_levels({2: xr.Dataset({"forecast_hours": ("time", [0.0])})}, partial=True)
        with pytest.raises(ValueError, match="level 3 holds HEALPix data of level 2"):
            check_pyramid_levels({3: forecast_hours}, partial=True)

    def test_rejects_mixed_earth_models(self) -> None:
        grid = HealpixGrid(level=0, ellipsoid="WGS84")
        coarse = HealpixMetadata(grid).apply(self._healpix(0, metadata=False))
        fine = self._healpix(1)  # spherical
        check_pyramid_levels({0: coarse})
        check_pyramid_levels({1: fine})
        with pytest.raises(ValueError):
            check_pyramid_levels({0: coarse, 1: fine})

    def test_rejects_mixed_indexing_schemes(self) -> None:
        ring = HealpixMetadata(HealpixGrid(level=0, indexing_scheme="ring")).apply(self._healpix(0, metadata=False))
        with pytest.raises(ValueError, match=r"levels 0 and 1 use different HEALPix grids: \(ring.*\(nested"):
            check_pyramid_levels({0: ring, 1: self._healpix(1)})

    def test_rejects_other_earth_radius(self) -> None:
        small = HealpixMetadata(HealpixGrid(level=0, earth_radius=6_000_000.0)).apply(self._healpix(0, metadata=False))
        with pytest.raises(ValueError, match=r"\(nested, ellipsoid=sphere, earth_radius=6000000.0\)"):
            check_pyramid_levels({0: small, 1: self._healpix(1)})

    def test_levels_without_metadata_join_any_grid(self) -> None:
        wgs84 = HealpixMetadata(HealpixGrid(level=0, ellipsoid="WGS84")).apply(self._healpix(0, metadata=False))
        check_pyramid_levels({0: wgs84, 1: self._healpix(1, metadata=False)})

    def test_rejects_latlon_data(self) -> None:
        latlon = xr.Dataset({"t": (("lat", "lon"), np.zeros((18, 36)))})
        with pytest.raises(ValueError, match=r"level 8 is not HEALPix data.*'lat': 18"):
            check_pyramid_levels({8: latlon})

    def test_rejects_wrong_level(self) -> None:
        with pytest.raises(ValueError, match="level 3 holds HEALPix data of level 2"):
            check_pyramid_levels({3: self._healpix(2)})

    def test_rejects_metadata_without_cell_dimension(self) -> None:
        point = self._healpix(1).isel(cell=0, drop=True)
        assert CRS_VAR in point.coords and "cell" not in point.dims
        with pytest.raises(ValueError, match="cell"):
            check_pyramid_levels({1: point})

    def test_rejects_wrong_cell_count_without_metadata(self) -> None:
        with pytest.raises(ValueError, match="level 1 has 12 cells but no HEALPix metadata; .* has 48"):
            check_pyramid_levels({1: self._healpix(0, metadata=False)})

    @pytest.mark.parametrize("structure", ["flat", "multiscales"])
    def test_save_pyramid_checks_before_writing(self, tmp_path: Path, structure: Literal["flat", "multiscales"]) -> None:
        latlon = xr.Dataset({"t": (("lat", "lon"), np.zeros((18, 36)))})
        with pytest.raises(ValueError, match="not HEALPix data"):
            save_pyramid({8: latlon}, str(tmp_path / "out"), mode="w", structure=structure)
        assert not (tmp_path / "out").exists()

    def test_init_pyramid_store_checks_before_writing(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="holds HEALPix data of level 2"):
            gd.init_pyramid_store({3: self._healpix(2)}, str(tmp_path / "out"))
        assert not (tmp_path / "out").exists()
