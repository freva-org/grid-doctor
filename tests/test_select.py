"""Cell, bounding-box and cone selection (``grid_doctor.select``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from grid_doctor import (
    save_pyramid,
    select_bbox,
    select_cells,
    select_cone,
)
from grid_doctor.io._save import WRITE_COORDS_MAX_LEVEL
from grid_doctor.metadata import HealpixGrid, HealpixMetadata
from grid_doctor.select import _contiguous_runs, _parents_to_ranges

from .helpers import with_healpix_metadata

LEVEL = 8
DELTA = 4
NPIX = 12 * 4**LEVEL
BBOX_LON = (13.1, 13.8)
BBOX_LAT = (52.3, 52.7)


def _centres(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from healpix_geo import nested

    lon, lat = nested.healpix_to_lonlat(
        np.asarray(cells, dtype=np.int64), LEVEL, ellipsoid="sphere"
    )
    return np.asarray(lon), np.asarray(lat)


@pytest.fixture
def dense_ds() -> xr.Dataset:
    """Dense global dataset whose values encode the cell index."""
    data = (np.arange(NPIX) % 97).astype(np.float32)
    return with_healpix_metadata(xr.Dataset({"t2m": ("cell", data)}), LEVEL)


class TestRangeMachinery:
    def test_contiguous_runs(self) -> None:
        ids = np.array([5, 1, 2, 3, 9, 10], dtype=np.int64)
        assert _contiguous_runs(ids) == [(1, 4), (5, 6), (9, 11)]

    def test_single_run(self) -> None:
        assert _contiguous_runs(np.arange(4, dtype=np.int64)) == [(0, 4)]

    def test_empty(self) -> None:
        assert _contiguous_runs(np.array([], dtype=np.int64)) == []

    def test_parents_to_ranges(self) -> None:
        parents = np.array([2, 3, 7], dtype=np.int64)
        assert _parents_to_ranges(parents, 2) == [(32, 64), (112, 128)]


class TestSelectCells:
    def test_attach_cell_coords_keeps_ring_grid(self) -> None:
        from healpix_geo import ring

        grid = HealpixGrid(level=2, indexing_scheme="ring", earth_radius=6371000.0)
        ds = HealpixMetadata(grid).apply(xr.Dataset({"t2m": ("cell", np.arange(grid.npix))}))
        cells = np.array([0, 1], dtype=np.int64)
        result = ds.isel(cell=cells).gd.attach_cell_coords(cells, level=grid.level)

        lon, lat = ring.healpix_to_lonlat(cells, grid.level, ellipsoid=grid.ellipsoid)
        np.testing.assert_allclose(result.longitude, lon)
        np.testing.assert_allclose(result.latitude, lat)
        assert HealpixMetadata.from_dataset(result).grid == grid

    def test_positional_dense_selection(self, dense_ds: xr.Dataset) -> None:
        cells = np.array([0, 1, 2, 100, 5000], dtype=np.int64)
        result = select_cells(dense_ds, cells)
        assert (result["cell"].values == cells).all()
        assert np.allclose(result["t2m"].values, cells % 97)

    def test_coords_are_reconstructed(self, dense_ds: xr.Dataset) -> None:
        cells = np.array([42, 43], dtype=np.int64)
        result = select_cells(dense_ds, cells)
        lon, lat = _centres(cells)
        assert np.allclose(result["longitude"].values, lon)
        assert np.allclose(result["latitude"].values, lat)
        assert "crs" in result.coords
        assert result["t2m"].attrs["grid_mapping"] == "crs"
        metadata = HealpixMetadata.from_dataset(result)
        assert metadata.sparse
        assert metadata.grid.level == LEVEL
        assert result["cell"].attrs["standard_name"] == "healpix_index"

    def test_selection_from_compact_subset(self, dense_ds: xr.Dataset) -> None:
        first = select_cells(dense_ds, np.arange(100, 200))
        second = select_cells(first, np.array([150, 160]))
        assert np.allclose(second["t2m"].values, np.array([150, 160]) % 97)

    def test_missing_cell_in_subset_raises(self, dense_ds: xr.Dataset) -> None:
        subset = select_cells(dense_ds, np.arange(100, 200))
        with pytest.raises(KeyError, match="not present"):
            select_cells(subset, np.array([5]))

    def test_out_of_range_raises(self, dense_ds: xr.Dataset) -> None:
        with pytest.raises(ValueError, match="within"):
            select_cells(dense_ds, np.array([NPIX]))

    def test_empty_selection_raises(self, dense_ds: xr.Dataset) -> None:
        with pytest.raises(ValueError, match="No cells"):
            select_cells(dense_ds, np.array([], dtype=np.int64))

    def test_missing_level_attribute_raises(self) -> None:
        ds = xr.Dataset({"t2m": ("cell", np.zeros(12))})
        with pytest.raises(ValueError, match="level="):
            select_cells(ds, np.array([0]))
        result = select_cells(ds, np.array([0]), level=0)
        assert result.sizes["cell"] == 1

    def test_ring_ordering_rejected(self, dense_ds: xr.Dataset) -> None:
        ds = with_healpix_metadata(dense_ds.drop_vars("crs"), LEVEL, indexing_scheme="ring")
        with pytest.raises(ValueError, match="nested"):
            select_cells(ds, np.array([0]))

    def test_batch_dimensions_preserved(self, dense_ds: xr.Dataset) -> None:
        ds = dense_ds.copy()
        ds["t2m"] = ds["t2m"].expand_dims(time=[0, 1])
        result = select_cells(ds, np.array([10, 11]))
        assert result["t2m"].dims == ("time", "cell")
        assert result.sizes == {"time": 2, "cell": 2}


class TestSelectBbox:
    def test_covers_the_box(self, dense_ds: xr.Dataset) -> None:
        result = select_bbox(
            dense_ds, lon=BBOX_LON, lat=BBOX_LAT, query_delta=DELTA
        )
        # Every cell whose centre lies inside the box must be included.
        lon, lat = _centres(np.arange(NPIX))
        inside = (
            (lon > BBOX_LON[0])
            & (lon < BBOX_LON[1])
            & (lat > BBOX_LAT[0])
            & (lat < BBOX_LAT[1])
        )
        assert np.isin(np.nonzero(inside)[0], result["cell"].values).all()
        assert np.allclose(result["t2m"].values, result["cell"].values % 97)

    def test_selection_is_local(self, dense_ds: xr.Dataset) -> None:
        """The covering superset stays within one parent cell of the box."""
        result = select_bbox(
            dense_ds, lon=BBOX_LON, lat=BBOX_LAT, query_delta=DELTA
        )
        parent_spacing = 58.6 / 2 ** (LEVEL - DELTA)
        lat = result["latitude"].values
        assert lat.min() > BBOX_LAT[0] - 2 * parent_spacing
        assert lat.max() < BBOX_LAT[1] + 2 * parent_spacing
        assert result.sizes["cell"] < NPIX // 100

    def test_query_delta_alignment(self, dense_ds: xr.Dataset) -> None:
        """Selected cells arrive in whole parent blocks of 4**delta."""
        result = select_bbox(
            dense_ds, lon=BBOX_LON, lat=BBOX_LAT, query_delta=DELTA
        )
        assert result.sizes["cell"] % 4**DELTA == 0
        parents = np.unique(result["cell"].values >> (2 * DELTA))
        assert result.sizes["cell"] == parents.size * 4**DELTA


class TestSelectCone:
    def test_contains_centre_cell(self, dense_ds: xr.Dataset) -> None:
        from healpix_geo import nested

        centre = nested.lonlat_to_healpix(
            np.array([13.4]), np.array([52.5]), depth=LEVEL, ellipsoid="sphere"
        )[0]
        result = select_cone(
            dense_ds, lon=13.4, lat=52.5, radius=0.5, query_delta=DELTA
        )
        assert int(centre) in result["cell"].values
        assert np.allclose(result["t2m"].values, result["cell"].values % 97)


class TestWriteCoords:
    @staticmethod
    def _with_coords(ds: xr.Dataset) -> xr.Dataset:
        from grid_doctor._geometry.healpix import _attach_healpix_coords

        return _attach_healpix_coords(ds, HealpixGrid(level=LEVEL))

    def test_false_drops_coordinate_arrays(
        self, dense_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        save_pyramid(
            {LEVEL: self._with_coords(dense_ds)},
            str(tmp_path),
            write_coords=False,
        )
        opened = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr", chunks=None)
        assert "latitude" not in opened and "longitude" not in opened
        assert "cell" not in opened.coords
        assert "crs" in opened.coords
        metadata = HealpixMetadata.from_dataset(opened)
        assert metadata.implicit_coords
        assert metadata.grid.level == LEVEL

    def test_true_keeps_coordinate_arrays(
        self, dense_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        save_pyramid(
            {LEVEL: self._with_coords(dense_ds)},
            str(tmp_path),
            write_coords=True,
        )
        opened = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr", chunks=None)
        assert {"latitude", "longitude", "cell"} <= set(opened.coords)
        assert "grid_doctor_implicit_coords" not in opened.attrs

    def test_auto_uses_level_threshold(
        self, dense_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        assert LEVEL <= WRITE_COORDS_MAX_LEVEL
        save_pyramid(
            {LEVEL: self._with_coords(dense_ds)},
            str(tmp_path),
            write_coords="auto",
        )
        opened = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr", chunks=None)
        assert "latitude" in opened.coords

    def test_round_trip_store_to_region(
        self, dense_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        """Coordinate-less store -> open chunks=None -> bbox -> values."""
        save_pyramid(
            {LEVEL: dense_ds},
            str(tmp_path),
            write_coords=False,
            encoding={LEVEL: {"t2m": {"chunks": (4**DELTA,)}}},
        )
        opened = xr.open_zarr(tmp_path / f"level_{LEVEL}.zarr", chunks=None)
        region = select_bbox(
            opened, lon=BBOX_LON, lat=BBOX_LAT, query_delta=DELTA
        )
        assert np.allclose(region["t2m"].values, region["cell"].values % 97)
        assert int(region.attrs["grid_doctor_sparse"]) == 1
