"""Source meshes, polygons and coverage (``grid_doctor._geometry.mesh``)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from grid_doctor._geometry import sphere as sphere_module
from grid_doctor._geometry.coords import (
    _get_spatial_dims,
    _get_unstructured_dim,
)
from grid_doctor._geometry.mesh import (
    _classify_source_kind,
    _collapse_repeated_corners,
    _corner_mesh_from_arrays,
    _infer_bounds_1d,
    _infer_curvilinear_corners,
    _lat_coverage_from_centres,
    _lon_coverage_from_centres,
    _looks_global,
    _median_positive_step,
    _mesh_to_polygons,
    _polygons_to_corner_arrays,
    _regular_grid_mesh,
    _source_mesh,
    _target_healpix_mesh,
)
from grid_doctor._geometry.sphere import _vectorized_polygon_centres
from grid_doctor.metadata import HealpixGrid

# ===================================================================
# Backend source classification and coverage helpers
# ===================================================================


class TestBackendClassificationAndCoverage:
    def test_dimension_and_coordinate_failures(self) -> None:
        unstructured_without_cell_dim = xr.Dataset(
            {
                "data": (("a", "b"), np.zeros((2, 2)), {"CDI_grid_type": "unstructured"}),
            },
            coords={
                "lat": (("a", "b"), np.zeros((2, 2))),
                "lon": (("a", "b"), np.zeros((2, 2))),
            },
        )
        with pytest.raises(ValueError, match="source cell dimension"):
            _get_unstructured_dim(unstructured_without_cell_dim)

        curvilinear = xr.Dataset(
            coords={
                "lat": (("row", "column"), np.zeros((2, 3))),
                "lon": (("row", "column"), np.zeros((2, 3))),
            }
        )
        assert _get_spatial_dims(curvilinear) == ("row", "column")

        with pytest.raises(ValueError, match="one-dimensional"):
            _infer_bounds_1d(np.zeros((2, 2)))
        with pytest.raises(ValueError, match="At least two"):
            _infer_bounds_1d(np.array([0.0]))
        with pytest.raises(ValueError, match="expects 2-D"):
            _infer_curvilinear_corners(np.zeros(2), np.zeros(2))

    def test_coverage_helpers_handle_empty_and_singleton_values(self) -> None:
        assert _median_positive_step(np.array([1.0])) == 0.0
        assert _median_positive_step(np.array([1.0, 1.0])) == 0.0
        assert _lon_coverage_from_centres(np.array([np.nan])) == 0.0
        assert _lon_coverage_from_centres(np.array([0.0])) == 0.0
        assert _lat_coverage_from_centres(np.array([np.nan])) == 0.0
        assert _lat_coverage_from_centres(np.array([0.0])) == 0.0

    def test_classify_source_kind_all_paths(
        self, regular_ds: xr.Dataset, curvilinear_ds: xr.Dataset, unstructured_ds: xr.Dataset
    ) -> None:
        assert _classify_source_kind(regular_ds, explicit_kind="regular") == "regular"
        assert _classify_source_kind(unstructured_ds, explicit_kind="auto") == "unstructured"
        assert _classify_source_kind(regular_ds, explicit_kind="auto") == "regular"
        assert _classify_source_kind(curvilinear_ds, explicit_kind="auto") == "curvilinear"
        invalid = xr.Dataset(coords={"lat": ("z", np.zeros(2)), "lon": ("z", np.zeros(2))})
        invalid["lat"] = (("a", "b", "c"), np.zeros((1, 1, 1)))
        invalid["lon"] = (("a", "b", "c"), np.zeros((1, 1, 1)))
        with pytest.raises(ValueError, match="Could not classify"):
            _classify_source_kind(invalid, explicit_kind="auto")
# ===================================================================
# Backend polygon mesh helpers
# ===================================================================


class TestBackendPolygonMeshes:
    def test_nearest_uses_declared_sample_positions(self) -> None:
        # Level-0 cell zero is at 45 E, 41.81 N. Its vertex average is at 48.64 N.
        ds = xr.Dataset(
            {
                "t": ("cell", [120.0, 370.0]),
                "lon_vertices": (("cell", "nv"), [[40., 50., 50., 40.]] * 2),
                "lat_vertices": (("cell", "nv"), [[0., 0., 44., 44.], [44., 44., 56., 56.]]),
            },
            coords={"lon": ("cell", [45., 45.]), "lat": ("cell", [42., 49.])},
        )
        source, _ = _source_mesh(ds, source_units="deg")
        _, target = _target_healpix_mesh(HealpixGrid(level=0))
        np.testing.assert_array_equal(source.face_lat, ds.lat)
        assert target.face_lon[0] == pytest.approx(45.0)
        assert target.face_lat[0] == pytest.approx(np.rad2deg(np.arcsin(2.0 / 3.0)))
        # Both source centres lie on the target meridian.
        nearest = np.argmin(np.abs(source.face_lat - target.face_lat[0]))
        assert ds.t.values[nearest] == 120.0

    def test_polygon_centres_reject_invalid_faces(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="at least one valid corner"):
            _vectorized_polygon_centres(
                np.array([[np.nan]]), np.array([[np.nan]])
            )
        monkeypatch.setattr(
            sphere_module.np, "sqrt", lambda values: np.zeros_like(values)
        )
        with pytest.raises(ValueError, match="zero-length"):
            _vectorized_polygon_centres(
                np.array([[0.0, 180.0]]), np.array([[0.0, 0.0]])
            )

    @pytest.mark.parametrize(("n_lon", "n_lat"), [(2, 2), (1, 2)])
    def test_face_centres_require_one_pair_per_polygon(self, n_lon: int, n_lat: int) -> None:
        with pytest.raises(ValueError, match="one longitude and latitude centre per mesh face"):
            _corner_mesh_from_arrays(
                np.array([[0.0, 1.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
                face_centres=(np.zeros(n_lon), np.zeros(n_lat)),
            )

    def test_corner_mesh_validates_and_collapses_repeated_nodes(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            _corner_mesh_from_arrays(np.zeros(3), np.zeros(3))
        with pytest.raises(ValueError, match="Source cell 0"):
            _corner_mesh_from_arrays(
                np.array([[0.0, 1.0, np.nan]]), np.array([[0.0, 0.0, np.nan]])
            )
        with pytest.raises(ValueError, match="fewer than three distinct"):
            _corner_mesh_from_arrays(
                np.array([[0.0, 1.0, 0.0, 0.0]]),
                np.array([[0.0, 0.0, 0.0, 0.0]]),
            )

        collapsed = _collapse_repeated_corners(
            np.array([[-1, -1, -1], [1, 2, 1]], dtype=np.int32)
        )
        np.testing.assert_array_equal(collapsed, np.array([[-1, -1, -1], [1, 2, -1]]))

    def test_polygon_corner_array_round_trip(self) -> None:
        polygons = [
            (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            (np.array([1.0, 2.0, 2.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0])),
        ]
        cell_lon, cell_lat = _polygons_to_corner_arrays(polygons)
        assert cell_lon.shape == (2, 4)
        assert np.isnan(cell_lon[0, -1])
        mesh = _corner_mesh_from_arrays(cell_lon, cell_lat)
        round_tripped = _mesh_to_polygons(mesh)
        assert [len(lon) for lon, _ in round_tripped] == [3, 4]
# ===================================================================
# Regular grid mesh (antimeridian & periodicity)
# ===================================================================


class TestRegularGridMesh:
    """Tests for the longitude unwrapping and periodic node wrapping."""

    def test_global_grid_no_giant_polygon(self) -> None:
        """All source polygons must be ≈ dlon wide, not ~180°."""
        lat = np.linspace(-90.0, 90.0, 8)
        lon = np.linspace(0.125, 359.875, 16)
        mesh = _regular_grid_mesh(lat, lon)
        # Gather corner longitudes for every face: shape (n_face, 4).
        corner_lons = mesh.node_lon[mesh.face_nodes]
        # Unwrap per-face to handle the ±180 wraparound.
        deltas = np.diff(corner_lons, axis=1)
        deltas = (deltas + 180.0) % 360.0 - 180.0
        unwrapped = np.concatenate(
            [corner_lons[:, :1], corner_lons[:, :1] + np.cumsum(deltas, axis=1)],
            axis=1,
        )
        spans = unwrapped.max(axis=1) - unwrapped.min(axis=1)
        dlon = 360.0 / lon.size
        worst = int(np.argmax(spans))
        assert spans.max() < 2.0 * dlon, (
            f"Face {worst} spans {spans[worst]:.1f}° in longitude"
        )

    def test_global_grid_node_count_excludes_duplicate_column(self) -> None:
        """Periodic grids should have (ny+1)*nx nodes, not (ny+1)*(nx+1)."""
        lat = np.linspace(-90.0, 90.0, 12)
        lon = np.linspace(0.0, 360.0, 24, endpoint=False)
        mesh = _regular_grid_mesh(lat, lon)
        ny, nx = lat.size, lon.size
        assert mesh.node_lon.size == (ny + 1) * nx

    def test_global_grid_last_face_wraps(self) -> None:
        """The last face in each lat row should reference column-0 nodes."""
        lat = np.linspace(-90.0, 90.0, 4)
        lon = np.linspace(0.0, 360.0, 8, endpoint=False)
        mesh = _regular_grid_mesh(lat, lon)
        nx = lon.size
        # Last face of the first lat row: face index nx-1.
        last_face = mesh.face_nodes[nx - 1]
        # The right-hand nodes (indices 1 and 2) should be in column 0,
        # i.e. node indices 0 and nx (first column, rows 0 and 1).
        assert last_face[1] == 0  # top-right wraps to column 0
        assert last_face[2] == nx  # bottom-right wraps to column 0

    def test_regional_grid_no_wrapping(self) -> None:
        """A regional grid must not have periodic wrapping."""
        lat = np.linspace(20.0, 40.0, 5)
        lon = np.linspace(10.0, 30.0, 6)
        mesh = _regular_grid_mesh(lat, lon)
        ny, nx = lat.size, lon.size
        # Non-periodic: (ny+1)*(nx+1) nodes.
        assert mesh.node_lon.size == (ny + 1) * (nx + 1)

    def test_antimeridian_bounds_are_monotonic(self) -> None:
        """Node longitudes across the antimeridian must stay monotonic."""
        lat = np.linspace(-90.0, 90.0, 4)
        lon = np.linspace(0.125, 359.875, 8)
        mesh = _regular_grid_mesh(lat, lon)
        # Extract the first row of node longitudes (ny+1 rows of nx nodes).
        nx = lon.size
        first_row_lons = mesh.node_lon[:nx]
        # The sequence must be monotonically increasing.
        assert np.all(np.diff(first_row_lons) > 0), (
            f"Node longitudes are not monotonic: {first_row_lons}"
        )


class TestRegularGridMeshPoles:
    """Inferred latitude bounds end at the poles (#147)."""

    @pytest.mark.parametrize(
        "lat",
        [
            pytest.param(np.linspace(90.0, -90.0, 721), id="era5-points-on-the-poles"),
            pytest.param(np.linspace(-88.0, 88.0, 8), id="8-rows-centres-at-88"),
            pytest.param(np.arange(-89.5, 90.0, 1.0), id="1deg-half-a-step-from-the-poles"),
        ],
    )
    def test_node_latitudes_stay_within_the_poles(self, lat: np.ndarray) -> None:
        lon = np.arange(0.0, 360.0, 1.0)
        mesh = _regular_grid_mesh(lat, lon)
        assert mesh.node_lat.min() >= -90.0
        assert mesh.node_lat.max() <= 90.0

    def test_polar_cells_of_points_on_the_poles_have_an_edge_at_the_pole(self) -> None:
        lat = np.linspace(90.0, -90.0, 181)
        lon = np.arange(0.0, 360.0, 1.0)
        mesh = _regular_grid_mesh(lat, lon)
        corner_lat = mesh.node_lat[mesh.face_nodes]
        nx = lon.size
        north_row, south_row = corner_lat[:nx], corner_lat[-nx:]
        np.testing.assert_array_equal(north_row.max(axis=1), 90.0)
        np.testing.assert_array_equal(south_row.min(axis=1), -90.0)

    def test_longitude_bounds_are_not_clipped(self) -> None:
        lat = np.linspace(-80.0, 80.0, 5)
        lon = np.arange(100.0, 145.0, 5.0)
        mesh = _regular_grid_mesh(lat, lon)
        assert mesh.node_lon.min() == pytest.approx(97.5)
        assert mesh.node_lon.max() == pytest.approx(142.5)


# ===================================================================
# Global coverage
# ===================================================================


class TestGlobalCoverage:
    def test_global_regular_grid(self, regular_ds: xr.Dataset) -> None:
        assert _looks_global(regular_ds, source_units="auto") is True

    def test_limited_area_grid(self, limited_area_ds: xr.Dataset) -> None:
        assert _looks_global(limited_area_ds, source_units="auto") is False


class TestPartialHealpixMesh:
    def test_part_equals_slice_of_whole(self) -> None:
        grid = HealpixGrid(level=2)
        _, whole = _target_healpix_mesh(grid)
        ipix, part = _target_healpix_mesh(grid, np.arange(40, 72, dtype=np.int64))
        np.testing.assert_array_equal(ipix, np.arange(40, 72))
        np.testing.assert_allclose(part.face_lon, whole.face_lon[40:72])
        np.testing.assert_allclose(part.face_lat, whole.face_lat[40:72])
        corners = part.node_lon[part.face_nodes], part.node_lat[part.face_nodes]
        expected = whole.node_lon[whole.face_nodes[40:72]], whole.node_lat[whole.face_nodes[40:72]]
        np.testing.assert_allclose(corners[0], expected[0])
        np.testing.assert_allclose(corners[1], expected[1])
