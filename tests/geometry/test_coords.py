"""Coordinate detection and resolution helpers (``grid_doctor._geometry.coords``)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from grid_doctor._geometry.coords import (
    _get_latlon_arrays,
    _get_spatial_dims,
    _get_unstructured_dim,
    _get_unstructured_vertices,
    _get_vertex_names,
    _is_unstructured,
    get_latlon_resolution,
)
from grid_doctor._geometry.healpix import resolution_to_healpix_level
from grid_doctor._geometry.mesh import (
    _infer_bounds_1d,
    _infer_curvilinear_corners,
    _source_mesh,
)
from grid_doctor._geometry.normalise import (
    _canonical_lon,
    _looks_like_radians,
    _normalise_angle_units,
)


class TestGridDetection:
    def test_is_unstructured_from_dimension(self, unstructured_ds: xr.Dataset) -> None:
        assert _is_unstructured(unstructured_ds) is True

    def test_is_unstructured_from_attribute(self) -> None:
        ds = xr.Dataset(
            {"t": (("points",), np.zeros(3), {"CDI_grid_type": "unstructured"})},
            coords={"lat": ("points", np.zeros(3)), "lon": ("points", np.zeros(3))},
        )
        assert _is_unstructured(ds) is True

    def test_is_unstructured_from_shared_dimension(
        self, unstructured_ds: xr.Dataset, era5_ds: xr.Dataset, curvilinear_ds: xr.Dataset
    ) -> None:
        ds = unstructured_ds.rename_dims(cell="i")
        assert _is_unstructured(ds) is True
        assert _get_unstructured_dim(ds) == "i"
        assert _source_mesh(ds, source_units="auto")[1] == ("i",)
        assert _is_unstructured(era5_ds) is False
        assert _is_unstructured(curvilinear_ds) is False
        assert _is_unstructured(xr.Dataset({"t": ("i", np.zeros(3))})) is False

    def test_get_unstructured_dim_prefers_known_name(
        self, unstructured_ds: xr.Dataset
    ) -> None:
        assert _get_unstructured_dim(unstructured_ds) == "cell"

    def test_get_unstructured_dim_falls_back_to_lat_dim(self) -> None:
        ds = xr.Dataset(
            {"t": (("points",), np.zeros(4))},
            coords={"clat": ("points", np.zeros(4)), "clon": ("points", np.zeros(4))},
        )
        assert _get_unstructured_dim(ds) == "points"

    def test_get_latlon_arrays_raises(self) -> None:
        with pytest.raises(ValueError, match="Could not locate"):
            _get_latlon_arrays(xr.Dataset({"t": (("x",), np.zeros(3))}))

    @pytest.mark.parametrize("lon_dims", [("x",), ("y", "other_x")])
    def test_curvilinear_centres_require_shared_dimensions(self, lon_dims: tuple[str, ...]) -> None:
        ds = xr.Dataset(coords={
            "lat": (("y", "x"), np.zeros((2, 2))),
            "lon": (lon_dims, np.zeros((2,) * len(lon_dims))),
        })
        with pytest.raises(ValueError, match="must share two spatial dimensions"):
            _get_latlon_arrays(ds)


class TestResolutionHelpers:
    @pytest.mark.parametrize("curvilinear", [False, True])
    @pytest.mark.parametrize("units", ["degrees", "radians"])
    def test_resolution_across_antimeridian(self, curvilinear: bool, units: str) -> None:
        lat, lon = np.array([-10.0, 10.0]), np.array([179.0, -179.0])
        if units == "radians":
            lat, lon = np.deg2rad(lat), np.deg2rad(lon)
        if curvilinear:
            lon, lat = np.meshgrid(lon, lat)
        ds = xr.Dataset(coords={
            "lat": (("y", "x") if curvilinear else "y", lat, {"units": units}),
            "lon": (("y", "x") if curvilinear else "x", lon, {"units": units}),
        })
        assert get_latlon_resolution(ds) == pytest.approx(2.0)

    def test_radian_resolution_is_reported_in_degrees(self) -> None:
        coords = np.deg2rad([10.0, 20.0, 30.0])
        ds = xr.Dataset(coords={
            "lat": ("lat", coords, {"units": "radians"}),
            "lon": ("lon", coords, {"units": "radians"}),
        })
        assert get_latlon_resolution(ds) == pytest.approx(10.0)

    def test_regular_resolution(self, regular_ds: xr.Dataset) -> None:
        resolution = get_latlon_resolution(regular_ds)
        assert 0.0 < resolution < 30.0

    def test_curvilinear_resolution(self, curvilinear_ds: xr.Dataset) -> None:
        resolution = get_latlon_resolution(curvilinear_ds)
        assert 0.0 < resolution < 30.0

    def test_unstructured_resolution(self, unstructured_ds: xr.Dataset) -> None:
        resolution = get_latlon_resolution(unstructured_ds)
        assert resolution > 0.0

    def test_resolution_to_healpix_level(self) -> None:
        assert resolution_to_healpix_level(1.0) >= 0
        with pytest.raises(ValueError, match="positive"):
            resolution_to_healpix_level(0.0)


# ===================================================================
# Primitive helpers (live in _geometry and remap._esmf, tested here for coverage)
# ===================================================================


class TestPrimitiveHelpers:
    def test_canonical_lon_wraps(self) -> None:
        lon = np.array([-190.0, -180.0, 0.0, 180.0, 190.0])
        wrapped = _canonical_lon(lon)
        np.testing.assert_allclose(
            wrapped, np.array([170.0, -180.0, 0.0, -180.0, -170.0])
        )

    def test_normalise_angle_units_auto_detects_radians(self) -> None:
        values = np.array([0.0, np.pi / 2.0, np.pi])
        result = _normalise_angle_units(values, "auto")
        np.testing.assert_allclose(result, np.array([0.0, 90.0, 180.0]))

    def test_infer_bounds_1d(self) -> None:
        values = np.array([0.0, 2.0, 4.0])
        bounds = _infer_bounds_1d(values)
        np.testing.assert_allclose(bounds, np.array([-1.0, 1.0, 3.0, 5.0]))

    def test_infer_curvilinear_corners_shape(self, curvilinear_ds: xr.Dataset) -> None:
        lat = np.asarray(curvilinear_ds["lat"].values, dtype=np.float64)
        lon = np.asarray(curvilinear_ds["lon"].values, dtype=np.float64)
        lat_corner, lon_corner = _infer_curvilinear_corners(lat, lon)
        assert lat_corner.shape == (lat.shape[0] + 1, lat.shape[1] + 1)
        assert lon_corner.shape == (lon.shape[0] + 1, lon.shape[1] + 1)

    def test_get_spatial_dims_regular(self, regular_ds: xr.Dataset) -> None:
        assert _get_spatial_dims(regular_ds) == ("y", "x")

    def test_get_spatial_dims_era5(self, era5_ds: xr.Dataset) -> None:
        assert _get_spatial_dims(era5_ds) == ("lat", "lon")

    def test_get_spatial_dims_rejects_unstructured(
        self, unstructured_ds: xr.Dataset
    ) -> None:
        with pytest.raises(ValueError, match="Could not determine"):
            _get_spatial_dims(unstructured_ds)

    @pytest.mark.parametrize(
        ("test_ds", "is_rad"),
        [("unstructured_ds", False), ("unstructured_rad_ds", True)],
        indirect=["test_ds"],
    )
    def test_unstructured_looks_like_radians(self, test_ds: xr.Dataset, is_rad: bool) -> None:
        latv, lonv = _get_latlon_arrays(test_ds)
        assert is_rad == _looks_like_radians(latv)
        assert is_rad == _looks_like_radians(lonv)

    def test_unstructured_vertices_resolution(self, unstructured_ds: xr.Dataset) -> None:
        assert _get_unstructured_vertices(unstructured_ds) == (
            "clon_vertices",
            "clat_vertices",
        )

        ds = unstructured_ds.rename(
            {
                "clon": "lon",
                "clat": "lat",
                "clon_vertices": "cell_longitude_bounds",
                "clat_vertices": "cell_latitude_bounds",
            }
        )
        ds["lon"].attrs["bounds"] = "cell_longitude_bounds"
        ds["lat"].attrs["bounds"] = "cell_latitude_bounds"

        assert _get_unstructured_vertices(ds) == (
            "cell_longitude_bounds",
            "cell_latitude_bounds",
        )

        ds = xr.Dataset({"temperature": ("cell", np.zeros(2))})

        assert _get_unstructured_vertices(ds) == (None, None)

    def test_bounds_of_latitude_longitude(self, unstructured_ds: xr.Dataset) -> None:
        """CMOR names the centres latitude/longitude and the corners vertices_*."""
        ds = unstructured_ds.rename(
            clon="longitude", clat="latitude", clon_vertices="vertices_longitude", clat_vertices="vertices_latitude"
        )
        ds["longitude"].attrs["bounds"] = "vertices_longitude"
        ds["latitude"].attrs["bounds"] = "vertices_latitude"

        assert _get_unstructured_vertices(ds) == ("vertices_longitude", "vertices_latitude")
        assert _get_vertex_names(ds) == ("vertices_latitude", "vertices_longitude")
        mesh, dims = _source_mesh(ds, source_units="auto")
        expected, _ = _source_mesh(unstructured_ds, source_units="auto")
        assert dims == ("cell",)
        assert mesh.face_count == expected.face_count

    @pytest.mark.parametrize("dims", [("latitude", "longitude"), ("j", "i")])
    def test_bounds_of_latitude_longitude_on_structured_grids(self, dims: tuple[str, str]) -> None:
        """Their digests must not change, so stored weights are still found."""
        lat, lon = np.array([-45.0, 45.0]), np.array([0.0, 120.0, 240.0])
        if dims == ("j", "i"):
            lat, lon = np.meshgrid(lat, lon, indexing="ij")
        lat_dims, lon_dims = (dims, dims) if lat.ndim == 2 else (dims[:1], dims[1:])
        ds = xr.Dataset(
            {
                "lat_corners": ((*lat_dims, "nv"), np.stack([lat - 1, lat + 1], axis=-1)),
                "lon_corners": ((*lon_dims, "nv"), np.stack([lon, lon + 1], axis=-1)),
            },
            coords={
                "latitude": (lat_dims, lat, {"bounds": "lat_corners"}),
                "longitude": (lon_dims, lon, {"bounds": "lon_corners"}),
            },
        )
        with pytest.raises(ValueError, match="Could not find per-cell vertex"):
            _get_vertex_names(ds)

    def test_source_mesh_geometry_dispatch(
        self, unstructured_ds: xr.Dataset, curvilinear_ds: xr.Dataset
    ) -> None:
        with pytest.raises(ValueError, match="require per-cell vertex coordinates"):
            _source_mesh(
                unstructured_ds.drop_vars(["clon_vertices", "clat_vertices"]),
                source_units="deg",
            )

        mesh, source_dims = _source_mesh(unstructured_ds, source_units="deg")

        assert source_dims == ("cell",)
        assert mesh.face_nodes.shape == (4, 3)

        mesh, source_dims = _source_mesh(curvilinear_ds, source_units="deg")

        assert source_dims == ("y", "x")
        assert mesh.face_nodes.shape == (12 * 24, 4)

        invalid_ds = xr.Dataset(
            coords={
                "lat": (("y", "x", "z"), np.zeros((2, 2, 2))),
                "lon": (("y", "x", "z"), np.zeros((2, 2, 2))),
            }
        )

        with pytest.raises(ValueError, match="must be 1-D or 2-D"):
            _source_mesh(invalid_ds, source_units="deg")
