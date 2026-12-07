"""Applying weight files (``grid_doctor.remap._apply``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import xarray as xr

from grid_doctor import remap
from grid_doctor.metadata import _keys as keys
from grid_doctor.remap import _apply as apply_module
from grid_doctor.remap import apply_weight_file
from grid_doctor.remap._apply import (
    _flattened_size,
    _guess_source_dims_from_size,
    _parse_source_dims_attr,
    _resolve_source_dims_for_weight_application,
)
from grid_doctor.weights import _source_hash, describe_source

from ..helpers import _weight_file

# ===================================================================
# Source-dimension resolution
# ===================================================================


class TestFlattenedSize:
    def test_single_dim(self) -> None:
        ds = xr.Dataset(coords={"cell": np.arange(5)})
        assert _flattened_size(ds, ("cell",)) == 5

    def test_multiple_dims(self) -> None:
        ds = xr.Dataset(coords={"y": np.arange(3), "x": np.arange(4)})
        assert _flattened_size(ds, ("y", "x")) == 12

    def test_missing_dim_raises(self) -> None:
        ds = xr.Dataset(coords={"cell": np.arange(5)})
        with pytest.raises(ValueError, match="Missing"):
            _flattened_size(ds, ("cell", "time"))


class TestParseSourceDimsAttr:
    def test_none_returns_none(self) -> None:
        assert _parse_source_dims_attr(None) is None

    def test_empty_string_returns_none(self) -> None:
        assert _parse_source_dims_attr("") is None

    def test_json_string(self) -> None:
        assert _parse_source_dims_attr('["y", "x"]') == ("y", "x")

    def test_plain_string(self) -> None:
        assert _parse_source_dims_attr("cell") == ("cell",)

    def test_comma_separated_string(self) -> None:
        assert _parse_source_dims_attr("y, x") == ("y", "x")

    def test_tuple(self) -> None:
        assert _parse_source_dims_attr(("y", "x")) == ("y", "x")

    def test_list(self) -> None:
        assert _parse_source_dims_attr(["y", "x"]) == ("y", "x")

    def test_invalid_value_returns_none(self) -> None:
        assert _parse_source_dims_attr(123) is None
        assert _parse_source_dims_attr(["y", 1]) is None


class TestGuessSourceDimsFromSize:
    def test_prefers_unstructured_dim(self) -> None:
        ds = xr.Dataset(
            coords={
                "cell": np.arange(10),
                "member": np.arange(10),
            }
        )
        assert _guess_source_dims_from_size(ds, 10) == ("cell",)

    def test_unique_non_unstructured_match(self) -> None:
        ds = xr.Dataset(coords={"points": np.arange(7), "time": np.arange(3)})
        assert _guess_source_dims_from_size(ds, 7) == ("points",)

    def test_ambiguous_match_returns_none(self) -> None:
        ds = xr.Dataset(coords={"a": np.arange(8), "b": np.arange(8)})
        assert _guess_source_dims_from_size(ds, 8) is None

    def test_no_match_returns_none(self) -> None:
        ds = xr.Dataset(coords={"y": np.arange(3), "x": np.arange(4)})
        assert _guess_source_dims_from_size(ds, 99) is None


class TestResolveSourceDims:
    def test_uses_explicit_source_dims(self) -> None:
        ds = xr.Dataset(coords={"cell": np.arange(5)})
        result = _resolve_source_dims_for_weight_application(
            ds,
            n_source=5,
            grid=None,
            source_dims=("cell",),
            source_units="auto",
            stored_source_dims=None,
        )
        assert result == ("cell",)

    def test_explicit_source_dims_size_mismatch_raises(self) -> None:
        ds = xr.Dataset(coords={"cell": np.arange(5)})
        with pytest.raises(ValueError, match="mismatch"):
            _resolve_source_dims_for_weight_application(
                ds,
                n_source=4,
                grid=None,
                source_dims=("cell",),
                source_units="auto",
                stored_source_dims=None,
            )

    def test_uses_stored_source_dims_when_valid(self) -> None:
        ds = xr.Dataset(coords={"y": np.arange(3), "x": np.arange(4)})
        result = _resolve_source_dims_for_weight_application(
            ds,
            n_source=12,
            grid=None,
            source_dims=None,
            source_units="auto",
            stored_source_dims=("y", "x"),
        )
        assert result == ("y", "x")

    def test_uses_grid_when_dataset_lacks_geometry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {"temperature": (("time", "cell"), np.ones((2, 5)))},
            coords={"time": [0, 1], "cell": np.arange(5)},
        )
        grid = xr.Dataset(coords={"cell": np.arange(5)})

        monkeypatch.setattr(
            apply_module, "_source_centre_arrays",
            lambda obj, source_units="auto": (
                np.arange(5, dtype=np.float64),
                np.arange(5, dtype=np.float64),
                ("cell",),
            ),
        )
        result = _resolve_source_dims_for_weight_application(
            ds,
            n_source=5,
            grid=grid,
            source_dims=None,
            source_units="auto",
            stored_source_dims=None,
        )
        assert result == ("cell",)

    def test_falls_back_to_size_guess(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {"temperature": (("time", "cell"), np.ones((2, 5)))},
            coords={"time": [0, 1], "cell": np.arange(5)},
        )

        def raise_no_geometry(
            obj: xr.Dataset, source_units: str = "auto"
        ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
            raise ValueError("no geometry")

        monkeypatch.setattr(apply_module, "_source_centre_arrays", raise_no_geometry)
        result = _resolve_source_dims_for_weight_application(
            ds,
            n_source=5,
            grid=None,
            source_dims=None,
            source_units="auto",
            stored_source_dims=None,
        )
        assert result == ("cell",)

    def test_geometry_mismatch_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {"temperature": (("time", "cell"), np.ones((2, 5)))},
            coords={"time": [0, 1], "cell": np.arange(5)},
        )
        monkeypatch.setattr(
            apply_module, "_source_centre_arrays",
            lambda obj, source_units="auto": (
                np.arange(8, dtype=np.float64),
                np.arange(8, dtype=np.float64),
                ("cell",),
            ),
        )
        with pytest.raises(ValueError, match="source_dims"):
            _resolve_source_dims_for_weight_application(
                ds,
                n_source=6,
                grid=None,
                source_dims=None,
                source_units="auto",
                stored_source_dims=None,
            )


# ===================================================================
# Weight-file application (end-to-end through apply_weight_file)
# ===================================================================


class TestApplyWeightFile:
    @pytest.mark.parametrize("layout", ["legacy-yx", "legacy-xy", "canonical", "legacy-mixed"])
    def test_curvilinear_weight_column_order(self, curvilinear_ds: xr.Dataset, tmp_path: Path, layout: str) -> None:
        # Identity rows make the result read back the matrix's source order.
        source = curvilinear_ds.isel(time=0, level=0, y=slice(0, 3), x=slice(0, 3))
        desc = describe_source(source, source_units="deg")
        geometry = desc.geometry
        attrs = desc.metadata.copy()
        stored_order = ("y", "x")
        if layout != "canonical":
            del attrs[keys.CURVILINEAR_LAYOUT_ATTR]
        if layout == "legacy-xy":
            stored_order = ("x", "y")
            geometry = geometry.transpose(*stored_order)
        if layout == "legacy-mixed":
            geometry = geometry.assign_coords(lon=geometry.lon.T.variable)
        attrs[keys.SOURCE_HASH_ATTR] = _source_hash(geometry)
        addr = np.arange(1, 10)
        weights = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("link", addr), "col": ("link", addr), "S": ("link", np.ones(9))}, attrs=attrs
        ).to_netcdf(weights)
        data = source.drop_vars(["lat", "lon"])

        if layout == "legacy-mixed":
            # A legacy mesh built by pairing unlike axis orders has no valid order.
            with pytest.raises(ValueError, match="regenerate"):
                apply_weight_file(source, weights)
            return
        expected = source.temperature.transpose(*stored_order).values.ravel()
        np.testing.assert_array_equal(apply_weight_file(source, weights).temperature, expected)
        np.testing.assert_array_equal(apply_weight_file(data, weights, grid=source).temperature, expected)
        if layout == "canonical":
            np.testing.assert_array_equal(apply_weight_file(data, weights).temperature, expected)
        else:
            with pytest.raises(ValueError, match="grid=.*source_dims="):
                apply_weight_file(data, weights)
            np.testing.assert_array_equal(apply_weight_file(data, weights, source_dims=stored_order).temperature, expected)

    @pytest.mark.parametrize("mapped_cells", [[2], []], ids=["regional", "no-overlap"])
    def test_preserves_full_target_grid(self, tmp_path: Path, mapped_cells: list[int]) -> None:
        # A regional ESMF weight file has no records for uncovered cells.
        path = tmp_path / "weights.nc"
        cells = np.array(mapped_cells, dtype=np.int32)
        xr.Dataset(
            {
                "row": ("link", cells + 1),
                "col": ("link", np.ones(cells.size, dtype=np.int32)),
                "S": ("link", np.ones(cells.size)),
            },
            attrs={"grid_doctor_level": 0, "grid_doctor_source_size": 2},
        ).to_netcdf(path)
        src = xr.Dataset({"t": ("cell", [9.0, 7.0])}).chunk(cell=1)
        out = apply_weight_file(src, path, source_dims=("cell",), backend="scipy", cell_chunks=4)

        assert out.t.chunks == ((4, 4, 4),)
        np.testing.assert_array_equal(out.cell, np.arange(12))
        expected = np.full(12, np.nan)
        expected[cells] = 9.0
        np.testing.assert_allclose(out.t.values, expected)

    @pytest.mark.parametrize(
        ("src_dim", "dst_dim", "col", "row", "weight"),
        [
            ("n_a", "n_b", "col", "row", "S"),
            ("src_grid_size", "dst_grid_size", "src_address", "dst_address", "remap_matrix"),
        ],
    )
    def test_uses_standard_grid_sizes(
        self, tmp_path: Path, src_dim: str, dst_dim: str, col: str, row: str, weight: str
    ) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {row: ("link", [2]), col: ("link", [1]), weight: ("link", [1.0])},
            coords={src_dim: np.arange(3), dst_dim: np.arange(4)},
        ).to_netcdf(path)
        src = xr.Dataset({"t": ("cell", [1.0, 2.0, 3.0])})
        out = apply_weight_file(src, path, source_dims=("cell",), backend="scipy")
        np.testing.assert_allclose(out.t.values, [np.nan, 1.0, np.nan, np.nan])

    @pytest.mark.parametrize("file_format", ["netcdf3", "netcdf4"])
    def test_reads_dimensions_without_coordinate_variables(
        self, tmp_path: Path, file_format: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Links-only NetCDF files can declare grid sizes without writing
        # coordinate arrays for them. xarray.Dataset.sizes omits those dimensions.
        path = tmp_path / "weights.nc"
        dimensions = {"n_a": 3, "n_b": 4, "n_s": 1}
        links = {"row": np.array([2], dtype="i4"), "col": np.array([1], dtype="i4"), "S": np.array([1.0])}
        if file_format == "netcdf4":
            import h5netcdf

            with h5netcdf.File(path, "w") as store:
                store.dimensions = dimensions
                for name, array in links.items():
                    store.create_variable(name, ("n_s",), data=array)
        else:
            from scipy.io import netcdf_file

            with netcdf_file(path, "w") as nc:
                for name, size in dimensions.items():
                    nc.createDimension(name, size)
                for name, array in links.items():
                    nc.createVariable(name, array.dtype.char, ("n_s",))[:] = array

        # Either format must work when the optional netCDF4 package is absent.
        engines = xr.backends.list_engines()
        available = {name: engines[name] for name in ("h5netcdf", "scipy")}
        monkeypatch.setattr(xr.backends, "list_engines", lambda: available)
        source = xr.Dataset({"t": ("cell", [10.0, 20.0, 30.0])})
        result = apply_weight_file(source, path, source_dims=("cell",), backend="scipy")
        np.testing.assert_allclose(result.t.values, [np.nan, 10.0, np.nan, np.nan])

    def test_xarray_backend_preserves_unmapped_targets(self, tmp_path: Path) -> None:
        path = tmp_path / "weights.zarr"
        xr.Dataset(
            {"row": ("link", [2]), "col": ("link", [1]), "S": ("link", [1.0])},
            coords={"n_b": np.arange(3)},
        ).to_zarr(path, zarr_format=2)
        source = xr.Dataset({"t": ("sample", [4.0])})
        result = apply_weight_file(source, path, backend="scipy")
        np.testing.assert_allclose(result.t.values, [np.nan, 4.0, np.nan])

    def test_strict_coverage_requires_known_target_size(self, tmp_path: Path) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset({"row": ("link", [1]), "col": ("link", [1]), "S": ("link", [1.0])}).to_netcdf(path)
        source = xr.Dataset({"t": ("sample", [7.0])})
        with pytest.raises(ValueError, match="declared destination grid size or an explicit target_level"):
            apply_weight_file(source, path, ignore_unmapped=False)

    def test_legacy_nearest_weights_warn_and_remain_readable(self, tmp_path: Path) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("link", [1]), "col": ("link", [1]), "S": ("link", [1.0])},
            attrs={keys.METHOD_ATTR: "nearest", keys.WEIGHTS_VERSION_ATTR: 1},
        ).to_netcdf(path)
        source = xr.Dataset({"t": ("sample", [7.0])})
        with pytest.warns(UserWarning, match="Regenerate the file with compute_healpix_weights"):
            result = apply_weight_file(source, path, backend="scipy")
        np.testing.assert_equal(result.t.values, [7.0])

    def test_horizontal_size_mismatch_cannot_remap_time(self, tmp_path: Path) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("link", [1]), "col": ("link", [1]), "S": ("link", [1.0])},
            attrs={"grid_doctor_source_size": 4},
        ).to_netcdf(path)
        source = xr.Dataset(
            {"t": (("time", "lat", "lon"), np.zeros((4, 2, 3)))},
            coords={"time": np.arange(4), "lat": [-30, 30], "lon": [0, 120, 240]},
        )
        with pytest.raises(ValueError, match="expects 4 source cells, dataset has 6"):
            apply_weight_file(source, path)

    def test_conflicting_declared_size_and_recorded_level(self, tmp_path: Path) -> None:
        import h5netcdf

        path = tmp_path / "weights.nc"
        with h5netcdf.File(path, "w") as store:
            store.dimensions = {"n_s": 1, "n_b": 48}
            store.attrs.update(grid_doctor_level=0, grid_doctor_source_size=1)
            for name in ("row", "col", "S"):
                store.create_variable(name, ("n_s",), data=[1])
        source = xr.Dataset({"t": ("cell", [5.0])})
        with pytest.raises(ValueError, match="48 destination cells, but HEALPix level 0 has 12"):
            apply_weight_file(source, path)

    def test_renumbering_zero_based_regional_links(self, tmp_path: Path) -> None:
        from grid_doctor.weights import nested_to_ring

        path = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("link", [0]), "col": ("link", [1]), "S": ("link", [1.0])},
            attrs={"grid_doctor_level": 1, "grid_doctor_source_size": 2},
        ).to_netcdf(path)
        source = xr.Dataset({"t": ("src", [5.0, 9.0])})
        result = apply_weight_file(source, path, source_dims=("src",), indexing_scheme="ring", backend="scipy")
        expected = np.full(48, np.nan)
        expected[nested_to_ring([0], 1)] = 9.0
        np.testing.assert_allclose(result.t.values, expected)

    @pytest.mark.parametrize("invalid", [1.5, 50.0])
    def test_renumbering_validates_addresses(self, tmp_path: Path, invalid: float) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("link", [invalid]), "col": ("link", [1]), "S": ("link", [1.0])},
            attrs={"grid_doctor_level": 1, "grid_doctor_source_size": 1},
        ).to_netcdf(path)
        source = xr.Dataset({"t": ("src", [5.0])})
        with pytest.raises(ValueError, match="address"):
            apply_weight_file(source, path, source_dims=("src",), indexing_scheme="ring")

    @staticmethod
    def _unused_trailing_sources(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_source: int, source_size: int | None
    ) -> tuple[xr.Dataset, Path]:
        """Weights where only source cells 1 and 3 are used, like ``nearest`` output."""
        ds = xr.Dataset(
            {"t": ("cell", np.arange(1.0, n_source + 1.0))},
            coords={"cell": np.arange(n_source)},
        )
        # Toy weights with 2 targets are no real HEALPix grid: leave the
        # level unset so no coordinates are attached.
        attrs: dict[str, Any] = {}
        if source_size is not None:
            attrs["grid_doctor_source_size"] = source_size
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {
                "row": ("nnz", np.array([1, 2], dtype=np.int32)),
                "col": ("nnz", np.array([1, 3], dtype=np.int32)),
                "S": ("nnz", np.array([1.0, 1.0])),
            },
            attrs=attrs,
        ).to_netcdf(path)

        monkeypatch.setattr(
            apply_module, "_source_centre_arrays",
            lambda ds, source_units="auto": (
                np.zeros(n_source),
                np.arange(float(n_source)),
                ("cell",),
            ),
        )
        return ds, path

    def test_uses_stored_source_size(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Trailing source cells without weights must not shrink the matrix."""
        ds, path = self._unused_trailing_sources(tmp_path, monkeypatch, n_source=5, source_size=5)
        result = apply_weight_file(ds, path)
        np.testing.assert_array_equal(result["t"].values, [1.0, 3.0])

    def test_infers_source_size_without_attribute(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Older weight files without grid_doctor_source_size still work."""
        ds, path = self._unused_trailing_sources(tmp_path, monkeypatch, n_source=3, source_size=None)
        result = apply_weight_file(ds, path)
        np.testing.assert_array_equal(result["t"].values, [1.0, 3.0])

    def test_renormalizes_missing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {
                "temperature": xr.DataArray(
                    [[np.array([1.0, np.nan, 3.0], dtype=np.float32)]],
                    dims=("time", "level", "cell"),
                    coords={
                        "time": [0],
                        "level": [0],
                        "cell": [0, 1, 2],
                    },
                ),
                "static": xr.DataArray(
                    [10.0, 20.0],
                    dims=("level",),
                    coords={"level": [0, 1]},
                ),
            },
            attrs={"source": "synthetic"},
        )

        weights = xr.Dataset(
            {
                "row": ("nnz", np.array([1, 1, 2], dtype=np.int32)),
                "col": ("nnz", np.array([1, 2, 3], dtype=np.int32)),
                "S": ("nnz", np.array([0.5, 0.5, 1.0], dtype=np.float64)),
            },
        )
        path = tmp_path / "weights.nc"
        weights.to_netcdf(path)

        monkeypatch.setattr(
            apply_module, "_source_centre_arrays",
            lambda ds, source_units="auto": (
                np.array([0.0, 1.0, 2.0], dtype=np.float64),
                np.array([10.0, 20.0, 30.0], dtype=np.float64),
                ("cell",),
            ),
        )
        result = apply_weight_file(ds, path, missing_policy="renormalize")

        assert "cell" in result.dims
        assert result.sizes["cell"] == 2
        out = result["temperature"].isel(time=0, level=0).values
        np.testing.assert_allclose(out, [1.0, 3.0])
        np.testing.assert_allclose(result["static"].values, ds["static"].values)

    def test_with_explicit_source_dims(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {
                "temperature": xr.DataArray(
                    [[1.0, np.nan, 3.0]],
                    dims=("time", "cell"),
                    coords={"time": [0], "cell": [0, 1, 2]},
                ),
            },
        )
        weights = xr.Dataset(
            {
                "row": ("nnz", np.array([1, 1, 2], dtype=np.int32)),
                "col": ("nnz", np.array([1, 2, 3], dtype=np.int32)),
                "S": ("nnz", np.array([0.5, 0.5, 1.0], dtype=np.float64)),
            },
            attrs={"grid_doctor_source_dims": json.dumps(["cell"])},
        )
        path = tmp_path / "weights.nc"
        weights.to_netcdf(path)

        result = apply_weight_file(
            ds,
            path,
            source_dims=("cell",),
        )
        assert result.sizes["cell"] == 2
        out = result["temperature"].isel(time=0).values
        np.testing.assert_allclose(out, [1.0, 3.0])

    def test_stored_source_dims_without_geometry(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {
                "temperature": xr.DataArray(
                    np.arange(6, dtype=np.float64).reshape(1, 2, 3),
                    dims=("time", "y", "x"),
                    coords={"time": [0], "y": [0, 1], "x": [0, 1, 2]},
                )
            },
        )
        weights = xr.Dataset(
            {
                "row": ("nnz", np.array([1, 1, 2], dtype=np.int32)),
                "col": ("nnz", np.array([1, 2, 6], dtype=np.int32)),
                "S": ("nnz", np.array([0.5, 0.5, 1.0], dtype=np.float64)),
            },
            attrs={
                "grid_doctor_source_dims": json.dumps(["y", "x"]),
            },
        )
        path = tmp_path / "weights.nc"
        weights.to_netcdf(path)

        def no_geometry(
            obj: xr.Dataset, source_units: str = "auto"
        ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
            raise ValueError("geometry not embedded")

        monkeypatch.setattr(apply_module, "_source_centre_arrays", no_geometry)

        result = apply_weight_file(ds, path)
        out = result["temperature"].isel(time=0).values
        np.testing.assert_allclose(out, [0.5, 5.0])

    def test_rejects_mismatched_geometry(
        self,
        regular_ds: xr.Dataset,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {
                "row": ("nnz", np.array([1], dtype=np.int32)),
                "col": ("nnz", np.array([100], dtype=np.int32)),
                "S": ("nnz", np.array([1.0], dtype=np.float64)),
            }
        ).to_netcdf(path)
        with pytest.raises(ValueError, match="does not match|source_dims"):
            apply_weight_file(regular_ds, path)

    def test_geometry_mismatch_with_explicit_dims_raises(
        self,
        tmp_path: Path,
    ) -> None:
        ds = xr.Dataset(
            {
                "temperature": xr.DataArray(
                    [[1.0, 2.0, 3.0]],
                    dims=("time", "cell"),
                    coords={"time": [0], "cell": [0, 1, 2]},
                )
            }
        )
        weights = xr.Dataset(
            {
                "row": ("nnz", np.array([1], dtype=np.int32)),
                "col": ("nnz", np.array([4], dtype=np.int32)),
                "S": ("nnz", np.array([1.0], dtype=np.float64)),
            }
        )
        path = tmp_path / "weights.nc"
        weights.to_netcdf(path)
        with pytest.raises(ValueError, match="mismatch"):
            apply_weight_file(ds, path, source_dims=("cell",))

    def test_backend_parameter_forwarded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify the backend kwarg reaches apply_weights_nd."""
        ds = xr.Dataset(
            {
                "t": xr.DataArray(
                    [[1.0, 2.0]],
                    dims=("time", "cell"),
                    coords={"time": [0], "cell": [0, 1]},
                )
            },
        )
        weights = xr.Dataset(
            {
                "row": ("nnz", np.array([1, 2], dtype=np.int32)),
                "col": ("nnz", np.array([1, 2], dtype=np.int32)),
                "S": ("nnz", np.array([1.0, 1.0], dtype=np.float64)),
            },
            attrs={
                "grid_doctor_source_dims": json.dumps(["cell"]),
            },
        )
        path = tmp_path / "weights.nc"
        weights.to_netcdf(path)

        result = apply_weight_file(ds, path, backend="scipy")
        np.testing.assert_allclose(result["t"].isel(time=0).values, [1.0, 2.0])
# ===================================================================
# End-to-end weight application with grid argument
# ===================================================================


class TestApplyWeightFileWithGrid:
    def test_with_grid_argument(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = xr.Dataset(
            {
                "temperature": xr.DataArray(
                    [[1.0, 2.0, 3.0]],
                    dims=("time", "cell"),
                    coords={"time": [0], "cell": [0, 1, 2]},
                )
            }
        )
        grid = xr.Dataset(coords={"cell": [0, 1, 2]})

        weights = xr.Dataset(
            {
                "row": (
                    "nnz",
                    np.array([1, 2, 2], dtype=np.int32),
                ),
                "col": (
                    "nnz",
                    np.array([1, 2, 3], dtype=np.int32),
                ),
                "S": (
                    "nnz",
                    np.array([1.0, 0.25, 0.75], dtype=np.float64),
                ),
            },
        )
        path = tmp_path / "weights.nc"
        weights.to_netcdf(path)

        monkeypatch.setattr(
            apply_module, "_source_centre_arrays",
            lambda obj, source_units="auto": (
                np.array([0.0, 1.0, 2.0], dtype=np.float64),
                np.array([10.0, 20.0, 30.0], dtype=np.float64),
                ("cell",),
            ),
        )
        result = apply_weight_file(ds, path, grid=grid)
        out = result["temperature"].isel(time=0).values
        np.testing.assert_allclose(out, [1.0, 2.75])
LEVEL = 3
NPIX = 12 * 4**LEVEL
NLAT, NLON = 8, 16


def _values_with_nans(shape: tuple[int, ...], seed: int = 54) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=shape)
    values[..., : shape[-1] // 3] = np.nan  # a clustered "coastline"
    values[rng.random(shape) < 0.3] = np.nan
    return values


def _source(chunked: bool) -> xr.Dataset:
    values = _values_with_nans((4, NLAT, NLON), seed=1)
    values[:, :2, :] = np.nan
    ds = xr.Dataset(
        {"sst": (("time", "lat", "lon"), values)},
        coords={
            "time": np.arange(4),
            "lat": np.linspace(-80, 80, NLAT),
            "lon": np.linspace(0, 337.5, NLON),
        },
    )
    return ds.chunk(time=1) if chunked else ds


@pytest.mark.parametrize(("chunked", "cell_chunks"), [(False, None), (True, None), (True, 256)])
def test_empty_time_selection(tmp_path: Path, chunked: bool, cell_chunks: int | None) -> None:
    weights = _weight_file(tmp_path / "weights.nc")
    source = _source(chunked)
    expected = remap.apply_weight_file(source, weights, backend="scipy").isel(time=slice(0, 0))
    empty = remap.apply_weight_file(
        source.isel(time=slice(0, 0)), weights, backend="scipy", cell_chunks=cell_chunks
    )

    xr.testing.assert_identical(empty.compute(), expected.compute())


class TestRowBlockedRegrid:
    @pytest.mark.parametrize("keep_attrs", [True, False, "default"])
    def test_variable_attributes_match_unchunked(
        self, tmp_path: Path, keep_attrs: bool | str
    ) -> None:
        weights = _weight_file(tmp_path / "w.nc")
        source = _source(False)
        source["sst"].attrs = {"units": "K", "standard_name": "sea_surface_temperature"}
        with xr.set_options(keep_attrs=keep_attrs):
            eager = remap.apply_weight_file(source, weights)
            blocked = remap.apply_weight_file(source.chunk(time=1), weights, cell_chunks=256)

        assert blocked["sst"].attrs == eager["sst"].attrs
        if keep_attrs is True:
            assert blocked["sst"].attrs["units"] == "K"
            assert blocked["sst"].attrs["standard_name"] == "sea_surface_temperature"

    def test_matches_unchunked(self, tmp_path: Path) -> None:
        weights = _weight_file(tmp_path / "w.nc")
        reference = remap.apply_weight_file(_source(False), weights, cell_chunks=None)
        chunked = remap.apply_weight_file(_source(True), weights, cell_chunks=256)
        assert chunked["sst"].chunks == ((1, 1, 1, 1), (256, 256, 256))
        xr.testing.assert_identical(reference, chunked.compute())

    @pytest.mark.parametrize("policy", ["renormalize", "propagate"])
    def test_missing_policies(self, tmp_path: Path, policy: str) -> None:
        weights = _weight_file(tmp_path / "w.nc")
        kwargs: dict[str, Any] = {"missing_policy": policy}
        reference = remap.apply_weight_file(
            _source(False), weights, cell_chunks=None, **kwargs
        )
        chunked = remap.apply_weight_file(
            _source(True), weights, cell_chunks=100, **kwargs
        )
        np.testing.assert_allclose(
            reference["sst"].values, chunked["sst"].values, equal_nan=True
        )

    def test_auto_skips_small_targets(self, tmp_path: Path) -> None:
        weights = _weight_file(tmp_path / "w.nc")
        out = remap.apply_weight_file(_source(True), weights)
        assert out["sst"].chunks[-1] == (NPIX,)

    @pytest.mark.parametrize("cell_chunks", ["auto", None])
    def test_single_target_chunk_with_chunked_source(
        self, tmp_path: Path, cell_chunks: Literal["auto"] | None
    ) -> None:
        weights = _weight_file(tmp_path / "w.nc")
        source = _source(False)
        expected = remap.apply_weight_file(source, weights, backend="scipy")
        chunked = source.chunk({"time": 2, "lat": NLAT // 2, "lon": NLON // 2})

        result = remap.apply_weight_file(chunked, weights, backend="scipy", cell_chunks=cell_chunks)

        assert result.sst.chunks == ((2, 2), (NPIX,))
        xr.testing.assert_identical(result.compute(), expected)

    def test_rejects_tiny_chunks(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="cell_chunks"):
            remap.apply_weight_file(
                _source(True), _weight_file(tmp_path / "w.nc"), cell_chunks=2
            )


def test_row_blocks_share_weight_buffers() -> None:
    from scipy.sparse import random as sparse_random

    matrix = sparse_random(100, 40, density=0.2, format="csr", random_state=0)
    blocks = apply_module._row_blocks(matrix, 32)
    assert [b.shape[0] for b in blocks] == [32, 32, 32, 4]
    assert all(np.shares_memory(b.data, matrix.data) for b in blocks)
    from scipy.sparse import vstack

    assert (vstack(blocks) != matrix).nnz == 0


def test_row_blocks_with_distinct_column_indices_have_distinct_tasks() -> None:
    import dask.array as da
    from scipy.sparse import csr_matrix

    values = np.arange(8.0)
    source = da.from_array(values)
    weights = np.ones(8)
    outputs = []
    for cols in (np.arange(8), np.arange(7, -1, -1)):
        # The numerical weights share their buffer but map different sources.
        matrix = csr_matrix((weights, cols, np.arange(9)), shape=(8, 8))
        outputs.append(
            apply_module._apply_weights_rowblocked(
                source,
                n_source_dims=1,
                row_blocks=apply_module._row_blocks(matrix, 4),
                missing_policy="renormalize",
                backend="scipy",
            )
        )

    np.testing.assert_array_equal(da.stack(outputs).compute(), [values, values[::-1]])


@pytest.mark.parametrize(
    ("chunked", "cell_chunks", "expected"),
    [(True, 256, False), (True, None, False), (False, None, True)],
)
def test_dask_tasks_use_serial_kernels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunked: bool,
    cell_chunks: int | None,
    expected: bool,
) -> None:
    """Dask threads must not start their own thread teams (thread limits)."""
    seen: list[bool] = []
    original = apply_module.apply_weights_nd

    def recording(values: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["parallel"])
        return original(values, **kwargs)

    monkeypatch.setattr(apply_module, "apply_weights_nd", recording)
    weights = _weight_file(tmp_path / "w.nc")
    remap.apply_weight_file(
        _source(chunked), weights, cell_chunks=cell_chunks
    ).compute()
    assert seen and set(seen) == {expected}
