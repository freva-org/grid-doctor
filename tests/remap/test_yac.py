"""YAC weight backend (``grid_doctor.remap._yac``)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from grid_doctor import config
from grid_doctor._geometry.mesh import PolygonMesh, _target_healpix_mesh
from grid_doctor.metadata import HealpixGrid
from grid_doctor.metadata import _keys as keys
from grid_doctor.remap import _yac as yac_module
from grid_doctor.remap import apply_weight_file, compute_healpix_weights, regrid_to_healpix
from grid_doctor.weights import WeightsStore, cached_weights, describe_source, nested_to_ring

LEVEL = 3


def _esmf_weights() -> xr.Dataset:
    return xr.Dataset(
        {
            "row": ("n_s", np.array([1, 2, 2, 4], dtype=np.int32)),
            "col": ("n_s", np.array([3, 1, 2, 2], dtype=np.int32)),
            "S": ("n_s", np.array([1.0, 0.25, 0.75, 1.0])),
        },
        attrs={keys.BACKEND_ATTR: "esmpy", keys.LEVEL_ATTR: 3},
    )


class TestLayoutConversion:
    def test_round_trip(self, tmp_path: Path) -> None:
        esmf = _esmf_weights()
        yac_module.esmf_to_yac(esmf).to_netcdf(tmp_path / "yac.nc")
        with xr.open_dataset(tmp_path / "yac.nc") as yac:
            back = yac_module.yac_to_esmf(yac.load())
        xr.testing.assert_identical(back, esmf)

    def test_yac_file_layout(self, tmp_path: Path) -> None:
        """The file has what YAC's weight-file reader (``interp_method_file.c``) requires."""
        import h5py

        path = tmp_path / "w.nc"
        yac_module.esmf_to_yac(_esmf_weights(), src_grid_name="src", dst_grid_name="dst").to_netcdf(path)
        with h5py.File(path, "r") as f:
            for name in f.attrs:  # YAC reads text attributes with nc_get_att_text: no NetCDF-4 strings
                string = h5py.check_string_dtype(f.attrs.get_id(name).dtype)
                assert string is None or string.length is not None, name
        with xr.open_dataset(path) as w:
            assert w.attrs["version"] == "yac weight file 1.0"
            assert (w.attrs["src_grid_name"], w.attrs["dst_grid_name"]) == ("src", "dst")
            assert (w.attrs["contains_links"], w.attrs["contains_fixed_dst"]) == ("TRUE", "FALSE")
            assert w.attrs[keys.BACKEND_ATTR] == "esmpy"
            assert dict(w.sizes) == {"num_links": 4, "num_wgts": 1, "num_src_fields": 1}
            assert w["num_links_per_src_field"].values.tolist() == [4]
            assert w["dst_location"].values.item() == b"CELL"
            assert w["src_locations"].values.tolist() == [b"CELL"]
        with h5py.File(path, "r") as f:
            assert f["dst_location"].shape == (10,) and f["src_locations"].shape == (1, 10)
            np.testing.assert_array_equal(w["remap_matrix"].values[:, 0], [1.0, 0.25, 0.75, 1.0])

    def test_no_links(self) -> None:
        empty = _esmf_weights().isel(n_s=slice(0, 0))
        yac = yac_module.esmf_to_yac(empty)
        assert yac.attrs["contains_links"] == b"FALSE" and "src_address" not in yac
        assert yac_module.yac_to_esmf(yac).sizes["n_s"] == 0

    def test_several_weights_per_link_rejected(self) -> None:
        yac = yac_module.esmf_to_yac(_esmf_weights())
        yac = yac.assign(remap_matrix=(("num_links", "num_wgts"), np.ones((4, 2))))
        with pytest.raises(ValueError, match="2 weights per link"):
            yac_module.yac_to_esmf(yac)

    def test_esmf_to_yac_needs_esmf_layout(self) -> None:
        with pytest.raises(ValueError, match="row, col and S"):
            yac_module.esmf_to_yac(xr.Dataset({"x": ("n", [1.0])}))


class TestYacFileGuards:
    def _write(self, path: Path, **extra: xr.DataArray) -> Path:
        ds = xr.Dataset(
            {
                "src_address": ("num_links", np.array([1, 2], dtype=np.int32)),
                "dst_address": ("num_links", np.array([1, 2], dtype=np.int32)),
                "remap_matrix": (("num_links", "num_wgts"), np.ones((2, 1))),
                **extra,
            }
        )
        ds.to_netcdf(path)
        return path

    def test_plain_file_applies(self, tmp_path: Path) -> None:
        path = self._write(tmp_path / "w.nc")
        out = apply_weight_file(xr.Dataset({"v": ("ncells", np.array([3.0, 4.0]))}), path, source_dims=["ncells"])
        np.testing.assert_array_equal(out["v"].values, [3.0, 4.0])

    def test_fixed_values_rejected(self, tmp_path: Path) -> None:
        path = self._write(
            tmp_path / "w.nc",
            fixed_values=xr.DataArray(np.array([42.0]), dims="num_fixed_values"),
            dst_address_fixed=xr.DataArray(np.array([3], dtype=np.int32), dims="num_fixed_dst"),
        )
        with pytest.raises(ValueError, match="fixed values"):
            apply_weight_file(xr.Dataset({"v": ("ncells", np.array([3.0, 4.0]))}), path, source_dims=["ncells"])


class TestRequireYac:
    @pytest.mark.parametrize("version", ["3.20.0", "2.9.1"])
    def test_old_version_rejected(self, version: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(yac_module, "yac_version", lambda: version)
        with pytest.raises(ImportError, match=f"3.23 or newer, found {version}"):
            yac_module._require_yac()

    def test_missing_yac(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(yac_module, "yac_version", lambda: "unknown")
        with pytest.raises(ImportError, match="YAC is required"):
            yac_module._require_yac()

    @pytest.mark.parametrize(("version", "parsed"), [("3.23.0", (3, 23)), ("10.1rc1", (10, 1)), ("dev", None)])
    def test_parse_version(self, version: str, parsed: tuple[int, int] | None) -> None:
        assert yac_module._parse_version(version) == parsed


@pytest.fixture
def use_yac(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("yac", reason="YAC (pip install yac) is not installed")
    monkeypatch.setattr(config, "weights_backend", "yac")


def _global_5deg() -> xr.Dataset:
    """A global 5-degree grid whose inferred bounds are exactly the 5-degree boxes."""
    lat = np.arange(-87.5, 90.0, 5.0)
    lon = np.arange(0.0, 360.0, 5.0)
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {"t": (("lat", "lon"), rng.random((lat.size, lon.size)))},
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
    )


def _polygon_areas(mesh: PolygonMesh) -> np.ndarray:
    """Areas of the great-circle polygons of *mesh* on the unit sphere (triangle fan)."""
    lon, lat = np.deg2rad(mesh.node_lon), np.deg2rad(np.clip(mesh.node_lat, -90.0, 90.0))
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    areas = np.zeros(mesh.face_count)
    for k in range(1, mesh.max_face_nodes - 1):
        valid = mesh.face_nodes[:, k + 1] >= 0
        a, b, c = (xyz[mesh.face_nodes[valid, i]] for i in (0, k, k + 1))
        numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
        denominator = 1 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
        areas[valid] += np.abs(2 * np.arctan2(numerator, denominator))
    return areas


@pytest.mark.usefixtures("use_yac")
class TestYacWeights:
    def test_stored_like_esmf_weights(self, regular_ds: xr.Dataset, _isolated_weights_store: Path) -> None:
        path = cached_weights(regular_ds, LEVEL)
        (ref,) = WeightsStore().find()
        assert path.as_posix().endswith(ref.path)  # the same path as ESMF weights
        assert "backend=" not in ref.path
        with xr.open_dataset(path) as w:
            assert {"row", "col", "S"} <= set(map(str, w.variables))
            assert not {"src_address", "dst_address", "remap_matrix", "src_locations"} & set(map(str, w.variables))
            assert w.attrs[keys.BACKEND_ATTR] == "yac"
            assert w.attrs[keys.YAC_VERSION_ATTR] != "unknown"
            assert keys.ESMF_VERSION_ATTR not in w.attrs
            assert "src_grid_name" not in w.attrs and "version" not in w.attrs

    @pytest.mark.parametrize("test_ds", ["regular_ds", "era5_ds", "curvilinear_ds"], indirect=True)
    def test_conservative_keeps_constants(self, test_ds: xr.Dataset) -> None:
        name = next(iter(test_ds.data_vars))
        ds = test_ds.assign({name: xr.full_like(test_ds[name], 7.0, dtype=np.float64)})
        values = regrid_to_healpix(ds, LEVEL, ignore_unmapped=True)[name].values
        assert np.isfinite(values).any()
        np.testing.assert_allclose(values[np.isfinite(values)], 7.0, rtol=1e-10)

    def test_conservative_conserves_global_integral(self) -> None:
        ds = _global_5deg()
        out = regrid_to_healpix(ds, LEVEL)
        _, healpix = _target_healpix_mesh(HealpixGrid(level=LEVEL))
        source_areas = _polygon_areas(describe_source(ds).source_mesh)
        assert source_areas.sum() == pytest.approx(4 * np.pi, rel=1e-12)
        source = float((ds["t"].values.ravel() * source_areas).sum())
        target = float((out["t"].values * _polygon_areas(healpix)).sum())
        assert target == pytest.approx(source, rel=1e-9)

    def test_nearest_picks_nearest_centre(self, unstructured_ds: xr.Dataset, tmp_path: Path) -> None:
        path = compute_healpix_weights(unstructured_ds, LEVEL, method="nearest", weights_path=tmp_path / "w.nc")
        src = describe_source(unstructured_ds).source_mesh
        _, tgt = _target_healpix_mesh(HealpixGrid(level=LEVEL))

        def xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
            lon, lat = np.deg2rad(lon), np.deg2rad(lat)
            return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)

        expected = np.argmax(xyz(tgt.face_lon, tgt.face_lat) @ xyz(src.face_lon, src.face_lat).T, axis=1)
        with xr.open_dataset(path) as w:
            order = np.argsort(w["row"].values)
            np.testing.assert_array_equal(w["row"].values[order], np.arange(1, tgt.face_count + 1))
            np.testing.assert_array_equal(w["col"].values[order] - 1, expected)

    def test_unmapped_cells_raise_unless_ignored(self, limited_area_ds: xr.Dataset, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not covered"):
            compute_healpix_weights(limited_area_ds, LEVEL, weights_path=tmp_path / "a.nc", ignore_unmapped=False)
        path = compute_healpix_weights(limited_area_ds, LEVEL, weights_path=tmp_path / "b.nc", ignore_unmapped=True)
        with xr.open_dataset(path) as w:
            assert 0 < w.attrs[keys.UNMAPPED_CELLS_ATTR] < 12 * 4**LEVEL

    def test_ring_order(self) -> None:
        ds = _global_5deg()
        nested = regrid_to_healpix(ds, LEVEL, indexing_scheme="nested")["t"].values
        ring = regrid_to_healpix(ds, LEVEL, indexing_scheme="ring")["t"].values
        order = nested_to_ring(np.arange(12 * 4**LEVEL), LEVEL)
        np.testing.assert_allclose(ring[order], nested)


class TestMpiRank:
    def test_first_known_variable_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in yac_module._RANK_VARIABLES:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("SLURM_PROCID", "3")
        monkeypatch.setenv("PMI_RANK", "2")
        assert yac_module._mpi_rank() == 2

    def test_no_launcher(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in yac_module._RANK_VARIABLES:
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(RuntimeError, match="MPI rank"):
            yac_module._mpi_rank()


def _links(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the weight file's (row, column, weight) triplets in a fixed order."""
    with xr.open_dataset(path) as w:
        dst, src, wgt = w["row"].values, w["col"].values, w["S"].values
    order = np.lexsort((src, dst))
    return dst[order], src[order], wgt[order]


@pytest.mark.usefixtures("use_yac")
class TestYacMpi:
    @pytest.mark.parametrize("method", ["conservative", "nearest"])
    def test_matches_serial(self, method: str, tmp_path: Path) -> None:
        if shutil.which("mpirun") is None:
            pytest.skip("mpirun is not installed")
        ds = _global_5deg()
        serial = compute_healpix_weights(ds, LEVEL, method=method, weights_path=tmp_path / "serial.nc")
        parallel = compute_healpix_weights(ds, LEVEL, method=method, weights_path=tmp_path / "mpi.nc", nproc=3)
        for a, b in zip(_links(serial), _links(parallel), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12)
        assert not list(tmp_path.glob("*.npz")) and not list(tmp_path.glob(".*"))

    def test_missing_launcher(self, tmp_path: Path) -> None:
        source = describe_source(_global_5deg()).source_mesh
        _, target = _target_healpix_mesh(HealpixGrid(level=1))
        with pytest.raises(FileNotFoundError, match="MPI launcher"):
            yac_module.compute_weights_yac(
                source_mesh=source,
                target_mesh=target,
                weights_path=tmp_path / "w.nc",
                method="conservative",
                nproc=2,
                mpirun="no-such-mpirun",
            )


def _matrix(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """The weight file's dense (target, source) matrix."""
    with xr.open_dataset(path) as w:
        matrix = np.zeros(shape)
        np.add.at(matrix, (w["row"].values - 1, w["col"].values - 1), w["S"].values)
    return matrix


def _unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


class TestAgreesWithEsmf:
    """ESMF and YAC weights are interchangeable, which is why they share one store key."""

    @pytest.fixture(autouse=True)
    def _backends(self) -> None:
        pytest.importorskip("esmpy", reason="ESMPy is not installed")
        pytest.importorskip("yac", reason="YAC (pip install yac) is not installed")

    def _both(self, ds: xr.Dataset, method: str, tmp_path: Path) -> tuple[Path, Path]:
        paths = []
        for backend in ("esmf", "yac"):
            with config.set(weights_backend=backend):
                paths.append(
                    compute_healpix_weights(
                        ds, LEVEL, method=method, weights_path=tmp_path / f"{backend}.nc", ignore_unmapped=True
                    )
                )
        return paths[0], paths[1]

    @pytest.mark.parametrize("test_ds", ["regular_ds", "curvilinear_ds", "unstructured_ds"], indirect=True)
    def test_conservative(self, test_ds: xr.Dataset, tmp_path: Path) -> None:
        esmf, yac = self._both(test_ds, "conservative", tmp_path)
        shape = (12 * 4**LEVEL, describe_source(test_ds).source_mesh.face_count)
        np.testing.assert_allclose(_matrix(yac, shape), _matrix(esmf, shape), rtol=0, atol=1e-6)

    @pytest.mark.parametrize("test_ds", ["regular_ds", "curvilinear_ds", "unstructured_ds"], indirect=True)
    def test_nearest_up_to_ties(self, test_ds: xr.Dataset, tmp_path: Path) -> None:
        """Both pick a nearest source centre; on equidistant ties they may pick different ones."""
        esmf, yac = self._both(test_ds, "nearest", tmp_path)
        src = describe_source(test_ds).source_mesh
        _, tgt = _target_healpix_mesh(HealpixGrid(level=LEVEL))
        centres = _unit_vectors(tgt.face_lon, tgt.face_lat)
        sources = _unit_vectors(src.face_lon, src.face_lat)
        chosen = {}
        for name, path in (("esmf", esmf), ("yac", yac)):
            with xr.open_dataset(path) as w:
                assert np.all(w["S"].values == 1.0)
                chosen[name] = dict(zip(w["row"].values - 1, w["col"].values - 1, strict=True))
        assert chosen["esmf"].keys() == chosen["yac"].keys()
        rows = np.array(sorted(chosen["esmf"]))
        cos_esmf = np.einsum("ij,ij->i", centres[rows], sources[[chosen["esmf"][r] for r in rows]])
        cos_yac = np.einsum("ij,ij->i", centres[rows], sources[[chosen["yac"][r] for r in rows]])
        np.testing.assert_allclose(cos_yac, cos_esmf, rtol=0, atol=1e-9)
