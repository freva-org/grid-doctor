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
from grid_doctor.weights import WeightsRef, WeightsStore, cached_weights, describe_source, nested_to_ring

LEVEL = 3
KEY = "0" * 64


class TestWeightsRefBackend:
    def test_esmf_path_unchanged(self) -> None:
        ref = WeightsRef("conservative", 4, KEY)
        assert ref.backend == "esmf"
        assert ref.path == f"version=1/grid=healpix/ellipsoid=sphere/level=4/method=conservative/{KEY}.nc"

    def test_yac_path_round_trip(self) -> None:
        ref = WeightsRef("nearest", 4, KEY, backend="YAC")
        assert ref.path.startswith("backend=yac/version=2/")
        assert WeightsRef.parse(ref.path) == ref

    @pytest.mark.parametrize("prefix", ["backend=esmf/", "backend=cdo/"])
    def test_parse_rejects_backend_dirs(self, prefix: str) -> None:
        with pytest.raises(ValueError, match="Not a weight reference"):
            WeightsRef.parse(prefix + WeightsRef("conservative", 4, KEY).path)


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
    def test_metadata_and_cache_path(self, regular_ds: xr.Dataset, _isolated_weights_store: Path) -> None:
        path = cached_weights(regular_ds, LEVEL)
        assert "/backend=yac/" in path.as_posix()
        with xr.open_dataset(path) as w:
            assert w.attrs[keys.BACKEND_ATTR] == "yac"
            assert w.attrs[keys.YAC_VERSION_ATTR] != "unknown"
            assert keys.ESMF_VERSION_ATTR not in w.attrs
        store = WeightsStore()
        assert [r.backend for r in store.find(backend="yac")] == ["yac"]
        assert store.find() == []  # ESMF weights are listed separately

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
            order = np.argsort(w["dst_address"].values)
            np.testing.assert_array_equal(w["dst_address"].values[order], np.arange(1, tgt.face_count + 1))
            np.testing.assert_array_equal(w["src_address"].values[order] - 1, expected)

    def test_unmapped_cells_raise_unless_ignored(self, limited_area_ds: xr.Dataset, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not covered"):
            compute_healpix_weights(limited_area_ds, LEVEL, weights_path=tmp_path / "a.nc", ignore_unmapped=False)
        path = compute_healpix_weights(limited_area_ds, LEVEL, weights_path=tmp_path / "b.nc", ignore_unmapped=True)
        with xr.open_dataset(path) as w:
            assert 0 < w.attrs[keys.UNMAPPED_CELLS_ATTR] < 12 * 4**LEVEL

    def test_weight_file_text_attributes_are_char(self, tmp_path: Path) -> None:
        """YAC reads weight files (``user_file``) only with NetCDF ``char`` text attributes."""
        import h5py

        path = compute_healpix_weights(_global_5deg(), LEVEL, weights_path=tmp_path / "w.nc")
        with h5py.File(path, "r") as f:
            for name in f.attrs:
                string = h5py.check_string_dtype(f.attrs.get_id(name).dtype)
                assert string is None or string.length is not None, name
        with xr.open_dataset(path) as w:
            assert w.attrs[keys.BACKEND_ATTR] == "yac"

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
        dst, src, wgt = w["dst_address"].values, w["src_address"].values, w["remap_matrix"].values[:, 0]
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
