"""Weight generation and ``regrid_to_healpix`` (``grid_doctor.remap._regrid``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import xarray as xr

from grid_doctor import config, remap
from grid_doctor._geometry import healpix as healpix_module
from grid_doctor._geometry import mesh as mesh_module
from grid_doctor.metadata import ELLIPSOID_ATTR, HealpixMetadata
from grid_doctor.remap import _esmf as esmf_module
from grid_doctor.remap import _regrid as regrid_module
from grid_doctor.remap import (
    compute_healpix_weights,
    regrid_to_healpix,
)
from grid_doctor.types import Ellipsoid, RemapMethod
from grid_doctor.weights import nested_to_ring

from ..helpers import _FakeHealpixModule


@pytest.mark.parametrize(
    "missing_policy",
    ["renormalize", "propagate"],
)
def test_regrid_to_healpix_weight_methods_delegate(
    regular_ds: xr.Dataset,
    missing_policy: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    weight_file = tmp_path / "weights.nc"
    calls: dict[str, Any] = {}

    def fake_compute(ds: xr.Dataset, level: int, **kwargs: Any) -> Path:
        del ds, level
        calls["compute"] = kwargs
        weight_file.write_text("ok")
        return weight_file

    def fake_apply(
        ds: xr.Dataset,
        path: str | Path,
        *,
        missing_policy: str = "renormalize",
        **kwargs: Any,
    ) -> xr.Dataset:
        calls["apply"] = {"path": Path(path), "missing_policy": missing_policy}
        return xr.Dataset(
            {"temperature": (("cell",), np.arange(3, dtype=np.float64))},
            attrs=ds.attrs.copy(),
        )

    monkeypatch.setattr(regrid_module, "compute_healpix_weights", fake_compute)
    monkeypatch.setattr(remap, "compute_healpix_weights", fake_compute)  # cached_weights
    monkeypatch.setattr(regrid_module, "apply_weight_file", fake_apply)

    result = regrid_to_healpix(
        regular_ds, level=1, method="nearest", missing_policy=missing_policy
    )
    assert result.sizes["cell"] == 3
    assert calls["apply"]["missing_policy"] == missing_policy


def test_regrid_to_healpix_reuses_default_store(
    regular_ds: xr.Dataset, monkeypatch: pytest.MonkeyPatch, _isolated_weights_store: Path
) -> None:
    """Without ``weights_path`` weights come from the default store: computed once, then reused."""
    computed: list[Path] = []

    def fake_compute(ds: xr.Dataset, level: int, **kwargs: Any) -> Path:
        path = Path(kwargs["weights_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("weights")
        computed.append(path)
        return path

    applied: list[Path] = []

    def fake_apply(ds: xr.Dataset, path: str | Path, **kwargs: Any) -> xr.Dataset:
        applied.append(Path(path))
        return xr.Dataset({"temperature": (("cell",), np.zeros(3))})

    monkeypatch.setattr(regrid_module, "compute_healpix_weights", fake_compute)
    monkeypatch.setattr(remap, "compute_healpix_weights", fake_compute)  # cached_weights
    monkeypatch.setattr(regrid_module, "apply_weight_file", fake_apply)

    regrid_to_healpix(regular_ds)  # level derived from the grid resolution
    regrid_to_healpix(regular_ds)
    assert len(computed) == 1
    assert applied == computed * 2
    assert computed[0].is_relative_to(_isolated_weights_store / "weights")  # the default store


# ===================================================================
# Public regridding entry points
# ===================================================================


class TestPublicRegridding:
    @pytest.mark.parametrize(("rows", "weights", "unmapped"), [([1, 2], [1.0, 0.0], 11), ([], [], 12)])
    def test_strict_coverage_checks_raw_weight_links(
        self, tmp_path: Path, rows: list[int], weights: list[float], unmapped: int
    ) -> None:
        path = tmp_path / "regional.nc"
        xr.Dataset(
            {
                "row": ("n_s", np.asarray(rows, dtype=int)),
                "col": ("n_s", np.ones(len(rows), dtype=int)),
                "S": ("n_s", weights),
            },
            coords={"n_a": [0], "n_b": np.arange(12)},
        ).to_netcdf(path)
        source = xr.Dataset({"t": ("sample", [7.0])})
        with pytest.raises(ValueError, match=rf"{unmapped} HEALPix target cells"):
            regrid_to_healpix(source, weights_path=path, ignore_unmapped=False)
        out = regrid_to_healpix(source, weights_path=path, backend="scipy")
        assert np.isnan(out.t.values).sum() == unmapped

    def test_existing_weights_honor_strict_coverage(self, regular_ds: xr.Dataset, tmp_path: Path) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(attrs={"grid_doctor_unmapped_cells": 2}).to_netcdf(path)
        with pytest.raises(ValueError, match="2 HEALPix target cells"):
            regrid_to_healpix(regular_ds, weights_path=path, ignore_unmapped=False)

    def test_rejects_mismatched_weight_file_level(self, regular_ds: xr.Dataset, tmp_path: Path) -> None:
        path = tmp_path / "weights.nc"
        xr.Dataset(
            {"row": ("n_s", [1]), "col": ("n_s", [1]), "S": ("n_s", [1.0])},
            attrs={"grid_doctor_level": 3},
        ).to_netcdf(path)
        with pytest.raises(ValueError, match="level 3, but level 2 was requested"):
            regrid_to_healpix(regular_ds, 2, weights_path=path)

    @pytest.mark.parametrize("size_dim", ["n_b", "dst_grid_size", None])
    def test_raw_regional_weights_resolve_ring_level(self, tmp_path: Path, size_dim: str | None) -> None:
        # Only the first nested cell is mapped; the last row cannot reveal the grid size.
        path = tmp_path / "raw.nc"
        weights = xr.Dataset({"row": ("n_s", [1]), "col": ("n_s", [1]), "S": ("n_s", [1.0])})
        if size_dim is not None:
            weights = weights.assign_coords({size_dim: np.arange(48)})
        weights.to_netcdf(path)
        source = xr.Dataset({"t": ("sample", [7.0])})

        if size_dim is None:
            with pytest.raises(ValueError, match="supply a level"):
                regrid_to_healpix(source, weights_path=path, indexing_scheme="ring")
        else:
            with pytest.raises(ValueError, match="48 destination cells"):
                regrid_to_healpix(source, 2, weights_path=path, indexing_scheme="ring")

        level = 1 if size_dim is None else None
        out = regrid_to_healpix(source, level, weights_path=path, indexing_scheme="ring", backend="scipy")
        grid = HealpixMetadata.from_dataset(out).grid
        assert grid.level == 1 and grid.indexing_scheme == "ring"
        expected = np.full(48, np.nan)
        expected[nested_to_ring(np.array([0]), 1)] = 7.0
        np.testing.assert_equal(out.t.values, expected)

    def test_regrid_to_healpix_nearest(
        self,
        monkeypatch: pytest.MonkeyPatch,
        regular_ds: xr.Dataset,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "weights.nc"
        called: dict[str, Any] = {}

        def fake_compute(ds: xr.Dataset, level: int, **kwargs: Any) -> Path:
            called["computed"] = True
            path.write_text("placeholder")
            return path

        def fake_apply(
            ds: xr.Dataset,
            weights_path: str | Path,
            **kwargs: Any,
        ) -> xr.Dataset:
            called["applied"] = True
            return xr.Dataset(
                {"t": ("cell", np.arange(3, dtype=np.float64))},
                attrs=ds.attrs.copy(),
            )

        monkeypatch.setattr(regrid_module, "compute_healpix_weights", fake_compute)
        monkeypatch.setattr(regrid_module, "apply_weight_file", fake_apply)

        result = regrid_to_healpix(regular_ds, 2, method="nearest", weights_path=path)
        assert called == {"computed": True, "applied": True}
        assert result.sizes["cell"] == 3
# ===================================================================
# Fake ESMPy objects for in-memory weight generation
# ===================================================================


@pytest.mark.parametrize("method", ["conservative", "nearest"])
@pytest.mark.parametrize("level", [1, None])
def test_cmor_names_regrid_like_the_renamed_file(
    cmor_ds: xr.Dataset, tmp_path: Path, method: RemapMethod, level: int | None
) -> None:
    """Dimension ``i``, centres ``latitude``/``longitude`` and corners from ``bounds`` (#160)."""
    pytest.importorskip("esmpy")
    renamed = cmor_ds.rename(i="cell", longitude="lon", latitude="lat")
    out = regrid_to_healpix(cmor_ds, level, method=method, weights_path=tmp_path / "cmor.nc")
    expected = regrid_to_healpix(renamed, level, method=method, weights_path=tmp_path / "renamed.nc")
    assert out["tos"].notnull().all()
    np.testing.assert_array_equal(out["tos"], expected["tos"])


class _FakeMesh:
    def __init__(self, **_: Any) -> None:
        self.element_count = 0
        self.node_count = 0

    def add_nodes(
        self,
        *,
        node_count: int,
        node_ids: np.ndarray,
        node_coords: np.ndarray,
        node_owners: np.ndarray,
    ) -> None:
        self.node_count = node_count
        assert node_ids.shape[0] == node_count
        assert node_coords.shape[0] == 2 * node_count
        assert node_owners.shape[0] == node_count

    def add_elements(
        self,
        *,
        element_count: int,
        element_ids: np.ndarray,
        element_types: np.ndarray,
        element_conn: np.ndarray,
        element_coords: np.ndarray,
    ) -> None:
        self.element_count = element_count
        assert element_ids.shape[0] == element_count
        assert element_types.shape[0] == element_count
        assert element_coords.shape[0] == 2 * element_count
        assert element_conn.size >= 3 * element_count


class _FakeField:
    def __init__(
        self, mesh: _FakeMesh, name: str, meshloc: object
    ) -> None:
        self.mesh = mesh
        self.name = name
        self.meshloc = meshloc
        self.data = np.zeros(mesh.element_count, dtype=np.float64)


class _FakeRegrid:
    last_kwargs: dict[str, Any] | None = None

    def __init__(
        self,
        src_field: _FakeField,
        dst_field: _FakeField,
        **kwargs: Any,
    ) -> None:
        self.src_field = src_field
        self.dst_field = dst_field
        self.kwargs = kwargs
        _FakeRegrid.last_kwargs = kwargs
        filename = Path(kwargs["filename"])
        n_target = dst_field.data.size
        ds = xr.Dataset(
            {
                "row": (
                    "nnz",
                    np.arange(1, n_target + 1, dtype=np.int32),
                ),
                "col": ("nnz", np.ones(n_target, dtype=np.int32)),
                "S": ("nnz", np.ones(n_target, dtype=np.float64)),
            }
        )
        ds.to_netcdf(filename)

    def destroy(self) -> None:
        return None


class _FakeESMPy:
    Mesh = _FakeMesh
    Field = _FakeField
    Regrid = _FakeRegrid
    MeshElemType = SimpleNamespace(TRI=3, QUAD=4)
    CoordSys = SimpleNamespace(SPH_DEG="SPH_DEG")
    MeshLoc = SimpleNamespace(ELEMENT="ELEMENT")
    RegridMethod = SimpleNamespace(
        NEAREST_STOD="nearest", CONSERVE="conserve"
    )
    UnmappedAction = SimpleNamespace(IGNORE="ignore", ERROR="error")
    NormType = SimpleNamespace(DSTAREA="dstarea")
    LineType = SimpleNamespace(GREAT_CIRCLE="great_circle")


# ===================================================================
# Weight generation tests
# ===================================================================


class TestWeightGeneration:
    def test_compute_healpix_weights_nearest(
        self,
        monkeypatch: pytest.MonkeyPatch,
        regular_ds: xr.Dataset,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(
            esmf_module, "_require_esmpy", lambda: _FakeESMPy()
        )
        monkeypatch.setattr(
            mesh_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        monkeypatch.setattr(
            healpix_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        path = tmp_path / "weights.nc"
        result = compute_healpix_weights(
            regular_ds, 1, method="nearest", weights_path=path
        )
        assert result == path
        with xr.open_dataset(path) as ds:
            assert ds.attrs["grid_doctor_method"] == "nearest"
            assert ds.attrs["grid_doctor_level"] == 1
        assert _FakeRegrid.last_kwargs is not None
        assert (
            _FakeRegrid.last_kwargs["regrid_method"]
            == _FakeESMPy.RegridMethod.NEAREST_STOD
        )

    def _fake_healpix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(esmf_module, "_require_esmpy", lambda: _FakeESMPy())
        for module in (mesh_module, healpix_module):
            monkeypatch.setattr(module, "_require_healpix_geo_module", lambda grid: (_FakeHealpixModule(), {}))

    @pytest.mark.parametrize("explicit_path", [False, True])
    def test_auto_level_uses_external_grid_in_degrees(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit_path: bool
    ) -> None:
        self._fake_healpix(monkeypatch)
        ds = xr.Dataset({"t": (("y", "x"), np.ones((2, 2)))})
        grid = xr.Dataset(coords={"lat": ("y", np.deg2rad([0, 30])), "lon": ("x", np.deg2rad([0, 30]))})
        result = regrid_to_healpix(
            ds, grid=grid, source_units="rad", method="nearest", backend="scipy",
            weights_path=tmp_path / "weights.nc" if explicit_path else None,
        )
        # A 30-degree grid selects level 1, with 48 pixels.
        assert result.sizes == {"cell": 48}
        np.testing.assert_array_equal(result.t, np.ones(48))

    def test_write_is_atomic(
        self, monkeypatch: pytest.MonkeyPatch, regular_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        """Only the finished, annotated file appears; no scratch files are left behind."""
        self._fake_healpix(monkeypatch)
        out = tmp_path / "out" / "weights.nc"
        assert compute_healpix_weights(regular_ds, 1, method="nearest", weights_path=out) == out
        assert [p.name for p in out.parent.iterdir()] == ["weights.nc"]
        with xr.open_dataset(out) as ds:
            assert ds.attrs["grid_doctor_method"] == "nearest"

    def test_provenance_matches_weights_ref(
        self, monkeypatch: pytest.MonkeyPatch, regular_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        """A weight file names its whole identity, so a store can be verified from the files alone."""
        from grid_doctor.metadata import HealpixGrid
        from grid_doctor.metadata import _keys as keys
        from grid_doctor.weights import (
            WeightsDescription,
            describe_source,
        )

        self._fake_healpix(monkeypatch)
        out = compute_healpix_weights(regular_ds, 1, method="nearest", indexing_scheme="ring", weights_path=tmp_path / "w.nc")
        ref = WeightsDescription(describe_source(regular_ds), HealpixGrid(level=1, indexing_scheme="ring"), "nearest").ref
        with xr.open_dataset(out) as ds:
            attrs = ds.attrs
        assert attrs[keys.WEIGHTS_VERSION_ATTR] == ref.version == 2
        assert attrs[keys.SOURCE_HASH_ATTR] == ref.key
        assert attrs[keys.LEVEL_ATTR] == ref.level
        assert attrs[keys.ORDER_ATTR] == "ring"  # stored files are nested; this one was renumbered
        assert attrs[keys.ELLIPSOID_ATTR] == ref.ellipsoid
        assert attrs[keys.METHOD_ATTR] == ref.method
        assert keys.VERSION_ATTR in attrs  # grid-doctor version
        assert attrs[keys.ESMF_VERSION_ATTR]  # installed ESMPy version, or "unknown"
        assert attrs[keys.UNMAPPED_CELLS_ATTR] >= 0

    def test_failed_generation_leaves_nothing(
        self, monkeypatch: pytest.MonkeyPatch, regular_ds: xr.Dataset, tmp_path: Path
    ) -> None:
        self._fake_healpix(monkeypatch)

        def broken(**kwargs: Any) -> Path:
            Path(kwargs["weights_path"]).write_bytes(b"partial")
            raise RuntimeError("ESMF crashed")

        monkeypatch.setattr(esmf_module, "_compute_weights_in_memory", broken)
        out = tmp_path / "out" / "weights.nc"
        with pytest.raises(RuntimeError, match="ESMF crashed"):
            compute_healpix_weights(regular_ds, 1, method="nearest", weights_path=out)
        assert list(out.parent.iterdir()) == []

    def test_default_path_follows_weights_ref(
        self,
        monkeypatch: pytest.MonkeyPatch,
        regular_ds: xr.Dataset,
        tmp_path: Path,
    ) -> None:
        """Without ``weights_path`` the same weights always land at the same local path."""
        from grid_doctor.metadata import HealpixGrid
        from grid_doctor.weights import WeightsDescription, describe_source

        monkeypatch.setattr(esmf_module, "_require_esmpy", lambda: _FakeESMPy())
        for module in (mesh_module, healpix_module):
            monkeypatch.setattr(module, "_require_healpix_geo_module", lambda grid: (_FakeHealpixModule(), {}))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

        result = compute_healpix_weights(regular_ds, 1, method="nearest", indexing_scheme="ring")

        desc = WeightsDescription(describe_source(regular_ds), HealpixGrid(level=1, indexing_scheme="ring"), "nearest")
        assert result == tmp_path / "grid-doctor" / "weights" / desc.ref.path  # the default layout holds nested weights
        assert result.exists()
        with xr.open_dataset(result) as ds:
            assert ds.attrs["grid_doctor_order"] == "nested"
        assert compute_healpix_weights(regular_ds, 1, method="nearest", indexing_scheme="ring") == result

    @pytest.mark.parametrize(
        ("argument", "expected"), [(None, "WGS84"), ("sphere", "sphere")], ids=["config", "argument"]
    )
    def test_weight_file_records_its_ellipsoid(
        self,
        monkeypatch: pytest.MonkeyPatch,
        regular_ds: xr.Dataset,
        tmp_path: Path,
        argument: Ellipsoid | None,
        expected: Ellipsoid,
    ) -> None:
        monkeypatch.setattr(esmf_module, "_require_esmpy", lambda: _FakeESMPy())
        monkeypatch.setattr(
            mesh_module, "_require_healpix_geo_module", lambda grid: (_FakeHealpixModule(), {})
        )
        path = tmp_path / "weights.nc"
        with config.set(ellipsoid="WGS84"):
            compute_healpix_weights(regular_ds, 1, method="nearest", weights_path=path, ellipsoid=argument)
        with xr.open_dataset(path) as ds:
            assert ds.attrs[ELLIPSOID_ATTR] == expected

    def test_compute_healpix_weights_conservative(
        self,
        monkeypatch: pytest.MonkeyPatch,
        regular_ds: xr.Dataset,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(
            esmf_module, "_require_esmpy", lambda: _FakeESMPy()
        )
        monkeypatch.setattr(
            mesh_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        monkeypatch.setattr(
            healpix_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        path = tmp_path / "weights.nc"
        compute_healpix_weights(
            regular_ds, 1, method="conservative", weights_path=path
        )
        assert _FakeRegrid.last_kwargs is not None
        assert (
            _FakeRegrid.last_kwargs["regrid_method"]
            == _FakeESMPy.RegridMethod.CONSERVE
        )
        assert (
            _FakeRegrid.last_kwargs["line_type"]
            == _FakeESMPy.LineType.GREAT_CIRCLE
        )

    def test_limited_area_ignores_unmapped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        limited_area_ds: xr.Dataset,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(
            esmf_module, "_require_esmpy", lambda: _FakeESMPy()
        )
        monkeypatch.setattr(
            mesh_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        monkeypatch.setattr(
            healpix_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        path = tmp_path / "weights.nc"
        compute_healpix_weights(
            limited_area_ds,
            1,
            method="conservative",
            weights_path=path,
        )
        assert _FakeRegrid.last_kwargs is not None
        assert (
            _FakeRegrid.last_kwargs["unmapped_action"]
            == _FakeESMPy.UnmappedAction.IGNORE
        )
