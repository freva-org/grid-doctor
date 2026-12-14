"""YAC weight files and backend-specific weight references."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from grid_doctor.remap import apply_weight_file
from grid_doctor.weights import WeightsRef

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
