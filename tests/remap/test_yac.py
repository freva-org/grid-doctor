"""Reading YAC weight files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from grid_doctor.remap import apply_weight_file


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
