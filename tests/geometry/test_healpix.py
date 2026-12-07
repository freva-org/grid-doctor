"""HEALPix cell centres and coordinates (``grid_doctor._geometry.healpix``)."""

from __future__ import annotations

import inspect
from typing import get_args

import numpy as np
import pytest
import xarray as xr

from grid_doctor._geometry import healpix as healpix_module
from grid_doctor._geometry.healpix import (
    _attach_healpix_coords,
    _healpix_centres,
)
from grid_doctor.metadata import HealpixGrid
from grid_doctor.types import IndexingScheme

from ..helpers import _FakeHealpixModule

# ===================================================================
# HEALPix centres
# ===================================================================


class TestHealpixCentres:
    def test_uses_healpix_geo_module(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            healpix_module,
            "_require_healpix_geo_module",
            lambda grid: (_FakeHealpixModule(), {}),
        )
        lat, lon = _healpix_centres(HealpixGrid(level=1))
        assert lat.shape == lon.shape
        assert lat.size == 48


# ===================================================================
# Attach HEALPix coords
# ===================================================================


class TestAttachHealpixCoords:
    def test_attach_coords(self) -> None:
        ds = xr.Dataset({"t": ("cell", np.arange(12.0))})
        result = _attach_healpix_coords(
            ds, HealpixGrid(level=0, indexing_scheme="ring"), method="nearest"
        )
        assert "latitude" in result.coords
        assert "longitude" in result.coords
        np.testing.assert_array_equal(result["cell"].values, np.arange(12))
        assert result["cell"].attrs["standard_name"] == "healpix_index"
        assert result["crs"].attrs == {
            "grid_mapping_name": "healpix",
            "indexing_scheme": "ring",
            "refinement_level": 0,
        }
        assert result["t"].attrs["grid_mapping"] == "crs"
        assert result.attrs["grid_doctor_method"] == "nearest"

    def test_rejects_wrong_cell_count(self) -> None:
        ds = xr.Dataset({"t": ("cell", np.arange(2.0))})
        with pytest.raises(ValueError, match="conflicting sizes|cells"):
            _attach_healpix_coords(ds, HealpixGrid(level=2))


# ==================================================================
# Test Healpix Indexing Scheme
# ==================================================================


class TestRequireHealpixGeoModule:
    @pytest.mark.parametrize("scheme", get_args(IndexingScheme))
    def test_every_supported_scheme_has_a_compatible_module(self, scheme: str) -> None:
        from grid_doctor._geometry.healpix import _require_healpix_geo_module

        module, kwargs = _require_healpix_geo_module(
            HealpixGrid(level=1, indexing_scheme=scheme)
        )
        assert module.__name__ == f"healpix_geo.{scheme}"
        # The callers pass (ipix, level, ...); zuniq's functions, for example, take no level.
        for function in (module.healpix_to_lonlat, module.vertices):
            assert list(inspect.signature(function).parameters)[:2] == ["ipix", "depth"]

    def test_an_unsupported_scheme_is_refused(self) -> None:
        from grid_doctor._geometry.healpix import _require_healpix_geo_module

        grid = HealpixGrid(level=1)
        object.__setattr__(
            grid, "indexing_scheme", "zuniq"
        )  # bypasses HealpixGrid's own validation
        with pytest.raises(
            NotImplementedError,
            match=r"'zuniq' is not supported; supported are nested, ring",
        ):
            _require_healpix_geo_module(grid)
