"""``indexing_scheme`` is checked before any work is done."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import grid_doctor as gd

BAD_SCHEMES = ["nest", "NESTED", "zuniq", "nuniq", True, None]


def _calls(source: xr.Dataset, tmp_path: Path) -> dict[str, Callable[[object], object]]:
    observations = xr.Dataset(
        {"t": ("sample", [1.0])}, coords={"lat": ("sample", [10.0]), "lon": ("sample", [20.0])}
    )
    return {
        "regrid_to_healpix": lambda scheme: gd.regrid_to_healpix(source, 1, indexing_scheme=scheme),
        "compute_healpix_weights": lambda scheme: gd.compute_healpix_weights(
            source, 1, indexing_scheme=scheme, weights_path=tmp_path / "w.nc"
        ),
        "create_healpix_pyramid": lambda scheme: gd.create_healpix_pyramid(source, 1, indexing_scheme=scheme),
        "bin_to_healpix": lambda scheme: gd.bin_to_healpix(observations, 1, indexing_scheme=scheme),
        "accessor": lambda scheme: source.gd.regrid_to_healpix(1, indexing_scheme=scheme),
    }


@pytest.mark.parametrize("scheme", BAD_SCHEMES)
@pytest.mark.parametrize(
    "entry",
    ["regrid_to_healpix", "compute_healpix_weights", "create_healpix_pyramid", "bin_to_healpix", "accessor"],
)
def test_unknown_scheme_fails_before_any_work(
    entry: str, scheme: object, regular_ds: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_weights(*args: object, **kwargs: object) -> None:
        raise AssertionError("weights were computed for an invalid indexing_scheme")

    monkeypatch.setattr("grid_doctor.remap._regrid.compute_healpix_weights_backend", no_weights)
    with pytest.raises(ValueError, match=r"indexing_scheme must be one of \['nested', 'ring'\]"):
        _calls(regular_ds, tmp_path)[entry](scheme)


def test_apply_weight_file_checks_the_scheme_before_reading(tmp_path: Path) -> None:
    source = xr.Dataset({"t": ("src", np.ones(3))})
    with pytest.raises(ValueError, match="indexing_scheme must be one of"):
        gd.apply_weight_file(source, tmp_path / "missing.nc", indexing_scheme="nest")  # type: ignore[arg-type]


def test_the_old_nest_keyword_is_gone(regular_ds: xr.Dataset) -> None:
    with pytest.raises(TypeError, match="nest"):
        gd.regrid_to_healpix(regular_ds, 1, nest=False)  # type: ignore[call-arg]
