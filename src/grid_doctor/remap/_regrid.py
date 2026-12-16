"""High-level remapping entry points: compute weights, regrid a dataset.

[`compute_healpix_weights`][grid_doctor.remap.compute_healpix_weights]
writes a reusable ESMF weight file;
[`regrid_to_healpix`][grid_doctor.remap.regrid_to_healpix] computes or
reuses one and applies it.  Two methods are supported:

- ``"nearest"``: source-to-destination nearest-neighbour mapping.
- ``"conservative"``: first-order area-weighted conservative remapping.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import xarray as xr

if TYPE_CHECKING:
    from ..weights import SourceDescription

from .._geometry.coords import get_latlon_resolution
from .._geometry.healpix import (
    _ellipsoid_or_config,
    resolution_to_healpix_level,
)
from ..metadata._grid import _as_indexing_scheme
from ..types import (
    ApplyBackend,
    Ellipsoid,
    IndexingScheme,
    MissingPolicy,
    RemapMethod,
    SourceKind,
    SourceUnits,
    WeightOptions,
)
from ..weights import cached_weights, describe_source
from ._apply import apply_weight_file
from ._compute import compute_healpix_weights_backend
from ._esmf import OfflineWeightConfig, resolve_esmf_regrid_weightgen

logger = logging.getLogger(__name__)


# ===================================================================
# Weight generation facade
# ===================================================================


def compute_healpix_weights(
    ds: xr.Dataset | str | Path,
    level: int,
    *,
    method: RemapMethod = "conservative",
    indexing_scheme: IndexingScheme = "nested",
    source_units: SourceUnits = "auto",
    weights_path: str | Path | None = None,
    grid: xr.Dataset | None = None,
    source_kind: SourceKind = "auto",
    ignore_unmapped: bool | None = None,
    large_file: bool = True,
    prefer_offline: bool | None = None,
    nproc: int = 1,
    esmf_regrid_weightgen: str | None = None,
    keep_intermediates: bool = False,
    workdir: str | Path | None = None,
    spectral_transform_command: list[str] | tuple[str, ...] | None = None,
    ellipsoid: Ellipsoid | None = None,
    source_description: SourceDescription | None = None,
) -> Path:
    """Generate a reusable NetCDF weight file for HEALPix remapping.

    Parameters
    ----------
    ds:
        Source dataset or a source path.
    level:
        HEALPix refinement level.  ``nside = 2**level``.
    method:
        ``"nearest"`` or ``"conservative"``.
    indexing_scheme:
        HEALPix cell order of the weights, ``"nested"`` (default) or
        ``"ring"``.  Weights for the default path are always stored
        nested (ring output renumbers their rows); ``"ring"`` writes
        ring-order rows only to an explicit *weights_path*.
    source_units:
        Unit convention of the source coordinates.
    weights_path:
        Output NetCDF file. Defaults to the local weights directory in the
        [`WeightsRef`][grid_doctor.weights.WeightsRef] layout (see
        [`local_weights_dir`][grid_doctor.weights.local_weights_dir]), so
        the same weights always land at the same path.
    grid:
        Optional external geometry dataset.
    source_kind:
        Explicit source representation or ``"auto"``.
    ignore_unmapped:
        Ignore unmapped destination cells.
    large_file:
        Forwarded to the in-memory ESMPy workflow.
    prefer_offline:
        Force or disable the offline ESMF path.
    nproc:
        Number of MPI ranks for the offline ESMF path, or for YAC
        when ``grid_doctor.config.weights_backend`` is ``"yac"``.
    esmf_regrid_weightgen:
        Name or path of the offline ESMF executable.  Defaults to
        ``grid_doctor.config.esmf_regrid_weightgen``, or
        ``ESMF_RegridWeightGen`` from ``PATH``.
    keep_intermediates:
        Keep intermediate mesh files.
    workdir:
        Working directory for offline intermediate files, kept after the
        run.  Defaults to a temporary directory, removed after the run, in
        ``grid_doctor.config.scratch_dir`` or the system's temporary
        directory.
    spectral_transform_command:
        External command for ``source_kind="spectral"``.
    ellipsoid:
        Ellipsoid of the HEALPix geometry, ``"sphere"`` or
        ``"WGS84"``.  Defaults to ``grid_doctor.config.ellipsoid``.
    source_description:
        Description of *ds* from
        [`describe_source`][grid_doctor.weights.describe_source],
        e.g. when the caller already built one to look the weights up;
        skips describing the source again.

    Returns
    -------
    pathlib.Path
        Path to the generated NetCDF weight file.

    See Also
    --------
    [`apply_weight_file`][grid_doctor.remap.apply_weight_file]:
        Apply a previously generated weight file.

    Examples
    --------
    ```python
    path = gd.compute_healpix_weights(ds, 9)                     # in Python, with ESMPy
    path = gd.compute_healpix_weights(ds, 12, prefer_offline=True, nproc=128)   # MPI
    path = gd.compute_healpix_weights("icon_grid_R02B09.nc", 11, method="nearest")

    hpx = gd.apply_weight_file(ds, path)
    ```
    """
    indexing_scheme = _as_indexing_scheme(indexing_scheme)
    offline = OfflineWeightConfig(
        enabled=bool(prefer_offline) if prefer_offline is not None else False,
        nproc=nproc,
        esmf_regrid_weightgen=resolve_esmf_regrid_weightgen(esmf_regrid_weightgen),
        keep_intermediates=keep_intermediates,
        workdir=Path(workdir) if workdir is not None else None,
    )
    return compute_healpix_weights_backend(
        ds,
        level,
        method=method,
        indexing_scheme=indexing_scheme,
        source_units=source_units,
        weights_path=weights_path,
        grid=grid,
        source_kind=source_kind,
        ignore_unmapped=ignore_unmapped,
        large_file=large_file,
        offline=offline,
        spectral_transform_command=spectral_transform_command,
        ellipsoid=_ellipsoid_or_config(ellipsoid),
        source_description=source_description,
    )


# ===================================================================
# High-level remapping entry points
# ===================================================================


def regrid_to_healpix(
    ds: xr.Dataset,
    level: int | None = None,
    *,
    indexing_scheme: IndexingScheme = "nested",
    method: RemapMethod = "conservative",
    source_units: SourceUnits = "auto",
    weights_path: str | Path | None = None,
    missing_policy: MissingPolicy = "renormalize",
    backend: ApplyBackend = "auto",
    grid: xr.Dataset | None = None,
    source_kind: SourceKind = "auto",
    ignore_unmapped: bool | None = None,
    large_file: bool = True,
    prefer_offline: bool | None = None,
    nproc: int = 1,
    esmf_regrid_weightgen: str | None = None,
    keep_intermediates: bool = False,
    workdir: str | Path | None = None,
    spectral_transform_command: list[str] | tuple[str, ...] | None = None,
    cell_chunks: int | Literal["auto"] | None = "auto",
    ellipsoid: Ellipsoid | None = None,
) -> xr.Dataset:
    """Regrid *ds* to a HEALPix target grid.

    Parameters
    ----------
    ds:
        Source dataset on a regular, curvilinear, or unstructured grid.
    level:
        HEALPix refinement level. With existing weights the file's level
        or declared target grid size determines it. Supply the level for
        a raw weight file that records neither. New weights default to the
        level derived from the source resolution.
    indexing_scheme:
        HEALPix cell order of the result, ``"nested"`` (default) or
        ``"ring"``.  Pyramids, coarsening and the region selection
        functions need nested ordering.
    method:
        ``"nearest"`` or ``"conservative"``.
    source_units:
        Coordinate units for the source grid.
    weights_path:
        Optional existing or target weight file. When omitted, the
        weights come from the default
        [`WeightsStore`][grid_doctor.weights.WeightsStore] (see
        [`cached_weights`][grid_doctor.weights.cached_weights]): computed
        once, then reused.
    missing_policy:
        How NaN values in the source grid are treated.
        ``"renormalize"`` (default) excludes NaN source cells and
        rescales the remaining weights so that a target cell is valid
        whenever at least one source cell contributes, which suits
        most continuous fields.  ``"propagate"`` sets a target
        cell to NaN if any contributing source cell is NaN, which is
        useful for strict budget-closure checks but very aggressive along
        coastlines and data edges.  See
        [`apply_weight_file`][grid_doctor.remap.apply_weight_file]
        for a detailed description.
    backend:
        Application backend (``"auto"``, ``"scipy"``, ``"numba"``).
    grid:
        Optional external geometry dataset.
    source_kind:
        Explicit source representation or ``"auto"``.
    ignore_unmapped:
        Ignore unmapped destination cells.
    large_file:
        Forwarded to the in-memory ESMPy workflow.
    prefer_offline:
        Force or disable the offline ESMF path.
    nproc:
        Number of MPI ranks for the offline ESMF path, or for YAC
        when ``grid_doctor.config.weights_backend`` is ``"yac"``.
    esmf_regrid_weightgen:
        Name or path of the offline ESMF executable.  Defaults to
        ``grid_doctor.config.esmf_regrid_weightgen``, or
        ``ESMF_RegridWeightGen`` from ``PATH``.
    keep_intermediates:
        Keep intermediate mesh files.
    workdir:
        Working directory for offline intermediate files, kept after the
        run.  Defaults to a temporary directory, removed after the run, in
        ``grid_doctor.config.scratch_dir`` or the system's temporary
        directory.
    spectral_transform_command:
        External command for ``source_kind="spectral"``.
    cell_chunks:
        Output chunk size along ``cell`` for dask-backed input, see
        [`apply_weight_file`][grid_doctor.remap.apply_weight_file].
        Coarser pyramid levels keep the same chunk size.
    ellipsoid:
        Ellipsoid of the HEALPix geometry, ``"sphere"`` or ``"WGS84"``.
        New weights are generated on it, by default on
        ``grid_doctor.config.ellipsoid``.  An existing
        *weights_path* keeps the ellipsoid it was generated on; a
        different explicit value raises ``ValueError``.

    Returns
    -------
    xarray.Dataset
        Regridded dataset on the HEALPix grid.

    Examples
    --------
    ```python
    hpx = gd.regrid_to_healpix(ds)                 # level from the source resolution
    hpx = gd.regrid_to_healpix(ds, 9)              # conservative, to level 9
    hpx = gd.regrid_to_healpix(landuse, 9, method="nearest")      # categorical data
    hpx = gd.regrid_to_healpix(ocean, 8, missing_policy="propagate")
    ```

    Reuse a weight file computed elsewhere:

    ```python
    hpx = gd.regrid_to_healpix(ds, 10, weights_path="weights/icon_l10.nc")
    ```
    """
    indexing_scheme = _as_indexing_scheme(indexing_scheme)
    options: WeightOptions = {
        "grid": grid,
        "source_kind": source_kind,
        "prefer_offline": prefer_offline,
        "nproc": nproc,
        "esmf_regrid_weightgen": esmf_regrid_weightgen,
        "keep_intermediates": keep_intermediates,
        "workdir": workdir,
        "spectral_transform_command": spectral_transform_command,
        "ignore_unmapped": ignore_unmapped,
        "large_file": large_file,
    }
    if weights_path is None:
        weight_file = cached_weights(
            ds, level, method=method, source_units=source_units, ellipsoid=ellipsoid, **options
        )
    else:
        weight_file = Path(weights_path)
        if not weight_file.exists():
            description = None
            if level is None:
                description = describe_source(
                    ds,
                    grid=grid,
                    source_units=source_units,
                    source_kind=source_kind,
                    spectral_transform_command=spectral_transform_command,
                    workdir=Path(workdir) if workdir is not None else None,
                )
                level = resolution_to_healpix_level(get_latlon_resolution(description.geometry))
            weight_file = compute_healpix_weights(
                ds,
                level,
                method=method,
                indexing_scheme=indexing_scheme,
                source_units=source_units,
                weights_path=weight_file,
                ellipsoid=ellipsoid,
                source_description=description,
                **options,
            )
    return apply_weight_file(
        ds,
        weight_file,
        missing_policy=missing_policy,
        grid=grid,
        source_units=source_units,
        backend=backend,
        cell_chunks=cell_chunks,
        ellipsoid=ellipsoid,
        indexing_scheme=indexing_scheme,
        target_level=level if level is not None else "auto",
        ignore_unmapped=ignore_unmapped is not False,
    )


__all__ = [
    "compute_healpix_weights",
    "regrid_to_healpix",
]
