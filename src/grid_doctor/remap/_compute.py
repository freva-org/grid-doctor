"""Compute and annotate HEALPix weight files with the configured backend.

Dispatches to ESMF ([`_esmf`][grid_doctor.remap._esmf], in-memory ESMPy or
offline ``ESMF_RegridWeightGen``) or YAC ([`_yac`][grid_doctor.remap._yac])
and writes every weight file in the same ESMF layout (``row``/``col``/``S``)
with grid-doctor's provenance attributes, so weights are stored and reused
alike whichever backend computed them.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from .. import config as _settings
from .._geometry.healpix import _ellipsoid_or_config
from .._geometry.mesh import _target_healpix_mesh
from ..metadata import HealpixGrid, Provenance
from ..metadata import _keys as keys
from ..types import Ellipsoid, IndexingScheme, RemapMethod, SourceKind, SourceUnits, WeightsBackend
from . import _esmf
from ._yac import compute_weights_yac, yac_backend_attrs, yac_to_esmf

if TYPE_CHECKING:
    from ..weights import SourceDescription, WeightsDescription


def compute_healpix_weights_backend(
    source: xr.Dataset | str | Path,
    level: int,
    *,
    method: RemapMethod,
    indexing_scheme: IndexingScheme,
    source_units: SourceUnits,
    weights_path: str | Path | None,
    grid: xr.Dataset | None = None,
    source_kind: SourceKind = "auto",
    ignore_unmapped: bool | None = None,
    large_file: bool = True,
    offline: _esmf.OfflineWeightConfig | None = None,
    spectral_transform_command: (list[str] | tuple[str, ...] | None) = None,
    ellipsoid: Ellipsoid | None = None,
    source_description: SourceDescription | None = None,
    backend: WeightsBackend | None = None,
) -> Path:
    """Compute reusable HEALPix weights.

    This is the main backend entry point.  It resolves the source
    description, builds the HEALPix target mesh, and dispatches to
    the in-memory ESMPy workflow, the offline ``ESMF_RegridWeightGen``
    path, or YAC.

    Parameters
    -------
        source: Source dataset or source path.
        level: HEALPix refinement level.
        method: Weight method (``"nearest"`` or ``"conservative"``).
        indexing_scheme: ``"ring"`` writes ring-order rows to an
            explicit *weights_path*. ESMF always computes nested weights;
            ring rows are renumbered (see
            [`nested_to_ring`][grid_doctor.weights.nested_to_ring]). Files
            at the default path are always nested.
        source_units: Angular unit convention of the source
            coordinates.
        weights_path: Output weight file path. Defaults to the local
            weights directory in the
            [`WeightsRef`][grid_doctor.weights.WeightsRef] layout (see
            [`local_weights_dir`][grid_doctor.weights.local_weights_dir]),
            in nested order; choose ring order when applying them.
        grid: Optional external geometry dataset.
        source_kind: Explicit source representation or ``"auto"``.
        ignore_unmapped: Whether destination cells without source
            coverage should be ignored.
        large_file: Forwarded to ESMPy for the in-memory path.
        offline: Offline weight-generation configuration.
        spectral_transform_command: External command used when
            ``source_kind="spectral"``.
        ellipsoid: Ellipsoid of the target geometry; ``None`` uses
            ``grid_doctor.config.ellipsoid``.
        source_description: Description of *source* from
            [`describe_source`][grid_doctor.weights.describe_source];
            skips describing the source again.
        backend: ``"esmf"`` or ``"yac"``; ``None`` uses
            ``grid_doctor.config.weights_backend``. With ``"yac"`` only
            ``offline.nproc`` is used (MPI processes for YAC); the other
            offline and ESMPy options are ignored.

    Returns
    -------
        Path to the generated weight file.

    Raises
    -------
        ValueError: When *method* is not supported.
        FileNotFoundError: When the offline ESMF executable or MPI
            launcher cannot be found.
    """
    if method not in {"nearest", "conservative"}:
        raise ValueError("Only 'nearest' and 'conservative' are supported.")

    from ..weights import WeightsDescription, describe_source, local_weights_dir

    offline_cfg = offline or _esmf.OfflineWeightConfig()
    source_desc = source_description or describe_source(
        source,
        grid=grid,
        source_kind=source_kind,
        source_units=source_units,
        spectral_transform_command=spectral_transform_command,
        workdir=offline_cfg.workdir,
    )
    target_grid = HealpixGrid(level, indexing_scheme=indexing_scheme, ellipsoid=_ellipsoid_or_config(ellipsoid))
    backend = backend or _settings.weights_backend
    desc = WeightsDescription(source_desc, target_grid, method)
    target = Path(weights_path) if weights_path is not None else local_weights_dir() / desc.ref.path
    ring = target_grid.indexing_scheme == "ring" and weights_path is not None  # the store layout holds nested weights
    target.parent.mkdir(parents=True, exist_ok=True)
    # ring: rows renumbered below
    _, target_mesh = _target_healpix_mesh(HealpixGrid(level=level, ellipsoid=target_grid.ellipsoid))

    use_yac = backend == "yac"
    use_offline = not use_yac and _esmf._default_offline_enabled(
        method=method,
        source_cell_count=source_desc.source_mesh.face_count,
        target_cell_count=target_mesh.face_count,
        config=offline_cfg,
    )
    if use_yac:
        backend_attrs = yac_backend_attrs()
    else:
        backend_attrs = {
            keys.BACKEND_ATTR: "offline-esmf" if use_offline else "esmpy",
            keys.ESMF_VERSION_ATTR: _esmf._esmf_version(use_offline, offline_cfg),
        }
    eff_ignore = source_desc.ignore_unmapped if ignore_unmapped is None else ignore_unmapped
    meta = weights_attrs(desc, ring=ring, backend_attrs=backend_attrs, ignore_unmapped=eff_ignore)
    # Generate and annotate next to *target*, then rename: readers never
    # see a partial weight file, and the scratch dir is always removed.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as scratch:
        raw, annotated = Path(scratch) / "raw.nc", Path(scratch) / "annotated.nc"
        if use_yac:
            compute_weights_yac(
                source_mesh=source_desc.source_mesh,
                target_mesh=target_mesh,
                weights_path=raw,
                method=method,
                nproc=offline_cfg.nproc,
                mpirun=offline_cfg.mpirun,
            )
        elif use_offline:
            _esmf._run_offline_esmf(
                source_desc=source_desc,
                target_mesh=target_mesh,
                target_path=raw,
                level=level,
                method=method,
                config=offline_cfg,
                ignore_unmapped=eff_ignore,
            )
        else:
            _esmf._compute_weights_in_memory(
                source_mesh=source_desc.source_mesh,
                target_mesh=target_mesh,
                weights_path=raw,
                method=method,
                ignore_unmapped=eff_ignore,
                large_file=large_file,
            )
        annotate_weights(
            raw,
            annotated,
            meta,
            n_target=target_mesh.face_count,
            ring_level=level if ring else None,
            yac=use_yac,
            ignore_unmapped=eff_ignore,
        )
        os.replace(annotated, target)
    return target


def weights_attrs(
    desc: WeightsDescription,
    *,
    ring: bool,
    backend_attrs: Mapping[str, str],
    ignore_unmapped: bool,
) -> dict[str, str | int | float | bool]:
    """Return the grid-doctor provenance attributes of the weight file of *desc*.

    They record every part of the weights' identity, so a store can be
    re-verified from the files alone.
    """
    target = desc.target
    return {
        **Provenance(method=desc.method).to_attrs(),
        keys.WEIGHTS_VERSION_ATTR: desc.ref.version,
        keys.SOURCE_HASH_ATTR: desc.source.digest,
        keys.LEVEL_ATTR: target.level,
        keys.ORDER_ATTR: "ring" if ring else "nested",
        keys.ELLIPSOID_ATTR: target.ellipsoid,  # as spelled in ELLIPSOIDS (the ref is lowercase)
        **backend_attrs,
        keys.IGNORE_UNMAPPED_ATTR: int(bool(ignore_unmapped)),
        **desc.source.metadata,
    }


def annotate_weights(
    raw: Path,
    annotated: Path,
    meta: Mapping[str, str | int | float | bool],
    *,
    n_target: int,
    ring_level: int | None,
    yac: bool,
    ignore_unmapped: bool,
) -> None:
    """Write *raw* with the attributes *meta* (and the unmapped-cell count) to *annotated*.

    YAC weights (*yac*) are converted to the ESMF layout first
    ([`yac_to_esmf`][grid_doctor.remap._yac.yac_to_esmf]), so every
    stored weight file has the same layout.  Rows are renumbered to ring
    order on level *ring_level* unless it is ``None``.

    Raises
    -------
        ValueError: For YAC weights with unmapped target cells unless
            *ignore_unmapped*.
    """
    with xr.open_dataset(raw) as weights:
        weights = weights.load()
    if yac:
        weights = yac_to_esmf(weights)
    attrs: dict[str, object] = {**meta, keys.UNMAPPED_CELLS_ATTR: n_target - np.unique(weights["row"].values).size}
    if yac and not ignore_unmapped and attrs[keys.UNMAPPED_CELLS_ATTR]:
        # ESMF raises for unmapped cells unless they are ignored; YAC leaves them without links.
        raise ValueError(
            f"{attrs[keys.UNMAPPED_CELLS_ATTR]} HEALPix target cells are not covered by the source grid; "
            "pass ignore_unmapped=True to accept them as missing values."
        )
    if ring_level is not None:
        weights = _renumber_to_ring(weights, ring_level)
    weights.assign_attrs(attrs).to_netcdf(annotated)


def _renumber_to_ring(weights: xr.Dataset, level: int) -> xr.Dataset:
    """Return nested-order *weights* with their target cells numbered in ring order.

    Renumbers the (1-based) rows and reorders ESMF's per-target-cell
    arrays (dimension ``n_b``).
    """
    from ..weights import nested_to_ring

    ring_of = nested_to_ring(np.arange(12 * 4**level), level)
    weights["row"] = weights["row"].copy(data=(ring_of[weights["row"].values.astype(np.int64) - 1] + 1))
    nested_of = np.argsort(ring_of)  # ring cell i holds nested cell nested_of[i]
    for name in [n for n, v in weights.data_vars.items() if "n_b" in v.dims]:
        weights[name] = weights[name].isel(n_b=nested_of)
    return weights
