"""YAC grids, weights and the interpolation of a batch run.

Rank 0 provides the whole source grid and an empty target grid; every
writer provides an empty source grid and its own range of HEALPix cells,
whose global ids are their nested cell indices.  The weights are either
computed by YAC over all ranks or read from a weight file (YAC
``user_file``); weight files are decomposition-independent, so every
stored weight file is reused, whichever backend computed it, once rank 0
has converted it to YAC's layout
([`yac_readable`][grid_doctor.batch._setup.yac_readable]).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

from .._geometry.mesh import PolygonMesh, _target_healpix_mesh
from ..metadata import HealpixGrid
from ..remap._yac import _SOURCE, _TARGET, _basic_grid, _empty_field, _interp_field, _interpolation_stack
from ..types import FloatArray, RemapMethod


def source_field(yac_core: ModuleType, mesh: PolygonMesh | None, *, method: RemapMethod) -> object:
    """Return the source field: the whole *mesh* on rank 0, an empty grid (``None``) elsewhere."""
    centres = method == "nearest"
    if mesh is None:
        return _empty_field(yac_core, _SOURCE, centres=centres)
    grid = _basic_grid(yac_core, _SOURCE, mesh)
    return _interp_field(yac_core, grid, mesh, centres=centres)


def target_field(yac_core: ModuleType, grid: HealpixGrid, cells: tuple[int, int], *, method: RemapMethod) -> object:
    """Return the target field made of the nested cells ``range(*cells)`` of *grid*."""
    centres = method == "nearest"
    start, stop = cells
    if start == stop:
        return _empty_field(yac_core, _TARGET, centres=centres)
    ipix, mesh = _target_healpix_mesh(grid, np.arange(start, stop, dtype=np.int64))
    yac_grid = _basic_grid(yac_core, _TARGET, mesh, global_ids=ipix)
    return _interp_field(yac_core, yac_grid, mesh, centres=centres)


def interpolation_stack(yac_core: ModuleType, method: RemapMethod, weights_file: Path | None) -> object:
    """Return the stack that reads *weights_file*, or computes *method* weights without one."""
    if weights_file is None:
        return _interpolation_stack(yac_core, method)
    stack = yac_core.InterpolationStack()
    stack.add_user_file(str(weights_file), on_success="YAC_INTERP_FILE_SUCCESS_STOP")
    return stack


@dataclass
class Remapper:
    """The YAC weights and interpolation of one rank, applied in collections of fields.

    Attributes
    -------
        yac_core: The ``yac.core`` module.
        weights: ``yac.core.InterpWeights`` (kept to write them to a file).
        interpolation: ``yac.core.Interpolation`` with fractional masking.
        collection_size: Number of fields per exchange.
        is_source: Whether this rank provides source data.
        n_target: Number of target cells of this rank.
    """

    yac_core: ModuleType
    weights: object
    interpolation: object
    collection_size: int
    is_source: bool
    n_target: int

    def exchange(self, values: FloatArray | None, frac_mask: FloatArray | None) -> FloatArray:
        """Remap one collection of fields and return this rank's target values.

        The exchange is synchronous on every rank.  (``execute_async`` of
        the YAC Python interface is an asyncio coroutine; overlap with
        reading is done by the reader instead, see
        [`prefetched`][grid_doctor.batch._tasks.prefetched].)

        Parameters
        -------
            values: ``(collection_size, n_source)`` source values on the
                source rank, ``None`` elsewhere; must be finite.
            frac_mask: Same shape, 1 for valid and 0 for missing source
                values.

        Returns
        -------
            ``(collection_size, n_target)`` target values, NaN where no
            valid source value contributes.
        """
        size = self.collection_size
        target = np.full((size, self.n_target), np.nan) if self.n_target else None
        src = None if values is None else np.ascontiguousarray(values, dtype=np.float64).reshape(size, 1, -1)
        frac = None if frac_mask is None else np.ascontiguousarray(frac_mask, dtype=np.float64).reshape(size, 1, -1)
        self.interpolation(src, tgt=target, frac_mask=frac)  # type: ignore[operator]
        return target if target is not None else np.empty((size, 0))

    def write_weights(self, path: Path, n_source: int, n_target: int) -> None:
        """Write the weights to *path* (collective; sizes are only needed on rank 0)."""
        self.weights.write_to_file(  # type: ignore[attr-defined]
            str(path),
            _SOURCE,
            _TARGET,
            n_source,
            n_target,
            on_existing=self.yac_core.yac_weight_file_on_existing.YAC_WEIGHT_FILE_OVERWRITE,
        )

    def close(self) -> None:
        """Release the YAC objects (before MPI is finalised)."""
        del self.interpolation, self.weights


def build_remapper(
    yac_core: ModuleType,
    *,
    src_field: object,
    tgt_field: object,
    method: RemapMethod,
    weights_file: Path | None,
    collection_size: int,
    is_source: bool,
    n_target: int,
) -> Remapper:
    """Compute (or read) the weights collectively and set up their interpolation.

    The interpolation applies the weights on the target ranks
    (``YAC_MAPPING_ON_TGT``), so the source rank only sends raw values,
    and renormalises with the fractional mask, falling back to NaN for
    target cells without any valid source value.
    """
    stack = interpolation_stack(yac_core, method, weights_file)
    weights = yac_core.compute_weights(stack, src_field, tgt_field)
    interpolation = weights.get_interpolation(
        reorder=yac_core.yac_interp_weights_reorder_type.YAC_MAPPING_ON_TGT,
        collection_size=collection_size,
        frac_mask_fallback_value=float("nan"),
        is_source=is_source,
        is_target=n_target > 0,
    )
    return Remapper(yac_core, weights, interpolation, collection_size, is_source, n_target)
