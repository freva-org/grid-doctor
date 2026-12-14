"""Writer side of a batch run: local pyramid and region writes.

Every writer holds the finest-level values of its cell range for one task.
It writes them, coarsens them locally level by level with the same
kernels as [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid]
(running sums and counts for means, so every level is exact), and writes
each level's part of the store.  Levels coarser than the decomposition's
``local_min_level`` are gathered on the first writer, which finishes them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import xarray as xr
import zarr

from ..io import PyramidManifest, WriteTask
from ..io._fanout import _Target
from ..io._zarr import encode_zarr_variable, get_array, stored_encodings
from ..metadata import CELL_DIM
from ..pyramid._blocks import STEP, MeanPartials
from ..pyramid._kernels import _coarsen_array_mode
from ..types import EncodingDict, FloatArray, NumberArray, S3Options
from ._decomp import Decomposition
from ._tasks import TaskLayout

if TYPE_CHECKING:
    from mpi4py import MPI


@dataclass
class Chain:
    """Coarsening state of one variable: the values of the current level and, for means, their partials."""

    values: FloatArray
    partials: MeanPartials | None = None

    def coarsen(self, mode: Literal["mean", "mode"], min_valid_fraction: float) -> Chain:
        """Return the state one level coarser."""
        if mode == "mode":
            return Chain(_coarsen_array_mode(self.values, factor=STEP, min_valid_fraction=min_valid_fraction))
        partials = MeanPartials.from_values(self.values) if self.partials is None else self.partials.coarsen()
        return Chain(np.asarray(partials.mean(min_valid_fraction), dtype=np.float64), partials)

    def arrays(self) -> tuple[NumberArray, ...]:
        """Arrays (cell axis last) that a coarser level is computed from."""
        if self.partials is None:
            return (self.values,)
        return (np.asarray(self.partials.sums), np.asarray(self.partials.counts))

    def from_arrays(self, arrays: tuple[NumberArray, ...], min_valid_fraction: float) -> Chain:
        """Rebuild a state like this one from gathered *arrays*."""
        if self.partials is None:
            return Chain(np.asarray(arrays[0], dtype=np.float64))
        partials = MeanPartials(sums=arrays[0], counts=arrays[1], n_fine=self.partials.n_fine)
        return Chain(np.asarray(partials.mean(min_valid_fraction), dtype=np.float64), partials)


def gather_cells(comm: MPI.Intracomm, local: NumberArray) -> NumberArray | None:
    """Concatenate the writers' *local* arrays along the cell axis (last) on rank 0 of *comm*.

    Writers hold consecutive cell ranges in rank order, so the result is
    the whole level.  Returns ``None`` on the other ranks.
    """
    moved = np.ascontiguousarray(np.moveaxis(local, -1, 0))
    counts = comm.gather(moved.size, root=0)
    n_cells = comm.gather(moved.shape[0], root=0)
    if comm.rank != 0:
        comm.Gatherv(moved, None, root=0)
        return None
    assert counts is not None and n_cells is not None
    received = np.empty(sum(counts), dtype=moved.dtype)
    comm.Gatherv(moved, [received, counts], root=0)
    whole = received.reshape(sum(n_cells), *moved.shape[1:])
    return np.moveaxis(whole, 0, -1)


class PyramidWriter:
    """Writes the pyramid levels of one writer's cell range into the level stores.

    Parameters
    -------
        manifest: The store's manifest.
        s3_options: Options for S3 targets.
        decomposition: Cell ranges of all writers.
        writer: Index of this writer.
        comm: Communicator of all writers.
        coarsen_mode: ``"mean"`` or ``"mode"``.
        min_valid_fraction: Minimum valid fraction of coarse cells.
    """

    def __init__(
        self,
        manifest: PyramidManifest,
        s3_options: S3Options | None,
        decomposition: Decomposition,
        writer: int,
        comm: MPI.Intracomm,
        *,
        coarsen_mode: Literal["mean", "mode"],
        min_valid_fraction: float,
    ) -> None:
        self.manifest = manifest
        self.decomposition = decomposition
        self.writer = writer
        self.comm = comm
        self.coarsen_mode = coarsen_mode
        self.min_valid_fraction = min_valid_fraction
        target = _Target(manifest.path, s3_options)
        self._groups: dict[int, zarr.Group] = {}
        self._encodings: dict[int, EncodingDict] = {}
        for spec in manifest.levels:
            store = target.store(spec.store)
            self._groups[spec.level] = zarr.open_group(store, mode="r+", zarr_format=manifest.zarr_format)
            self._encodings[spec.level] = stored_encodings(store, zarr_format=manifest.zarr_format)

    @property
    def is_root(self) -> bool:
        """Whether this writer finishes the levels coarser than the local ones."""
        return bool(self.comm.rank == 0)

    def write(self, task: WriteTask, layout: TaskLayout, values: FloatArray) -> None:
        """Write all levels of *task* from this writer's finest-level *values*."""
        region = {dim: (start, stop) for dim, start, stop in task.region}
        levels = set(task.levels)
        local_min = self.decomposition.local_min_level
        for block, data in layout.split(values):
            dims = (*block.dims, CELL_DIM)
            chain = Chain(np.ascontiguousarray(data))
            level = self.decomposition.max_level
            while True:
                start, stop = self.decomposition.cells(self.writer, level)
                if level in levels and stop > start:
                    self._write(level, block.name, dims, chain.values, {**region, CELL_DIM: (start, stop)})
                if level == local_min:
                    break
                chain = chain.coarsen(self.coarsen_mode, self.min_valid_fraction)
                level -= 1
            if any(lvl < local_min for lvl in levels):
                self._finish_on_root(task, block.name, dims, chain, region)

    def _finish_on_root(
        self,
        task: WriteTask,
        name: str,
        dims: tuple[str, ...],
        chain: Chain,
        region: Mapping[str, tuple[int, int]],
    ) -> None:
        """Gather *chain* (on ``local_min_level``) and write the coarser levels on the root writer."""
        gathered = tuple(gather_cells(self.comm, array) for array in chain.arrays())
        if not self.is_root:
            return
        whole = chain.from_arrays(tuple(a for a in gathered if a is not None), self.min_valid_fraction)
        for level in range(self.decomposition.local_min_level - 1, min(task.levels) - 1, -1):
            whole = whole.coarsen(self.coarsen_mode, self.min_valid_fraction)
            if level in task.levels:
                self._write(level, name, dims, whole.values, {**region, CELL_DIM: (0, whole.values.shape[-1])})

    def _write(
        self,
        level: int,
        name: str,
        dims: tuple[str, ...],
        values: FloatArray,
        region: Mapping[str, tuple[int, int]],
    ) -> None:
        """Encode *values* like ``to_zarr`` would and write them to *region* of *name* on *level*."""
        var = xr.Variable(dims, values)
        var.encoding = dict(self._encodings[level].get(name, {}))
        encoded = encode_zarr_variable(var, name=name, zarr_format=self.manifest.zarr_format)
        array = get_array(self._groups[level], name)
        stored_dims = self.manifest.level(level).array(name).dims
        if stored_dims != dims:
            raise ValueError(f"{name!r} on level {level} is stored with dims {stored_dims}, not {dims}")
        selection = tuple(slice(*region[d]) if d in region else slice(None) for d in dims)
        array[selection] = np.asarray(encoded.data)
