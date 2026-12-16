"""What one task sends and receives: the fields of its variables, in a fixed order.

The reader and the writers derive the same layout from the manifest, so
the number of exchanges and the place of every field in them agree
without further communication.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import xarray as xr

from ..io import PyramidManifest, WriteTask
from ..metadata import CELL_DIM
from ..types import FloatArray

_T = TypeVar("_T")


@dataclass(frozen=True)
class FieldBlock:
    """The fields of one variable in one task.

    Attributes
    -------
        name: Variable name.
        dims: Dimensions of the stored variable other than ``cell``, in
            stored order.
        shape: Size of the task region along *dims*.
    """

    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]

    @property
    def count(self) -> int:
        """Number of horizontal fields."""
        return math.prod(self.shape)


@dataclass(frozen=True)
class TaskLayout:
    """The fields of a task and how they are cut into exchanges."""

    blocks: tuple[FieldBlock, ...]
    collection_size: int

    @property
    def n_fields(self) -> int:
        """Number of horizontal fields of the task."""
        return sum(block.count for block in self.blocks)

    @property
    def n_exchanges(self) -> int:
        """Number of exchanges (the last one may be padded)."""
        return math.ceil(self.n_fields / self.collection_size)

    def split(self, values: FloatArray) -> Iterator[tuple[FieldBlock, FloatArray]]:
        """Cut received ``(n_exchanges * collection_size, n_cells)`` values into the blocks' arrays."""
        offset = 0
        for block in self.blocks:
            yield block, values[offset : offset + block.count].reshape(*block.shape, values.shape[-1])
            offset += block.count


def task_layout(manifest: PyramidManifest, task: WriteTask, collection_size: int) -> TaskLayout:
    """Return the layout of *task*, read from the finest level of *manifest*."""
    spec = manifest.level(task.levels[0])
    region = {dim: stop - start for dim, start, stop in task.region}
    blocks = []
    for name in task.variables:
        array = spec.array(name)
        dims = tuple(d for d in array.dims if d != CELL_DIM)
        blocks.append(FieldBlock(name, dims, tuple(region.get(d, array.size(d)) for d in dims)))
    return TaskLayout(tuple(blocks), collection_size)


def source_exchanges(
    ds: xr.Dataset, task: WriteTask, layout: TaskLayout, source_dims: Sequence[str]
) -> Iterator[tuple[FloatArray, FloatArray]]:
    """Yield the ``(values, frac_mask)`` of every exchange of *task*, read from *ds*.

    Values are flattened in *source_dims* order, missing values are 0 with
    mask 0, and the last exchange is padded with masked fields.
    """
    size = layout.collection_size
    pending: list[FloatArray] = []
    n_pending = 0
    for block in layout.blocks:
        region = {dim: slice(start, stop) for dim, start, stop in task.region if dim in block.dims}
        data = ds[block.name].isel(region).transpose(*block.dims, *source_dims).values
        fields = np.asarray(data, dtype=np.float64).reshape(block.count, -1)
        pending.append(fields)
        n_pending += block.count
        while n_pending >= size:
            batch, pending, n_pending = _take(pending, size)
            yield _masked(batch)
    if n_pending:
        batch = np.concatenate(pending)
        padding = np.full((size - n_pending, batch.shape[1]), np.nan)
        yield _masked(np.concatenate([batch, padding]))


def _take(pending: list[FloatArray], size: int) -> tuple[FloatArray, list[FloatArray], int]:
    """Take *size* fields from the front of *pending*."""
    joined = np.concatenate(pending) if len(pending) > 1 else pending[0]
    rest = joined[size:]
    return joined[:size], ([rest] if len(rest) else []), len(rest)


def _masked(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return finite values and the fractional mask of *values*."""
    valid = np.isfinite(values)
    return np.where(valid, values, 0.0), valid.astype(np.float64)


_DONE = object()


def prefetched(items: Iterable[_T]) -> Iterator[_T]:
    """Yield *items*, computing the next one in a background thread while the caller uses the current one.

    The reader uses it to read and prepare the next exchange while the
    current one is sent.
    """
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-reader") as pool:
        future = pool.submit(next, iterator, _DONE)
        while True:
            item = future.result()
            if item is _DONE:
                return
            future = pool.submit(next, iterator, _DONE)
            yield item  # type: ignore[misc]
