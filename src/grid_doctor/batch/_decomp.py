"""Split the nested HEALPix cells of the finest level over the writer ranks.

Every writer gets a contiguous range of nested cells.  A range on level
``L`` covers the range ``[start // 4**k, stop // 4**k)`` on level ``L - k``,
so a writer can coarsen its own cells.  Ranges start on multiples of the
Zarr chunk size along ``cell`` of every level a writer writes, so no two
writers ever touch the same chunk.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Decomposition:
    """Cell ranges of the writers, and the levels they write themselves.

    Attributes
    -------
        max_level: Finest level, the one the ranges refer to.
        local_min_level: Coarsest level the writers coarsen and write
            locally.  Coarser levels are gathered on one writer.
        ranges: ``(start, stop)`` of every writer on *max_level*; empty
            ranges (``start == stop``) are allowed.
    """

    max_level: int
    local_min_level: int
    ranges: tuple[tuple[int, int], ...]

    def cells(self, writer: int, level: int) -> tuple[int, int]:
        """Return the ``(start, stop)`` cell range of *writer* on *level*."""
        if not self.local_min_level <= level <= self.max_level:
            raise ValueError(f"level {level} is not written locally (levels {self.local_min_level}..{self.max_level})")
        factor = 1 << (2 * (self.max_level - level))
        start, stop = self.ranges[writer]
        return start // factor, stop // factor


def npix(level: int) -> int:
    """Return the number of HEALPix cells on *level*."""
    return 12 << (2 * level)


def _unit(max_level: int, depth: int, chunks: Mapping[int, int]) -> int:
    """Smallest number of finest-level cells that is chunk-aligned on levels ``max_level - depth .. max_level``."""
    unit = 1 << (2 * depth)
    for step in range(depth + 1):
        level = max_level - step
        unit = math.lcm(unit, min(chunks[level], npix(level)) << (2 * step))
    return unit


def decompose(max_level: int, min_level: int, n_writers: int, chunks: Mapping[int, int]) -> Decomposition:
    """Split the cells of *max_level* over *n_writers* writers.

    The writers coarsen locally down to the coarsest level on which every
    writer still gets at least one aligned unit of cells (but never below
    *min_level*); with more writers than units on *max_level* itself some
    writers get no cells.

    Parameters
    -------
        max_level: Finest level.
        min_level: Coarsest level of the pyramid.
        n_writers: Number of writer ranks.
        chunks: Chunk size along ``cell`` of every level in the store.

    Returns
    -------
        The decomposition.

    Examples
    -------
    ```python
    d = decompose(4, 0, 3, {lvl: 64 for lvl in range(5)})
    d.ranges  # ((0, 1024), (1024, 2048), (2048, 3072))
    ```
    """
    if n_writers < 1:
        raise ValueError("At least one writer is needed.")
    if not 0 <= min_level <= max_level:
        raise ValueError(f"Invalid level range {min_level}..{max_level}.")
    depth = 0
    while max_level - depth > min_level and npix(max_level) // _unit(max_level, depth + 1, chunks) >= n_writers:
        depth += 1
    unit = _unit(max_level, depth, chunks)
    n_units = math.ceil(npix(max_level) / unit)
    base, extra = divmod(n_units, n_writers)
    ranges: list[tuple[int, int]] = []
    start = 0
    for writer in range(n_writers):
        stop = min(start + (base + (writer < extra)) * unit, npix(max_level))
        ranges.append((start, stop))
        start = stop
    return Decomposition(max_level=max_level, local_min_level=max_level - depth, ranges=tuple(ranges))
