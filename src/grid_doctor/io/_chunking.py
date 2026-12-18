"""Chunk and shard sizes for HEALPix stores.

Chunks group neighbouring cells: in nested order the ``4**k`` cells of one
level-``(level - k)`` parent are contiguous, so a cell chunk of ``4**k``
cells is one compact patch of the sphere.  The time dimension fills the
rest of the chunk.  Shards bundle whole chunks up to a larger size, or the
whole level when it fits.

```python
chunks = gd.healpix_chunks(10, ntime=16)                 # {'time': 16, 'cell': 262144}
shards = gd.healpix_shards(10, chunks, ntime=16)         # {'time': 16, 'cell': 4194304}
pyramid, encoding = gd.chunk_pyramid(pyramid)            # every level at once
gd.save_pyramid(pyramid, path, zarr_format=3, encoding=encoding)
```
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping

import numpy as np
import numpy.typing as npt
import xarray as xr

from grid_doctor.types import EncodingDict, PyramidEncoding

MIB = 1024 * 1024
"""Bytes in a mebibyte."""

_BASE_PIXELS = 12
"""Number of level-0 HEALPix cells."""


def _ncell(level: int) -> int:
    if level < 0:
        raise ValueError(f"HEALPix level must be >= 0, got {level}")
    return _BASE_PIXELS * int(4**level)


def _cell_blocks(level: int) -> list[int]:
    """Cell counts that are one patch of neighbouring cells, ascending.

    These are ``4**k`` cells (one parent cell of level ``level - k``) and
    whole groups of level-0 cells.  Every one divides the number of cells
    of the level.
    """
    blocks = [4**k for k in range(level)]
    blocks += [d * 4**level for d in (1, 2, 3, 4, 6, 12)]
    return blocks


def _budget(target_mib: float, compression_ratio: float, itemsize: int) -> int:
    """Return the number of elements in a chunk of *target_mib* on disk."""
    if target_mib <= 0:
        raise ValueError(f"target size must be > 0 MiB, got {target_mib}")
    if compression_ratio <= 0:
        raise ValueError(f"compression_ratio must be > 0, got {compression_ratio}")
    return max(1, int(target_mib * MIB * compression_ratio) // itemsize)


def _divisors(n: int) -> list[int]:
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def _is_power_of_four(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0 and n.bit_length() % 2 == 1


def healpix_chunks(
    level: int,
    *,
    ntime: int | None = None,
    dtype: npt.DTypeLike = "float32",
    target_mib: float = 16.0,
    compression_ratio: float = 1.0,
    min_cell_block: int = 4**5,
    time_dim: str = "time",
    cell_dim: str = "cell",
) -> dict[str, int]:
    """Chunk sizes for one HEALPix level: blocks of neighbouring cells times time.

    The cell chunk is the largest patch of neighbouring cells (``4**k``
    cells, see the module docs) that fits *target_mib* together with
    *ntime* time steps.  If even a patch of *min_cell_block* cells with all
    *ntime* steps is too large, the cell chunk stays at *min_cell_block*
    and the time chunk gets shorter instead.  If the whole level fits, the
    chunk is the whole level.

    So a short *ntime* gives large patches (good for maps), a long one
    small patches with long time series, down to *min_cell_block* cells.

    Parameters
    ----------
    level:
        HEALPix level.
    ntime:
        Time steps a chunk may span, usually the steps one write job
        covers or the whole series.  ``None`` for data without time:
        the result then has no *time_dim* entry.
    dtype:
        Data type of the stored values (after packing, if any).
    target_mib:
        Wanted chunk size in MiB on disk.
    compression_ratio:
        Expected ``uncompressed / compressed`` size.  The default ``1.0``
        sizes chunks by their uncompressed size, which is predictable;
        compression then only makes them smaller.
    min_cell_block:
        Smallest cell chunk, a power of 4.  Capped at the cells of the level.
    time_dim, cell_dim:
        Dimension names used as keys of the result.

    Returns
    -------
    dict[str, int]
        Chunk size per dimension, e.g. ``{"time": 16, "cell": 262144}``.

    Raises
    ------
    ValueError
        For a negative level, ``ntime < 1``, a non-positive size or ratio,
        or a *min_cell_block* that is not a power of 4.

    Examples
    --------
    ```python
    gd.healpix_chunks(10, ntime=16)     # {'time': 16, 'cell': 262144}: 16 MiB
    gd.healpix_chunks(10, ntime=8760)   # {'time': 4096, 'cell': 1024}: time series
    gd.healpix_chunks(7, ntime=16)      # {'time': 16, 'cell': 196608}: whole level
    gd.healpix_chunks(10)               # {'cell': 4194304}: no time dimension
    ```
    """
    ncell = _ncell(level)
    if not _is_power_of_four(min_cell_block):
        raise ValueError(f"min_cell_block must be a power of 4, got {min_cell_block}")
    if ntime is not None and ntime < 1:
        raise ValueError(f"ntime must be >= 1, got {ntime}")
    budget = _budget(target_mib, compression_ratio, np.dtype(dtype).itemsize)
    steps = ntime or 1

    if ncell * steps <= budget:
        cells, time = ncell, steps
    else:
        fitting = [b for b in _cell_blocks(level) if b * steps <= budget]
        smallest = min(min_cell_block, ncell)
        if fitting and fitting[-1] >= smallest:
            cells, time = fitting[-1], steps
        else:
            cells = smallest
            time = max(1, min(steps, budget // cells))

    chunks = {cell_dim: cells}
    if ntime is not None:
        chunks = {time_dim: time, **chunks}
    return chunks


def healpix_shards(
    level: int,
    chunks: Mapping[str, int],
    *,
    ntime: int | None = None,
    dtype: npt.DTypeLike = "float32",
    target_mib: float = 256.0,
    compression_ratio: float = 1.0,
    time_dim: str = "time",
    cell_dim: str = "cell",
) -> dict[str, int]:
    """Shard sizes for one HEALPix level: whole chunks up to *target_mib*.

    Shards first take more cells, as many whole cell chunks as fit and
    divide the level evenly, up to the whole level.  Only once a shard
    holds the whole level does it also take more time chunks, up to
    *ntime* steps.  Other dimensions keep their chunk size.

    Shards need ``zarr_format=3``.

    Parameters
    ----------
    level:
        HEALPix level.
    chunks:
        Chunk sizes, e.g. from [`healpix_chunks`][grid_doctor.healpix_chunks].
    ntime:
        Time steps a shard may span; ``None`` keeps the time chunk.
    dtype:
        Data type of the stored values (after packing, if any).
    target_mib:
        Largest shard size in MiB on disk.  A shard is never smaller than
        one chunk.
    compression_ratio:
        Expected ``uncompressed / compressed`` size, as for ``healpix_chunks``.
    time_dim, cell_dim:
        Dimension names in *chunks*.

    Returns
    -------
    dict[str, int]
        Shard size per dimension, with the keys of *chunks*.

    Raises
    ------
    ValueError
        If *chunks* has no *cell_dim* or its cell chunk does not divide the
        cells of the level.

    Examples
    --------
    ```python
    chunks = gd.healpix_chunks(10, ntime=16)     # 16 MiB
    gd.healpix_shards(10, chunks, ntime=16)      # {'time': 16, 'cell': 4194304}: 256 MiB
    gd.healpix_shards(9, gd.healpix_chunks(9, ntime=16), ntime=16)
    # {'time': 16, 'cell': 3145728}: the whole level, 192 MiB
    ```
    """
    ncell = _ncell(level)
    if cell_dim not in chunks:
        raise ValueError(f"chunks have no {cell_dim!r} entry: {dict(chunks)}")
    cell_chunk = int(chunks[cell_dim])
    if cell_chunk < 1 or ncell % cell_chunk:
        raise ValueError(f"cell chunk {cell_chunk} does not divide the {ncell} cells of level {level}")
    budget = _budget(target_mib, compression_ratio, np.dtype(dtype).itemsize)
    chunk_size = math.prod(int(n) for n in chunks.values())

    nchunks = ncell // cell_chunk
    factor = max((d for d in _divisors(nchunks) if d * chunk_size <= budget), default=1)
    shards = {dim: int(n) for dim, n in chunks.items()}
    shards[cell_dim] = cell_chunk * factor

    time_chunk = shards.get(time_dim)
    if shards[cell_dim] == ncell and ntime is not None and time_chunk is not None:
        most = max(1, ntime // time_chunk)
        times = max(1, min(most, budget // (chunk_size * factor)))
        shards[time_dim] = time_chunk * times
    return shards


def chunk_pyramid(
    pyramid: Mapping[int, xr.Dataset],
    *,
    chunk_mib: float = 16.0,
    shard_mib: float | None = 256.0,
    ntime: int | None = None,
    compression_ratio: float = 1.0,
    min_cell_block: int = 4**5,
    time_dim: str = "time",
    cell_dim: str = "cell",
) -> tuple[dict[int, xr.Dataset], PyramidEncoding]:
    """Rechunk a pyramid for writing and return the matching store encoding.

    For each level, chunk and shard sizes come from
    [`healpix_chunks`][grid_doctor.healpix_chunks] and
    [`healpix_shards`][grid_doctor.healpix_shards], based on the largest
    data type of the level's variables.  Every data variable with a
    *cell_dim* gets them as ``"chunks"`` and ``"shards"`` in the encoding;
    other dimensions of those variables get chunks of 1.  The dask chunks
    of the returned levels are the shards, the unit one task writes.

    Parameters
    ----------
    pyramid:
        ``{level: Dataset}``, e.g. from
        [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid].
    chunk_mib:
        Wanted chunk size in MiB on disk.
    shard_mib:
        Largest shard size in MiB.  ``None`` writes no shards (needed for
        ``zarr_format=2``); the dask chunks are then the chunks.
    ntime:
        Time steps a chunk or shard may span.  Defaults to the length of
        *time_dim*.  For a fan-out write, use the ``split`` length along
        time: chunks then never cross the boundary of two tasks.
    compression_ratio, min_cell_block:
        As for ``healpix_chunks``.
    time_dim, cell_dim:
        Dimension names.

    Returns
    -------
    tuple[dict[int, xr.Dataset], PyramidEncoding]
        The rechunked pyramid and the encoding for
        [`save_pyramid`][grid_doctor.save_pyramid] or
        [`init_pyramid_store`][grid_doctor.init_pyramid_store].  Merge it
        with your own encoding (compressors, packing) per variable.

    Examples
    --------
    ```python
    pyramid = gd.create_healpix_pyramid(ds, max_level=10)
    pyramid, encoding = gd.chunk_pyramid(pyramid)
    gd.save_pyramid(pyramid, "s3://bucket/tas", s3, zarr_format=3, encoding=encoding)

    # fan-out: one task per 16 time steps
    pyramid, encoding = gd.chunk_pyramid(pyramid, ntime=16)
    gd.init_pyramid_store(pyramid, path, zarr_format=3, encoding=encoding, split={"time": 16})
    ```
    """
    chunked: dict[int, xr.Dataset] = {}
    encoding: dict[int, EncodingDict] = {}
    for level, dataset in pyramid.items():
        names: list[Hashable] = [name for name, var in dataset.data_vars.items() if cell_dim in var.dims]
        if not names:
            chunked[level] = dataset
            encoding[level] = {}
            continue
        dtypes = [np.dtype(dataset[name].encoding.get("dtype", dataset[name].dtype)) for name in names]
        dtype = max(dtypes, key=lambda dt: dt.itemsize)
        steps = ntime if ntime is not None else dataset.sizes.get(time_dim)
        has_time = time_dim in dataset.dims
        chunks = healpix_chunks(
            level,
            ntime=steps if has_time else None,
            dtype=dtype,
            target_mib=chunk_mib,
            compression_ratio=compression_ratio,
            min_cell_block=min_cell_block,
            time_dim=time_dim,
            cell_dim=cell_dim,
        )
        unit = dict(chunks)
        if shard_mib is not None:
            unit = healpix_shards(
                level,
                chunks,
                ntime=steps if has_time else None,
                dtype=dtype,
                target_mib=shard_mib,
                compression_ratio=compression_ratio,
                time_dim=time_dim,
                cell_dim=cell_dim,
            )
        other = {str(dim): 1 for name in names for dim in dataset[name].dims if dim not in (time_dim, cell_dim)}
        chunked[level] = dataset.chunk({**{dim: min(n, dataset.sizes[dim]) for dim, n in unit.items()}, **other})
        level_encoding: EncodingDict = {}
        for name in names:
            dims = [str(dim) for dim in dataset[name].dims]
            var_encoding: dict[str, object] = {"chunks": tuple({**chunks, **other}[dim] for dim in dims)}
            if shard_mib is not None:
                var_encoding["shards"] = tuple({**unit, **other}[dim] for dim in dims)
            level_encoding[str(name)] = var_encoding
        encoding[level] = level_encoding
    return chunked, encoding
