# Chunks and shards

How a store is chunked decides how fast it can be read. A reader always
fetches whole chunks, so chunks that are too large make small selections
slow, and chunks that are too small make a store of millions of tiny
objects, slow to list, copy and delete. Shards fix the second problem:
a shard is one object on disk that holds many chunks, and a reader can
still fetch a single chunk out of it.

grid-doctor picks both for you, per level.

## The short version

=== "xarray accessor"

    ```python
    hpx, encoding = ds.gd.regrid_to_healpix(10).gd.chunk_for_store()
    hpx.gd.save_store("s3://bucket/t2m", zarr_format=3, encoding=encoding)

    # a whole pyramid as a DataTree
    dt, encoding = dt.gd.chunk_for_store()
    dt.gd.save_store("s3://bucket/t2m", zarr_format=3, encoding=encoding)
    ```

=== "Functions"

    ```python
    pyramid = gd.create_healpix_pyramid(ds, max_level=10)
    pyramid, encoding = gd.chunk_pyramid(pyramid)
    gd.save_pyramid(pyramid, "s3://bucket/t2m", zarr_format=3, encoding=encoding)
    ```

`chunk_pyramid` (and `chunk_for_store`) return two things: the data
rechunked into the pieces that are written in one go (the shards), and
the encoding that tells zarr the chunk and shard sizes. Always pass both
on. Shards need `zarr_format=3`.

## How the sizes are chosen

A **chunk** is a patch of neighbouring cells times some time steps. The
patch is always a whole coarser cell: 4, 16, 64, ... cells, which in
nested order lie next to each other on the sphere. The patch is made as
large as fits into **16 MiB** together with the time steps; if the whole
level fits, the chunk is the whole level.

A **shard** bundles whole chunks up to **256 MiB**, or holds the whole
level if that is smaller. Only a shard that already holds the whole
level grows along time.

With 16 time steps of `float32`:

| Level | Chunk (cells × steps) | Shard |
|---|---|---|
| 10 | 4⁹ × 16, 16 MiB | 4¹¹ × 16, 256 MiB (3 shards cover the level) |
| 9 | 4⁹ × 16, 16 MiB | whole level, 192 MiB |
| 8 | 4⁹ × 16, 16 MiB | whole level, 48 MiB |
| 7 and below | whole level | whole level |

Patches grow in steps of 4, so a chunk ends up between a quarter of the
target and the target, never above it. The sizes are of the
**uncompressed** data; the objects on disk are smaller.

## Maps or time series: `ntime`

`ntime` is the number of time steps one chunk may span, and it decides
the shape of the chunks. By default it is the length of the time
dimension of your data.

```python
gd.healpix_chunks(10, ntime=1)      # {'time': 1, 'cell': 4194304}: large map patches
gd.healpix_chunks(10, ntime=16)     # {'time': 16, 'cell': 262144}
gd.healpix_chunks(10, ntime=8760)   # {'time': 4096, 'cell': 1024}: long time series
```

- Data mostly read as **maps** (one time step, a large region): use a
  small `ntime`, e.g. 1 or a day of steps.
- Data mostly read as **time series** (a few cells, many years): use a
  large `ntime`. The patch shrinks until it reaches `min_cell_block`
  cells (1024 by default); from there on the time chunk gets shorter
  instead. Lower `min_cell_block` (a power of 4) for even longer series
  per chunk:

```python
gd.healpix_chunks(10, ntime=8760, min_cell_block=64)   # {'time': 8760, 'cell': 256}
```

The same options work for the whole pyramid:

```python
pyramid, encoding = gd.chunk_pyramid(pyramid, ntime=1)
dt, encoding = dt.gd.chunk_for_store(ntime=1)
```

## Other settings

| Option | Default | Change it when |
|---|---|---|
| `chunk_mib` | 16 | readers fetch much less (smaller) or more (larger) than a chunk |
| `shard_mib` | 256 | your object store prefers other object sizes; `None` writes no shards |
| `compression_ratio` | 1.0 | you know how well your data compress and want the sizes on disk to match the targets; 3 means "the stored chunk is a third of the raw size" |
| `min_cell_block` | 1024 | time-series chunks should cover fewer (or more) cells |
| `time_dim`, `cell_dim` | `"time"`, `"cell"` | your dimensions have other names |

Variables with other dimensions as well, e.g. pressure levels, get
chunks of 1 along them. The chunk size is based on the largest data type
of the level's variables.

## zarr v2

zarr v2 has no shards. Pass `shard_mib=None`; the data are then
rechunked into the chunks themselves:

```python
pyramid, encoding = gd.chunk_pyramid(pyramid, shard_mib=None)
gd.save_pyramid(pyramid, "s3://bucket/t2m", zarr_format=2, encoding=encoding)
```

## Adding your own encoding

The returned encoding only holds `"chunks"` and `"shards"`. Add fill
values, packing or compressors per variable before saving:

```python
from zarr.codecs import BloscCodec

pyramid, encoding = gd.chunk_pyramid(pyramid)
for level in encoding:
    encoding[level]["tas"]["compressors"] = [BloscCodec(cname="zstd", clevel=5)]
gd.save_pyramid(pyramid, path, zarr_format=3, encoding=encoding)
```

## Parallel writes

For a [parallel conversion](parallel-writes.md), set `ntime` to the
number of time steps one task writes, the `split` length. Then no chunk
or shard is shared by two tasks, and the split is used as you asked:

```python
pyramid, encoding = gd.chunk_pyramid(pyramid, ntime=72)
manifest = gd.init_pyramid_store(pyramid, path, zarr_format=3, encoding=encoding, split={"time": 72})
```

`ds.gd.init_pyramid_store` builds the pyramid itself and cannot take
chunk settings yet; build the pyramid, call `chunk_pyramid` and use
`gd.init_pyramid_store` (or `dt.gd.init_store`) as above.

## Checking the result

The chunk and shard sizes are in the encoding of the stored variables:

```python
stored = xr.open_zarr("s3://bucket/t2m/level_10.zarr")
stored["tas"].encoding["chunks"]   # (16, 262144)
stored["tas"].encoding["shards"]   # (16, 4194304)
```
