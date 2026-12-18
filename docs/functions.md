# Function API

Everything on the [Working with xarray](accessor.md) page is also a plain
function in the `grid_doctor` namespace, taking the dataset as its first
argument. Functions are the natural choice in scripts and workflow
engines, where a pyramid (a `{level: Dataset}` dict) or a manifest is
passed from one step to the next. Some steps exist only as functions:
binning point data, coarsening, and inspecting stores.

```python
import xarray as xr

import grid_doctor as gd
```

| Task | Functions |
|---|---|
| [Find the HEALPix level](#find-the-healpix-level) | `get_latlon_resolution`, `resolution_to_healpix_level` |
| [Regrid](#regrid-to-healpix) | `regrid_to_healpix` |
| [Build a pyramid](#build-a-pyramid) | `create_healpix_pyramid`, `coarsen_healpix` |
| [Point data](#point-data) | `bin_to_healpix`, `sparse_to_dense` |
| [Weights](#weights) | `compute_healpix_weights`, `cached_weights`, `apply_weight_file` |
| [Save](#save) | `save_pyramid`, `get_s3_options` |
| [Chunks and shards](#chunks-and-shards) | `chunk_pyramid`, `healpix_chunks`, `healpix_shards` |
| [Convert large data in parallel](#convert-large-data-in-parallel) | `init_pyramid_store`, `write_pyramid_task`, `load_manifest`, `is_task_done`, `is_current`, `check_pyramid_store` |
| [Select a region](#select-a-region) | `select_bbox`, `select_cone`, `select_cells`, `attach_cell_coords` |
| [Logging and bug reports](#logging-and-bug-reports) | `setup_logging`, `show_versions` |

## Find the HEALPix level

```python
ds = xr.open_dataset("era5_t2m.nc")         # 0.25 degree lat/lon

resolution = gd.get_latlon_resolution(ds)    # 0.25
gd.resolution_to_healpix_level(resolution)   # 8
gd.resolution_to_healpix_level(0.1)          # 9
```

## Regrid to HEALPix

```python
hpx = gd.regrid_to_healpix(ds)                       # level from the resolution
hpx = gd.regrid_to_healpix(ds, 9)                    # a level of your choice
hpx = gd.regrid_to_healpix(landuse, 9, method="nearest")
hpx = gd.regrid_to_healpix(ocean, 8, missing_policy="propagate")
```

The options are the same as for
[`ds.gd.regrid_to_healpix`](accessor.md#regrid-to-healpix).

## Build a pyramid

```python
pyramid = gd.create_healpix_pyramid(ds)              # finest level from the resolution, down to 0
pyramid = gd.create_healpix_pyramid(ds, 9, 3)        # levels 9 to 3
pyramid = gd.create_healpix_pyramid(sst, 8, valid_fraction=["sst"])
```

`coarsen_healpix` builds a coarser level from any HEALPix dataset, e.g. to
extend a pyramid you built yourself:

```python
level9 = gd.regrid_to_healpix(ds, 9)
pyramid = {9: level9}
for level in range(8, -1, -1):
    pyramid[level] = gd.coarsen_healpix(pyramid[level + 1], level)

classes = gd.coarsen_healpix(landuse9, 5, coarsen_mode="mode")
```

## Point data

Swaths, stations and trajectories, where every sample has its own
position, are binned into cells instead of regridded:

```python
swath = xr.open_dataset("sentinel3_slstr.nc")      # dims (row, column), 2-D lat/lon

hpx = gd.bin_to_healpix(swath, 11)                 # mean per cell, on the full grid
hpx = gd.bin_to_healpix(
    swath,
    11,
    agg={"radiance": "mean", "cloud_type": "mode"},
    fill_values={"cloud_type": 255},
    with_counts=True,                              # adds the number of samples per cell
)
```

Cells without samples are missing. At high levels, where a single granule
touches only a tiny part of the globe, keep only the cells that received
samples (`dense=False`) and place them on the full grid when needed:

```python
part = gd.bin_to_healpix(swath, 14, dense=False)  # a few thousand cells
full = gd.sparse_to_dense(part)                    # 12 * 4**14 cells
```

Coarser levels come from `coarsen_healpix`, as above. The
[point data recipe](recipes/point-data.md) has the details.

## Weights

```python
path = gd.compute_healpix_weights(ds, 10)                              # in Python, with ESMPy
path = gd.compute_healpix_weights(ds, 10, prefer_offline=True, nproc=64)  # ESMF_RegridWeightGen under MPI
path = gd.compute_healpix_weights("icon_grid_0015_R02B09_G.nc", 10)       # from a grid file

path = gd.cached_weights(ds, 8)                                        # reuse from the weights store
path = gd.cached_weights(ds, 8, store="/work/ab1234/weights")          # a shared store

hpx = gd.apply_weight_file(other, path)
```

`regrid_to_healpix` and `create_healpix_pyramid` call `cached_weights`
themselves, so you only need these functions to prepare weights in a
separate step. See the [weights store](api/weights.md) for where weights
are kept and how to share them.

## Save

```python
gd.save_pyramid(pyramid, "/work/ab1234/t2m")                    # one store per level: level_<n>.zarr
gd.save_pyramid(pyramid, "/work/ab1234/t2m", mode="w")          # replace existing stores
gd.save_pyramid(pyramid, "/work/ab1234/t2m.zarr", structure="multiscales")   # one store, a group per level
gd.save_pyramid({8: hpx}, "/work/ab1234/t2m")                   # a single level
```

To S3, with credentials from a JSON file holding `accessKey` and
`secretKey`:

```python
s3 = gd.get_s3_options("https://s3.example.org", "/home/user/.s3-secrets.json")
gd.save_pyramid(pyramid, "s3://bucket/t2m", s3, zarr_format=3)
```

`save_pyramid` only writes HEALPix data of the right level: lat/lon data,
or a level stored under the wrong number, is an error before anything is
written. Chunks follow the dask chunks of each level; see
[Chunks and shards](#chunks-and-shards) to choose them.

## Chunks and shards

`chunk_pyramid` picks chunk and shard sizes for every level and returns
the rechunked pyramid together with the encoding to save it with:

```python
pyramid, encoding = gd.chunk_pyramid(pyramid)
gd.save_pyramid(pyramid, "s3://bucket/t2m", s3, zarr_format=3, encoding=encoding)
```

A chunk is a patch of neighbouring cells (4, 16, 64, ... cells of one
coarser parent cell) times as many time steps as fit into about 16 MiB.
A shard bundles whole chunks up to 256 MiB, or the whole level if it is
smaller. With 16 time steps of `float32`:

| Level | Chunk (cells × steps) | Shard |
|---|---|---|
| 10 | 4⁹ × 16, 16 MiB | 4¹¹ × 16, 256 MiB |
| 9 | 4⁹ × 16, 16 MiB | whole level, 192 MiB |
| 8 | 4⁹ × 16, 16 MiB | whole level, 48 MiB |
| 7 and below | whole level | whole level |

Sizes are uncompressed, so the stored objects are smaller. Shards need
`zarr_format=3`; pass `shard_mib=None` for zarr v2. For a
[parallel conversion](#convert-large-data-in-parallel), pass the time
steps of one task as `ntime`, so no chunk spans two tasks:

```python
pyramid, encoding = gd.chunk_pyramid(pyramid, ntime=16)
manifest = gd.init_pyramid_store(pyramid, path, zarr_format=3, encoding=encoding, split={"time": 16})
```

The sizes of one level come from `healpix_chunks` and `healpix_shards`.
A long `ntime` gives long time series of small patches, down to
`min_cell_block` cells (1024 by default):

```python
gd.healpix_chunks(10, ntime=16)                          # {'time': 16, 'cell': 262144}
gd.healpix_chunks(10, ntime=8760)                        # {'time': 4096, 'cell': 1024}
gd.healpix_shards(10, gd.healpix_chunks(10, ntime=16), ntime=16)  # {'time': 16, 'cell': 4194304}
```

## Convert large data in parallel

The same two steps as
[with the accessor](accessor.md#convert-large-data-in-parallel), but you
build the pyramid yourself. The init needs the whole (lazy) pyramid; each
task builds it from its own slice of the source:

```python
ds = xr.open_mfdataset("icon/*.nc", chunks={"time": 24})
options = {"method": "conservative"}

pyramid = gd.create_healpix_pyramid(ds, 10, **options)
manifest = gd.init_pyramid_store(pyramid, "/work/ab1234/icon", split={"time": 240})
```

In each array task:

```python
import os

manifest = gd.load_manifest("/work/ab1234/icon")
task = manifest.tasks[int(os.environ["SLURM_ARRAY_TASK_ID"])]

if not gd.is_task_done(task):                      # skip tasks a previous run finished
    part = ds.isel(task.isel())                    # this task's time steps only
    gd.write_pyramid_task(gd.create_healpix_pyramid(part, 10, **options), task)
```

Afterwards:

```python
report = gd.check_pyramid_store("/work/ab1234/icon")
print(report.summary())
report.raise_if_incomplete()                       # in a final job step

gd.is_current(manifest)                            # False once the store was re-initialised
```

To continue after a time-out, initialise again with `if_exists="resume"`:
the store is kept and the finished tasks are marked done. The
[parallel writes recipe](recipes/parallel-writes.md) explains the options
and a complete Slurm setup.

## Select a region

```python
level = xr.open_zarr("s3://bucket/t2m/level_8.zarr")

alps = gd.select_bbox(level, lon=(5, 17), lat=(43, 49))
berlin = gd.select_cone(level, lon=13.41, lat=52.52, radius=0.5)
three = gd.select_cells(level, [1000, 1001, 1002])

import numpy as np

part = level16.isel(cell=slice(0, 1_000_000))
part = gd.attach_cell_coords(part, np.arange(0, 1_000_000), level=16)
```

## Logging and bug reports

grid-doctor logs through the standard `logging` module under the
`grid_doctor` logger. For a quick setup in scripts:

```python
gd.setup_logging(verbosity=1)       # INFO, like one -v
gd.setup_logging(level="DEBUG")     # an explicit level
```

For a bug report, include the output of
[`show_versions`][grid_doctor.show_versions]: the versions of grid-doctor
and its dependencies, the ESMF build and the config files in use.

```python
gd.show_versions()
```
