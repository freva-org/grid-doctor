---
title: grid-doctor
template: home.html
hide:
  - navigation
  - toc
  - path
---

`grid-doctor` allows you to put climate and Earth-system data on a
[HEALPix](https://healpix.sourceforge.io/) grid: equal-area cells, a fixed
hierarchy of resolutions, and no crowding at the poles. It works on any
source grid (regular like ERA5 and CMIP, curvilinear and rotated like NEMO
and CORDEX, unstructured like ICON), builds multi-resolution pyramids, and
writes them to Zarr on disk or S3.

Importing grid-doctor adds a `.gd` namespace to every xarray dataset, so
most work is one method call on data you already have open. Everything
below runs lazily with dask.

## Regrid a dataset

```python
import xarray as xr

import grid_doctor as gd  # adds ds.gd to xarray

ds = xr.open_dataset("era5_t2m.nc")        # 0.25 degree lat/lon
ds.gd.get_healpix_level()                  # 8: the level matching 0.25 degrees

hpx = ds.gd.regrid_to_healpix()            # conservative remapping to level 8
hpx.sizes                                  # {'time': 744, 'cell': 786432}
```

The remapping weights are computed on the first call and kept in a
[weights store](api/weights.md), so the next file on the same grid is
regridded without computing them again.

## Build a pyramid and save it

```python
pyramid = ds.gd.create_healpix_pyramid()   # {8: ..., 7: ..., ..., 0: ...}
gd.save_pyramid(pyramid, "s3://bucket/era5-t2m", mode="w")
```

Level 8 is regridded from the source; every coarser level is coarsened
from the one above it. The result is one Zarr store per level,
`level_8.zarr` down to `level_0.zarr`. A single level is saved the same
way:

```python
hpx.gd.save_store("/work/ab1234/era5-t2m")  # writes level_8.zarr
```

Chunks follow the dask chunks of the data. To get chunks that suit the
store, about 16 MiB of neighbouring cells bundled into shards of up to
256 MiB, let grid-doctor choose them:

```python
pyramid, encoding = gd.chunk_pyramid(pyramid)
gd.save_pyramid(pyramid, "s3://bucket/era5-t2m", mode="w", zarr_format=3, encoding=encoding)
```

[Chunks and shards](recipes/chunking.md) explains the choice and how to
tune it for maps or time series.

The pyramid can also go into a single store, with a group per level, that
opens as an `xarray.DataTree`:

```python
gd.save_pyramid(pyramid, "s3://bucket/era5-t2m.zarr", structure="multiscales")

dt = xr.open_datatree("s3://bucket/era5-t2m.zarr", engine="zarr")
dt["level_5"]
```

## Select a region

```python
level = xr.open_zarr("s3://bucket/era5-t2m/level_8.zarr")

alps = level.gd.select_bbox(lon=(5, 17), lat=(43, 49))
berlin = level.gd.select_cone(lon=13.4, lat=52.5, radius=0.5)

alps["t2m"].mean("cell").plot()            # area mean: all cells have the same area
```

Only the selected cells are read, and each comes with its longitude and
latitude.

## Convert large data on an HPC system

```python
ds = xr.open_mfdataset("icon/*.nc", chunks={"time": 24})

manifest = ds.gd.init_pyramid_store("/work/ab1234/icon", max_level=10, split={"time": 240})

# in Slurm array task i:
ds.gd.write_pyramid_task(manifest.tasks[i], max_level=10)
```

`init_pyramid_store` creates the empty stores and splits the work; every
array task then reads, regrids and writes only its own time steps.

## Where to go next

- [Working with xarray](accessor.md): everything `ds.gd` and `dt.gd` can
  do, with examples.
- [Function API](functions.md): the same tasks as plain functions, for
  scripts and pipelines.
- [Setup](setup.md): installation, ESMF, configuration, S3 and
  logging.
- [Recipes](recipes/index.md): worked examples for each kind of source
  data.
- [API reference](api/index.md): every function, class and option.
