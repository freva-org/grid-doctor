# Working with xarray

`import grid_doctor` registers two accessors: `ds.gd` on every
`xarray.Dataset` and `dt.gd` on every `xarray.DataTree`. Each method calls
the grid-doctor function of the same name with the dataset as its first
argument and returns the result; the [Function API](functions.md) page
shows the same tasks as plain function calls.

```python
import xarray as xr

import grid_doctor as gd  # registers ds.gd and dt.gd
```

| Task | Methods |
|---|---|
| [Find the HEALPix level](#find-the-healpix-level) | `get_healpix_level`, `get_latlon_resolution` |
| [Regrid](#regrid-to-healpix) | `regrid_to_healpix` |
| [Build a pyramid](#build-a-pyramid) | `create_healpix_pyramid` |
| [Precompute and reuse weights](#precompute-and-reuse-weights) | `compute_healpix_weights`, `apply_weight_file` |
| [Save](#save) | `chunk_for_store`, `save_store` |
| [Convert large data in parallel](#convert-large-data-in-parallel) | `init_pyramid_store`, `write_pyramid_task` |
| [Select a region](#select-a-region) | `select_bbox`, `select_cone`, `select_cells`, `attach_cell_coords` |
| [Pyramids as DataTrees](#pyramids-as-datatrees) | `dt.gd.chunk_for_store`, `dt.gd.save_store`, `dt.gd.init_store`, `dt.gd.write_store_task` |

## Find the HEALPix level

```python
ds = xr.open_dataset("era5_t2m.nc")    # 0.25 degree lat/lon

ds.gd.get_latlon_resolution()           # 0.25
ds.gd.get_healpix_level()               # 8
```

`get_healpix_level` gives the level whose cells match the resolution of
the source grid; that is the level `regrid_to_healpix` and
`create_healpix_pyramid` pick when you pass none. On data that is
already HEALPix it returns the level recorded in its metadata:

```python
hpx = ds.gd.regrid_to_healpix(6)
hpx.gd.get_healpix_level()              # 6
```

For reference: 1° is level 6, 0.25° level 8, 0.1° level 9, and each level
up halves the cell size.

## Regrid to HEALPix

```python
hpx = ds.gd.regrid_to_healpix()         # level from the resolution, conservative
hpx = ds.gd.regrid_to_healpix(9)        # a level of your choice
```

The grid type (regular, curvilinear, unstructured) is detected from the
dataset. The result has a `cell` dimension in place of the horizontal
dimensions, the CF `healpix` grid mapping in `crs`, and `latitude` and
`longitude` of the cell centres.

Use nearest-neighbour remapping for categorical fields, where averaging
makes no sense:

```python
landuse = xr.open_dataset("landuse.nc").gd.regrid_to_healpix(9, method="nearest")
```

Missing values (e.g. land in an ocean field) are left out of the average
by default, and the result is renormalised over the valid part of each
cell. To let any missing source value make the target cell missing:

```python
sst = ocean.gd.regrid_to_healpix(8, missing_policy="propagate")
```

Ring instead of nested cell order, and source coordinates in radians:

```python
hpx = ds.gd.regrid_to_healpix(8, indexing_scheme="ring")
hpx = icon.gd.regrid_to_healpix(10, source_units="rad")   # usually detected
```

## Build a pyramid

```python
pyramid = ds.gd.create_healpix_pyramid()          # finest level from the resolution, down to 0
pyramid = ds.gd.create_healpix_pyramid(9, 3)      # levels 9 to 3 only
sorted(pyramid)                                    # [3, 4, 5, 6, 7, 8, 9]
```

The finest level is regridded from the source, every coarser one is
coarsened from the level above. By default (`coarsen_mode="auto"`) that
follows the remapping method: with conservative remapping the four child
cells are averaged, with nearest-neighbour remapping the most common
value wins. Set it yourself for mixed cases:

```python
classes = landuse.gd.create_healpix_pyramid(9, method="nearest")    # most common class
mean_class = landuse.gd.create_healpix_pyramid(9, method="nearest", coarsen_mode="mean")
```

For fields with missing values, a coarse cell is valid when at least half
of its child cells are (`min_valid_fraction=0.5`), and the valid fraction
can be stored next to the field, so area means stay unbiased:

```python
pyramid = sst.gd.create_healpix_pyramid(8, valid_fraction=["sst"], min_valid_fraction=0.25)
pyramid[3]["sst_valid_fraction"]                  # 0..1 per cell
```

All [regridding options](#regrid-to-healpix) are accepted as well, e.g.
`method="nearest"`.

## Precompute and reuse weights

Weights are computed on the first regrid and reused afterwards from the
[weights store](api/weights.md), so you rarely need these two methods.
They help when the weights should be computed in a separate step, e.g. on
many cores for a fine source grid:

```python
path = ds.gd.compute_healpix_weights(10, prefer_offline=True, nproc=64)
```

`prefer_offline=True` runs ESMF's `ESMF_RegridWeightGen` under MPI instead
of in Python. Apply an existing weight file to any dataset on the same
source grid:

```python
hpx = other.gd.apply_weight_file(path)
hpx = other.gd.apply_weight_file("weights/icon_r2b9_l10_conservative.nc", missing_policy="propagate")
```

## Save

`save_store` writes HEALPix data as the pyramid level it is:

```python
hpx = ds.gd.regrid_to_healpix(8)

hpx.gd.save_store("/work/ab1234/t2m")                        # /work/ab1234/t2m/level_8.zarr
hpx.gd.save_store("/work/ab1234/t2m", mode="w")              # replace an existing store
hpx.gd.save_store("/work/ab1234/t2m", zarr_format=3)
hpx.gd.save_store(
    "s3://bucket/t2m",
    s3_options=gd.get_s3_options("https://s3.example.org", "/home/user/.s3-secrets.json"),
)
```

`chunk_for_store` groups neighbouring cells into chunks of about 16 MiB
and those into shards of up to 256 MiB (see
[Chunks and shards](functions.md#chunks-and-shards)), and returns the
encoding that goes with them:

```python
hpx, encoding = ds.gd.regrid_to_healpix(10).gd.chunk_for_store()
hpx.gd.save_store("/work/ab1234/t2m", zarr_format=3, encoding=encoding)
```

Both need data with HEALPix metadata, as written by `regrid_to_healpix`;
regrid source data first. A whole pyramid is saved with
[`gd.save_pyramid`](functions.md#save), or through a
[DataTree](#pyramids-as-datatrees).

## Convert large data in parallel

For data too large for one job, split the conversion into tasks: one call
creates the empty stores and plans the work, then each task, e.g. one
Slurm array-job element, regrids and writes only its own part.

```python
ds = xr.open_mfdataset("icon/*.nc", chunks={"time": 24})
options = {"max_level": 10, "method": "conservative"}

manifest = ds.gd.init_pyramid_store("/work/ab1234/icon", split={"time": 240}, **options)
len(manifest.tasks)                                # e.g. 37
```

In each array task:

```python
import os

ds = xr.open_mfdataset("icon/*.nc", chunks={"time": 24})
manifest = gd.load_manifest("/work/ab1234/icon")
task = manifest.tasks[int(os.environ["SLURM_ARRAY_TASK_ID"])]

ds.gd.write_pyramid_task(task, **options)          # same options as for the init
```

When all tasks have run, check the result:

```python
report = gd.check_pyramid_store("/work/ab1234/icon")
report.complete                                    # True
```

Pass the same pyramid options to every `write_pyramid_task` as to
`init_pyramid_store`: the tasks must build the pyramid the store was
planned for. Every task opens the source again, so for many input files
it pays to open them once and keep a virtual reference (e.g. with
VirtualiZarr or kerchunk) that later opens read cheaply.
`init_pyramid_store` also takes the store options of
[`init_pyramid_store`](api/parallel.md), e.g. `if_exists="resume"` to
continue after a time-out. The [parallel writes recipe](recipes/parallel-writes.md)
has a complete Slurm example.

## Select a region

```python
level = xr.open_zarr("s3://bucket/t2m/level_8.zarr")

alps = level.gd.select_bbox(lon=(5, 17), lat=(43, 49))
berlin = level.gd.select_cone(lon=13.41, lat=52.52, radius=0.5)   # radius in degrees
three = level.gd.select_cells([1000, 1001, 1002])
```

Each returns a small, loaded dataset of only those cells: `cell` holds
their global HEALPix indices, with `latitude` and `longitude`. Only the
chunks the region touches are read. Pass `load=False` to keep it lazy.

The selections cover the region, so cells on its edge are included. To
cut it exactly:

```python
inside = (alps.longitude >= 5) & (alps.longitude <= 17) & (alps.latitude >= 43) & (alps.latitude <= 49)
alps = alps.isel(cell=inside.values.nonzero()[0])
```

The same cells from another dataset on the same level:

```python
alps_precip = precip_level.gd.select_cells(alps.cell.values)
```

Fine levels are stored without coordinate arrays (they would take
hundreds of gigabytes); the select methods compute them for the cells
they return. For cells you take out yourself, `attach_cell_coords` adds
them:

```python
import numpy as np

part = level16.isel(cell=slice(0, 1_000_000))
part = part.gd.attach_cell_coords(np.arange(0, 1_000_000), level=16)
```

## Pyramids as DataTrees

A pyramid is a dict, `{level: Dataset}`. Put it into an `xarray.DataTree`,
with one `level_<n>` group per level, to work on all levels at once and to
save it with `dt.gd`:

```python
pyramid = ds.gd.create_healpix_pyramid()
dt = xr.DataTree.from_dict({f"level_{n}": level for n, level in pyramid.items()})

dt = dt.sel(time="2020")                                            # every level at once

dt.gd.save_store("s3://bucket/t2m.zarr", structure="multiscales")  # one store, a group per level
dt.gd.save_store("/work/ab1234/t2m")                                # or one store per level
```

`dt.gd.chunk_for_store` chunks and shards every level at once:

```python
dt, encoding = dt.gd.chunk_for_store()
dt.gd.save_store("/work/ab1234/t2m", zarr_format=3, encoding=encoding)
```

A store written with `structure="multiscales"` opens as the same tree:

```python
dt = xr.open_datatree("s3://bucket/t2m.zarr", engine="zarr")
dt["level_5"]
```

The parallel conversion works on trees too:

```python
manifest = dt.gd.init_store("/work/ab1234/t2m", split={"time": 240})
for task in manifest.tasks:                        # or one array task each
    dt.gd.write_store_task(task)
```
