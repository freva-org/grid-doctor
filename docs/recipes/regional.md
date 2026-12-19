# Regional grids (CORDEX)

This recipe converts regional model output to a HEALPix pyramid, with
CORDEX rotated-pole domains as the canonical case, and shows how to
access the result.  The output is a standard **dense global** store
that is simply NaN outside the domain; with aligned chunks and NaN fill,
storage and reads stay proportional to the domain, not the globe.

Nothing here needs special machinery.  Rotated-pole grids are detected
automatically (`rlat`/`rlon` come first among grid-doctor's dimension
candidates, and the 2-D `lat(rlat, rlon)` coordinates classify the grid
as curvilinear).  Conservative remapping to a global HEALPix mesh leaves
every cell without domain overlap unmapped, that is NaN.

## Creation

=== "xarray accessor"

    ```python
    import numpy as np
    import xarray as xr

    import grid_doctor as gd

    ds = xr.open_mfdataset("CORDEX/EUR-11/.../tas_*.nc")

    # EUR-11: 0.11 deg -> level 9 (~0.115 deg cell spacing)
    level = ds.gd.get_healpix_level()

    tas = ds[["tas"]]
    weights = gd.cached_weights(tas, level, method="conservative", grid=ds)
    hpx = tas.gd.apply_weight_file(weights, grid=ds)
    ```

=== "Functions"

    ```python
    import numpy as np
    import xarray as xr

    import grid_doctor as gd

    ds = xr.open_mfdataset("CORDEX/EUR-11/.../tas_*.nc")

    # EUR-11: 0.11 deg -> level 9 (~0.115 deg cell spacing)
    level = gd.resolution_to_healpix_level(gd.get_latlon_resolution(ds))

    tas = ds[["tas"]]
    weights = gd.cached_weights(tas, level, method="conservative", grid=ds)
    hpx = gd.apply_weight_file(tas, weights, grid=ds)
    ```

The full dataset supplies the grid geometry, including any CF bounds.
Selecting `tas` keeps those bounds out of the remapped data variables.

### Domain-edge cells: mask by coverage

Conservative weights are normalised by the **full** destination-cell
area, so a HEALPix cell only partly inside the domain receives weights
summing to its coverage fraction.  The default
`missing_policy="renormalize"` gives the mean over the valid part of
the cell. A cell 5% inside EUR-11 can therefore carry a temperature
based on just that 5%. With `"propagate"`, a fully observed source
field contributes its mean over the covered area multiplied by the
coverage fraction. An overlapping NaN source value makes that result NaN.

The weight application has no coverage threshold yet, so mask by
coverage explicitly. Remapping a field of ones with the same conservative
weights and `missing_policy="propagate"` gives the sum of those weights,
which is the covered fraction of each destination cell.

```python
ones = xr.ones_like(ds["tas"].isel(time=0, drop=True)).to_dataset(name="coverage_fraction")
coverage = gd.apply_weight_file(ones, weights, grid=ds, missing_policy="propagate")["coverage_fraction"]

hpx["tas"] = hpx["tas"].where(coverage >= 0.5)
hpx["coverage_fraction"] = coverage.fillna(0.0).astype("float32")
```

This keeps temperatures only where the domain covers at least half the
cell. Applying the mask to the temperature variable preserves the scalar
grid mapping and any coordinates independent of `cell`. The stored
geometric fraction lets readers apply a stricter cutoff. Choose a lower
cutoff before writing if those boundary values are needed.

### Categorical variables: the mask is mandatory

For categorical fields, `method="nearest"` uses ESMF's nearest
source-to-destination method, which assigns **every** global cell its
nearest source value: a EUR-11 land-use field would paint European
classes over the Pacific. Use the conservative coverage mask from above
if the categorical field uses the same source geometry and target grid.
For a different source grid, compute conservative coverage for that grid.

```python
classes = ds_categorical[["landuse"]]
landuse = gd.regrid_to_healpix(classes, level, method="nearest", grid=ds_categorical)
landuse["landuse"] = landuse["landuse"].where(coverage >= 0.5)
```

### Pyramid, storage, and upload

Coarsen each level directly from the masked finest level. The coarse
`tas_valid_fraction` counts the fraction of finest cells with a valid
temperature. The coarse `coverage_fraction` averages the geometric
coverage over **all** finest cells, including zeros outside the domain.

```python
pyramid = {level: hpx}
for lvl in range(level - 1, -1, -1):
    pyramid[lvl] = gd.coarsen_healpix(hpx, lvl, valid_fraction={"tas": True})

bounds = {
    "geospatial_lat_min": float(ds["lat"].min()),
    "geospatial_lat_max": float(ds["lat"].max()),
    "geospatial_lon_min": float(ds["lon"].min()),
    "geospatial_lon_max": float(ds["lon"].max()),
}
for data in pyramid.values():
    data.attrs.update(bounds)

# Small map chunks (16 KiB, 4**6 cells) so chunks outside the domain are
# never written; zarr v2 has no shards.
pyramid, encoding = gd.chunk_pyramid(pyramid, ntime=1, chunk_mib=1 / 64, shard_mib=None)
for lvl, data in pyramid.items():
    for name in data.data_vars:
        fill = 0.0 if name in ("coverage_fraction", "tas_valid_fraction") else np.nan
        encoding[lvl].setdefault(name, {})["_FillValue"] = fill

gd.save_pyramid(
    pyramid,
    "s3://my-bucket/cordex-eur11-tas.zarr",
    encoding=encoding,
    s3_options=gd.get_s3_options("https://s3.example.org", "~/.s3-credentials.json"),
)
```

Two encoding choices make the mostly-NaN globe cheap:

- **Small, compact chunks.** `chunk_pyramid` makes every chunk a
  `4**k`-cell patch, one level-`(L-k)` parent cell, so it is spatially
  compact. With `ntime=1` and a small `chunk_mib` (4096 cells per time
  step) most chunks lie fully inside or outside the domain.
  `tas(time, cell)` gets a time chunk as well, while
  `coverage_fraction(cell)` has only a spatial chunk. See
  [Chunks and shards](chunking.md).
- **Matching fill values.** NaN for temperature and zero for fractions
  let Zarr omit chunks outside the domain. By default xarray decodes
  stored fill values as missing, so read the fractions with `.fillna(0)`.

The bounding-box attributes on each level let viewers zoom to the domain
instead of opening on an empty globe.

## Access

Regional stores at typical CORDEX levels (≤ 10) are ordinary HEALPix
datasets: the coordinates are stored, viewers render them, and any
HEALPix-aware tool works unchanged.  NaN outside the domain is the
expected state, not an error.

Even at the finest level, a retained boundary cell can be only partly
covered. For a field such as `tas` with complete observations inside
the source domain, weight by its covered area to get the mean over the
retained footprint:

```python
import xarray as xr

ds9 = xr.open_zarr("s3://my-bucket/cordex-eur11-tas.zarr/level_9.zarr", chunks=None)
footprint = ds9["coverage_fraction"].fillna(0)
domain_mean = ds9["tas"].weighted(footprint).mean("cell")
```

For missing observations *within* the footprint, remap a per-time
validity indicator (`tas.notnull().astype("float32")`) using the same
conservative weights and `missing_policy="propagate"` to obtain the
observed-area weights.

The coarse temperatures above average valid finest-cell values equally.
Weight their means by `tas_valid_fraction` to count the valid finest
cells represented by the surviving parents:

```python
ds5 = xr.open_zarr("s3://my-bucket/cordex-eur11-tas.zarr/level_5.zarr", chunks=None)
mean_over_represented_cells = ds5["tas"].weighted(ds5["tas_valid_fraction"].fillna(0)).mean("cell")
```

This counts a partly covered, valid finest cell as one. The default 50%
coarsening threshold also omits parents with too few valid finest cells.
To preserve the footprint-weighted mean at every level, coarsen the
weighted numerator and its coverage separately and divide at each level.
See [Coarsening and averaging masked fields](averaging.md).

Sub-domains are extracted with the same selectors as everything else,
which read only the chunks the box touches:

```python
import grid_doctor as gd

alps = ds9.gd.select_bbox(lon=(5.0, 16.0), lat=(43.0, 48.5))
alps["tas"].weighted(alps["coverage_fraction"].fillna(0)).mean("cell")
```

When both datasets share the same HEALPix level, index ordering, and
Earth model, comparing the CORDEX domain against a global dataset needs
no interpolation: select the same cells from both.

```python
era5 = xr.open_zarr("s3://my-bucket/era5.zarr/level_9.zarr", chunks=None)
era5_alps = era5.gd.select_cells(alps["cell"].values)
bias = alps["tas"] - era5_alps["t2m"]                # cell by cell, exact
```

For evaluation workflows this is the payoff of one shared indexing
geometry: differences between model and reanalysis are positional
subtractions, never regridding.
