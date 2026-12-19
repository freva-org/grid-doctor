# Weights store

Remapping weights depend only on the source grid, the HEALPix target and
the method, so grid-doctor computes them once and reuses them. Every
weight file has one name, derived from what it describes, and lives in a
**weights store**: a local (POSIX) directory. Callers only choose the
store's root; everything below it is grid-doctor's layout.

## Getting weights

[`cached_weights`][grid_doctor.cached_weights] is the usual entry point.
It returns a local weight file, looking it up in this order:

1. the store,
2. the local cache (weights computed while the store was read-only),
3. otherwise the weights are computed into the store, or into the local
   cache when the store is read-only.

```python
import grid_doctor as gd

weights_file = gd.cached_weights(ds, level=9)                    # default store
weights_file = gd.cached_weights(ds, level=9, store="/work/ab1234/weights")
pyramid = gd.create_healpix_pyramid(ds, max_level=9, weights_path=weights_file)
```

[`regrid_to_healpix`][grid_doctor.regrid_to_healpix] and
[`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid] use the
default store when no `weights_path` is given, so this is enough to
compute the weights once and reuse them afterwards:

```python
hp_ds = gd.regrid_to_healpix(ds)  # level derived from the grid resolution
```

### Lookup within one Earth model

The store keeps spherical and WGS84 weights in separate directories.
`ellipsoid="WGS84"` selects the WGS84 directory; otherwise the configured
Earth model applies (a sphere by default).

The default store is the `GRID_DOCTOR_WEIGHTS_STORE` environment
variable, or `$XDG_CACHE_HOME/grid-doctor/weights` (`~/.cache/grid-doctor/weights`) when it is unset. To compute into an
explicit file instead, use
[`compute_healpix_weights(weights_path=...)`][grid_doctor.compute_healpix_weights].

Only three parameters determine which weight file is used: the source grid, the HEALPix
level, and the method.
The same grid is recognised whatever its conventions: coordinates in
radians or degrees, longitudes in `0..360` or `[-180, 180)` and differing
variable names all lead to the same weight file.

Options such as `ignore_unmapped`, `large_file`,
`nproc` or `prefer_offline` change how weights are computed, not the
weights themselves. With `ignore_unmapped=False`, a file found in the store
is still checked: the call fails if the regridding would leave HEALPix cells unmapped.

### Nested and ring order

Weight files are always stored nested; their order is recorded in the
`grid_doctor_order` attribute. Ring and nested weights differ only in how
the HEALPix cells are numbered, so ring order is chosen when the weights
are applied, and one file serves both use cases:

```python
ds_ring = gd.apply_weight_file(ds, weights_file, indexing_scheme="ring")
pyramid = gd.create_healpix_pyramid(ds, max_level=9, weights_path=weights_file, indexing_scheme="ring")
```

Renumbering the target rows uses the same weights for either order at
each level (see [`nested_to_ring`][grid_doctor.weights.nested_to_ring]).
For a ring pyramid, `weights_path` supplies the finest level. Each coarser
level looks up its own weights in the default store and computes them on a
cache miss using the finest file's ellipsoid and recorded method. For an
external file without a recorded method, pass the matching `method=`.

A raw NetCDF weight file for a HEALPix target can
declare the target size through `n_b` or `dst_grid_size`. Files without
`grid_doctor_order` are assumed to use nested order. If a file records
neither a size nor a level, pass `level=` to `regrid_to_healpix` or
`max_level=` to `create_healpix_pyramid`. This retains unmapped cells at
the end of a regional weight matrix. Pass `ignore_unmapped=False` to
require a contributing source cell for every target cell when applying the file.

## Sharing weights

Several users or jobs can share weights in the same directory, e.g.
`GRID_DOCTOR_WEIGHTS_STORE=/work/ab1234/weights`. Files are written
atomically, so readers never see a partial file. A directory you cannot
write to is used read-only: missing weights are computed into your local
cache instead.

Only local directories and in-memory filesystems (`memory://`, for tests)
are supported for now.

`grid-doctor` does not manage permissions: directories and weight files are
created as the user's umask, or the directory's default ACL, allows. A
store shared between users needs a default ACL on its root, set once by
whoever administers it, e.g. for the group `ab1234`:

```bash
setfacl -m g:ab1234:rwx -d -m g:ab1234:rwx /work/ab1234/weights
```

Every directory and file created below the root then inherits it,
whatever each user's umask. A `PermissionError` on a shared store
therefore points at the store's setup, not at grid-doctor.

## Layout

Weight files are stored under Hive-style directories, followed by the
digest of the source grid:

```
<root>/version=1/grid=healpix/ellipsoid=sphere/level=9/method=conservative/<digest>.nc
<root>/version=1/grid=healpix/ellipsoid=wgs84/level=9/method=conservative/<digest>.nc
<root>/version=2/grid=healpix/ellipsoid=sphere/level=9/method=nearest/<digest>.nc
```

Version 2 nearest weights use the published HEALPix cell centres. Older
nearest weights may select a different source cell. Cached lookups compute
new nearest weights automatically. For explicit files, regenerate them with
`compute_healpix_weights(ds, level, method="nearest", weights_path=path)`.

Tools such as pyarrow, DuckDB or Polars read the directory names as
columns. One grid has the same digest at every level and method, so
[`WeightsStore.find`][grid_doctor.weights.WeightsStore.find] lists all
targets of a grid, or all grids of a target:

```python
from grid_doctor.weights import WeightsStore

store = WeightsStore("/work/ab1234/weights")
store.find(level=9, method="conservative")
```

Each file also records its identity (source digest, level, indexing
scheme, ellipsoid, method, grid-doctor and layout version), the ESMF
version and the number of unmapped HEALPix cells as global attributes,
so a store can be checked from the files alone.

## Source digest

The file name is the SHA-256 digest of the source grid's geometry, salted
for some grid types (see [Mesh policy](#mesh-policy)). It depends only on
the cells and their order, so other tools can compute the same digest and
share weight files with grid-doctor:

1. **Coordinates.** Take the cell-centre latitude and longitude and, if
   present, the cell-vertex latitude and longitude, in degrees. Align
   curvilinear centres on `(y, x)` when their dimension names identify the
   axes. For unnamed axes use the latitude coordinate's dimension order.
   Put those same horizontal dimensions first on curvilinear bounds,
   retaining the vertex order within each cell.
2. **Quantise.** Round every value to integer micro-degrees,
   `round(value * 1_000_000)` (round half to even). Wrap longitudes into
   `[-180_000_000, 180_000_000)`, so `180` and `-180` are equal. Missing
   vertices (NaN) become `-2**63`.
3. **Dimensions.** Number the dimensions by first appearance, in the
   order of step 4. A regular grid has `lat` on `(0,)` and `lon` on
   `(1,)`. An unstructured grid has both on `(0,)`, and its vertices on
   `(0, 1)`.
4. **Hash.** For centre latitude, centre longitude, vertex latitude and
   vertex longitude in that order, add `dims=<dims>;shape=<shape>;` (Python tuple notation,
   e.g. `dims=(0, 1);shape=(2, 2);`), followed by the integers as
   little-endian 64-bit values in C (row-major) order.

Variable names, dtypes, units (radians are converted first) and the
longitude convention do not change the digest. Cell order does, because
it defines the columns of the weight matrix. Vertex coordinates are hashed
instead of a node/connectivity list (`face_nodes`): they describe the same
cells and need no shared node numbering between tools.

### Mesh policy

The cells of a regular grid, and of a curvilinear grid without bounds, are
built by grid-doctor (a regular grid's even when it has `lat_bnds`), so their
shape can change between releases even when the coordinates do not, as when
the inferred latitude bounds of regular grids were clipped to the poles
(#149). Weights computed from the old cells must then not be reused. Each
mesh builder (`regular`, `curvilinear`, `unstructured`) therefore has a
version in [`MESH_POLICY`][grid_doctor.weights.MESH_POLICY]. At version 1 the
source digest is the geometry digest above. Above 1 it is

```text
sha256(f"{geometry_digest};mesh={builder}:{version}")
```

as a hex string, so bumping a builder renames, and so recomputes, the weight
files of every grid of that type. The builder is the source kind (see
[`describe_source`][grid_doctor.weights.describe_source]); a weight file
records it, its version and the unsalted digest in its `grid_doctor_mesh_builder`,
`grid_doctor_mesh_policy_version` and `grid_doctor_source_geometry_hash` attributes. Regular grids are at version 2;
curvilinear and unstructured grids at 1. A test records the mesh each
builder makes for a fixed grid and fails when it changes without a bump.

Older grid-doctor curvilinear files may record the wrong source dimension
order. When applying one, supply the original coordinates in the dataset or
via `grid=` so grid-doctor can verify their order against the stored digest.
With a geometry-free dataset, pass `source_dims=` to
[`apply_weight_file`][grid_doctor.apply_weight_file] in the original
latitude coordinate's array order.

## API

::: grid_doctor.cached_weights

::: grid_doctor.weights.WeightsStore

::: grid_doctor.weights.WeightsDescription

::: grid_doctor.weights.describe_source

::: grid_doctor.weights.SourceDescription

::: grid_doctor.weights.MESH_POLICY

::: grid_doctor.weights.WeightsRef

::: grid_doctor.weights.nested_to_ring

::: grid_doctor.weights.ring_to_nested

::: grid_doctor.weights.local_weights_dir

::: grid_doctor.weights.check_coverage
