# What's new

Changes that users of grid-doctor notice, newest release first. A pull
request that changes behaviour adds a line to the section of the coming
release at the top; that section says `(unreleased)` until the release
dates it. Release candidates (`vX.Y.ZrcN`) share the section of their
release.

## v2612.0.1 (unreleased)

### Fixes

- The cells inferred for a regular latitude/longitude grid without bounds
  end at the poles. When the outermost row was less than half a grid step
  from a pole (ERA5 has its rows on the poles), the polar cells reached
  past it and folded over it: ESMF computed conservative weights on that
  geometry and YAC refused the mesh. Weights cached for such grids are
  recomputed automatically: see the next entry.

### Weights

- The source digest of a grid now includes the version of the mesh builder
  for its type ([`MESH_POLICY`][grid_doctor.weights.MESH_POLICY]), so a
  change in how grid-doctor builds the cells of a grid type makes weights
  cached from the old cells stop matching, and they are recomputed. Regular
  latitude/longitude grids are at version 2 (the clip above), so their
  digest, and the name of their weight files, changes once. grid-doctor
  always builds the cells of a regular grid itself, even when it has
  `lat_bnds`, so this recomputes the weights of every regular grid once,
  including grids whose cells did not change; regular weights are cheap to
  compute. Curvilinear and unstructured grids keep their digest, and old
  curvilinear weight files are still found. (#150)
- The mesh builder, and so the digest, follow the source kind: an explicit
  `source_kind` is used to build the mesh, and `"auto"` classifies a grid by
  its latitude and longitude coordinates. One-dimensional coordinates on two
  dimensions are a regular grid, and on one shared dimension an unstructured
  grid, whose cell dimension is the one they share. Two-dimensional
  coordinates are curvilinear unless an unstructured marker is on their own
  dimensions. So an unrelated variable or a missing `CDI_grid_type`
  attribute no longer changes the kind. An explicit `source_kind` the
  coordinates do not describe raises a `ValueError` (`"regular"` needs 1-D
  coordinates on two dimensions, `"curvilinear"` 2-D coordinates), and an
  explicit kind that builds another mesh than `"auto"` would gets its own
  digest. A `SourceDescription` built with `kind="auto"` is classified. Weight files record the builder, its policy
  version and the unsalted geometry digest (`grid_doctor_mesh_builder`,
  `grid_doctor_mesh_policy_version`, `grid_doctor_source_geometry_hash`). (#150)

## v2612.0.0 (2026-12-07)

First public release, under the BSD 3-Clause License.

### Remapping

- [`regrid_to_healpix`][grid_doctor.regrid_to_healpix] puts regular,
  curvilinear, rotated and unstructured grids (ERA5, CMIP, CORDEX, NEMO,
  ICON) on a HEALPix grid with ESMF weights, conservative or nearest
  neighbour, on a sphere or the WGS84 ellipsoid.
- Missing values are renormalised over the valid part of each cell, or
  propagated with `missing_policy="propagate"`.
- Weights are computed once and kept in a [weights store](api/weights.md);
  [`cached_weights`][grid_doctor.cached_weights] and
  [`apply_weight_file`][grid_doctor.apply_weight_file] reuse them for
  every file on the same grid. ESMF and CDO weight files work too.
- [`bin_to_healpix`][grid_doctor.bin_to_healpix] bins point data such as
  stations, swaths and trajectories into HEALPix cells.

### Pyramids and stores

- [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid] builds
  every level from the finest by coarsening nested cells, with
  `coarsen_mode` and `valid_fraction` for masked fields.
- [`save_pyramid`][grid_doctor.save_pyramid] writes a pyramid to Zarr on
  disk or S3, as one store per level or as a single multiscales store that
  `xr.open_datatree` opens.
- [`init_pyramid_store`][grid_doctor.init_pyramid_store] and
  [`write_pyramid_task`][grid_doctor.write_pyramid_task] split large
  conversions into independent tasks for Slurm array jobs or
  [reflow](https://reflow-hpc.org); a manifest tracks them, workers
  refuse data built from other sources or settings, and
  [`check_pyramid_store`][grid_doctor.check_pyramid_store] reports what is
  missing.
- Stores carry the CF-1.13 `healpix` grid mapping (`indexing_scheme`,
  `refinement_level`, `healpix_index`) and record how each level was made.

### Working with the data

- Importing grid-doctor adds `ds.gd` and `dt.gd` to xarray datasets and
  datatrees; see [Working with xarray](accessor.md).
- [`select_bbox`][grid_doctor.select_bbox],
  [`select_cone`][grid_doctor.select_cone] and
  [`select_cells`][grid_doctor.select_cells] cut regions out of HEALPix
  data, at any level.
- Settings such as the weights store and the default ellipsoid live in a
  [config file](api/config.md) per environment and per user.
- [`show_versions`][grid_doctor.show_versions] prints the versions of
  grid-doctor, its dependencies and ESMF for bug reports.
