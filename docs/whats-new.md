# What's new

Changes that users of grid-doctor notice, newest release first. A pull
request that changes behaviour adds a line to the section of the coming
release at the top; that section says `(unreleased)` until the release
dates it. Release candidates (`vX.Y.ZrcN`) share the section of their
release.

## v2612.1.0 (unreleased)

### Pyramids and stores

- `init_pyramid_store` and `save_pyramid` take `level_name`, the name
  of each level store as a format string: `"level_{level}.zarr"`
  (default, as before), `"level_{level}"` or `"level_{level:02d}"`.
- `write_pyramid_group` writes the group with the `multiscales` layout
  above the level stores of a parallel write, so the pyramid opens with
  `xr.open_datatree`.
- `dt.gd` also takes the levels listed in the `multiscales` layout of the
  root, so a pyramid published by `write_pyramid_group` works with any
  `level_name`.
- `init_pyramid_store(..., if_exists="overwrite")` removes the level
  stores of the earlier init and the group above them, so a reopened
  datatree shows only the new levels.  Other files below the path stay.
- grid-doctor needs xarray 2025.7.1 or newer.

## v2612.0.1 (unreleased)

### Installation

- A plain `pip install grid-doctor` now installs only the remapping core.
  Zarr, S3, Numba and requests moved to the extras `zarr`, `s3`, `fast`
  and `scripts`; `pip install "grid-doctor[full]"` installs all of them,
  as before. The conda-forge package is unchanged. A function whose extra
  is missing says which one to install, and writing stores with zarr 2
  installed stops before any write and asks for zarr 3. Without Numba,
  weights are applied with SciPy, which needs much more memory; a warning
  says so once. See [Extras](setup.md#extras).
- `import grid_doctor` is about ten times faster: storage, remapping and
  pyramid code load when first used.
- The `all` extra (development tools) is now called `dev-all`.

### Fixes

- The cells inferred for a regular latitude/longitude grid without bounds
  end at the poles. When the outermost row was less than half a grid step
  from a pole (ERA5 has its rows on the poles), the polar cells reached
  past it and folded over it: ESMF computed conservative weights on that
  geometry and YAC refused the mesh. The source digest of such a grid does
  not change, so delete conservative weights cached for it before
  this release to have them recomputed.

### Remapping

- New setting [`weights_backend`][grid_doctor.config.weights_backend]:
  `"yac"` computes weights with the `yac.core` Python interface of the YAC
  coupler (`pip install 'grid-doctor[yac]'`, YAC 3.23 or newer) instead of ESMF, conservative or
  nearest neighbour as before. YAC weights are converted to the ESMF
  `row`/`col`/`S` layout and stored under the same paths as ESMF weights, so
  stored weights are reused whichever backend computed them; the backend is
  recorded in the `grid_doctor_backend` attribute.
  With `nproc` > 1 YAC runs under MPI (`mpirun` or `srun`) on that many
  processes.
- [`apply_weight_file`][grid_doctor.apply_weight_file] rejects YAC weight
  files it cannot apply as one sparse matrix (fixed target values, several
  weights per link or several source fields) instead of misreading them.
- New command `batch-grid-doctor` (`pip install 'grid-doctor[batch]'`)
  converts a dataset into a flat pyramid store as one MPI job. YAC computes
  the weights in memory, distributed over all ranks, and applies them on the
  writer ranks, so no weight file is needed. Weights already in the weights
  store are reused, whichever backend computed them; new ones are added to
  it, or written to a file with `--weights-out`. See the
  [MPI batch conversion](recipes/batch.md) recipe.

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
