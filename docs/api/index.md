# API reference

Everything listed here is imported from `grid_doctor` (`import grid_doctor
as gd`), unless the page names a submodule.

| Page | What it covers |
|------|----------------|
| [xarray accessors](accessor.md) | `ds.gd` and `dt.gd`: the functions as methods of datasets and DataTrees |
| [Remapping](remap.md) | `regrid_to_healpix`, `compute_healpix_weights`, `apply_weight_file` |
| [Weights store](weights.md) | `cached_weights`, `WeightsStore` and how weight files are named and shared |
| [Pyramids](pyramid.md) | `create_healpix_pyramid`, `coarsen_healpix`, resolution helpers |
| [Point binning](swath.md) | `bin_to_healpix`, `sparse_to_dense` |
| [Writing stores](io.md) | `save_pyramid`, `get_s3_options`, `chunk_for_target_store_size` |
| [Parallel writes](parallel.md) | `init_pyramid_store`, `write_pyramid_task`, `check_pyramid_store`, `write_pyramid_group` and the manifest |
| [Region selection](select.md) | `select_bbox`, `select_cone`, `select_cells`, `attach_cell_coords` |
| [Metadata](metadata.md) | `grid_doctor.metadata`: the CF attributes and HEALPix metadata of the outputs |
| [Configuration](config.md) | `grid_doctor.config`: settings and config files |
| [Types](types.md) | `grid_doctor.types`: type aliases for annotating your own code |
| [Command line](cli.md) | `grid_doctor.cli`, `setup_logging` and `show_versions` |
