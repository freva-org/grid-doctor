# Grid Doctor HEALs your Grids

<p align="center">
  <img src="docs/assets/logo-512.png" alt="Logo" width="200"><br>
  <a href="https://grid-doctor.org/">
    <img
      src="https://img.shields.io/badge/grid--doctor-Documentation-green?logo=readthedocs&logoColor=white"
      alt="Documentation"
    >
  </a>
  <a href="https://codecov.io/gh/freva-org/grid-doctor">
    <img
      src="https://codecov.io/gh/freva-org/grid-doctor/branch/main/graph/badge.svg"
      alt="Coverage"
    >
  </a>
  <a href="https://pypi.org/project/grid-doctor/">
    <img src="https://img.shields.io/pypi/v/grid-doctor" alt="PyPI">
  </a>
  <a href="https://pypi.org/project/grid-doctor/">
    <img src="https://img.shields.io/pypi/pyversions/grid-doctor" alt="Python versions">
  </a>
</p>

grid-doctor puts climate and Earth-system data on a
[HEALPix](https://healpix.sourceforge.io/) grid: equal-area cells, a fixed
hierarchy of resolutions, and no crowding at the poles. It works on any
source grid (regular like ERA5 and CMIP, curvilinear and rotated like NEMO
and CORDEX, unstructured like ICON), builds multi-resolution pyramids, and
writes them to Zarr on disk or S3.

## Installation

From conda-forge, with [ESMF](https://earthsystemmodeling.org/regrid/),
which computes the remapping weights:

```console
conda install -c conda-forge grid-doctor   # or mamba, micromamba, pixi add
```

From PyPI; ESMF is not on PyPI, so it comes from conda-forge:

```console
python -m pip install "grid-doctor[full]"  # or uv pip install
conda install -c conda-forge esmpy
```

A plain `pip install grid-doctor` gives only the remapping core; writing
Zarr stores (`zarr`), S3 (`s3`) and the faster Numba kernels (`fast`) are
extras, and `full` has them all. The `gpu` extra adds
[CuPy](https://cupy.dev/) for applying weights on a GPU. See [Setup](https://grid-doctor.org/latest/setup/)
for HPC systems (the MPI build of ESMF) and the configuration file.

## Quick start

Importing grid-doctor adds a `.gd` namespace to every xarray dataset:

```python
import xarray as xr

import grid_doctor as gd  # adds ds.gd to xarray

ds = xr.open_dataset("era5_t2m.nc")        # 0.25 degree lat/lon
ds.gd.get_healpix_level()                  # 8: the level matching 0.25 degrees

hpx = ds.gd.regrid_to_healpix()            # conservative remapping to level 8

pyramid = ds.gd.create_healpix_pyramid()   # {8: ..., 7: ..., ..., 0: ...}
gd.save_pyramid(pyramid, "s3://bucket/era5-t2m", mode="w")
```

The remapping weights are computed once and reused for every file on the
same grid. Each coarser level of the pyramid is coarsened from the one
above it.

## Documentation

The documentation at <https://grid-doctor.org> has

* [Working with xarray](https://grid-doctor.org/latest/accessor/): everything
  `ds.gd` and `dt.gd` do, with examples,
* [Recipes](https://grid-doctor.org/latest/recipes/) for structured,
  unstructured, regional and point data, and for converting large
  archives in parallel on an HPC system,
* the [API reference](https://grid-doctor.org/latest/api/) and
  [what's new](https://grid-doctor.org/latest/whats-new/) in each release.

## Contributing

Bug reports and pull requests are welcome on
[GitHub](https://github.com/freva-org/grid-doctor/issues).
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up a development
environment, the git hooks, the documentation and how releases are made.

## License

grid-doctor is licensed under the [BSD 3-Clause License](LICENSE),
© Deutsches Klimarechenzentrum (DKRZ).
