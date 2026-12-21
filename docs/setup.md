# Setup

Installation and the settings that belong to your machine rather than
to a single call. For what grid-doctor does, start with the
[examples](index.md).

## Installation

grid-doctor is on [PyPI](https://pypi.org/project/grid-doctor/) and
[conda-forge](https://anaconda.org/conda-forge/grid-doctor). Remapping
weights are computed with [ESMF](#esmf), which only conda-forge provides:
the conda-forge package installs it with grid-doctor, a PyPI install
needs it from conda-forge separately.

=== "conda"

    ```console
    conda install -c conda-forge grid-doctor
    ```

    Includes ESMF. Always name the `conda-forge` channel: grid-doctor
    is not in Anaconda's `defaults` channel. GPU support:
    `conda install -c conda-forge cupy`.

=== "mamba"

    ```console
    mamba install -c conda-forge grid-doctor
    ```

    Includes ESMF. GPU support: `mamba install -c conda-forge cupy`.

=== "micromamba"

    ```console
    micromamba install -c conda-forge grid-doctor
    ```

    Includes ESMF. GPU support: `micromamba install -c conda-forge cupy`.

=== "pixi"

    ```console
    pixi add grid-doctor
    ```

    In a [pixi](https://pixi.sh) project, whose channel is conda-forge.
    Includes ESMF. GPU support: `pixi add cupy`.

=== "pip"

    ```console
    python -m pip install "grid-doctor[full]"
    mamba install -c conda-forge esmpy   # ESMF, see below
    ```

    `full` installs every [extra](#extras) except `gpu`. GPU-accelerated
    weight application: `pip install "grid-doctor[gpu]"` (adds
    [CuPy](https://cupy.dev/)).

=== "uv"

    ```console
    uv pip install "grid-doctor[full]"
    mamba install -c conda-forge esmpy   # ESMF, see below
    ```

    In a uv project, `uv add "grid-doctor[full]"` instead. GPU support:
    `uv pip install "grid-doctor[gpu]"`.

### Extras

From PyPI, a plain `pip install grid-doctor` gives the remapping core:
regridding, weights, pyramids in memory, region selection and binning.
Writing stores and the rest are extras, so you only install what you
use. The conda-forge package always includes all of them.

| Extra | Adds | For |
|---|---|---|
| `zarr` | zarr 3, numcodecs | Writing pyramids to Zarr stores on disk |
| `s3` | `zarr` and s3fs | Writing to S3 |
| `fast` | Numba | Faster, leaner weight application; recommended for high-resolution data |
| `scripts` | requests | Download helpers in `grid_doctor.cli` |
| `full` | all of the above | |
| `gpu` | CuPy | Applying weights on a GPU |

A function whose extra is missing says which one to install. Writing
stores needs zarr 3; with zarr 2 installed, grid-doctor stops before
writing anything and says to upgrade.

Without `fast`, weights are applied with SciPy. The result is the same,
but it is slower and needs two to three times the size of each field as
extra memory, over ten times what Numba needs. With high-resolution data or
many Dask tasks at once, that can run a job out of memory, so install
`fast` there. grid-doctor logs a warning once when it falls back to
SciPy.

Release candidates are published to PyPI only. pip and uv install them
only when asked (`pip install --pre grid-doctor`). The latest
development version comes from GitHub:

```console
python -m pip install git+https://github.com/freva-org/grid-doctor.git
```

### ESMF

Remapping weights are generated with
[ESMF](https://earthsystemmodeling.org/regrid/): in memory through its
Python bindings (ESMPy), or for large grids with the parallel
`ESMF_RegridWeightGen` command under MPI. ESMF is not available from
PyPI, only from conda-forge.

On an HPC system, pick the ESMF build that matches the system's MPI
library by adding it to the install command, here for Open MPI:

=== "conda"

    ```console
    conda install -c conda-forge grid-doctor "esmf=*=mpi_openmpi_*"
    ```

=== "mamba"

    ```console
    mamba install -c conda-forge grid-doctor "esmf=*=mpi_openmpi_*"
    ```

=== "micromamba"

    ```console
    micromamba install -c conda-forge grid-doctor "esmf=*=mpi_openmpi_*"
    ```

=== "pixi"

    ```console
    pixi add grid-doctor "esmf=*=mpi_openmpi_*"
    ```

=== "pip"

    ```console
    python -m pip install grid-doctor
    mamba install -c conda-forge esmpy "esmf=*=mpi_openmpi_*"
    ```

=== "uv"

    ```console
    uv pip install grid-doctor
    mamba install -c conda-forge esmpy "esmf=*=mpi_openmpi_*"
    ```

For MPICH, use `"esmf=*=mpi_mpich_*"`; `"esmf=*=nompi_*"` is the build
without MPI, which runs on a single process.

ESMF is only needed to *generate* weights. Applying existing weight
files, binning point data, coarsening, selecting regions and writing
stores work without it.

## Configuration

Some settings belong to your machine rather than to a single call: where
weights are kept, which `ESMF_RegridWeightGen` to run, where temporary
files go, and the ellipsoid of new grids. Set them once in a config file
instead of passing them every time. Write your config file from a template
that lists every setting, commented out at its default:

```console
python -m grid_doctor.config.template
```

It lands in your user config directory (`~/.config/grid-doctor/config.toml`
on Linux). Uncomment and edit the lines you need, or set them from the
command line. On an HPC system, where the home directory usually has a small
quota, that could be:

```console
python -m grid_doctor.config.template \
    --set weights_store=/work/ab1234/grid-doctor/weights \
    --set scratch_dir=/scratch/a/ab1234/grid-doctor
```

A conda environment shared by a project can carry its own file, which
applies to everyone using the environment. Your own file overrides it key by
key:

```console
python -m grid_doctor.config.template -o "$CONDA_PREFIX/etc/grid-doctor"
```

For a single job, environment variables override both files, e.g.
`GRID_DOCTOR_WEIGHTS_STORE=/tmp/weights python convert.py ...`. In Python,
`gd.config.set` changes settings from a file or one by one, for the rest of
the session or, with `with`, only for a block:

```python
import grid_doctor as gd

gd.config.set("project.toml")            # until changed
with gd.config.set(scratch_dir="/tmp/gd"):
    ...                                  # restored after the block

print(gd.config.get())                   # all settings in effect
print(gd.config.loaded_files)            # the config files in effect
```

All settings and the full order in which they are resolved are listed on
the [Configuration](api/config.md) page.

## Writing to S3

Pass an `s3://` URL and the storage options.
[`get_s3_options`][grid_doctor.get_s3_options] reads the access and secret
key from a JSON file with the fields `accessKey` and `secretKey`:

```python
gd.save_pyramid(
    pyramid,
    "s3://my-bucket/my-dataset",
    s3_options=gd.get_s3_options("https://s3.example.org", "~/.s3-credentials.json"),
)
```

!!! warning "Keep credentials out of scripts"
    Read secrets from a credentials file or the environment, and never
    commit them to a repository.

## Conversion scripts

[`grid_doctor.cli.get_parser`][grid_doctor.cli.get_parser] returns an
argument parser with the options `--s3-bucket`, `--s3-endpoint`,
`--s3-credentials-file` and `-v` already defined:

```python
import xarray as xr

import grid_doctor as gd
import grid_doctor.cli as gd_cli

parser = gd_cli.get_parser("my-dataset", "Convert my-dataset to HEALPix.")
parser.add_argument("files", nargs="+")
args = parser.parse_args()
gd_cli.setup_logging_from_args(args)

ds = xr.open_mfdataset(args.files)
pyramid = ds.gd.create_healpix_pyramid()
gd.save_pyramid(
    pyramid,
    f"s3://{args.s3_bucket}/my-dataset",
    s3_options=gd.get_s3_options(args.s3_endpoint, args.s3_credentials_file),
)
```

```console
python convert.py --s3-bucket my-bucket --s3-endpoint https://s3.example.org data/*.nc -vv
```

## Logging

Each `-v` on the command line raises the log level:

| Flags | Level |
|-------|-------|
| *(none)* | WARNING |
| `-v` | INFO |
| `-vv` | DEBUG |

Outside a script, set the level directly:

```python
import grid_doctor as gd

gd.setup_logging(level="DEBUG")  # or verbosity=2
```
