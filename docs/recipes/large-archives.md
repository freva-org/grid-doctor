# Large archives

This recipe converts a whole archive into HEALPix pyramids: many
variables, each spread over thousands of files, for example decades of
hourly ERA5 or a CMIP6 experiment. Every variable becomes its own
pyramid, and all of them are written by one
[reflow](https://reflow-hpc.org) workflow on an HPC system.

Two things make archives different from a single dataset:

- **Opening thousands of files is slow**, and every array task of a
  [parallel write](parallel-writes.md) opens the source again. Virtual
  references, built once per variable with
  [VirtualiZarr](https://virtualizarr.readthedocs.io), make those opens
  cheap: they record where every chunk of every file is, so opening the
  whole variable reads one small reference file instead of thousands of
  file headers.
- **The work is many stores times many tasks.** One init creates all
  stores and returns the tasks of all of them, and a single array job
  writes them, so the scheduler sees one queue of independent work.

```mermaid
flowchart LR
    D["discover<br/>files per variable"] --> I1["index tas"]
    D --> I2["index pr"]
    D --> I3["index …"]
    I1 --> N["init<br/>all stores, all tasks"]
    I2 --> N
    I3 --> N
    N --> W1["write task 0"]
    N --> W2["write task 1"]
    N --> W3["write task …"]
    W1 --> C["check<br/>all stores"]
    W2 --> C
    W3 --> C
```

## Virtual references

For one variable, outside the workflow:

```python
from pathlib import Path

import xarray as xr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from virtualizarr import open_virtual_mfdataset
from virtualizarr.parsers import HDFParser

files = sorted(str(f) for f in Path("/pool/data/era5/tas").glob("*.nc"))

registry = ObjectStoreRegistry({"file:///": LocalStore()})
vds = open_virtual_mfdataset(
    files, registry=registry, parser=HDFParser(), combine="nested", concat_dim="time"
)
vds.vz.to_kerchunk("/work/ab1234/refs/tas.parquet", format="parquet")
```

Opening the references gives the same dataset as `open_mfdataset` on all
files, in a fraction of the time, and the accessor works on it as usual:

```python
ds = xr.open_dataset("/work/ab1234/refs/tas.parquet", engine="kerchunk", chunks={"time": 24})
ds.gd.get_healpix_level()
```

The references point at the original files, which must stay where they
are and be readable from the compute nodes. `HDFParser` reads NetCDF4
and HDF5 files; VirtualiZarr has other parsers for other formats.
Install `virtualizarr`, `obstore` and `kerchunk` next to grid-doctor.

## The workflow

The archive is expected as one directory per variable; adapt `discover`
to your layout.

```python
"""convert_archive.py: one HEALPix pyramid per variable of an archive."""

from pathlib import Path
from typing import Annotated

import xarray as xr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from reflow import Param, Result, Workflow
from virtualizarr import open_virtual_mfdataset
from virtualizarr.parsers import HDFParser

import grid_doctor as gd

wf = Workflow("archive-healpix")

# Pyramid options: the same for the init and every write element.
PYRAMID = {"method": "conservative"}


def open_refs(refs: str) -> xr.Dataset:
    """A variable of the archive, opened through its references."""
    return xr.open_dataset(refs, engine="kerchunk", chunks={"time": 24})


@wf.job(cache=False, cpus=1, mem="4G", time="00:10:00")
def discover(
    archive: Annotated[str, Param(help="Directory with one sub-directory per variable")],
) -> list[list[str]]:
    """The files of every variable: one index element per variable."""
    return [
        sorted(str(f) for f in variable.glob("*.nc"))
        for variable in sorted(Path(archive).iterdir())
        if variable.is_dir()
    ]


@wf.job(array=True, array_parallelism=16, cpus=4, mem="16G", time="01:00:00")
def index(
    files: Annotated[list[str], Result(step="discover")],
    refs: Annotated[str, Param(help="Directory for the virtual references")],
) -> str:
    """Virtual references for one variable."""
    registry = ObjectStoreRegistry({"file:///": LocalStore()})
    vds = open_virtual_mfdataset(
        files, registry=registry, parser=HDFParser(), combine="nested", concat_dim="time"
    )
    out = Path(refs) / f"{Path(files[0]).parent.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    vds.vz.to_kerchunk(str(out), format="parquet")
    return str(out)


# Not cached, like the init of the parallel-writes recipe.
@wf.job(cache=False, cpus=4, mem="16G", time="01:00:00")
def init(
    ref_files: Annotated[list[str], Result(step="index")],
    target: Annotated[str, Param(help="Root of the pyramids, local path or s3://")],
    max_level: Annotated[int, Param(help="Finest HEALPix level")] = 9,
    time_per_task: Annotated[int, Param(help="Time steps per write element")] = 168,
    overwrite: Annotated[bool, Param(help="Discard existing stores")] = False,
) -> list[gd.WriteTask]:
    """Empty stores for all variables; the tasks of all of them."""
    tasks: list[gd.WriteTask] = []
    for refs in ref_files:
        manifest = open_refs(refs).gd.init_pyramid_store(
            f"{target}/{Path(refs).stem}",
            max_level,
            split={"time": time_per_task},
            if_exists="overwrite" if overwrite else "resume",
            **PYRAMID,
        )
        tasks.extend(manifest.tasks)
    return tasks


@wf.job(
    array=True,
    array_parallelism=64,
    cpus=16,
    mem="64G",
    time="02:00:00",
    verify=gd.is_task_done,
)
def write(
    task: Annotated[gd.WriteTask, Result(step="init")],
    refs: Annotated[str, Param(help="Directory for the virtual references")],
    max_level: Annotated[int, Param(help="Finest HEALPix level")] = 9,
) -> gd.WriteTask:
    """One task of one variable: its time steps, regridded and written."""
    variable = Path(task.path).name
    return open_refs(f"{refs}/{variable}.parquet").gd.write_pyramid_task(task, max_level, **PYRAMID)


@wf.job(cpus=1, mem="4G", time="00:10:00")
def check(done: Annotated[list[gd.WriteTask], Result(step="write")]) -> list[str]:
    """Fail the run if any store is incomplete."""
    reports = [gd.check_pyramid_store(path) for path in sorted({task.path for task in done})]
    for report in reports:
        report.raise_if_incomplete()
    return [report.summary() for report in reports]


if __name__ == "__main__":
    wf.cli()
```

Submit it and follow it like any reflow workflow:

```console
$ python convert_archive.py submit --run-dir /scratch/ab1234/runs \
      --archive /pool/data/era5/hourly --refs /work/ab1234/refs \
      --target /work/ab1234/era5-healpix --max-level 9
$ python convert_archive.py status <run-id>
$ python convert_archive.py retry <run-id> --task write   # only the failed elements
```

The result is one pyramid per variable, e.g.
`/work/ab1234/era5-healpix/tas/level_9.zarr` down to `level_0.zarr`.

## Notes on the design

- **Each write element finds its source from its task.** A task records
  the path of its store, `<target>/<variable>`, so the element opens
  `<refs>/<variable>.parquet`. The tasks of all variables can therefore
  go into one array job.
- **`time_per_task` must be a multiple of the source chunks.** The
  references are opened with 24 time steps per chunk, and tasks never
  share a chunk; 168 is one week of hourly data.
- **`array_parallelism` on `index`** limits how many variables are
  scanned at once. Scanning reads the header of every file, which can
  strain a parallel file system's metadata servers.
- **Same options everywhere.** The init and every write element build
  the pyramid with the same `max_level` and `PYRAMID` options; a write
  element with other options would not match the planned store.

### Caching and re-running

- **`discover` and `init` are not cached**, so every `submit` looks at
  the archive again. With `if_exists="resume"`, the init of a store that
  is already planned is cheap and returns the same tasks as last time.
- **`index` is cached by its input, the list of files.** A variable is
  only scanned again when its files change.
- **A re-submit only redoes what is missing.** The write elements that
  succeeded are found in reflow's cache (and checked with
  `gd.is_task_done`); only failed or timed-out elements run again.
- **A variable that has grown** (new files appended) no longer matches
  its stored plan: resuming it fails with a `StoreExistsError` that names
  the difference, instead of mixing old and new layouts. Convert it into
  a new target, or submit with `--overwrite` once nothing else writes
  into the target.

The [parallel writes](parallel-writes.md) recipe explains the manifest,
resuming, retries and S3 credentials in detail; everything there applies
to each store here.
