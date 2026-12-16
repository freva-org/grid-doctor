# MPI batch conversion with YAC

`batch-grid-doctor` converts a dataset into a HEALPix pyramid as a single
MPI job, with [YAC](https://dkrz-sw.gitlab-pages.dkrz.de/yac/) doing the
whole remapping. It writes the same flat stores as the
[parallel writes](parallel-writes.md) recipe (one Zarr store per level, a
manifest and completion markers), so
[`check_pyramid_store`][grid_doctor.check_pyramid_store] and readers see
no difference.

Use it for large conversions on an HPC system, when one MPI job is easier
to run than an array job of independent workers. For interactive work,
keep using [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid].

## Install

```bash
pip install 'grid-doctor[batch]'
```

The `batch` extra installs `yac` (3.23 or newer) and `mpi4py`. Both must
use the same MPI library as `mpirun` or `srun`. ESMF is not needed.

## Run

```bash
mpirun -n 17 batch-grid-doctor /work/icon/atm_2d_*.nc -o /scratch/icon-hp --level 9 --time-chunk 24
```

or with Slurm:

```bash
srun -n 129 batch-grid-doctor era5/tas_*.nc -o s3://bucket/era5-tas \
    --s3-endpoint https://s3.example.org --level 8 --time-chunk 24 --task-size 96
```

`batch-grid-doctor --help` lists every option. Running
`python -m grid_doctor.batch` does the same.

## What happens

```mermaid
flowchart LR
    R["rank 0<br/>reads the source<br/>(whole source grid)"] -->|"YAC exchange<br/>raw values + mask"| W1["writer 1<br/>cells 0 … a"]
    R --> W2["writer 2<br/>cells a … b"]
    R --> W3["writer …"]
    W1 --> S[("level stores")]
    W2 --> S
    W3 --> S
```

1. Rank 0 opens the input with xarray, describes the source grid, creates
   the empty stores and plans tasks along the time dimension, exactly like
   [`init_pyramid_store`][grid_doctor.init_pyramid_store].
2. The other ranks (*writers*) each take a contiguous range of nested
   HEALPix cells on the finest level. The ranges are aligned to the Zarr
   chunks of every level a writer writes, so no two writers ever share a
   chunk.
3. YAC computes the weights distributed over all ranks and keeps them in
   memory. Weights already in the [weights store](../api/weights.md) are
   read instead, whether ESMF or YAC computed them: rank 0 converts the
   stored ESMF-style file to YAC's weight-file layout. Newly computed
   weights are converted to the ESMF layout and added to the store, so later
   runs and `regrid_to_healpix` (with either backend) reuse them.
   `--weights-out FILE` also writes them to a file of your choice. If the
   store cannot be written, the file is kept next to the work directory and
   its path is logged, so you can copy it to the store yourself.
4. For every task, rank 0 reads the fields and sends the raw values with a
   fractional mask of the valid ones. The writers apply the weights
   (`YAC_MAPPING_ON_TGT`), so missing values are renormalised as with
   `missing_policy="renormalize"`. Target cells with no valid source get
   NaN. Rank 0 reads the next fields while the current ones are sent.
5. Each writer coarsens its cells to the coarser levels with the same
   kernels as [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid]
   and writes its part of every level. The few coarsest levels, where a
   writer's range would be smaller than a chunk, are gathered on one
   writer.
6. Once every writer has finished a task, rank 0 writes its completion
   marker. At the end it checks the store.

The results match `create_healpix_pyramid` with
`weights_backend="yac"` to rounding, for any number of ranks.

## Choosing the sizes

- **Ranks**: one reader plus the writers. The writers do the remapping and
  the writing, so add writers until the reader's read bandwidth is the
  limit. With a single rank, that rank does everything.
- `--time-chunk`: Zarr chunk size along time. `--task-size`: time steps
  per task (default: one chunk). A task is the unit of restart, and rank 0
  holds one task of source data in memory.
- `--cell-chunk`: Zarr chunk size along `cell`. Writers get whole chunks,
  so at most `12 * 4**level / cell_chunk` writers have work on the finest
  level.
- `--collection-size`: horizontal fields per YAC exchange. Larger values
  mean fewer, larger messages.

## Restarting

`--if-exists resume` keeps an existing store and writes only the tasks
without a completion marker, for example after a job ran out of time. The
number of ranks can differ between the runs.

## Limitations

- Conservative and nearest-neighbour remapping, with nested order and
  flat stores (`structure="flat"`) only.
- Spectral input and point data are not supported. Use the
  [point data](point-data.md) recipe for swaths.
- `missing_policy="propagate"` and `valid_fraction` variables are not
  available yet.
- Rank 0 reads the whole source grid. The input must be readable from
  rank 0, and newly computed weights are written to `--workdir`, which all
  ranks must see.
