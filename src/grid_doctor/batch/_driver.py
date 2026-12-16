"""Run a batch conversion on all MPI ranks."""

from __future__ import annotations

import argparse
import itertools
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import xarray as xr

from .. import config
from .._geometry.healpix import _ellipsoid_or_config
from ..io import PyramidManifest, WriteTask, check_pyramid_store, get_s3_options, is_task_done
from ..io._fanout import mark_task_done
from ..metadata import CELL_DIM, HealpixGrid
from ..pyramid._levels import resolve_coarsen_mode
from ..types import S3Options
from ..weights import SourceDescription, WeightsDescription, WeightsStore
from . import _setup
from ._decomp import decompose
from ._tasks import prefetched, source_exchanges, task_layout
from ._writer import PyramidWriter
from ._yac import Remapper, build_remapper, source_field, target_field

if TYPE_CHECKING:
    from mpi4py import MPI

logger = logging.getLogger(__name__)


@dataclass
class _ReaderState:
    """What only rank 0 holds: the source and the weights bookkeeping."""

    ds: xr.Dataset
    source: SourceDescription
    desc: WeightsDescription
    store: WeightsStore
    workdir: Path
    own_workdir: bool


@dataclass
class _Pending:
    """A task whose data was sent and whose writers may still be writing."""

    task: WriteTask
    started: float
    request: MPI.Request


def s3_options(args: argparse.Namespace) -> S3Options | None:
    """S3 options from the command line, for S3 targets."""
    if not str(args.output).startswith("s3://"):
        return None
    if not args.s3_endpoint:
        raise ValueError("An s3:// output needs --s3-endpoint.")
    return get_s3_options(args.s3_endpoint, args.s3_credentials_file)


def _prepare(args: argparse.Namespace, s3: S3Options | None) -> tuple[_setup.Job, _ReaderState]:
    """Rank 0: describe the source, create the store and look the weights up."""
    ds = _setup.open_source(args.input, args.variables)
    grid_ds = xr.open_dataset(args.grid) if args.grid else None
    source, level = _setup.describe(ds, grid=grid_ds, source_units=args.source_units, level=args.level)
    ds = _setup.drop_geometry(ds)
    ellipsoid = _ellipsoid_or_config(args.ellipsoid)
    grid = HealpixGrid(level=level, ellipsoid=ellipsoid)
    min_level = min(args.min_level, level)
    pyramid, copied = _setup.template_pyramid(
        ds,
        source_dims=source.source_dims,
        grid=grid,
        min_level=min_level,
        method=args.method,
        coarsen_mode=args.coarsen_mode,
        min_valid_fraction=args.min_valid_fraction,
        chunks={args.time_dim: args.time_chunk},
        cell_chunk=args.cell_chunk,
    )
    coarsen_mode = resolve_coarsen_mode(pyramid[level], args.coarsen_mode)
    split = {args.time_dim: args.task_size or args.time_chunk} if args.time_dim in ds.dims else {}
    manifest_json = _setup.init_store(
        pyramid,
        args.output,
        s3,
        copied=copied,
        split=split,
        zarr_format=args.zarr_format,
        dtype=args.dtype,
        if_exists=args.if_exists,
    )
    manifest = PyramidManifest.from_json(manifest_json)
    todo = tuple(task.task_id for task in manifest.tasks if not is_task_done(task, s3))
    logger.info("%d of %d tasks to write into %s", len(todo), len(manifest.tasks), manifest.path)

    own_workdir = args.workdir is None
    base = args.workdir or config.scratch_dir or Path.cwd()
    workdir = Path(tempfile.mkdtemp(prefix="batch-grid-doctor-", dir=base)) if own_workdir else Path(base)
    workdir.mkdir(parents=True, exist_ok=True)
    store = WeightsStore(args.weights_store)
    desc = WeightsDescription(source, grid, args.method)
    weights_file = _setup.stored_weights(desc, store, workdir)
    new_weights = None
    if weights_file is None and (args.store_weights or args.weights_out is not None):
        new_weights = str(workdir / f"weights-{source.digest[:16]}.nc")
    job = _setup.Job(
        manifest_json=manifest_json,
        todo=todo,
        max_level=level,
        min_level=min_level,
        ellipsoid=ellipsoid,
        method=args.method,
        coarsen_mode=coarsen_mode,
        min_valid_fraction=args.min_valid_fraction,
        n_source=source.source_mesh.face_count,
        source_dims=tuple(source.source_dims),
        weights_file=str(weights_file) if weights_file is not None else None,
        new_weights_file=new_weights,
    )
    return job, _ReaderState(ds, source, desc, store, workdir, own_workdir)


def _cell_chunks(manifest: PyramidManifest) -> dict[int, int]:
    """Chunk size along ``cell`` of every level (the largest over its variables)."""
    return {
        spec.level: max((a.chunk(CELL_DIM) for a in spec.data_vars if CELL_DIM in a.dims), default=1)
        for spec in manifest.levels
    }


def run(args: argparse.Namespace, comm: MPI.Intracomm, yac_core: ModuleType) -> None:
    """Run the conversion described by *args* on every rank of *comm*."""
    from mpi4py import MPI

    rank, size = comm.rank, comm.size
    writers = list(range(1, size)) if size > 1 else [0]
    is_reader, is_writer = rank == 0, rank in writers
    s3 = s3_options(args)

    state: _ReaderState | None = None
    job: _setup.Job | None = None
    if is_reader:
        job, state = _prepare(args, s3)
    job = cast(_setup.Job, comm.bcast(job, root=0))
    manifest = PyramidManifest.from_json(job.manifest_json)
    grid = HealpixGrid(level=job.max_level, ellipsoid=job.ellipsoid)
    decomposition = decompose(job.max_level, job.min_level, len(writers), _cell_chunks(manifest))
    if is_reader:
        logger.info(
            "%d writer(s), local levels %d..%d, %d tasks",
            len(writers),
            decomposition.local_min_level,
            job.max_level,
            len(job.todo),
        )
    writer_index = writers.index(rank) if is_writer else None
    cells = decomposition.ranges[writer_index] if writer_index is not None else (0, 0)

    if job.todo:  # nothing to do: no weights either
        started = time.monotonic()
        remapper = build_remapper(
            yac_core,
            src_field=source_field(yac_core, state.source.source_mesh if state else None, method=job.method),
            tgt_field=target_field(yac_core, grid, cells, method=job.method),
            method=job.method,
            weights_file=Path(job.weights_file) if job.weights_file else None,
            collection_size=args.collection_size,
            is_source=is_reader,
            n_target=cells[1] - cells[0],
        )
        if is_reader:
            logger.info("Weights ready in %.1fs", time.monotonic() - started)
        if job.new_weights_file is not None:
            remapper.write_weights(Path(job.new_weights_file), job.n_source if is_reader else 0, grid.npix)
            if state is not None:
                _setup.publish_weights(
                    state.desc,
                    state.store if args.store_weights else None,
                    Path(job.new_weights_file),
                    out=args.weights_out,
                    keep_dir=state.workdir.parent if state.own_workdir else state.workdir,
                )

        writer_comm = comm.Split(0 if is_writer else MPI.UNDEFINED, rank)
        writer = None
        if writer_index is not None:
            mode = cast(Literal["mean", "mode"], job.coarsen_mode)
            writer = PyramidWriter(
                manifest,
                s3,
                decomposition,
                writer_index,
                writer_comm,
                coarsen_mode=mode,
                min_valid_fraction=job.min_valid_fraction,
            )
        try:
            _convert(job, manifest, remapper, writer, state, s3, comm)
        finally:
            remapper.close()
            if writer_comm != MPI.COMM_NULL:
                writer_comm.Free()
    if state is not None:
        report = check_pyramid_store(manifest, s3)
        logger.info("%s", report.summary())
        if state.own_workdir:
            shutil.rmtree(state.workdir, ignore_errors=True)
        report.raise_if_incomplete()


def _convert(
    job: _setup.Job,
    manifest: PyramidManifest,
    remapper: Remapper,
    writer: PyramidWriter | None,
    state: _ReaderState | None,
    s3: S3Options | None,
    comm: MPI.Intracomm,
) -> None:
    """Send, remap and write every task of *job*; rank 0 marks the finished ones."""
    collection_size = remapper.collection_size
    pending: list[_Pending] = []
    for task_id in job.todo:
        task = manifest.task(task_id)
        started = time.monotonic()
        layout = task_layout(manifest, task, collection_size)
        exchanges = (
            prefetched(source_exchanges(state.ds, task, layout, job.source_dims))
            if state is not None
            else itertools.repeat((None, None), layout.n_exchanges)
        )
        received = np.empty((layout.n_exchanges * collection_size, remapper.n_target)) if writer else None
        count = 0
        for count, (values, mask) in enumerate(exchanges, start=1):
            out = remapper.exchange(values, mask)
            if received is not None:
                received[(count - 1) * collection_size : count * collection_size] = out
        if count != layout.n_exchanges:
            raise RuntimeError(f"{task_id}: {count} exchanges instead of {layout.n_exchanges}")
        if writer is not None and received is not None:
            writer.write(task, layout, received)
        pending.append(_Pending(task, started, comm.Ibarrier()))
        pending = _finish(pending, s3, mark=state is not None, wait=False)
    _finish(pending, s3, mark=state is not None, wait=True)


def _finish(pending: list[_Pending], s3: S3Options | None, *, mark: bool, wait: bool) -> list[_Pending]:
    """Mark the tasks every rank has finished (in order) and return the others."""
    while pending:
        if wait:
            pending[0].request.Wait()
        elif not pending[0].request.Test():
            break
        done = pending.pop(0)
        if mark:
            mark_task_done(done.task, s3, elapsed_s=time.monotonic() - done.started)
    return pending


__all__ = ["run"]
