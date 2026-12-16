"""Command line of ``batch-grid-doctor``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from ..cli.parser import ArgFormatter, setup_logging_from_args
from ..io._fanout import IfExists
from ..remap._apply import DEFAULT_CELL_CHUNK
from ..types import CoarsenMode, Ellipsoid, RemapMethod, SourceUnits

logger = logging.getLogger("grid_doctor.batch")


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {number}")
    return number


def get_parser() -> argparse.ArgumentParser:
    """Return the argument parser of ``batch-grid-doctor``.

    Examples
    --------
    ```python
    args = get_parser().parse_args(["in.nc", "-o", "out", "--level", "8"])
    ```
    """
    parser = argparse.ArgumentParser(
        prog="batch-grid-doctor",
        description=(
            "Convert a dataset into a HEALPix pyramid store with MPI and YAC. "
            "Run it as `mpirun -n N batch-grid-doctor ...`: rank 0 reads, the other ranks remap and write."
        ),
        formatter_class=ArgFormatter,
    )
    parser.add_argument("input", nargs="+", help="Input file(s), opened lazily with xarray.")
    parser.add_argument("-o", "--output", required=True, help="Pyramid root: a directory or an s3:// URL.")
    parser.add_argument("--variables", nargs="+", help="Data variables to convert (default: all).")
    parser.add_argument("--grid", type=Path, help="File with the source geometry, if the input has none.")
    parser.add_argument("--source-units", default="auto", choices=get_args(SourceUnits), help="Coordinate units.")

    remap = parser.add_argument_group("remapping")
    remap.add_argument("--level", type=int, help="Finest HEALPix level (default: from the source resolution).")
    remap.add_argument("--min-level", type=int, default=0, help="Coarsest HEALPix level.")
    remap.add_argument("--method", default="conservative", choices=get_args(RemapMethod), help="Remapping method.")
    remap.add_argument("--ellipsoid", choices=get_args(Ellipsoid), help="HEALPix ellipsoid (default: config).")
    remap.add_argument("--coarsen-mode", default="auto", choices=get_args(CoarsenMode), help="Coarsening of levels.")
    remap.add_argument("--min-valid-fraction", type=float, default=0.5, help="Minimum valid fraction of a coarse cell.")
    remap.add_argument("--collection-size", type=_positive, default=8, help="Horizontal fields remapped per exchange.")
    remap.add_argument("--weights-store", help="Weights store (default: grid_doctor.config.weights_store).")
    remap.add_argument(
        "--no-store-weights",
        dest="store_weights",
        action="store_false",
        help="Do not add newly computed weights to the weights store.",
    )
    remap.add_argument(
        "--weights-out",
        type=Path,
        help="Also write newly computed weights to this file, in the layout of the weights store, "
        "e.g. to upload them to a store by hand.  Weights read from the store are not written.",
    )
    remap.add_argument(
        "--workdir",
        type=Path,
        help="Directory shared by all ranks for weight files (default: a temporary one in the "
        "configured scratch directory or the current one).",
    )

    out = parser.add_argument_group("output")
    out.add_argument("--time-dim", default="time", help="Dimension the work is split along.")
    out.add_argument("--time-chunk", type=_positive, default=1, help="Zarr chunk size along the time dimension.")
    out.add_argument("--task-size", type=_positive, help="Time steps per task (default: one time chunk).")
    out.add_argument("--cell-chunk", type=_positive, default=DEFAULT_CELL_CHUNK, help="Zarr chunk size along cell.")
    out.add_argument("--dtype", help="On-disk dtype of the remapped variables, e.g. float32 (default: float64).")
    out.add_argument("--zarr-format", type=int, default=2, choices=(2, 3), help="Zarr format.")
    out.add_argument(
        "--if-exists",
        default="error",
        choices=get_args(IfExists),
        help="What to do with an existing store; `resume` skips the tasks already written.",
    )
    out.add_argument("--s3-endpoint", help="S3 endpoint URL, for s3:// output.")
    out.add_argument(
        "--s3-credentials-file",
        default=Path.home() / ".s3-credentials.json",
        type=Path,
        help="JSON file with accessKey/secretKey, for s3:// output.",
    )
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="More output; ranks other than 0 log with -vv."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``batch-grid-doctor`` on this MPI rank; return the exit code."""
    args = get_parser().parse_args(argv)
    # mpi4py first: it initialises MPI before YAC does.
    from mpi4py import MPI

    from ..remap._yac import _require_yac
    from ._driver import run

    comm = MPI.COMM_WORLD
    if comm.rank != 0:
        args.verbose = max(0, args.verbose - 1)  # warnings only, unless -vv
    setup_logging_from_args(args, fmt=f"%(asctime)s [rank {comm.rank}] %(levelname)s %(name)s: %(message)s")
    if args.verbose < 3:
        logging.getLogger("yac").setLevel(logging.WARNING)  # YAC logs every call at INFO
    try:
        run(args, comm, _require_yac())
    except BaseException:
        logger.exception("batch-grid-doctor failed on rank %d", comm.rank)
        sys.stdout.flush()
        sys.stderr.flush()
        if comm.size > 1:
            comm.Abort(1)  # the other ranks would wait forever
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
