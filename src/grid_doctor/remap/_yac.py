"""Generate HEALPix weight files with YAC.

Turns the source and target [`PolygonMesh`][grid_doctor._geometry.mesh.PolygonMesh]
objects into YAC grids and computes the weights with the ``yac.core``
Python interface (``pip install yac``).  YAC writes its weight files in
the SCRIP-style layout (``src_address``/``dst_address``/``remap_matrix``);
grid-doctor stores every weight file in the ESMF layout (``row``/``col``/``S``),
whichever backend computed it, so [`yac_to_esmf`][grid_doctor.remap._yac.yac_to_esmf]
converts YAC's files before they are stored and
[`esmf_to_yac`][grid_doctor.remap._yac.esmf_to_yac] converts stored files
back for YAC's ``user_file`` interpolation.  Both are 1-based sparse
matrices, so the conversion only renames and reshapes.

The methods match the ESMF ones grid-doctor uses:

- ``"conservative"``: first-order conservative with destination-area
  normalisation, keeping partly covered target cells (ESMF ``CONSERVE``
  with ``DSTAREA``).
- ``"nearest"``: one nearest source cell centre per target cell centre
  (ESMF ``NEAREST_STOD``).

Cell edges are great circles, as in ESMF, so both backends see the same
geometry.  The weights are computed in this process, or under MPI with
``nproc`` processes: the first one provides both grids, the others empty
ones, and YAC distributes the work over all of them.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import xarray as xr

from .._geometry.mesh import PolygonMesh
from .._geometry.spectral import _run_subprocess
from ..metadata import _keys as keys
from ..types import Int64Array, RemapMethod

MIN_YAC_VERSION: tuple[int, int] = (3, 23)
"""Oldest supported YAC; older ones abort the interpreter at exit unless ``mpi4py`` is imported first."""

_INSTALL_HINT = "pip install 'yac>=3.23'"

_SOURCE, _TARGET = "grid_doctor_source", "grid_doctor_target"
_WEIGHT_FILE_VERSION = "yac weight file 1.0"
"""Value of the ``version`` attribute YAC requires in a weight file it reads."""
_MAX_LOC_STR_LEN = 10
"""Length of YAC's location strings (``YAC_MAX_LOC_STR_LEN``)."""
_YAC_ATTRS = ("version", "src_grid_name", "dst_grid_name", "contains_links", "contains_fixed_dst")
"""Global attributes of a YAC weight file that describe YAC's own layout."""
_MESH_FIELDS = ("node_lon", "node_lat", "face_nodes", "face_lon", "face_lat")
_RANK_VARIABLES = ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK", "SLURM_PROCID", "MV2_COMM_WORLD_RANK")
"""Environment variables in which MPI launchers (Open MPI, PMIx, MPICH/Intel MPI, Slurm, MVAPICH) pass the rank."""


def _parse_version(version: str) -> tuple[int, int] | None:
    """Return ``(major, minor)`` of *version*, or ``None`` if it does not start with them."""
    match = re.match(r"(\d+)\.(\d+)", version)
    return (int(match[1]), int(match[2])) if match else None


def _check_yac_version() -> None:
    """Raise when YAC is missing or too old, without importing it.

    The version is read from the package metadata, so an unsupported YAC
    is never imported (importing ``yac.core`` initialises MPI).

    Raises
    -------
        ImportError: When YAC is not installed or older than
            ``MIN_YAC_VERSION``.
    """
    version = yac_version()
    if version == "unknown":
        raise ImportError(f"YAC is required for weights_backend='yac'. Install it with:\n  {_INSTALL_HINT}")
    parsed = _parse_version(version)
    if parsed is not None and parsed < MIN_YAC_VERSION:
        minimum = ".".join(map(str, MIN_YAC_VERSION))
        raise ImportError(
            f"weights_backend='yac' needs YAC {minimum} or newer, found {version}. Upgrade with:\n  {_INSTALL_HINT}"
        )


def _require_yac() -> ModuleType:
    """Import and return ``yac.core``, checking the installed version first.

    Raises
    -------
        ImportError: When YAC is not installed or older than
            ``MIN_YAC_VERSION``.
    """
    _check_yac_version()
    return importlib.import_module("yac.core")


def yac_version() -> str:
    """Return the version of the installed ``yac`` package, or ``"unknown"``.

    Read from the package metadata: importing ``yac.core`` would initialise MPI.
    """
    try:
        return importlib.metadata.version("yac")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def yac_backend_attrs() -> dict[str, str]:
    """Weight-file attributes that record YAC and its version as the backend."""
    return {keys.BACKEND_ATTR: "yac", keys.YAC_VERSION_ATTR: yac_version()}


def yac_to_esmf(weights: xr.Dataset) -> xr.Dataset:
    """Return the YAC weight file *weights* in the ESMF layout grid-doctor stores.

    ``dst_address``/``src_address``/``remap_matrix`` become ``row``/``col``/``S``
    along ``n_s``; YAC's location variables and layout attributes are
    dropped (other attributes are kept).

    Raises
    -------
        ValueError: When the file is more than one sparse matrix: several
            weights per link, several source fields or fixed target values.
    """
    if weights.sizes.get("num_wgts", 1) > 1:
        raise ValueError(f"The YAC weights have {weights.sizes['num_wgts']} weights per link; only one is supported.")
    if weights.sizes.get("num_src_fields", 1) > 1:
        raise ValueError(
            f"The YAC weights interpolate from {weights.sizes['num_src_fields']} source fields; only one is supported."
        )
    if "fixed_values" in weights and weights["fixed_values"].size:
        raise ValueError("The YAC weights give target cells fixed values, which are not supported.")
    if "dst_address" in weights:
        row, col = weights["dst_address"].values, weights["src_address"].values
        values = weights["remap_matrix"].values.reshape(-1)
    else:  # no links: contains_links = "FALSE"
        row = col = np.empty(0, dtype=np.int32)
        values = np.empty(0, dtype=np.float64)
    attrs = {k: v for k, v in weights.attrs.items() if k not in _YAC_ATTRS}
    return xr.Dataset(
        {
            "row": ("n_s", row.astype(np.int32)),
            "col": ("n_s", col.astype(np.int32)),
            "S": ("n_s", values.astype(np.float64)),
        },
        attrs=attrs,
    )


def esmf_to_yac(weights: xr.Dataset, *, src_grid_name: str = _SOURCE, dst_grid_name: str = _TARGET) -> xr.Dataset:
    """Return the ESMF-layout weight file *weights* as a weight file YAC can read (``user_file``).

    The links of every target cell are read from ``row``/``col``/``S``;
    YAC's grid names must be those of the YAC grids the file is used
    with.  Text attributes are NetCDF ``char`` attributes (``bytes``):
    YAC cannot read NetCDF-4 string attributes.  YAC reads the links in
    any order, so they are kept as they are.

    Raises
    -------
        ValueError: When *weights* has no ESMF ``row``/``col``/``S`` links.
    """
    if not {"row", "col", "S"} <= set(map(str, weights.variables)):
        raise ValueError("Not an ESMF weight file: it needs row, col and S.")
    n_links = weights["row"].size
    location = np.array(b"CELL", dtype=f"S{_MAX_LOC_STR_LEN}")  # grid-doctor weights are always cell to cell
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "src_locations": (("num_src_fields",), location[np.newaxis]),
        "dst_location": ((), location),
    }
    if n_links:
        data_vars |= {
            "src_address": (("num_links",), weights["col"].values.astype(np.int32)),
            "dst_address": (("num_links",), weights["row"].values.astype(np.int32)),
            "remap_matrix": (("num_links", "num_wgts"), weights["S"].values.astype(np.float64)[:, np.newaxis]),
            "num_links_per_src_field": (("num_src_fields",), np.array([n_links], dtype=np.int32)),
        }
    attrs: dict[str, object] = {
        **{k: v for k, v in weights.attrs.items() if k not in _YAC_ATTRS},
        "version": _WEIGHT_FILE_VERSION,
        "src_grid_name": src_grid_name,
        "dst_grid_name": dst_grid_name,
        "contains_links": "TRUE" if n_links else "FALSE",
        "contains_fixed_dst": "FALSE",
    }
    yac = xr.Dataset(data_vars, attrs={k: np.bytes_(v.encode()) if isinstance(v, str) else v for k, v in attrs.items()})
    for name in yac.variables:
        yac[name].encoding = {"_FillValue": None}
    for name in ("src_locations", "dst_location"):  # char arrays padded with NULs to YAC_MAX_LOC_STR_LEN
        yac[name].encoding["char_dim_name"] = "max_loc_str_len"
    return yac


def _check_mesh(mesh: PolygonMesh, name: str) -> None:
    """Raise when *mesh* has nodes YAC cannot place on the sphere.

    YAC stops the whole process (``MPI_Abort``) on invalid geometry instead
    of raising, so obvious problems are caught here first.

    Raises
    -------
        ValueError: For non-finite node coordinates.
    """
    if not (np.isfinite(mesh.node_lon).all() and np.isfinite(mesh.node_lat).all()):
        raise ValueError(f"The {name} mesh has non-finite node coordinates; YAC cannot use it.")


def _basic_grid(yac_core: ModuleType, name: str, mesh: PolygonMesh, global_ids: Int64Array | None = None) -> object:
    """Build a ``yac.core.BasicGrid`` with great-circle edges from *mesh*.

    Node latitudes are clipped to ``[-90, 90]``: bounds inferred for grids
    with cell centres on a pole reach past it, which ESMF tolerates and
    YAC rejects.  Cell global ids are *global_ids*, by default the mesh
    face numbers, so the weight file addresses are ``id + 1``.  A rank
    that holds part of a grid passes the ids of its cells in the whole one.
    """
    _check_mesh(mesh, name)
    valid = mesh.face_nodes >= 0
    grid = yac_core.BasicGrid.unstruct_new(
        name,
        valid.sum(axis=1),
        np.deg2rad(mesh.node_lon),
        np.deg2rad(np.clip(mesh.node_lat, -90.0, 90.0)),
        mesh.face_nodes[valid],
    )
    ids = np.arange(mesh.face_count) if global_ids is None else global_ids
    grid.set_global_index(yac_core.yac_location.YAC_LOC_CELL, ids)
    return grid


def _interp_field(yac_core: ModuleType, grid: object, mesh: PolygonMesh, *, centres: bool) -> object:
    """Return a cell field of *grid*, with the face centres as points when *centres*."""
    cell = yac_core.yac_location.YAC_LOC_CELL
    if centres:
        coords = grid.add_coordinates(cell, np.deg2rad(mesh.face_lon), np.deg2rad(mesh.face_lat))  # type: ignore[attr-defined]
    else:
        coords = grid.add_coordinates(cell)  # type: ignore[attr-defined]
    return yac_core.InterpField(coords)


def _interpolation_stack(yac_core: ModuleType, method: RemapMethod) -> object:
    """Return the YAC interpolation stack that matches the ESMF *method*."""
    if method == "conservative":
        return yac_core.InterpolationStack.from_list(
            [
                (
                    "conservative",
                    {
                        "order": 1,
                        "partial_coverage": True,
                        "normalisation": "YAC_INTERP_CONSERV_DESTAREA",
                    },
                )
            ]
        )
    return yac_core.InterpolationStack.from_list([("nnn", {"n": 1, "nnn_type": "YAC_INTERP_NNN_AVG"})])


def _empty_field(yac_core: ModuleType, name: str, *, centres: bool) -> object:
    """Return a cell field of an empty grid, for a rank that holds no part of a grid.

    Every rank must refer to the same coordinate set as the root.  Empty
    grids cannot hold coordinates, so the index the root's centres get
    (the grid's first coordinate set, 0) is given by hand.
    """
    grid = yac_core.BasicGrid.empty(name)
    cell = yac_core.yac_location.YAC_LOC_CELL
    coords = (
        yac_core.Coordinates(basic_grid=grid, location=cell, coord_idx=0) if centres else grid.add_coordinates(cell)
    )
    return yac_core.InterpField(coords)


def _write_weights(
    yac_core: ModuleType,
    *,
    source_mesh: PolygonMesh | None,
    target_mesh: PolygonMesh | None,
    weights_path: Path,
    method: RemapMethod,
) -> None:
    """Compute the weights and write them to *weights_path* (collective over ``MPI_COMM_WORLD``).

    The rank that passes the meshes provides the whole grids; ranks that
    pass ``None`` provide empty ones and YAC spreads the work over all of
    them.
    """
    centres = method == "nearest"
    # Every YAC object lives in this frame only: destroying them after
    # YAC finalised MPI at interpreter exit fails.
    if source_mesh is not None and target_mesh is not None:
        src_grid = _basic_grid(yac_core, _SOURCE, source_mesh)
        tgt_grid = _basic_grid(yac_core, _TARGET, target_mesh)
        src_field = _interp_field(yac_core, src_grid, source_mesh, centres=centres)
        tgt_field = _interp_field(yac_core, tgt_grid, target_mesh, centres=centres)
        sizes = (source_mesh.face_count, target_mesh.face_count)
        del src_grid, tgt_grid  # the fields keep their grids
    else:
        src_field = _empty_field(yac_core, _SOURCE, centres=centres)
        tgt_field = _empty_field(yac_core, _TARGET, centres=centres)
        sizes = (0, 0)  # only written for OASIS; grid-doctor does not read them
    stack = _interpolation_stack(yac_core, method)
    weights = yac_core.compute_weights(stack, src_field, tgt_field)
    weights.write_to_file(
        str(weights_path),
        _SOURCE,
        _TARGET,
        *sizes,
        on_existing=yac_core.yac_weight_file_on_existing.YAC_WEIGHT_FILE_OVERWRITE,
    )
    del weights, stack, src_field, tgt_field


def compute_weights_yac(
    *,
    source_mesh: PolygonMesh,
    target_mesh: PolygonMesh,
    weights_path: Path,
    method: RemapMethod,
    nproc: int = 1,
    mpirun: str = "mpirun",
) -> Path:
    """Compute weights with YAC and write them to *weights_path*.

    With *nproc* 1 the weights are computed in this process.  Otherwise
    *mpirun* starts *nproc* Python processes: the first gets both meshes
    from a file next to *weights_path*, the others start with empty grids,
    and YAC distributes the work over all of them.

    Parameters
    -------
        source_mesh: Source polygon mesh.
        target_mesh: Target polygon mesh (HEALPix, nested order).
        weights_path: Output YAC weight file.
        method: ``"nearest"`` or ``"conservative"``.
        nproc: Number of MPI processes.
        mpirun: MPI launcher (``mpirun`` or ``srun``) used when
            *nproc* > 1.

    Returns
    -------
        Path to the generated weight file.

    Raises
    -------
        ValueError: When *method* is not supported or a mesh is invalid.
        FileNotFoundError: When *nproc* > 1 and *mpirun* is not found.
        RuntimeError: When the MPI run fails.
    """
    if method not in {"nearest", "conservative"}:
        raise ValueError("Only 'nearest' and 'conservative' are supported.")
    _check_mesh(source_mesh, "source")
    _check_mesh(target_mesh, "target")
    if nproc <= 1:
        _write_weights(
            _require_yac(), source_mesh=source_mesh, target_mesh=target_mesh, weights_path=weights_path, method=method
        )
        return weights_path

    _check_yac_version()  # fail here, not in every MPI process
    if shutil.which(mpirun) is None:
        raise FileNotFoundError(f"Could not find MPI launcher {mpirun!r} in PATH.")
    meshes = weights_path.with_name(f"{weights_path.name}.meshes.npz")
    np.savez(
        meshes,
        **{f"source_{k}": getattr(source_mesh, k) for k in _MESH_FIELDS},
        **{f"target_{k}": getattr(target_mesh, k) for k in _MESH_FIELDS},
    )
    try:
        flag = "-n" if Path(mpirun).name == "srun" else "-np"
        # os.environ, not the inherited C environment: once this process
        # imported yac.core, MPI has added variables there that make the
        # launcher fail.
        _run_subprocess(
            [mpirun, flag, str(nproc), sys.executable, "-m", __name__, str(meshes), str(weights_path), method],
            env=dict(os.environ),
        )
    finally:
        meshes.unlink(missing_ok=True)
    return weights_path


def _mpi_rank() -> int:
    """Return this process's rank in ``MPI_COMM_WORLD``, read from the launcher's environment.

    Raises
    -------
        RuntimeError: When no known launcher variable is set.
    """
    for name in _RANK_VARIABLES:
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    raise RuntimeError(f"Cannot tell this process's MPI rank: none of {', '.join(_RANK_VARIABLES)} is set.")


def _load_meshes(path: Path) -> tuple[PolygonMesh, PolygonMesh]:
    """Read the source and target meshes written by `compute_weights_yac`."""
    with np.load(path) as data:
        source, target = (
            PolygonMesh(**{k: data[f"{side}_{k}"] for k in _MESH_FIELDS}) for side in ("source", "target")
        )
    return source, target


def _main(argv: list[str]) -> None:
    """Run one MPI process of `compute_weights_yac`: ``MESHES WEIGHTS METHOD``."""
    meshes, weights_path, method = argv
    if method not in {"nearest", "conservative"}:
        raise ValueError("Only 'nearest' and 'conservative' are supported.")
    source_mesh, target_mesh = _load_meshes(Path(meshes)) if _mpi_rank() == 0 else (None, None)
    _write_weights(
        _require_yac(),
        source_mesh=source_mesh,
        target_mesh=target_mesh,
        weights_path=Path(weights_path),
        method=method,  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    _main(sys.argv[1:])
