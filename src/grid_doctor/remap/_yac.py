"""Generate HEALPix weight files with YAC.

Turns the source and target [`PolygonMesh`][grid_doctor._geometry.mesh.PolygonMesh]
objects into YAC grids and computes the weights with the ``yac.core``
Python interface (``pip install yac``), writing a YAC weight file
(SCRIP-like ``src_address``/``dst_address``/``remap_matrix``) that
[`apply_weight_file`][grid_doctor.remap.apply_weight_file] reads like an
ESMF one.

The methods match the ESMF ones grid-doctor uses:

- ``"conservative"``: first-order conservative with destination-area
  normalisation, keeping partly covered target cells (ESMF ``CONSERVE``
  with ``DSTAREA``).
- ``"nearest"``: one nearest source cell centre per target cell centre
  (ESMF ``NEAREST_STOD``).

Cell edges are great circles, as in ESMF, so both backends see the same
geometry.  The weights are computed on a single process.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from pathlib import Path
from types import ModuleType

import numpy as np

from .._geometry.mesh import PolygonMesh
from ..types import RemapMethod

MIN_YAC_VERSION: tuple[int, int] = (3, 23)
"""Oldest supported YAC; older ones abort the interpreter at exit unless ``mpi4py`` is imported first."""

_INSTALL_HINT = "pip install 'yac>=3.23'"


def _parse_version(version: str) -> tuple[int, int] | None:
    """Return ``(major, minor)`` of *version*, or ``None`` if it does not start with them."""
    match = re.match(r"(\d+)\.(\d+)", version)
    return (int(match[1]), int(match[2])) if match else None


def _require_yac() -> ModuleType:
    """Import and return ``yac.core``, checking the installed version first.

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
    return importlib.import_module("yac.core")


def yac_version() -> str:
    """Return the version of the installed ``yac`` package, or ``"unknown"``.

    Read from the package metadata: importing ``yac.core`` would initialise MPI.
    """
    try:
        return importlib.metadata.version("yac")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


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


def _basic_grid(yac_core: ModuleType, name: str, mesh: PolygonMesh) -> object:
    """Build a ``yac.core.BasicGrid`` with great-circle edges from *mesh*.

    Node latitudes are clipped to ``[-90, 90]``: bounds inferred for grids
    with cell centres on a pole reach past it, which ESMF tolerates and
    YAC rejects.  Cell global ids are the mesh face numbers, so the weight
    file addresses are ``face + 1``.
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
    grid.set_global_index(yac_core.yac_location.YAC_LOC_CELL, np.arange(mesh.face_count))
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


def compute_weights_yac(
    *,
    source_mesh: PolygonMesh,
    target_mesh: PolygonMesh,
    weights_path: Path,
    method: RemapMethod,
) -> Path:
    """Compute weights with YAC and write them to *weights_path*.

    Parameters
    -------
        source_mesh: Source polygon mesh.
        target_mesh: Target polygon mesh (HEALPix, nested order).
        weights_path: Output YAC weight file.
        method: ``"nearest"`` or ``"conservative"``.

    Returns
    -------
        Path to the generated weight file.

    Raises
    -------
        ValueError: When *method* is not supported or a mesh is invalid.
    """
    if method not in {"nearest", "conservative"}:
        raise ValueError("Only 'nearest' and 'conservative' are supported.")
    yac_core = _require_yac()
    centres = method == "nearest"
    # Every YAC object lives in this frame only: destroying them after
    # YAC finalised MPI at interpreter exit fails.
    src_grid = _basic_grid(yac_core, "grid_doctor_source", source_mesh)
    tgt_grid = _basic_grid(yac_core, "grid_doctor_target", target_mesh)
    src_field = _interp_field(yac_core, src_grid, source_mesh, centres=centres)
    tgt_field = _interp_field(yac_core, tgt_grid, target_mesh, centres=centres)
    stack = _interpolation_stack(yac_core, method)
    weights = yac_core.compute_weights(stack, src_field, tgt_field)
    weights.write_to_file(
        str(weights_path),
        "grid_doctor_source",
        "grid_doctor_target",
        source_mesh.face_count,
        target_mesh.face_count,
        on_existing=yac_core.yac_weight_file_on_existing.YAC_WEIGHT_FILE_OVERWRITE,
    )
    del weights, stack, src_field, tgt_field, src_grid, tgt_grid
    return weights_path
