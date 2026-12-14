"""Rank-0 setup of a batch run: source, template pyramid, store and weights."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dask.array as da
import h5py
import numpy as np
import xarray as xr

from .._geometry.coords import _get_unstructured_vertices, get_latlon_resolution
from .._geometry.healpix import _attach_healpix_coords, resolution_to_healpix_level
from ..io import init_pyramid_store
from ..io._fanout import IfExists
from ..metadata import CELL_DIM, HealpixGrid
from ..pyramid._kernels import _coarsen_array_mode
from ..pyramid._levels import coarse_levels, resolve_coarsen_mode
from ..remap._esmf import annotate_weights, weights_attrs, yac_backend_attrs
from ..types import CoarsenMode, Ellipsoid, RemapMethod, S3Options, SourceUnits
from ..weights import SourceDescription, WeightsDescription, WeightsStore, describe_source

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    """Everything every rank needs to know about a run, decided on rank 0.

    Attributes
    -------
        manifest_json: The store's manifest.
        todo: Ids of the tasks still to write.
        max_level: Finest HEALPix level.
        min_level: Coarsest HEALPix level.
        ellipsoid: Ellipsoid of the HEALPix grid.
        method: Remapping method.
        coarsen_mode: Resolved coarsening mode (``"mean"`` or ``"mode"``).
        min_valid_fraction: Minimum valid fraction for coarse cells.
        n_source: Number of source cells.
        source_dims: Source dimensions in flattening order.
        weights_file: YAC-readable weight file to reuse, or ``None`` to
            compute the weights.
        new_weights_file: Where to write newly computed weights for the
            store, or ``None``.
    """

    manifest_json: str
    todo: tuple[str, ...]
    max_level: int
    min_level: int
    ellipsoid: Ellipsoid
    method: RemapMethod
    coarsen_mode: CoarsenMode
    min_valid_fraction: float
    n_source: int
    source_dims: tuple[str, ...]
    weights_file: str | None
    new_weights_file: str | None


def open_source(paths: Sequence[str], variables: Sequence[str] | None) -> xr.Dataset:
    """Open the input files lazily as one dataset, keeping only *variables* (all when ``None``)."""
    if len(paths) == 1:
        ds = xr.open_dataset(paths[0], chunks={})
    else:
        ds = xr.open_mfdataset(paths, combine="by_coords", data_vars="minimal", coords="minimal", compat="override")
    if variables:
        missing = sorted(set(variables) - set(map(str, ds.data_vars)))
        if missing:
            raise ValueError(f"Variables {missing} are not in the input.")
        ds = ds[list(variables)]
    return ds


def describe(
    ds: xr.Dataset, *, grid: xr.Dataset | None, source_units: SourceUnits, level: int | None
) -> tuple[SourceDescription, int]:
    """Describe the source geometry and resolve the finest level."""
    source = describe_source(ds, grid=grid, source_units=source_units)
    if level is None:
        level = resolution_to_healpix_level(get_latlon_resolution(source.geometry))
        logger.info("Using HEALPix level %d from the source resolution", level)
    return source, level


def drop_geometry(ds: xr.Dataset) -> xr.Dataset:
    """Drop the cell vertex and coordinate bounds variables: they describe the source grid, not data."""
    names = {name for name in _get_unstructured_vertices(ds) if name is not None}
    for var in ds.variables.values():
        bounds = var.attrs.get("bounds")
        if isinstance(bounds, str):
            names.add(bounds)
    return ds.drop_vars(sorted(names & set(map(str, ds.variables))))


def remapped_variables(ds: xr.Dataset, source_dims: Sequence[str]) -> list[str]:
    """Return the data variables that have every source dimension; the others are copied as they are."""
    return [str(name) for name, var in ds.data_vars.items() if set(source_dims) <= set(map(str, var.dims))]


def template_pyramid(
    ds: xr.Dataset,
    *,
    source_dims: Sequence[str],
    grid: HealpixGrid,
    min_level: int,
    method: RemapMethod,
    coarsen_mode: CoarsenMode,
    min_valid_fraction: float,
    chunks: dict[str, int],
    cell_chunk: int,
) -> tuple[dict[int, xr.Dataset], list[str]]:
    """Build the lazy pyramid that describes the store: shapes, chunks, coordinates and metadata.

    Its remapped variables are dask zeros that are never computed; they
    only tell [`init_pyramid_store`][grid_doctor.init_pyramid_store] what
    to create.  Variables without the source dimensions are copied as
    they are (and written completely by the init).

    Returns
    -------
        ``(pyramid, copied)``: the pyramid and the names of the copied
        variables.
    """
    remapped = remapped_variables(ds, source_dims)
    if not remapped:
        raise ValueError(f"No data variable has the source dimensions {tuple(source_dims)}.")
    data_vars: dict[str, xr.DataArray] = {}
    for name in remapped:
        var = ds[name]
        batch = [str(d) for d in var.dims if d not in source_dims]
        shape = (*(var.sizes[d] for d in batch), grid.npix)
        chunking = (*(min(chunks.get(d, var.sizes[d]), var.sizes[d]) for d in batch), min(cell_chunk, grid.npix))
        zeros = da.zeros(shape, chunks=chunking, dtype=np.float64)
        data_vars[name] = xr.DataArray(zeros, dims=(*batch, CELL_DIM), attrs=var.attrs)
    copied = [str(name) for name in ds.data_vars if str(name) not in remapped]
    data_vars.update({name: ds[name] for name in copied})
    coords = {str(name): c.variable for name, c in ds.coords.items() if not set(map(str, c.dims)) & set(source_dims)}
    finest = _attach_healpix_coords(xr.Dataset(data_vars, coords=coords, attrs=ds.attrs), grid, method=method)
    pyramid = {grid.level: finest}
    pyramid.update(
        coarse_levels(
            finest,
            max_level=grid.level,
            min_level=min_level,
            coarsen_mode=resolve_coarsen_mode(finest, coarsen_mode),
            min_valid_fraction=min_valid_fraction,
            mode_kernel=_coarsen_array_mode,
        )
    )
    return pyramid, copied


def init_store(
    pyramid: dict[int, xr.Dataset],
    path: str,
    s3_options: S3Options | None,
    *,
    copied: list[str],
    split: dict[str, int],
    zarr_format: int,
    dtype: str | None,
    if_exists: IfExists,
) -> str:
    """Create the level stores and return the manifest as JSON."""
    encoding = None
    if dtype is not None:
        encoding = {
            level: {str(n): {"dtype": dtype} for n, v in ds.data_vars.items() if CELL_DIM in v.dims}
            for level, ds in pyramid.items()
        }
    manifest = init_pyramid_store(
        pyramid,
        path,
        s3_options,
        zarr_format=2 if zarr_format == 2 else 3,
        encoding=encoding,
        materialise=copied or None,
        split=split,
        if_exists=if_exists,
    )
    return manifest.to_json()


def _has_string_attrs(path: Path) -> bool:
    """Whether the NetCDF file *path* has NetCDF-4 string (variable-length) global attributes."""
    with h5py.File(path, "r") as f:
        for name in f.attrs:
            dtype = f.attrs.get_id(name).dtype
            if h5py.check_string_dtype(dtype) is not None and h5py.check_string_dtype(dtype).length is None:
                return True
    return False


def yac_readable(path: Path, workdir: Path) -> Path:
    """Return *path*, or a copy in *workdir* with ``char`` attributes if YAC could not read it.

    Weight files written by older grid-doctor versions store their text
    attributes as NetCDF-4 strings, which YAC's weight-file reader rejects.
    """
    if not _has_string_attrs(path):
        return path
    copy = workdir / path.name
    with xr.open_dataset(path) as weights:
        weights = weights.load()
    weights.attrs = {k: np.bytes_(v.encode()) if isinstance(v, str) else v for k, v in weights.attrs.items()}
    weights.to_netcdf(copy)
    logger.info("Rewrote the attributes of %s for YAC in %s", path, copy)
    return copy


def stored_weights(desc: WeightsDescription, store: WeightsStore, workdir: Path) -> Path | None:
    """Return a YAC-readable local copy of the weights of *desc* from *store*, or ``None``."""
    if not store.exists(desc):
        logger.info("No stored weights for %s; YAC computes them", desc.ref.path)
        return None
    path = store.fetch(desc)
    logger.info("Reusing weights %s", path)
    return yac_readable(path, workdir)


def publish_weights(desc: WeightsDescription, store: WeightsStore, raw: Path) -> None:
    """Annotate the YAC weight file *raw* like grid-doctor's YAC backend does and publish it to *store*.

    Failures are logged, not raised: the run does not depend on them.
    """
    annotated = raw.with_name(f"annotated-{raw.name}")
    try:
        meta = weights_attrs(desc, ring=False, backend_attrs=yac_backend_attrs(), ignore_unmapped=True)
        annotate_weights(
            raw,
            annotated,
            meta,
            n_target=desc.target.npix,
            ring_level=None,
            yac=True,
            ignore_unmapped=True,
        )
        ref = store.publish(desc, annotated)
        logger.info("Stored the weights as %s", ref.path)
    except Exception:  # noqa: BLE001 - storing weights is optional
        logger.warning("Could not store the weights", exc_info=True)
