r"""Region selection for (high-level) HEALPix datasets.

At high HEALPix levels the global cell dimension becomes enormous
(``12 * 4**16`` ≈ 5.2e10 cells at ~100 m resolution) while regional
datasets (a city, an island, a catchment) occupy a vanishing fraction
of it.  Such stores are written without materialised coordinate arrays
(see the ``write_coords`` parameter of
[`save_pyramid`][grid_doctor.save_pyramid]), and *all* access is
region-driven: nobody ever loads the full cell dimension, the same way
nobody downloads a full XYZ tile set.

The selectors in this module exploit the nested-ordering locality
property: every cell at query level :math:`L - \\Delta` corresponds to
exactly one *contiguous* index range :math:`[p \\cdot 4^\\Delta,
(p+1) \\cdot 4^\\Delta)` at level :math:`L`.  A bounding-box query is
answered at the coarse level (via ``healpix_geo``'s coverage searches),
merged into contiguous runs, and read as a handful of contiguous slices,
which map one-to-one onto Zarr chunks when the store is chunked at a
power of four.

The returned subset is the compact ("sparse") representation also
produced by ``bin_to_healpix(..., dense=False)``: the ``cell``
coordinate holds the actual global HEALPix indices, cell-centre
``latitude``/``longitude`` are computed on the fly for exactly the
selected cells, and the dataset is marked sparse (see
[`HealpixMetadata`][grid_doctor.metadata.HealpixMetadata]).

Open high-level stores with ``chunks=None``: with the default dask
chunking, ``xarray`` eagerly builds a chunk-grid description
proportional to the *global* chunk count, which is prohibitive at
level 16 and impossible at level 20.  Plain lazy Zarr-backed arrays
slice in O(selection).
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping
from dataclasses import replace

import numpy as np
import xarray as xr

from ._geometry.healpix import (
    _ellipsoid_or_config,
    _require_healpix_geo_module,
)
from ._geometry.normalise import _canonical_lon
from .metadata import (
    CELL_DIM,
    LAT_VAR,
    LON_VAR,
    HealpixGrid,
    HealpixMetadata,
    Provenance,
    has_healpix_metadata,
)
from .types import Ellipsoid, Int64Array

logger = logging.getLogger(__name__)

_DEFAULT_QUERY_DELTA = 8
"""Default level offset for coverage queries (ranges of ``4**8`` cells)."""


# ===================================================================
# Range machinery
# ===================================================================


def _contiguous_runs(ids: Int64Array) -> list[tuple[int, int]]:
    """Merge sorted cell IDs into ``[start, stop)`` runs of consecutive IDs."""
    if ids.size == 0:
        return []
    ids = np.sort(np.asarray(ids, dtype=np.int64))
    breaks = np.nonzero(np.diff(ids) > 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks, [ids.size - 1]))
    return [(int(ids[a]), int(ids[b]) + 1) for a, b in zip(starts, stops)]


def _parents_to_ranges(parents: Int64Array, delta: int) -> list[tuple[int, int]]:
    """Convert coarse parent IDs into fine-level ``[start, stop)`` ranges."""
    factor = 4**delta
    return [(start * factor, stop * factor) for start, stop in _contiguous_runs(parents)]


def _dataset_level(ds: xr.Dataset, level: int | None) -> int:
    """Resolve the HEALPix level of *ds*."""
    if level is not None:
        return level
    if not has_healpix_metadata(ds):
        raise ValueError("Dataset has no HEALPix grid mapping (`crs`); pass `level=` explicitly.")
    return HealpixMetadata.from_dataset(ds).grid.level


def _dataset_ellipsoid(ds: xr.Dataset) -> Ellipsoid:
    """Return the ellipsoid recorded in *ds*.

    A dataset without HEALPix metadata (selected with an explicit
    ``level=``) records none and gets ``grid_doctor.config.ellipsoid``.
    """
    if has_healpix_metadata(ds):
        return HealpixMetadata.from_dataset(ds).grid.ellipsoid
    return _ellipsoid_or_config(None)


def _require_nested(ds: xr.Dataset) -> None:
    """Range-based selection relies on nested ordering."""
    if not has_healpix_metadata(ds):
        return
    grid = HealpixMetadata.from_dataset(ds).grid
    if grid.indexing_scheme != "nested":
        raise ValueError(f"Region selection requires nested ordering, got {grid.indexing_scheme!r}.")


# ===================================================================
# Subset extraction
# ===================================================================


def select_cells(
    ds: xr.Dataset,
    cells: Int64Array | list[int],
    *,
    level: int | None = None,
    load: bool = True,
) -> xr.Dataset:
    """Extract the given HEALPix cells from a dataset.

    Works on dense datasets (positional index equals cell ID, with or
    without materialised coordinates) and on compact subsets (``cell``
    coordinate holds actual IDs).  Contiguous ID runs are read as
    contiguous slices, so a spatially compact selection touches only
    the chunks it needs.

    Parameters
    ----------
    ds:
        HEALPix dataset, typically opened with
        ``xr.open_zarr(store, chunks=None)``.
    cells:
        Global HEALPix cell IDs to extract (any order; duplicates are
        dropped).
    level:
        HEALPix level override when the dataset has no HEALPix grid
        mapping.
    load:
        Load the selected data into memory (default).  The selection is
        small by construction; that is the point of selecting.

    Returns
    -------
    xarray.Dataset
        Compact subset: ``cell`` coordinate holds the requested IDs,
        cell-centre ``latitude``/``longitude`` are attached, and the
        subset is marked sparse.

    Examples
    --------
    ```python
    three = gd.select_cells(level, [1000, 1001, 1002])

    alps = gd.select_bbox(t2m, lon=(5, 17), lat=(43, 49))
    alps_precip = gd.select_cells(precip, alps.cell.values)   # the same cells
    ```
    """
    _require_nested(ds)
    resolved_level = _dataset_level(ds, level)
    wanted = np.unique(np.asarray(cells, dtype=np.int64))
    if wanted.size == 0:
        raise ValueError("No cells requested.")
    npix = 12 * 4**resolved_level
    if int(wanted[0]) < 0 or int(wanted[-1]) >= npix:
        raise ValueError(f"Cell IDs must be within [0, {npix}) for level {resolved_level}.")

    if "cell" in ds.coords:
        # Compact dataset (or legacy dense store with coordinates):
        # positions are found through the coordinate values.
        coord = np.asarray(ds["cell"].values, dtype=np.int64)
        pos = np.searchsorted(coord, wanted)
        pos = np.clip(pos, 0, coord.size - 1)
        present = coord[pos] == wanted
        if not present.all():
            missing = wanted[~present]
            raise KeyError(
                f"{missing.size} requested cells are not present in the dataset (first missing: {int(missing[0])})."
            )
        pieces = [ds.isel(cell=slice(a, b)) for a, b in _contiguous_runs(pos)]
    else:
        # Dense store without materialised coordinates: positional
        # index *is* the cell ID.
        pieces = [ds.isel(cell=slice(a, b)) for a, b in _contiguous_runs(wanted)]

    subset = pieces[0] if len(pieces) == 1 else xr.concat(pieces, dim="cell", data_vars="minimal", coords="minimal")
    if load:
        subset = subset.load()
    return attach_cell_coords(subset, wanted, level=resolved_level, attrs=ds.attrs)


def select_bbox(
    ds: xr.Dataset,
    *,
    lon: tuple[float, float],
    lat: tuple[float, float],
    level: int | None = None,
    query_delta: int = _DEFAULT_QUERY_DELTA,
    load: bool = True,
) -> xr.Dataset:
    """Extract all cells covering a geographic bounding box.

    The box is rasterised at the coarse level ``level - query_delta``;
    every coarse parent expands to one contiguous fine-level range of
    ``4**query_delta`` cells.  The result therefore *covers* the box
    (cells straddling the edge are included) with read granularity set
    by *query_delta*; align it with the store's chunk exponent for
    reads with zero waste.

    Parameters
    ----------
    ds:
        HEALPix dataset (see [`select_cells`][grid_doctor.select_cells]).
    lon:
        ``(west, east)`` longitude bounds in degrees.
    lat:
        ``(south, north)`` latitude bounds in degrees.
    level:
        HEALPix level override.
    query_delta:
        Level offset for the coverage query.  Larger values mean fewer,
        larger contiguous reads; smaller values follow the box outline
        more tightly.
    load:
        Load the selection into memory (default).

    Returns
    -------
    xarray.Dataset
        Compact subset covering the box.

    Examples
    --------
    ```python
    level = xr.open_zarr("s3://bucket/t2m/level_9.zarr", chunks=None)
    alps = gd.select_bbox(level, lon=(5, 17), lat=(43, 49))
    alps["t2m"].mean("cell")                            # equal-area cells: a plain mean

    lazy = gd.select_bbox(level, lon=(-10, 30), lat=(35, 70), load=False)
    ```
    """
    resolved_level = _dataset_level(ds, level)
    query_level = max(0, resolved_level - query_delta)
    query_grid = HealpixGrid(level=query_level, ellipsoid=_dataset_ellipsoid(ds))
    module, kwargs = _require_healpix_geo_module(query_grid)
    coverage = np.asarray(
        module.zone_coverage(
            (lon[0], lat[0], lon[1], lat[1]),
            query_level,
            flat=True,
            **kwargs,
        )
    )
    parents = coverage[0].astype(np.int64)
    ranges = _parents_to_ranges(parents, resolved_level - query_level)
    logger.info(
        "Bounding box resolves to %d parent cells at level %d (%d contiguous ranges at level %d).",
        parents.size,
        query_level,
        len(ranges),
        resolved_level,
    )
    cells = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in ranges])
    return select_cells(ds, cells, level=resolved_level, load=load)


def select_cone(
    ds: xr.Dataset,
    *,
    lon: float,
    lat: float,
    radius: float,
    level: int | None = None,
    query_delta: int = _DEFAULT_QUERY_DELTA,
    load: bool = True,
) -> xr.Dataset:
    """Extract all cells within *radius* degrees of a centre point.

    Parameters
    ----------
    ds:
        HEALPix dataset (see [`select_cells`][grid_doctor.select_cells]).
    lon, lat:
        Centre coordinates in degrees.
    radius:
        Angular radius in degrees.
    level:
        HEALPix level override.
    query_delta:
        Level offset for the coverage query.
    load:
        Load the selection into memory (default).

    Returns
    -------
    xarray.Dataset
        Compact subset covering the cone.

    Examples
    --------
    ```python
    berlin = gd.select_cone(level, lon=13.41, lat=52.52, radius=0.5)   # degrees
    station = gd.select_cone(level, lon=13.41, lat=52.52, radius=0.05)
    ```
    """
    resolved_level = _dataset_level(ds, level)
    query_level = max(0, resolved_level - query_delta)
    query_grid = HealpixGrid(level=query_level, ellipsoid=_dataset_ellipsoid(ds))
    module, kwargs = _require_healpix_geo_module(query_grid)
    coverage = np.asarray(module.cone_coverage((lon, lat), radius, query_level, flat=True, **kwargs))
    parents = coverage[0].astype(np.int64)
    ranges = _parents_to_ranges(parents, resolved_level - query_level)
    cells = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in ranges])
    return select_cells(ds, cells, level=resolved_level, load=load)


# ===================================================================
# Coordinate reconstruction
# ===================================================================


def attach_cell_coords(
    ds: xr.Dataset,
    cells: Int64Array,
    *,
    level: int,
    attrs: Mapping[Hashable, object] | None = None,
) -> xr.Dataset:
    """Attach computed cell coordinates to a compact subset.

    HEALPix coordinates are a pure function of the cell index; stores
    written with ``write_coords=False`` carry none, and this function
    reconstructs them for exactly the cells at hand, using the ordering
    and earth geometry recorded in *ds*. Without HEALPix metadata it uses
    nested ordering and the configured ellipsoid.

    Parameters
    ----------
    ds:
        Subset whose ``cell`` dimension corresponds to *cells*.
    cells:
        Global HEALPix cell IDs, one per position along ``cell``.
    level:
        HEALPix level of the IDs.
    attrs:
        Optional attribute mapping to merge (e.g. the source store's
        attributes).

    Returns
    -------
    xarray.Dataset
        Subset with ``cell``, ``latitude``, ``longitude``, and ``crs``
        coordinates and grid-doctor metadata, marked sparse.

    Examples
    --------
    ```python
    cells = np.arange(1_000_000, 2_000_000)
    part = level16.isel(cell=slice(1_000_000, 2_000_000))
    part = gd.attach_cell_coords(part, cells, level=16)
    part.latitude, part.longitude
    ```
    """
    cells = np.asarray(cells, dtype=np.int64)
    if ds.sizes.get("cell") != cells.size:
        raise ValueError(f"Dataset has {ds.sizes.get('cell')} cells but {cells.size} IDs were provided.")
    if has_healpix_metadata(ds):
        grid = replace(HealpixMetadata.from_dataset(ds).grid, level=level)
    else:
        grid = HealpixGrid(level=level, ellipsoid=_ellipsoid_or_config(None))
    module, kwargs = _require_healpix_geo_module(grid)
    lon_deg, lat_deg = module.healpix_to_lonlat(cells, level, **kwargs)

    result = ds.assign_coords(
        {
            CELL_DIM: cells,
            LAT_VAR: (CELL_DIM, np.asarray(lat_deg, dtype=np.float64)),
            LON_VAR: (
                CELL_DIM,
                _canonical_lon(np.asarray(lon_deg, dtype=np.float64)),
            ),
        }
    )
    if attrs:
        merged = dict(attrs)
        merged.update(result.attrs)
        result.attrs = merged
    metadata = HealpixMetadata(
        grid,
        Provenance.from_attrs(result.attrs),
        sparse=True,
    )
    return metadata.apply(result)


__all__ = [
    "attach_cell_coords",
    "select_bbox",
    "select_cells",
    "select_cone",
]
