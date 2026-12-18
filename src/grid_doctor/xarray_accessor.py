"""xarray accessors: ``ds.gd`` on datasets and ``dt.gd`` on pyramids.

Importing ``grid_doctor`` registers both, so grid-doctor's functions can be
called as methods.  Each method calls the function of the same name (or,
for the stores, the matching pyramid function) and returns its result;
nothing is stored on the accessor.

```python
import grid_doctor as gd  # registers ds.gd and dt.gd

level = ds.gd.get_healpix_level()          # level matching the resolution
pyramid = ds.gd.create_healpix_pyramid()   # {level: Dataset}
hpx = ds.gd.regrid_to_healpix(level)       # one level
hpx.gd.save_store("s3://bucket/tas")       # writes level_<n>.zarr
alps = hpx.gd.select_bbox(lon=(5, 17), lat=(43, 49))

dt = xr.DataTree.from_dict({f"level_{n}": lvl for n, lvl in pyramid.items()})
dt.gd.save_store("s3://bucket/tas.zarr", structure="multiscales")
```

For large conversions on an HPC system,
[`init_pyramid_store`][grid_doctor.xarray_accessor.DatasetAccessor.init_pyramid_store]
and [`write_pyramid_task`][grid_doctor.xarray_accessor.DatasetAccessor.write_pyramid_task]
split the work into tasks, e.g. one per Slurm array-job element.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Unpack, cast

import xarray as xr

if TYPE_CHECKING:
    from .io import PyramidManifest, WriteTask
    from .weights import SourceDescription

from ._geometry.coords import get_latlon_resolution
from ._geometry.healpix import resolution_to_healpix_level
from .io import chunk_pyramid, init_pyramid_store, save_pyramid, write_pyramid_task
from .metadata import LEVEL_PREFIX, HealpixMetadata, has_healpix_metadata
from .pyramid import create_healpix_pyramid
from .remap import apply_weight_file, compute_healpix_weights, regrid_to_healpix
from .select import _DEFAULT_QUERY_DELTA, attach_cell_coords, select_bbox, select_cells, select_cone
from .types import (
    ApplyBackend,
    ChunkOptions,
    CoarsenMode,
    Ellipsoid,
    IndexingScheme,
    InitStoreOptions,
    Int64Array,
    MissingPolicy,
    PyramidEncoding,
    PyramidInitOptions,
    PyramidOptions,
    PyramidTaskOptions,
    RegridOptions,
    RemapMethod,
    S3Options,
    SaveOptions,
    SourceKind,
    SourceUnits,
    ValidFraction,
)

logger = logging.getLogger(__name__)


ACCESSOR_NAME = "gd"
"""Attribute under which the accessors are registered."""


@xr.register_dataset_accessor(ACCESSOR_NAME)
class DatasetAccessor:
    """grid-doctor methods on an ``xarray.Dataset`` (``ds.gd``)."""

    def __init__(self, ds: xr.Dataset) -> None:  # noqa: D107
        self._ds = ds

    def regrid_to_healpix(
        self,
        level: int | None = None,
        *,
        indexing_scheme: IndexingScheme = "nested",
        method: RemapMethod = "conservative",
        source_units: SourceUnits = "auto",
        weights_path: str | Path | None = None,
        missing_policy: MissingPolicy = "renormalize",
        backend: ApplyBackend = "auto",
        grid: xr.Dataset | None = None,
        source_kind: SourceKind = "auto",
        ignore_unmapped: bool | None = None,
        large_file: bool = True,
        prefer_offline: bool | None = None,
        nproc: int = 1,
        esmf_regrid_weightgen: str = "ESMF_RegridWeightGen",
        keep_intermediates: bool = False,
        workdir: str | Path | None = None,
        spectral_transform_command: list[str] | tuple[str, ...] | None = None,
        cell_chunks: int | Literal["auto"] | None = "auto",
        ellipsoid: Ellipsoid | None = None,
    ) -> xr.Dataset:
        """Regrid this dataset to a HEALPix target grid.

        Parameters
        ----------
        level:
            HEALPix refinement level. Derived from the grid resolution when
            omitted.
        indexing_scheme:
            HEALPix cell order of the result, ``"nested"`` (default) or
            ``"ring"``.  Pyramids, coarsening and the region selection
            methods need nested ordering.
        method:
            ``"nearest"`` or ``"conservative"``.
        source_units:
            Coordinate units for the source grid.
        weights_path:
            Optional existing or target weight file. When omitted, the
            weights come from the default
            [`WeightsStore`][grid_doctor.weights.WeightsStore] (see
            [`cached_weights`][grid_doctor.weights.cached_weights]): computed
            once, then reused.
        missing_policy:
            How NaN values in the source grid are treated.
            ``"renormalize"`` (default) excludes NaN source cells and
            rescales the remaining weights so that a target cell is valid
            whenever at least one source cell contributes, which suits
            most continuous fields.  ``"propagate"`` sets a target
            cell to NaN if any contributing source cell is NaN, which is
            useful for strict budget-closure checks but very aggressive along
            coastlines and data edges.  See
            [`apply_weight_file`][grid_doctor.remap.apply_weight_file]
            for a detailed description.
        backend:
            Application backend (``"auto"``, ``"scipy"``, ``"numba"``).
        grid:
            Optional external geometry dataset.
        source_kind:
            Explicit source representation or ``"auto"``.
        ignore_unmapped:
            Ignore unmapped destination cells.
        large_file:
            Forwarded to the in-memory ESMPy workflow.
        prefer_offline:
            Force or disable the offline ESMF path.
        nproc:
            Number of MPI ranks for the offline path.
        esmf_regrid_weightgen:
            Name or path of the offline ESMF executable.
        keep_intermediates:
            Keep intermediate mesh files.
        workdir:
            Working directory for offline intermediate files.
        spectral_transform_command:
            External command for ``source_kind="spectral"``.
        cell_chunks:
            Output chunk size along ``cell`` for dask-backed input, see
            [`apply_weight_file`][grid_doctor.remap.apply_weight_file].
            Coarser pyramid levels keep the same chunk size.
        ellipsoid:
            Ellipsoid of the HEALPix geometry, ``"sphere"`` or ``"WGS84"``.
            New weights are generated on it, by default on
            ``grid_doctor.config.ellipsoid``.  An existing
            *weights_path* keeps the ellipsoid it was generated on; a
            different explicit value raises ``ValueError``.

        Returns
        -------
        pathlib.Path
            Path to the generated NetCDF weight file.

        Examples
        --------
        ```python
        hpx = ds.gd.regrid_to_healpix()               # level from the source resolution
        hpx = ds.gd.regrid_to_healpix(9)
        hpx = landuse.gd.regrid_to_healpix(9, method="nearest")
        hpx = ocean.gd.regrid_to_healpix(8, missing_policy="propagate")
        ```
        """
        return regrid_to_healpix(
            self._ds,
            level,
            indexing_scheme=indexing_scheme,
            method=method,
            source_units=source_units,
            weights_path=weights_path,
            missing_policy=missing_policy,
            backend=backend,
            grid=grid,
            source_kind=source_kind,
            ignore_unmapped=ignore_unmapped,
            large_file=large_file,
            prefer_offline=prefer_offline,
            nproc=nproc,
            esmf_regrid_weightgen=esmf_regrid_weightgen,
            keep_intermediates=keep_intermediates,
            workdir=workdir,
            spectral_transform_command=spectral_transform_command,
            cell_chunks=cell_chunks,
            ellipsoid=ellipsoid,
        )

    def create_healpix_pyramid(
        self,
        max_level: int | None = None,
        min_level: int = 0,
        *,
        coarsen_mode: CoarsenMode = "auto",
        min_valid_fraction: float = 0.5,
        valid_fraction: ValidFraction = False,
        **kwargs: Unpack[RegridOptions],
    ) -> dict[int, xr.Dataset]:
        """Create a multi-resolution HEALPix pyramid.

        The dataset is first remapped to *max_level* with
            [`regrid_to_healpix`][grid_doctor.remap.regrid_to_healpix].
        For nested output ordering, lower levels are derived efficiently
        with
            [`coarsen_healpix`][grid_doctor.coarsen_healpix].
        For ring ordering, each lower level is regenerated directly from
            the source dataset.

        For dask-backed input the result is lazy and chunked along ``cell``
            (``cell_chunks``, forwarded to
            [`regrid_to_healpix`][grid_doctor.remap.regrid_to_healpix]); coarser
            levels keep that chunk size.  Every level builds on the finest one,
            so write the pyramid with
            [`save_pyramid`][grid_doctor.save_pyramid], which computes
            all levels in one pass.  Calling ``.compute()`` per level instead
            regrids the source once per level.

        Parameters
            ----------
        max_level:
            Finest HEALPix level.
        min_level:
            Coarsest HEALPix level to keep.
        coarsen_mode:
            Coarsening strategy for building lower pyramid levels.
            ``"mean"`` for continuous data, ``"mode"`` for categorical,
            ``"auto"`` to infer from the remapping method.
        min_valid_fraction:
            Minimum fraction of valid children for a parent cell to be
            valid.  Default ``0.5``.
        valid_fraction:
            Store ``<name>_valid_fraction`` next to the selected variables on
        every level: the fraction of valid finest-level cells under each
            cell, as float32, linked via the CF ``ancillary_variables``
            attribute.  Cell values are means over their valid area, so
            global or regional means over a coarse level need these weights,
            e.g. ``ds.sst.weighted(ds.sst_valid_fraction.fillna(0)).mean("cell")``.

            ``False`` (default) stores nothing.  ``True`` gives every cell
            variable a fraction of its full shape (correct for masks that
            change over time or height).  ``"static"`` stores one ``cell``-only
            fraction from the first slice along all other dimensions -- small,
            but only correct when the mask never changes (e.g. land/sea).
            A list of names selects variables (full shape); a mapping such as
            ``{"sst": "static", "ice": True}`` sets the shape per variable.
            Requires nested ordering.
        **kwargs:
            Forwarded to
            [`regrid_to_healpix`][grid_doctor.remap.regrid_to_healpix].

        Returns
            -------
            dict[int, xarray.Dataset]
            Pyramid keyed by level.

        Examples
        --------
        ```python
        pyramid = ds.gd.create_healpix_pyramid()          # finest level from the resolution
        pyramid = ds.gd.create_healpix_pyramid(9, 3)      # levels 9 down to 3
        gd.save_pyramid(pyramid, "/work/ab1234/t2m")

        classes = landuse.gd.create_healpix_pyramid(9, method="nearest")
        sst = ocean.gd.create_healpix_pyramid(8, valid_fraction=["sst"])
        ```
        """
        return create_healpix_pyramid(
            self._ds,
            max_level=max_level,
            min_level=min_level,
            coarsen_mode=coarsen_mode,
            min_valid_fraction=min_valid_fraction,
            valid_fraction=valid_fraction,
            **kwargs,
        )

    def compute_healpix_weights(
        self,
        level: int,
        *,
        method: RemapMethod = "conservative",
        indexing_scheme: IndexingScheme = "nested",
        source_units: SourceUnits = "auto",
        weights_path: str | Path | None = None,
        grid: xr.Dataset | None = None,
        source_kind: SourceKind = "auto",
        ignore_unmapped: bool | None = None,
        large_file: bool = True,
        prefer_offline: bool | None = None,
        nproc: int = 1,
        esmf_regrid_weightgen: str = "ESMF_RegridWeightGen",
        keep_intermediates: bool = False,
        workdir: str | Path | None = None,
        spectral_transform_command: list[str] | tuple[str, ...] | None = None,
        ellipsoid: Ellipsoid | None = None,
        source_description: SourceDescription | None = None,
    ) -> Path:
        """Generate a reusable NetCDF weight file for HEALPix remapping.

        Parameters
        ----------
        level:
            HEALPix refinement level.  ``nside = 2**level``.
        method:
            ``"nearest"`` or ``"conservative"``.
        indexing_scheme:
            HEALPix cell order of the weights, ``"nested"`` (default) or
            ``"ring"``.  Weights for the default path are always stored
            nested; ``"ring"`` writes ring-order rows only to an explicit
            *weights_path*.
        source_units:
            Unit convention of the source coordinates.
        weights_path:
            Output NetCDF file. Defaults to the local weights directory in the
            [`WeightsRef`][grid_doctor.weights.WeightsRef] layout (see
            [`local_weights_dir`][grid_doctor.weights.local_weights_dir]), so
            the same weights always land at the same path.
        grid:
            Optional external geometry dataset.
        source_kind:
            Explicit source representation or ``"auto"``.
        ignore_unmapped:
            Ignore unmapped destination cells.
        large_file:
            Forwarded to the in-memory ESMPy workflow.
        prefer_offline:
            Force or disable the offline ESMF path.
        nproc:
            Number of MPI ranks for the offline path.
        esmf_regrid_weightgen:
            Name or path of the offline ESMF executable.
        keep_intermediates:
            Keep intermediate mesh files.
        workdir:
            Working directory for offline intermediate files.
        spectral_transform_command:
            External command for ``source_kind="spectral"``.
        ellipsoid:
            Ellipsoid of the HEALPix geometry, ``"sphere"`` or
            ``"WGS84"``.  Defaults to ``grid_doctor.config.ellipsoid``.
        source_description:
            Description of *ds* from
            [`describe_source`][grid_doctor.weights.describe_source],
            e.g. when the caller already built one to look the weights up;
            skips describing the source again.

        Returns
        -------
        pathlib.Path
            Path to the generated NetCDF weight file.

        See Also
        --------
        [`apply_weight_file`][grid_doctor.remap.apply_weight_file]:
            Apply a previously generated weight file.

        Examples
        --------
        ```python
        path = ds.gd.compute_healpix_weights(9)
        path = ds.gd.compute_healpix_weights(12, prefer_offline=True, nproc=128)
        hpx = other.gd.apply_weight_file(path)
        ```
        """
        return compute_healpix_weights(
            self._ds,
            level,
            method=method,
            indexing_scheme=indexing_scheme,
            source_units=source_units,
            weights_path=weights_path,
            grid=grid,
            source_kind=source_kind,
            ignore_unmapped=ignore_unmapped,
            large_file=large_file,
            prefer_offline=prefer_offline,
            nproc=nproc,
            esmf_regrid_weightgen=esmf_regrid_weightgen,
            keep_intermediates=keep_intermediates,
            workdir=workdir,
            spectral_transform_command=spectral_transform_command,
            ellipsoid=ellipsoid,
            source_description=source_description,
        )

    def apply_weight_file(
        self,
        weights_path: str | Path,
        *,
        missing_policy: MissingPolicy = "renormalize",
        grid: xr.Dataset | None = None,
        source_dims: tuple[str, ...] | None = None,
        source_units: SourceUnits = "auto",
        backend: ApplyBackend = "auto",
        cell_chunks: int | Literal["auto"] | None = "auto",
        ellipsoid: Ellipsoid | None = None,
        indexing_scheme: IndexingScheme | None = None,
        target_level: int | Literal["auto"] | None = None,
        ignore_unmapped: bool = True,
    ) -> xr.Dataset:
        """Apply a previously generated ESMF weight file.

        Uses the batched engine in
        `grid_doctor.remap._sparse` which replaces per-slice
        ``vectorize=True`` with a single batched sparse matmul for a
        typical 10–50× speedup.

        Parameters
        ----------
        weights_path:
            Path to the NetCDF weight file.
        missing_policy:
            Strategy for handling NaN (missing) values in the source
            grid during weight application.

            ``"renormalize"`` (default)
                Source cells that are NaN are excluded from the
                weighted sum and the weights of the remaining valid
                source cells are rescaled so they sum to 1.  A target
                cell receives a valid value as long as **at least one**
                contributing source cell is valid.  This is the right
                choice for most climate fields: for instance, a
                HEALPix cell on a coastline that partly overlaps land
                (NaN) and partly ocean still receives a valid SST from
                the ocean fraction.

            ``"propagate"``
                If **any** contributing source cell is NaN, the target
                cell is set to NaN: no partial averages.  Use this
                when completeness of the source coverage matters more
                than spatial coverage of the output, for example when
                computing area-integrated flux budgets where a partial
                average would bias the integral.  Note that this is
                very aggressive: a single NaN source cell at the edge
                of a target cell's footprint is enough to discard it.
                For conservative remapping where a HEALPix cell can
                overlap dozens of source cells, large portions of the
                output along coastlines, swath edges, and orbit gaps
                will be NaN.
        grid:
            Optional grid dataset with source geometry.
        source_dims:
            Optional explicit source dimensions.
        source_units:
            Unit convention for geometry-based inference.
        backend:
            Application backend (``"auto"``, ``"scipy"``, ``"numba"``).

        cell_chunks:
            Chunk size of the output along ``cell`` for dask-backed input.
            Each output chunk is computed from its own slice of weight-matrix
            rows, so no task holds the whole HEALPix field.  ``"auto"`` uses
            ``DEFAULT_CELL_CHUNK`` cells (rounded to a multiple of 4), ``None``
            produces a single chunk.  NumPy-backed input is always computed
            in one piece.
        ellipsoid:
            Ellipsoid the weights must have been generated on.  ``None``
            (default) takes the one recorded in the weight file (a sphere
            for files that record none); the HEALPix cell centres are
            computed on it.
        indexing_scheme:
            HEALPix order of the output, ``"nested"`` or ``"ring"``.
            ``None`` (default) keeps the order of the weight file.  Stored
            weight files are nested; their rows are renumbered for ring
            output, so one file serves both orders.
        target_level:
            Expected HEALPix level. Use ``"auto"`` to resolve it from the
            weight file's metadata or declared target size. The default
            also accepts files describing other target grids.
        ignore_unmapped:
            Set to ``False`` to require a contributing source cell for every
            destination cell.

        Returns
        -------
        xarray.Dataset
            Dataset on the HEALPix target grid with a ``cell`` dimension.

        Examples
        --------
        ```python
        ds_hp = ds_icon.gd.apply_weight_file("icon_to_healpix_d8.nc")
        ```
        """
        return apply_weight_file(
            self._ds,
            weights_path=weights_path,
            missing_policy=missing_policy,
            grid=grid,
            source_dims=source_dims,
            source_units=source_units,
            backend=backend,
            target_level=target_level,
            ignore_unmapped=ignore_unmapped,
            cell_chunks=cell_chunks,
            ellipsoid=ellipsoid,
            indexing_scheme=indexing_scheme,
        )

    def init_pyramid_store(
        self,
        path: str,
        max_level: int | None = None,
        min_level: int = 0,
        **kwargs: Unpack[PyramidInitOptions],
    ) -> PyramidManifest | None:
        """Plan a fan-out conversion of this dataset into a pyramid store.

        Builds the lazy pyramid with
        [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid] and
        passes it to [`init_pyramid_store`][grid_doctor.init_pyramid_store],
        which creates the empty stores and plans the work.  Each task of the
        returned manifest is then written with
        [`write_pyramid_task`][grid_doctor.xarray_accessor.DatasetAccessor.write_pyramid_task],
        typically one Slurm array-job element per task.

        Opening the source is repeated by every task, so for many files it
        pays to open them once and keep a virtual reference (e.g. with
        VirtualiZarr or kerchunk) that later opens read cheaply.

        Parameters
        ----------
        path:
            Target prefix.  An ``"s3://bucket/pyramid"`` URL writes to S3; any
            other value is treated as a local directory path.
        max_level, min_level:
            Levels of the pyramid, as for ``create_healpix_pyramid``.
        **kwargs:
            Options of ``create_healpix_pyramid`` (e.g. ``method``) and of
            ``init_pyramid_store`` (e.g. ``split={"time": 72}``).  Pass the
            pyramid options unchanged to every ``write_pyramid_task`` call:
            the tasks must build the same pyramid the store was planned for.

        Returns
        -------
        PyramidManifest or None
            The plan, with one [`WriteTask`][grid_doctor.WriteTask] per unit
            of work; ``None`` for ``structure="multiscales"``.

        Examples
        --------
        ```python
        options = {"max_level": 9, "method": "conservative"}
        manifest = ds.gd.init_pyramid_store(path, split={"time": 72}, **options)
        # in each array-job element:
        ds.gd.write_pyramid_task(manifest.tasks[i], **options)
        ```
        """
        store_keys = InitStoreOptions.__optional_keys__
        store = cast(InitStoreOptions, {key: value for key, value in kwargs.items() if key in store_keys})
        build = cast(PyramidOptions, {key: value for key, value in kwargs.items() if key not in store_keys})
        pyramid = create_healpix_pyramid(self._ds, max_level, min_level, **build)
        return init_pyramid_store(pyramid, path, **store)

    def write_pyramid_task(
        self,
        task: WriteTask,
        max_level: int | None = None,
        min_level: int = 0,
        **kwargs: Unpack[PyramidTaskOptions],
    ) -> WriteTask:
        """Convert and write one task of a store planned with ``init_pyramid_store``.

        Selects the task's region of this dataset first (along the split
        dimensions, e.g. its time steps), builds the pyramid of only that
        slice with [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid],
        and writes it with [`write_pyramid_task`][grid_doctor.write_pyramid_task].
        So each task reads and regrids only its own part of the source.

        Parameters
        ----------
        task:
            The work unit, as taken from ``manifest.tasks``.
        max_level, min_level:
            Levels of the pyramid: the same as for ``init_pyramid_store``.
        **kwargs:
            The same pyramid options as for ``init_pyramid_store``, plus
            ``s3_options`` for the target store.

        Returns
        -------
        WriteTask
            *task* itself, after its data has been written.

        Examples
        --------
        ```python
        options = {"max_level": 10, "method": "conservative"}
        manifest = gd.load_manifest("/work/ab1234/icon")
        task = manifest.tasks[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        ds.gd.write_pyramid_task(task, **options)       # same options as for the init
        ```
        """
        build = cast(PyramidOptions, {key: value for key, value in kwargs.items() if key != "s3_options"})
        region = {dim: index for dim, index in task.isel().items() if dim in self._ds.dims}
        pyramid = create_healpix_pyramid(self._ds.isel(region), max_level, min_level, **build)
        return write_pyramid_task(pyramid, task, kwargs.get("s3_options"))

    def get_healpix_level(self) -> int:
        """Return the HEALPix level of the dataset.

        For HEALPix data, the level recorded in its metadata.  For other
        grids, the level matching their estimated horizontal resolution
        (resolution_to_healpix_level(get_latlon_resolution(ds))).

        Examples
        --------
        ```python
        xr.open_dataset("era5_t2m.nc").gd.get_healpix_level()     # 8 for 0.25 degrees
        ds.gd.regrid_to_healpix(6).gd.get_healpix_level()          # 6, from the metadata
        ```
        """
        if has_healpix_metadata(self._ds):
            return HealpixMetadata.from_dataset(self._ds).grid.level
        return resolution_to_healpix_level(self.get_latlon_resolution())

    def select_cells(
        self,
        cells: Int64Array | list[int],
        *,
        level: int | None = None,
        load: bool = True,
    ) -> xr.Dataset:
        """Extract the given HEALPix cells from the dataset.

        Works on dense datasets (positional index equals cell ID, with or
        without materialised coordinates) and on compact subsets (``cell``
        coordinate holds actual IDs).  Contiguous ID runs are read as
        contiguous slices, so a spatially compact selection touches only
        the chunks it needs.

        Parameters
        ----------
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
        three = level.gd.select_cells([1000, 1001, 1002])
        same = precip.gd.select_cells(alps.cell.values)
        ```
        """
        return select_cells(
            self._ds,
            cells,
            level=level,
            load=load,
        )

    def select_bbox(
        self,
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
        alps = level.gd.select_bbox(lon=(5, 17), lat=(43, 49))
        europe = level.gd.select_bbox(lon=(-10, 30), lat=(35, 70), load=False)
        ```
        """
        return select_bbox(
            self._ds,
            lon=lon,
            lat=lat,
            level=level,
            query_delta=query_delta,
            load=load,
        )

    def select_cone(
        self,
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
        berlin = level.gd.select_cone(lon=13.41, lat=52.52, radius=0.5)   # degrees
        ```
        """
        return select_cone(
            self._ds,
            lon=lon,
            lat=lat,
            radius=radius,
            level=level,
            query_delta=query_delta,
            load=load,
        )

    def attach_cell_coords(
        self,
        cells: Int64Array,
        *,
        level: int,
        attrs: Mapping[Hashable, object] | None = None,
    ) -> xr.Dataset:
        """Attach computed cell coordinates to a compact subset.

        HEALPix coordinates are a pure function of the cell index; stores
        written with ``write_coords=False`` carry none, and this method
        reconstructs them for exactly the cells at hand, on the ellipsoid
        recorded in the dataset (the configured one if it has no HEALPix
        metadata).

        Parameters
        ----------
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
        part = level16.isel(cell=slice(0, 1_000_000))
        part = part.gd.attach_cell_coords(np.arange(0, 1_000_000), level=16)
        ```
        """
        return attach_cell_coords(self._ds, cells, level=level, attrs=attrs)

    def get_latlon_resolution(self) -> float:
        """Estimate the horizontal resolution of the dataset in degrees.

        Returns
        -------
        float
            Approximate grid spacing in degrees.

        Examples
        --------
        ```python
        ds.gd.get_latlon_resolution()   # e.g. 0.25 for ERA5
        ```

        See Also
        --------
        [`get_healpix_level`][grid_doctor.xarray_accessor.DatasetAccessor.get_healpix_level]:
            The HEALPix level matching the resolution.
        """
        return get_latlon_resolution(self._ds)

    def chunk_for_store(self, **kwargs: Unpack[ChunkOptions]) -> tuple[xr.Dataset, PyramidEncoding]:
        """Rechunk HEALPix data for writing and return the store encoding.

        Calls [`chunk_pyramid`][grid_doctor.chunk_pyramid] with this
        dataset as its only level, the level recorded in its HEALPix
        metadata: neighbouring cells are grouped into chunks of about
        16 MiB and those into shards of up to 256 MiB.

        Parameters
        ----------
        **kwargs:
            Options of [`chunk_pyramid`][grid_doctor.chunk_pyramid], e.g.
            ``chunk_mib``, ``shard_mib`` or ``ntime``.

        Returns
        -------
        tuple[xr.Dataset, PyramidEncoding]
            The rechunked dataset and the encoding ``{level: {...}}`` for
            [`save_store`][grid_doctor.xarray_accessor.DatasetAccessor.save_store].

        Raises
        ------
        ValueError
            If the dataset has no HEALPix metadata.

        Examples
        --------
        ```python
        hpx, encoding = ds.gd.regrid_to_healpix(9).gd.chunk_for_store()
        hpx.gd.save_store("s3://bucket/tas", zarr_format=3, encoding=encoding)
        ```
        """
        if not has_healpix_metadata(self._ds):
            raise ValueError(
                "chunk_for_store needs HEALPix data with its metadata, as written by "
                "regrid_to_healpix.  Regrid the dataset first, e.g. "
                "ds.gd.regrid_to_healpix(level).gd.chunk_for_store()."
            )
        level = HealpixMetadata.from_dataset(self._ds).grid.level
        chunked, encoding = chunk_pyramid({level: self._ds}, **kwargs)
        return chunked[level], encoding

    def save_store(self, path: str, **kwargs: Unpack[SaveOptions]) -> None:
        """Save HEALPix data as the pyramid level it is.

        Calls [`save_pyramid`][grid_doctor.save_pyramid] with this dataset
        as its only level, the level recorded in its HEALPix metadata.  With
        the default ``structure="flat"`` it is written to
        ``<path>/level_<n>.zarr``.

        Parameters
        ----------
        path:
            Target prefix.  An ``"s3://bucket/pyramid"`` URL writes to S3; any
            other value is treated as a local directory path.
        kwargs:
            Other arguments to be passed to [`save_pyramid`][grid_doctor.save_pyramid].

        Raises
        ------
        ValueError
            If the dataset has no HEALPix metadata, e.g. because it was not
            regridded yet.

        Examples
        --------
        ```python
        ds.gd.regrid_to_healpix(9).gd.save_store("s3://bucket/tas")
        ```
        """
        if not has_healpix_metadata(self._ds):
            raise ValueError(
                "save_store needs HEALPix data with its metadata, as written by "
                "regrid_to_healpix.  Regrid the dataset first, e.g. "
                "ds.gd.regrid_to_healpix(level).gd.save_store(path)."
            )
        level = HealpixMetadata.from_dataset(self._ds).grid.level
        save_pyramid({level: self._ds}, path, **kwargs)


@xr.register_datatree_accessor(ACCESSOR_NAME)
class DataTreeAccessor:
    """grid-doctor methods on an ``xarray.DataTree`` pyramid (``dt.gd``)."""

    def __init__(self, dt: xr.DataTree) -> None:  # noqa: D107
        self._dt = dt

    def _tree_to_pyramid(self) -> dict[int, xr.Dataset]:
        """Return the tree's ``level_<n>`` groups as ``{n: Dataset}``.

        Coordinates stored in the root (e.g. ``time``) are inherited into
        every level.  Other groups are skipped with a warning.

        Raises
        ------
        ValueError
            If the tree has no ``level_<n>`` group.
        """
        pyramid = {}
        for leaf in self._dt.leaves:
            name = leaf.name
            if not name or not name.startswith(LEVEL_PREFIX):
                logger.warning("Invalid group name in datatree, skipping: %s", leaf)
                continue
            suffix = name.removeprefix(LEVEL_PREFIX)
            if suffix.isdigit():
                pyramid[int(suffix)] = leaf.to_dataset(inherit=True)
        if not pyramid:
            raise ValueError(f"DataTree has no {LEVEL_PREFIX}n groups; not a valid grid-doctor structure.")
        return pyramid

    def chunk_for_store(self, **kwargs: Unpack[ChunkOptions]) -> tuple[xr.DataTree, PyramidEncoding]:
        """Rechunk the pyramid for writing and return the store encoding.

        Calls [`chunk_pyramid`][grid_doctor.chunk_pyramid] with the tree's
        ``level_<n>`` groups as the pyramid and puts the rechunked levels
        back into a copy of the tree.

        Parameters
        ----------
        **kwargs:
            Options of [`chunk_pyramid`][grid_doctor.chunk_pyramid], e.g.
            ``chunk_mib``, ``shard_mib`` or ``ntime``.

        Returns
        -------
        tuple[xr.DataTree, PyramidEncoding]
            The rechunked tree and the encoding for
            [`save_store`][grid_doctor.xarray_accessor.DataTreeAccessor.save_store]
            or [`init_store`][grid_doctor.xarray_accessor.DataTreeAccessor.init_store].

        Examples
        --------
        ```python
        dt, encoding = dt.gd.chunk_for_store()
        dt.gd.save_store("s3://bucket/t2m.zarr", zarr_format=3, encoding=encoding)

        dt, encoding = dt.gd.chunk_for_store(ntime=16)      # fan-out, 16 steps per task
        manifest = dt.gd.init_store(path, zarr_format=3, encoding=encoding, split={"time": 16})
        ```
        """
        chunked, encoding = chunk_pyramid(self._tree_to_pyramid(), **kwargs)
        tree = self._dt.copy()
        for node in tree.leaves:
            suffix = (node.name or "").removeprefix(LEVEL_PREFIX)
            if not (node.name or "").startswith(LEVEL_PREFIX) or not suffix.isdigit():
                continue
            level = int(suffix)
            inherited = set(node.to_dataset(inherit=True).variables) - set(node.to_dataset(inherit=False).variables)
            node.dataset = chunked[level].drop_vars(inherited)
        return tree, encoding

    def save_store(self, path: str, **kwargs: Unpack[SaveOptions]) -> None:
        """Save the pyramid with [`save_pyramid`][grid_doctor.save_pyramid].

        The tree's ``level_<n>`` groups are the pyramid's levels.  With the
        default ``structure="flat"``, each level is written as its own store
        ``<path>/level_<n>.zarr``; with ``structure="multiscales"``, as one
        store with a group per level.

        Parameters
        ----------
        path:
            Target prefix.  An ``"s3://bucket/pyramid"`` URL writes to S3; any
            other value is treated as a local directory path.
        kwargs:
            Other arguments to be passed to [`save_pyramid`][grid_doctor.save_pyramid].

        Examples
        --------
        ```python
        pyramid = ds.gd.create_healpix_pyramid()
        dt = xr.DataTree.from_dict({f"level_{n}": level for n, level in pyramid.items()})
        dt.gd.save_store("s3://bucket/t2m.zarr", structure="multiscales")
        dt.gd.save_store("/work/ab1234/t2m")                    # one store per level
        ```
        """
        save_pyramid(self._tree_to_pyramid(), path, **kwargs)

    def init_store(self, path: str, **kwargs: Unpack[InitStoreOptions]) -> PyramidManifest | None:
        """Create the empty stores of the pyramid and plan the work to fill them.

        Step one of a fan-out write; see
        [`init_pyramid_store`][grid_doctor.init_pyramid_store], which this
        calls with the tree's ``level_<n>`` groups as the pyramid.  Each
        task of the returned manifest is then written with
        [`write_store_task`][grid_doctor.xarray_accessor.DataTreeAccessor.write_store_task].

        Parameters
        ----------
        path:
            Target prefix.  An ``"s3://bucket/pyramid"`` URL writes to S3; any
            other value is treated as a local directory path.
        **kwargs:
            Options of [`init_pyramid_store`][grid_doctor.init_pyramid_store],
            e.g. ``split={"time": 72}``.

        Returns
        -------
        PyramidManifest or None
            The plan, with one [`WriteTask`][grid_doctor.WriteTask] per unit
            of work; ``None`` for ``structure="multiscales"``.

        Examples
        --------
        ```python
        manifest = dt.gd.init_store("s3://bucket/tas", split={"time": 72})
        for task in manifest.tasks:          # one array-job element each
            dt.gd.write_store_task(task)
        ```
        """
        return init_pyramid_store(self._tree_to_pyramid(), path, **kwargs)

    def write_store_task(self, task: WriteTask, s3_options: S3Options | None = None) -> WriteTask:
        """Write one task of a store planned with ``init_store``.

        Calls [`write_pyramid_task`][grid_doctor.write_pyramid_task] with
        the tree's ``level_<n>`` groups as the pyramid; the task's region is
        selected there.

        Parameters
        ----------
        task:
            The work unit, as taken from ``manifest.tasks``.
        s3_options:
            Options for :class:`s3fs.S3FileSystem`.

        Returns
        -------
        WriteTask
            *task* itself, after its data has been written.

        Examples
        --------
        ```python
        manifest = dt.gd.init_store("/work/ab1234/t2m", split={"time": 240})
        for task in manifest.tasks:
            dt.gd.write_store_task(task)
        ```
        """
        return write_pyramid_task(self._tree_to_pyramid(), task, s3_options)


__all__ = ["ACCESSOR_NAME", "DataTreeAccessor", "DatasetAccessor"]
