"""Special type definitions.

Shared aliases, so that signatures say what a value is instead of
``Any``.  The only ``Any`` left in grid-doctor's own annotations is the
precision parameter of NumPy's generic float type (``FloatingArray``)
and keyword arguments passed through unchanged to third-party
functions.
"""

from collections.abc import Callable, Collection, Mapping, MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt
import xarray as xr

if TYPE_CHECKING:
    # Only for the ``ZarrArray`` alias: zarr is optional (``grid-doctor[zarr]``).
    import zarr
    from zarr.core.metadata import ArrayV2Metadata, ArrayV3Metadata

FloatingArray: TypeAlias = npt.NDArray[np.floating[Any]]
"""NumPy array of any float precision (``float16`` ... ``float128``)."""

GenericArray: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.generic]]
"""NumPy array of any dtype and shape (without ``Any`` in its type)."""

# Older xarray releases expose Variable as a non-generic class.

BoolArray: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
"""Boolean NumPy array of any shape."""

NumberArray: TypeAlias = npt.NDArray[np.number[Any]]
"""NumPy array of any numeric dtype."""

IndexSlice: TypeAlias = "slice[int | None, int | None, int | None]"
"""An index ``slice`` as used by ``isel`` and zarr regions."""

RegridFunc = Callable[[FloatingArray], FloatingArray]
"""A function regridding one block of values."""

XrVariable: TypeAlias = "xr.Variable[tuple[int, ...], np.dtype[np.generic]]"  # type: ignore[type-arg,unused-ignore]
"""An xarray Variable of any shape and dtype."""

# ---------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------

S3Options: TypeAlias = Mapping[str, object]
"""Keyword arguments for :class:`s3fs.S3FileSystem`, e.g. ``key``,
``secret`` and ``endpoint_url``.  Never stored in a manifest."""

Region: TypeAlias = "dict[str, slice[int | None, int | None, int | None]]"
"""Zarr write region: one slice of the ``cell`` (and other) dimensions."""


ZarrStore: TypeAlias = str | MutableMapping[str, bytes]
"""Where a zarr store lives: a local path or an fsspec mapping (S3)."""

ZarrArray: TypeAlias = "zarr.Array[ArrayV2Metadata] | zarr.Array[ArrayV3Metadata]"
"""A zarr array of format 2 or 3."""

# ---------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------

VarEncoding: TypeAlias = Mapping[str, object]
"""Encoding of one variable as accepted by ``to_zarr``, e.g.
``{"dtype": "int16", "scale_factor": 0.01, "chunks": (24, 4096)}``.

Kept open (not a ``TypedDict``) because zarr and xarray accept many
codec-specific keys (``compressors``, ``filters``, ``serializer``,
``shards``, ...)."""

LevelEncoding: TypeAlias = Mapping[str, VarEncoding]
"""Encodings of one dataset (pyramid level), keyed by variable name."""

PyramidEncoding: TypeAlias = Mapping[int, LevelEncoding]
"""Encodings of a whole pyramid, keyed by HEALPix level."""

EncodingDict: TypeAlias = dict[str, dict[str, object]]
"""A mutable per-variable encoding mapping, as built internally."""

# ---------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------

JSONValue: TypeAlias = "None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]"
"""Any value ``json.loads`` can return."""

RemapMethod = Literal["nearest", "conservative"]
"""Supported weight-generation methods."""

WeightsBackend = Literal["esmf", "yac"]
"""Library that computes weight files: ESMF (ESMPy or ``ESMF_RegridWeightGen``) or YAC (``yac.core``)."""

SourceUnits = Literal["auto", "deg", "rad"]
"""Angular unit convention for source coordinates."""

SourceKind = Literal["auto", "regular", "curvilinear", "unstructured", "spectral"]
"""Explicit source grid classification."""

Ellipsoid = Literal["sphere", "WGS84"]
"""Reference ellipsoid of the HEALPix geometry, as a ``healpix_geo`` name."""

IndexingScheme = Literal["nested", "ring"]
"""HEALPix indexing schemes grid-doctor produces.

``"nested"`` numbers the cells so that the four children of cell ``i``
are ``4i`` to ``4i + 3`` (pyramids, coarsening and the selection
functions rely on that); ``"ring"`` numbers them along rings of
constant latitude.  CF also defines ``nuniq`` and ``zuniq``; grid-doctor
does not write them, so they are rejected rather than half supported."""

CoarsenMode = Literal["mean", "mode", "auto"]
"""Coarsening strategy for HEALPix pyramid construction."""

ValidFraction = bool | Literal["static"] | Collection[str] | Mapping[str, bool | Literal["static"]]
"""Which variables get a ``<name>_valid_fraction`` companion, and its shape.

``True``/``"static"`` apply to every variable with a ``cell`` dimension;
a collection of names selects variables (full shape); a mapping sets the
shape per variable.  ``"static"`` stores the fraction of the first slice
along all non-cell dimensions only, for masks that never change."""

BinAgg = Literal["mean", "mode", "min", "max", "count"]
"""Per-cell aggregation methods for point binning."""

FloatArray = npt.NDArray[np.float64]
"""Shorthand for a float64 NumPy array."""

IntArray = npt.NDArray[np.int32]
"""Shorthand for a int32 NumPy array."""

Int64Array = npt.NDArray[np.int64]
"""Shorthand for a int64 NumPy array."""

MissingPolicy = Literal["renormalize", "propagate"]
"""Missing-value handling strategy for weight application."""

ApplyBackend = Literal["auto", "scipy", "numba", "cupy"]
"""Which application backend to use."""


class WeightOptions(TypedDict, total=False):
    """Options for generating weight files.

    Shared by
    [`compute_healpix_weights`][grid_doctor.compute_healpix_weights] and
    [`regrid_to_healpix`][grid_doctor.regrid_to_healpix].  Functions that pass them through unchanged (e.g.
    [`cached_weights`][grid_doctor.weights.cached_weights]) accept them as
    keyword arguments; see ``compute_healpix_weights`` for what each one
    does.
    """

    grid: xr.Dataset | None
    source_kind: SourceKind
    ignore_unmapped: bool | None
    large_file: bool
    prefer_offline: bool | None
    nproc: int
    esmf_regrid_weightgen: str | None
    keep_intermediates: bool
    workdir: str | Path | None
    spectral_transform_command: list[str] | tuple[str, ...] | None


class RegridOptions(WeightOptions, total=False):
    """Keyword options of [`regrid_to_healpix`][grid_doctor.regrid_to_healpix].

    Functions that build pyramids pass them through unchanged; see
    ``regrid_to_healpix`` for what each one does.
    """

    indexing_scheme: IndexingScheme
    method: RemapMethod
    ellipsoid: Ellipsoid | None
    source_units: SourceUnits
    weights_path: str | Path | None
    missing_policy: MissingPolicy
    backend: ApplyBackend
    cell_chunks: int | Literal["auto"] | None


class PyramidOptions(RegridOptions, total=False):
    """Keyword options of [`create_healpix_pyramid`][grid_doctor.create_healpix_pyramid].

    The regridding options of [`RegridOptions`][grid_doctor.types.RegridOptions]
    plus the ones for building the coarser levels.
    """

    coarsen_mode: CoarsenMode
    min_valid_fraction: float
    valid_fraction: ValidFraction


class SaveOptions(TypedDict, total=False):
    """Keyword options of [`save_pyramid`][grid_doctor.save_pyramid]."""

    s3_options: S3Options | None
    mode: Literal["a", "w", "r+"]
    region: Literal["auto"] | Region
    zarr_format: Literal[2, 3]
    encoding: PyramidEncoding | None
    write_coords: bool | Literal["auto"]
    structure: Literal["flat", "multiscales"]
    level_name: str


class InitStoreOptions(TypedDict, total=False):
    """Keyword options of [`init_pyramid_store`][grid_doctor.init_pyramid_store]."""

    s3_options: S3Options | None
    zarr_format: Literal[2, 3]
    encoding: PyramidEncoding | None
    write_coords: bool | Literal["auto"]
    materialise: list[str] | None
    structure: Literal["flat", "multiscales"]
    split: Mapping[str, int] | None
    variables_per_task: int | None
    if_exists: Literal["error", "resume", "overwrite"]
    level_name: str


class PyramidInitOptions(PyramidOptions, InitStoreOptions, total=False):
    """Options to build a pyramid and initialise its store in one go.

    Those of [`PyramidOptions`][grid_doctor.types.PyramidOptions] and of
    [`InitStoreOptions`][grid_doctor.types.InitStoreOptions] together.
    """


class PyramidTaskOptions(PyramidOptions, total=False):
    """Options to build a pyramid and write one task of it.

    Those of [`PyramidOptions`][grid_doctor.types.PyramidOptions] plus the
    S3 options of [`write_pyramid_task`][grid_doctor.write_pyramid_task].
    """

    s3_options: S3Options | None


class ZarrOptions(TypedDict, total=False):
    """Definitions of possible to_zarr arguments."""

    compute: bool
    mode: Literal["a", "w", "r+"]
    zarr_format: Literal[2, 3]
    consolidated: bool
    encoding: Mapping[str, Mapping[str, object]]
