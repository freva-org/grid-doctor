"""Descriptions of the source, target and weights used for HEALPix remapping.

These lightweight, hashable descriptions identify a remapping problem
(source geometry, HEALPix target grid, method). The source digest names the
weight file and target and method its directories, so equal problems
share weights.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Final,
    Unpack,
    cast,
    get_args,
)

import numpy as np
import numpy.typing as npt
import xarray as xr
from platformdirs import user_cache_path

from . import config
from ._geometry.coords import (
    _get_latlon_names,
    _get_vertex_names,
    get_latlon_resolution,
)
from ._geometry.healpix import (
    _ellipsoid_or_config,
    resolution_to_healpix_level,
)
from ._geometry.mesh import (
    PolygonMesh,
    _classify_source_kind,
    _looks_global,
    _source_mesh,
)
from ._geometry.normalise import _MICRO_SCALE, normalise_dataset
from ._geometry.spectral import _materialise_spectral_source
from .metadata import (
    ELLIPSOIDS,
    GRID_MAPPING_NAME,
    MAX_LEVEL,
    HealpixGrid,
)
from .metadata import _keys as keys
from .types import (
    Ellipsoid,
    MeshBuilder,
    RemapMethod,
    SourceKind,
    SourceUnits,
    WeightOptions,
)

if TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from fsspec.mapping import FSMap

logger = logging.getLogger(__name__)


MESH_POLICY: Final[Mapping[MeshBuilder, int]] = MappingProxyType(
    {
        "regular": 2,  # 2: inferred latitude bounds clipped to the poles (#149)
        "curvilinear": 1,
        "unstructured": 1,
    }
)
"""Version of each mesh builder, part of the source digest.

Bump a builder's version when a change alters the mesh it builds for the
same coordinates, so weight files cached for the old mesh stop matching and
are recomputed. Version 1 leaves the digest as the plain geometry hash.
"""


@dataclass(frozen=True, eq=False, repr=False)
class SourceDescription:
    """Resolved description of the source representation.

    Built by [`describe_source`][grid_doctor.weights.describe_source]
    and consumed by the weight-generation entry point and
    [`WeightsDescription`][grid_doctor.weights.WeightsDescription].

    Two descriptions are equal when their
    [`digest`][grid_doctor.weights.SourceDescription.digest] is, i.e. when
    they describe the same normalised geometry.

    Attributes
    -------
        dataset: Materialised gridpoint dataset used for weight
            generation.
        geometry: Normalised geometry dataset (degrees, longitudes in
            ``[-180, 180)``) the mesh is built from.
        kind: Source representation class.

    The source mesh and everything derived from it are built lazily on
    first access, so describing a source to look its weights up is cheap.
    """

    dataset: xr.Dataset
    geometry: xr.Dataset
    kind: SourceKind

    def __post_init__(self) -> None:  # noqa: D105
        # A description built directly with kind="auto" (or "spectral", already
        # transformed) gets the kind its geometry describes, as describe_source
        # gives it; an explicit kind is checked against the coordinates.
        object.__setattr__(self, "kind", _classify_source_kind(self.geometry, explicit_kind=self._requested_kind))

    @property
    def _requested_kind(self) -> SourceKind:
        return "auto" if self.kind == "spectral" else self.kind

    def __getstate__(self) -> dict[str, Any]:  # noqa: D105
        # Only the fields: the mesh, the digest and the other cached values are
        # rebuilt after unpickling, so a description pickled by one release does
        # not carry its mesh into a release whose mesh policy differs.
        return {"dataset": self.dataset, "geometry": self.geometry, "kind": self.kind}

    def __setstate__(self, state: dict[str, Any]) -> None:  # noqa: D105
        # A description pickled by an earlier release also carries its cached
        # mesh and digest; keep only the fields, so those are rebuilt.
        for name in ("dataset", "geometry", "kind"):
            object.__setattr__(self, name, state[name])

    @cached_property
    def _mesh_and_dims(self) -> tuple[PolygonMesh, tuple[str, ...]]:
        return _source_mesh(self.geometry, source_units="deg", kind=self.kind)

    @property
    def source_mesh(self) -> PolygonMesh:
        """Source mesh stored as compact node/connectivity arrays."""
        return self._mesh_and_dims[0]

    @property
    def source_dims(self) -> tuple[str, ...]:
        """Source dimensions in flattening order."""
        return self._mesh_and_dims[1]

    @cached_property
    def looks_global(self) -> bool:
        """Whether the source appears to cover the whole sphere (diagnostic only)."""
        return _looks_global(self.geometry, source_units="deg")

    @property
    def ignore_unmapped(self) -> bool:
        """Recommended default for ESMF unmapped handling; always ``True``.

        The HEALPix target tiles the whole sphere, so a source that does
        not (masked, regional, polar gaps) leaves destination cells
        without overlap. They must become missing values rather than abort
        weight generation; callers can pass ``ignore_unmapped=False`` to
        require full coverage. A source that looks global yet leaves cells
        unmapped may point at a grid problem (see ``looks_global``).
        """
        return True

    @cached_property
    def metadata(self) -> dict[str, str | int | float | bool]:
        """Source attributes to persist into the weight file."""
        attrs: dict[str, str | int | float | bool] = {
            keys.SOURCE_KIND_ATTR: self.kind,
            keys.SOURCE_DIMS_ATTR: json.dumps(list(self.source_dims)),
            keys.SOURCE_SIZE_ATTR: self.source_mesh.face_count,
            keys.SOURCE_UNITS_ATTR: "deg",
            keys.SOURCE_LOOKS_GLOBAL_ATTR: int(self.looks_global),
        }
        if self.kind == "curvilinear":
            attrs[keys.CURVILINEAR_LAYOUT_ATTR] = "yx"
        builder, version = self.mesh_policy
        attrs[keys.MESH_BUILDER_ATTR] = builder
        attrs[keys.MESH_POLICY_VERSION_ATTR] = version
        attrs[keys.SOURCE_GEOMETRY_HASH_ATTR] = self.geometry_digest
        return attrs

    @cached_property
    def geometry_digest(self) -> str:
        """Hash (sha256 hex digest) of the normalised source geometry alone."""
        return _source_hash(self.geometry)

    @cached_property
    def _classified_kind(self) -> MeshBuilder:
        """The kind the coordinates describe, as ``source_kind="auto"`` gives it."""
        return _classify_source_kind(self.geometry, explicit_kind="auto")

    @cached_property
    def mesh_policy(self) -> tuple[MeshBuilder, int]:
        """The mesh builder of this grid and its [`MESH_POLICY`][grid_doctor.weights.MESH_POLICY] version."""
        kind = cast("MeshBuilder", self.kind)
        return kind, MESH_POLICY[kind]

    @cached_property
    def digest(self) -> str:
        """Hash (sha256 hex digest) naming this grid's weight files.

        The geometry digest, salted with the mesh builder's
        [`MESH_POLICY`][grid_doctor.weights.MESH_POLICY] version when that
        is above 1, so weights computed from an older mesh are not reused.
        Independent of the target and the method, so one grid has one
        digest at every level, indexing scheme and method.
        """
        builder, version = self.mesh_policy
        if version == 1 and builder == self._classified_kind:
            # baseline: identical to the pre-policy digest. An explicit kind
            # that builds another mesh than the coordinates describe is salted,
            # so the two meshes never share weight files.
            return self.geometry_digest
        salt = f"{self.geometry_digest};mesh={builder}:{version}"
        return hashlib.sha256(salt.encode()).hexdigest()

    def __hash__(self) -> int:  # noqa: D105
        return hash(self.digest)

    def __eq__(self, other: object) -> bool:  # noqa: D105
        return isinstance(other, SourceDescription) and self.digest == other.digest


def describe_source(
    source: xr.Dataset | str | Path,
    *,
    grid: xr.Dataset | None = None,
    source_kind: SourceKind = "auto",
    source_units: SourceUnits = "auto",
    spectral_transform_command: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
) -> SourceDescription:
    """Describe a source for HEALPix weight generation.

    Normalises the source geometry and classifies the grid. The mesh
    and the weight-file metadata are built lazily, so describing a
    source to look its weights up does not mesh it.

    Parameters
    -------
    source: Source dataset or source path. A path is mainly
            useful for spectral inputs that need an external transform.
    grid: Optional grid dataset that supplies geometry when the
            data file itself only contains values on dimensions such
            as ``cell``.
    source_kind: Explicit source representation. Use ``"auto"``
            to infer it from the available coordinates.
    source_units: Angular unit convention of the source
            coordinates, used to normalise the geometry to degrees.
    spectral_transform_command: External command used when
            ``source_kind="spectral"``. The command may use
            ``{input}`` and ``{output}`` placeholders.
    workdir: Working directory for the spectral transform;
            a temporary directory when omitted.

    Raises
    -------
    ValueError: When the geometry cannot be normalised (see
            ``normalise_dataset``). In particular, cell centres with
            NaN coordinates (masked grids) are rejected.
    """
    dataset = source if isinstance(source, xr.Dataset) else xr.load_dataset(source)
    kind = source_kind
    if kind == "spectral":
        with tempfile.TemporaryDirectory(prefix="grid_doctor_source_") as scratch:
            dataset = _materialise_spectral_source(  # loads eagerly, scratch can go
                source,
                transform_command=spectral_transform_command,
                workdir=workdir or Path(scratch),
            )
        kind = "auto"

    # Only the geometry source is normalised: grid if given, else dataset.
    geometry = normalise_dataset(grid if grid is not None else dataset, source_units)
    kind = _classify_source_kind(geometry, explicit_kind=kind)
    return SourceDescription(dataset=dataset, geometry=geometry, kind=kind)


@dataclass(frozen=True, eq=False, repr=False)
class WeightsDescription:
    """Description of the weights of a remapping problem.

    Two descriptions are equal when they describe the same source
    geometry (by [`digest`][grid_doctor.weights.SourceDescription.digest]),
    target and method.

    Attributes
    -------
        source: Source description.
        target: HEALPix target grid.
        method: Remapping method.
    """

    source: SourceDescription
    target: HealpixGrid
    method: RemapMethod

    @property
    def ref(self) -> WeightsRef:
        """[`WeightsRef`][grid_doctor.weights.WeightsRef] under which these weights are stored.

        Weight files are nested; ring order is chosen when the weights
        are applied (see
        [`apply_weight_file`][grid_doctor.remap.apply_weight_file]), so
        both indexing schemes share one reference.
        """
        return WeightsRef(self.method, self.target.level, self.source.digest, ellipsoid=self.target.ellipsoid)

    def _identity(self) -> tuple[str, HealpixGrid, RemapMethod]:
        return (self.source.digest, self.target, self.method)

    def __hash__(self) -> int:  # noqa: D105
        return hash(self._identity())

    def __eq__(self, other: object) -> bool:  # noqa: D105
        return isinstance(other, WeightsDescription) and self._identity() == other._identity()


_NAN_MICRO: Final = np.iinfo(np.int64).min
"""Integer standing for NaN (e.g. padding vertices) in the digest."""


def _digest_coordinates(ds: xr.Dataset) -> tuple[list[xr.DataArray], list[xr.DataArray]]:
    """Return canonical and on-disk coordinate orders (identical for most grids)."""
    centres = [ds[name] for name in _get_latlon_names(ds)]
    try:
        vertices = [ds[name] for name in _get_vertex_names(ds)]
    except ValueError:
        return centres, centres

    original = centres + vertices
    axes = centres[0].dims
    if len(axes) != 2 or not all(set(axes).issubset(v.dims) for v in vertices):
        return original, original
    if all(v.dims[:2] == axes for v in vertices):
        return original, original
    return centres + [v.transpose(*axes, ...) for v in vertices], original


def _source_hash(ds: xr.Dataset) -> str:
    """Hash the cell centres and vertices of *ds*.

    *ds* is expected to be normalised (see
    [`normalise_dataset`][grid_doctor._geometry.normalise.normalise_dataset]):
    degrees, longitudes in ``[-180, 180)``, rounded to micro-degrees. The
    values are hashed as those integers, so float noise below half a
    micro-degree, dtypes and signed zeros do not change the digest.
    Variable and dimension names do not enter the hash; values, shapes,
    the order of the cells and which dimensions the coordinates share do
    (separate ``lat``/``lon`` dims form a regular grid, a shared ``cell``
    dim does not). The algorithm is specified in the weights store docs.
    """
    coordinates, _ = _digest_coordinates(ds)
    return _hash_coordinates(coordinates)


def _matches_source_hash(ds: xr.Dataset, digest: str) -> bool:
    """Also recognise old files hashed with curvilinear bounds in storage order."""
    coordinates, original = _digest_coordinates(ds)
    return _hash_coordinates(coordinates) == digest or (
        original is not coordinates and _hash_coordinates(original) == digest
    )


def _hash_coordinates(coordinates: list[xr.DataArray]) -> str:
    """Hash coordinate dimensions and quantised values in the supplied order."""
    # Dimensions as positions of first appearance: name-free, but keeps
    # which coordinates share a dimension.
    dim_ids: dict[str, int] = {}
    digest = hashlib.sha256()
    for coordinate in coordinates:
        dims = tuple(dim_ids.setdefault(str(d), len(dim_ids)) for d in coordinate.dims)
        values = np.asarray(coordinate.values, dtype=np.float64)
        nan = np.isnan(values)
        micro = np.where(nan, _NAN_MICRO, np.rint(np.where(nan, 0.0, values) * _MICRO_SCALE).astype(np.int64))
        digest.update(f"dims={dims};shape={values.shape};".encode())
        digest.update(np.ascontiguousarray(micro, dtype="<i8").tobytes())  # same bytes on any host
    return digest.hexdigest()


_SHA256_HEX: Final = re.compile(r"[0-9a-f]{64}")

_REF_ELLIPSOIDS: Final = frozenset(e.lower() for e in ELLIPSOIDS)
"""Ellipsoids as spelled in [`WeightsRef`][grid_doctor.weights.WeightsRef] paths."""

WEIGHTS_VERSION: Final = 1
"""Original weight reference version, still current for conservative weights."""

_NEAREST_CENTRE_VERSION: Final = 2
"""Nearest weights computed at the published HEALPix cell centres."""


@dataclass(frozen=True, slots=True)
class WeightsRef:
    """Reference to a weight file, as a Hive-style relative path.

    Lowercase throughout. One ``name=value`` directory per entry of
    [`HIERARCHY`][grid_doctor.weights.WeightsRef.HIERARCHY], followed by the
    source digest as file name::

        version=1/grid=healpix/ellipsoid=sphere/level=10/method=conservative/<key>.nc

    Every part that changes the weights is a directory, so the path is
    unique per weight file and the fields used for searching can be read
    from a listing without opening files. ``version`` identifies the path
    scheme and the weight computation. Files hold nested-order weights; ring order is a
    renumbering of their rows when they are applied, so it needs no file
    of its own.

    Attributes
    -------
        method: Remapping method.
        level: HEALPix level.
        key: Source digest (sha256 hex digest); see
            [`SourceDescription.digest`][grid_doctor.weights.SourceDescription.digest].
        grid: Target grid; always ``"healpix"``.
        ellipsoid: Ellipsoid of the HEALPix cell vertices, lowercased
            (``"sphere"`` or ``"wgs84"``).
        version: Defaults to 2 for nearest weights and 1 for conservative.
            An explicit 1 can also address historical nearest weights.
    """

    HIERARCHY: ClassVar[tuple[str, ...]] = (
        "version",
        "grid",
        "ellipsoid",
        "level",
        "method",
    )
    """Directory levels, outermost first."""

    method: RemapMethod
    level: int
    key: str
    grid: str
    ellipsoid: str
    version: int

    def __init__(
        self,
        method: RemapMethod,
        level: int,
        key: str,
        grid: str = GRID_MAPPING_NAME,
        ellipsoid: str = "sphere",
        version: int | None = None,
    ) -> None:
        """Normalise the reference and resolve the default version for the method.

        Raises
        -------
        ValueError: If a field cannot appear in a weight reference.
        """
        for name, value in (
            ("method", method),
            ("level", level),
            ("key", key),
            ("grid", grid),
            ("ellipsoid", ellipsoid),
        ):
            object.__setattr__(self, name, value.lower() if isinstance(value, str) else value)
        current = _NEAREST_CENTRE_VERSION if self.method == "nearest" else WEIGHTS_VERSION
        object.__setattr__(self, "version", current if version is None else version)
        valid = {
            "method": self.method in get_args(RemapMethod),
            "level": type(self.level) is int and 0 <= self.level <= MAX_LEVEL,
            "key": isinstance(self.key, str) and _SHA256_HEX.fullmatch(self.key) is not None,
            "grid": self.grid == GRID_MAPPING_NAME,
            "ellipsoid": self.ellipsoid in _REF_ELLIPSOIDS,
            "version": type(self.version) is int and self.version in (WEIGHTS_VERSION, current),
        }
        for name, ok in valid.items():
            if not ok:
                raise ValueError(f"Invalid weight reference {name}: {getattr(self, name)!r}")

    @property
    def path(self) -> str:
        """Relative (store-root) path of the weight file."""
        dirs = (f"{name}={getattr(self, name)}" for name in self.HIERARCHY)
        return "/".join((*dirs, f"{self.key}.nc"))

    @classmethod
    def parse(cls, path: str) -> WeightsRef:
        """Parse a relative weight file path, the inverse of [`path`][grid_doctor.weights.WeightsRef.path].

        Raises
        -------
        ValueError: If *path* does not follow the layout.
        """
        *dirs, file = path.strip("/").split("/")
        pairs = [d.partition("=") for d in dirs]
        values = {name: value for name, _, value in pairs}
        if (
            tuple(name for name, _, _ in pairs) != cls.HIERARCHY
            or any(sep != "=" for _, sep, _ in pairs)
            or not (values["version"].isdigit() and values["level"].isdigit())
            or not file.endswith(".nc")
        ):
            raise ValueError(f"Not a weight reference: {path!r}")
        try:
            return cls(
                method=cast(RemapMethod, values["method"]),
                level=int(values["level"]),
                key=file.removesuffix(".nc"),
                grid=values["grid"],
                ellipsoid=values["ellipsoid"],
                version=int(values["version"]),
            )
        except ValueError as exc:
            raise ValueError(f"Not a weight reference: {path!r} ({exc})") from None


_LOCAL_PROTOCOLS: Final = frozenset({"file", "local"})
_SUPPORTED_PROTOCOLS: Final = _LOCAL_PROTOCOLS | {"memory"}


def local_weights_dir() -> Path:
    """Local directory holding weight files in the [`WeightsRef`][grid_doctor.weights.WeightsRef] layout.

    ``grid-doctor/weights`` in the user cache directory of platformdirs:
    ``~/.cache/grid-doctor/weights`` on Linux (following
    ``XDG_CACHE_HOME``), ``~/Library/Caches/grid-doctor/weights`` on macOS.
    Generated weights land here by default and
    remote [`WeightsStore`][grid_doctor.weights.WeightsStore]s download
    into it, so one set of weights has one local path.
    """
    return user_cache_path("grid-doctor", appauthor=False) / "weights"


class WeightsStore:
    """Store of HEALPix weight files, laid out by [`WeightsRef`][grid_doctor.weights.WeightsRef].

    Callers pass a root; everything below it is grid-doctor's layout. The
    root is a local (POSIX) directory, or an in-memory fsspec filesystem
    (``memory://``, mainly for tests). ESMF and the weight readers need
    local files, so files of in-memory stores are copied once into a local
    cache that mirrors the same layout.

    Parameters
    ----------
    location: Root of the store: a local path, a ``file://`` or
            ``memory://`` URL, or an fsspec mapper of either. Defaults to
            [`grid_doctor.config.weights_store`][grid_doctor.config.weights_store]
            (environment variable ``GRID_DOCTOR_WEIGHTS_STORE``), else
            [`local_weights_dir()`][grid_doctor.weights.local_weights_dir].
        cache_dir: Local directory for copies of in-memory weights and for
            weights computed while the store is read-only. Defaults to
            [`local_weights_dir()`][grid_doctor.weights.local_weights_dir].
        read_only: Forbid [`publish`][grid_doctor.weights.WeightsStore.publish].
            When omitted, local stores are read-only if their directory is
            not writable.

    Raises
    ----------
    ValueError: For filesystems other than local and in-memory ones.

    Examples
    -------
        ```python
        store = WeightsStore("/work/ab1234/weights")
        if store.exists(desc):
            path = store.fetch(desc)
        ```
    """

    def __init__(  # noqa: D107
        self,
        location: str | Path | FSMap | None = None,
        *,
        cache_dir: str | Path | None = None,
        read_only: bool | None = None,
    ) -> None:
        from fsspec.core import url_to_fs
        from fsspec.mapping import FSMap

        if location is None:
            location = config.weights_store or local_weights_dir()
        fs: AbstractFileSystem
        if isinstance(location, FSMap):
            fs, root = location.fs, location.root
        elif isinstance(location, (str, os.PathLike)):
            fs, root = url_to_fs(str(location))
        else:
            raise TypeError(
                f"Unsupported weights store location {type(location).__name__!r}; "
                "expected a path, an fsspec URL or an fsspec mapper."
            )
        self.fs = fs
        self.root = str(root).rstrip("/")
        protocols = fs.protocol
        protocols = (protocols,) if isinstance(protocols, str) else tuple(protocols)
        if not _SUPPORTED_PROTOCOLS.intersection(protocols):
            raise ValueError(
                f"Unsupported weights store filesystem {protocols[0]!r}; "
                f"expected one of {sorted(_SUPPORTED_PROTOCOLS)}."
            )
        self.is_local = bool(_LOCAL_PROTOCOLS.intersection(protocols))
        self._protocol = protocols[0]
        if read_only is None:
            read_only = self.is_local and not _is_writable(Path(self.root))
        self.read_only = read_only
        self.cache_dir = Path(cache_dir) if cache_dir is not None else local_weights_dir()

    def __repr__(self) -> str:  # noqa: D105
        return f"{type(self).__name__}({self.url_root!r}, read_only={self.read_only})"

    @property
    def url_root(self) -> str:
        """URL of the store root."""
        return f"{self._protocol}://{self.root}"

    @staticmethod
    def _ref(item: WeightsDescription | WeightsRef | str) -> WeightsRef:
        if isinstance(item, WeightsDescription):
            return item.ref
        if isinstance(item, WeightsRef):
            return item
        return WeightsRef.parse(item)

    def _path(self, item: WeightsDescription | WeightsRef | str) -> str:
        return f"{self.root}/{self._ref(item).path}"

    def url(self, item: WeightsDescription | WeightsRef | str) -> str:
        """Return the full URL (``file://`` or ``memory://``) of a weight file."""
        return f"{self._protocol}://{self._path(item)}"

    def local_path(self, item: WeightsDescription | WeightsRef | str) -> Path:
        """Return where the local copy of a weight file lives.

        The file itself for local stores, its place in the local cache
        for in-memory ones. The file need not exist.
        """
        if self.is_local:
            return Path(self._path(item))
        return self.cache_dir / self._ref(item).path

    def exists(self, item: WeightsDescription | WeightsRef | str) -> bool:
        """Return whether the store holds the weight file."""
        return bool(self.fs.exists(self._path(item)))

    def fetch(self, item: WeightsDescription | WeightsRef | str) -> Path:
        """Return a local path to the weight file, downloading it if needed.

        Raises
        -------
        FileNotFoundError: If the store does not hold the file.
        """
        path = self._path(item)
        if self.is_local:
            if not self.fs.exists(path):
                raise FileNotFoundError(self.url(item))
            return Path(path)
        local = self.local_path(item)
        if local.exists():
            return local
        if not self.fs.exists(path):
            raise FileNotFoundError(self.url(item))
        logger.info("Copying weight file %s", self.url(item))
        _atomic_write(local, lambda tmp: self.fs.get_file(path, tmp))
        return local

    def publish(self, desc: WeightsDescription, local_file: str | Path) -> WeightsRef:
        """Store *local_file* as the weights of *desc* and return its reference.

        Readers never see a partial file: local stores write a temporary
        file and rename it.

        Raises
        -------
        PermissionError: If the store is read-only.
        """
        if self.read_only:
            raise PermissionError(f"{self!r} is read-only")
        ref = desc.ref
        path = self._path(ref)
        logger.info("Publishing weight file %s", self.url(ref))
        if self.is_local:
            _atomic_write(Path(path), lambda tmp: shutil.copyfile(local_file, tmp))
        else:
            self.fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
            self.fs.put_file(str(local_file), path)
        return ref

    def fetch_or_compute(self, desc: WeightsDescription, compute: Callable[[Path], Path]) -> Path:
        """Return a local copy of the weights of Description *desc*, computing them if needed.

        Looks for the local copy, then the store; otherwise calls
        ``compute(path)`` and publishes the result to a writable in-memory
        store. Weights for a read-only store are computed into and kept in
        ``cache_dir`` only.

        The store holds nested-order weights, so *compute* must write
        those, whatever the indexing scheme of *desc*.
        """
        local = self.local_path(desc)
        cached = self.cache_dir / desc.ref.path
        for path in dict.fromkeys((local, cached)):
            if path.exists():
                return path
        if self.exists(desc):
            return self.fetch(desc)
        target = local if (self.is_local and not self.read_only) else cached
        logger.info("Computing HEALPix weight file %s", target)
        target = compute(target)
        if not self.is_local and not self.read_only:
            self.publish(desc, target)
        return target

    def find(self, **filters: Any) -> list[WeightsRef]:
        """List the weight files whose reference fields match *filters*.

        Parameters
        -------
        **filters: Field values of [`WeightsRef`][grid_doctor.weights.WeightsRef],
                e.g. ``level``, ``method`` or ``key``.

        Raises
        -------
        TypeError: For unknown filter names.

        Examples
        -------
        ```python
        store.find(level=10, method="conservative")
        ```
        """
        fields = set(WeightsRef.__dataclass_fields__)
        unknown = set(filters) - fields
        if unknown:
            raise TypeError(f"Unknown filters: {sorted(unknown)}; expected {sorted(fields)}")
        filters = {k: v.lower() if isinstance(v, str) else v for k, v in filters.items()}
        dirs = (f"{name}={filters.get(name, '*')}" for name in WeightsRef.HIERARCHY)
        pattern = "/".join((*dirs, f"{filters.get('key', '*')}.nc"))
        found = []
        for path in sorted(self.fs.glob(f"{self.root}/{pattern}")):
            try:
                found.append(WeightsRef.parse(str(path).removeprefix(self.root)))
            except ValueError:
                continue
        return found


def nested_to_ring(cells: npt.ArrayLike, level: int) -> npt.NDArray[np.int64]:
    """Return the ring-order numbers of nested HEALPix cells (0-based) at *level*.

    Weight files are stored in nested order; their rows are renumbered
    with this when ring order is wanted, instead of computing the weights
    again.
    """
    from healpix_geo.nested import to_ring

    return np.asarray(to_ring(np.asarray(cells, dtype=np.uint64), depth=level), dtype=np.int64)


def ring_to_nested(cells: npt.ArrayLike, level: int) -> npt.NDArray[np.int64]:
    """Return the nested-order numbers of ring HEALPix cells (0-based) at *level*."""
    from healpix_geo.ring import to_nested

    return np.asarray(to_nested(np.asarray(cells, dtype=np.uint64), depth=level), dtype=np.int64)


def check_coverage(path: str | Path) -> None:
    """Raise when weight file *path* leaves HEALPix target cells unmapped.

    Repeats the check of ``ignore_unmapped=False`` for weights that were
    generated (and stored) with unmapped cells ignored. Files without the
    unmapped-cells attribute (older files) pass.

    Raises
    -------
        ValueError: If the file records unmapped target cells.
    """
    with xr.open_dataset(path) as ds:
        unmapped = int(ds.attrs.get(keys.UNMAPPED_CELLS_ATTR, 0))
    if unmapped:
        raise ValueError(
            f"{unmapped} HEALPix target cells of {path} are not covered by the source grid; "
            "pass ignore_unmapped=True to accept them as missing values."
        )


def _is_writable(path: Path) -> bool:
    """Return whether *path*, or its nearest existing parent, is writable."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return os.access(path, os.W_OK)


def _atomic_write(target: Path, write: Callable[[str], object]) -> None:
    """Call ``write(tmp)`` on a new file in a scratch dir next to *target*, then rename it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Not mkstemp: its file would stay 0600 (owner only); *write* creates the file, so the umask or default ACL applies.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as scratch:
        tmp = Path(scratch) / target.name
        write(str(tmp))
        os.replace(tmp, target)


def cached_weights(
    ds: xr.Dataset,
    level: int | None = None,
    *,
    method: RemapMethod = "conservative",
    source_units: SourceUnits = "auto",
    store: WeightsStore | str | Path | None = None,
    ellipsoid: Ellipsoid | None = None,
    **kwargs: Unpack[WeightOptions],
) -> Path:
    """Return a local HEALPix weight file, reusing it through a store.

    Weights are identified by their
    [`WeightsDescription`][grid_doctor.weights.WeightsDescription]: the
    normalised source geometry, the HEALPix target and the method. The
    lookup is done by
    [`WeightsStore.fetch_or_compute`][grid_doctor.weights.WeightsStore.fetch_or_compute].

    Parameters
    ----------
    ds:
        Source dataset whose grid geometry defines the weights.
    level:
        HEALPix level. Derived from the grid resolution when omitted.
    method:
        Weight-generation method. Supported values are `"nearest"` and
        `"conservative"`.
    source_units:
        Unit convention of the source coordinates.
    store:
        Weights store, or its location (see
        [`WeightsStore`][grid_doctor.weights.WeightsStore]). Defaults to
        [`grid_doctor.config.weights_store`][grid_doctor.config.weights_store],
        else the local weights directory.
    ellipsoid:
        Ellipsoid of the HEALPix target, ``"sphere"`` or ``"WGS84"``.
        Defaults to ``grid_doctor.config.ellipsoid``.  Part of
        the weights' identity, so weights are never reused across ellipsoids.
    **kwargs:
        Any additional keyword arguments for
        [`compute_healpix_weights`][grid_doctor.remap.compute_healpix_weights]

    Returns
    -------
    pathlib.Path
        Path to the local NetCDF weight file.

    Examples
    --------
    ```python
    weight_file = cached_weights(ds, level=8, store="/work/ab1234/weights")
    ```
    """
    from .remap import compute_healpix_weights  # remap builds on this module

    ellipsoid = _ellipsoid_or_config(ellipsoid)
    if not isinstance(store, WeightsStore):
        store = WeightsStore(store)
    describe_kwargs = {k: kwargs[k] for k in ("grid", "source_kind", "spectral_transform_command") if k in kwargs}
    source = describe_source(ds, source_units=source_units, **describe_kwargs)  # type: ignore[arg-type]
    if level is None:
        level = resolution_to_healpix_level(get_latlon_resolution(source.geometry))
    target = HealpixGrid(level=level, ellipsoid=ellipsoid)  # stored weights are nested
    desc = WeightsDescription(source, target, method)

    def compute(path: Path) -> Path:  # the store holds nested weights; ring is derived from them
        return compute_healpix_weights(
            ds,
            level,
            method=method,
            indexing_scheme="nested",
            source_units=source_units,
            weights_path=path,
            source_description=source,
            ellipsoid=ellipsoid,
            **kwargs,
        )

    path = store.fetch_or_compute(desc, compute)
    if kwargs.get("ignore_unmapped") is False:
        check_coverage(path)  # the stored weights may have been computed ignoring unmapped cells
    return path


__all__ = [
    "MESH_POLICY",
    "WEIGHTS_VERSION",
    "SourceDescription",
    "WeightsDescription",
    "WeightsRef",
    "WeightsStore",
    "cached_weights",
    "check_coverage",
    "describe_source",
    "local_weights_dir",
    "nested_to_ring",
    "ring_to_nested",
]
