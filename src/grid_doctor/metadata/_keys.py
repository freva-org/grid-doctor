"""Names of every variable, dimension and attribute grid-doctor owns.

Nothing outside [`grid_doctor.metadata`][grid_doctor.metadata] should
spell these strings out.  Renaming an attribute means changing it here
and nowhere else.
"""

from __future__ import annotations

from typing import Final

METADATA_VERSION: Final = 1
"""Version of the metadata layout described by this package.

Bump it whenever the meaning or spelling of a stored attribute changes,
so that [`HealpixMetadata.from_dataset`][grid_doctor.metadata.HealpixMetadata.from_dataset]
can tell layouts apart instead of guessing."""

CF_VERSION: Final = "CF-1.13"
"""CF version that introduced the ``healpix`` grid mapping."""

# ---------------------------------------------------------------------
# Variables and dimensions
# ---------------------------------------------------------------------

CELL_DIM: Final = "cell"
"""Name of the HEALPix cell dimension and of its index coordinate."""

CRS_VAR: Final = "crs"
"""Name of the scalar CF grid mapping variable."""

LAT_VAR: Final = "latitude"
"""Name of the cell-centre latitude coordinate."""

LON_VAR: Final = "longitude"
"""Name of the cell-centre longitude coordinate."""

# ---------------------------------------------------------------------
# CF vocabulary
# ---------------------------------------------------------------------

GRID_MAPPING_NAME: Final = "healpix"
"""Value of ``grid_mapping_name`` for HEALPix grids."""

WGS84_CF_NAME: Final = "WGS 84"
"""CF ``reference_ellipsoid_name`` of WGS84 (its OGC WKT name), as written."""

WGS84_CF_NAMES: Final = frozenset({WGS84_CF_NAME, "WGS84"})
"""``reference_ellipsoid_name`` values read as WGS84: the OGC WKT name and
the common spelling without a space (also ``healpix_geo``'s)."""

INDEX_STANDARD_NAME: Final = "healpix_index"
"""CF standard name identifying the HEALPix index coordinate.

Accepted in standard name table v94
(cf-convention/vocabularies#290).  A DGGS-generic replacement is under
discussion (cf-convention discussions #447); if one is adopted, only
this constant changes."""

LAT_UNITS: Final = "degrees_north"
"""CF ``units`` of latitude coordinates in degrees."""

LON_UNITS: Final = "degrees_east"
"""CF ``units`` of longitude coordinates in degrees."""

# ---------------------------------------------------------------------
# grid-doctor attributes
# ---------------------------------------------------------------------

ATTR_PREFIX: Final = "grid_doctor_"
"""Prefix of every global attribute grid-doctor writes besides CF ones."""

METADATA_VERSION_ATTR: Final = f"{ATTR_PREFIX}metadata_version"
VERSION_ATTR: Final = f"{ATTR_PREFIX}version"
METHOD_ATTR: Final = f"{ATTR_PREFIX}method"
COARSENED_FROM_ATTR: Final = f"{ATTR_PREFIX}coarsened_from_level"
COARSEN_MODE_ATTR: Final = f"{ATTR_PREFIX}coarsen_mode"
MIN_VALID_FRACTION_ATTR: Final = f"{ATTR_PREFIX}min_valid_fraction"
SPARSE_ATTR: Final = f"{ATTR_PREFIX}sparse"
IMPLICIT_COORDS_ATTR: Final = f"{ATTR_PREFIX}implicit_coords"

# ---------------------------------------------------------------------
# Weight-file attributes
# ---------------------------------------------------------------------
# Global attributes of HEALPix weight files. Existing names are kept so
# weight files written by older versions stay readable.

WEIGHTS_VERSION_ATTR: Final = f"{ATTR_PREFIX}weights_version"
"""Weight reference version for the file's remapping method."""
SOURCE_HASH_ATTR: Final = f"{ATTR_PREFIX}source_hash"
"""Digest of the normalised source geometry; the weight file name."""
LEVEL_ATTR: Final = f"{ATTR_PREFIX}level"
ORDER_ATTR: Final = f"{ATTR_PREFIX}order"
"""HEALPix indexing scheme of the weight rows (``"nested"``/``"ring"``)."""
ELLIPSOID_ATTR: Final = f"{ATTR_PREFIX}ellipsoid"
"""Ellipsoid of the HEALPix target, on weight files (datasets use the CF ``crs``)."""
BACKEND_ATTR: Final = f"{ATTR_PREFIX}backend"
IGNORE_UNMAPPED_ATTR: Final = f"{ATTR_PREFIX}ignore_unmapped"
UNMAPPED_CELLS_ATTR: Final = f"{ATTR_PREFIX}unmapped_cells"
"""Number of HEALPix target cells without weights (not covered by the source)."""
ESMF_VERSION_ATTR: Final = f"{ATTR_PREFIX}esmf_version"
"""Version of the ESMF (ESMPy or ``ESMF_RegridWeightGen``) that computed the weights."""
SOURCE_KIND_ATTR: Final = f"{ATTR_PREFIX}source_kind"
SOURCE_DIMS_ATTR: Final = f"{ATTR_PREFIX}source_dims"
CURVILINEAR_LAYOUT_ATTR: Final = f"{ATTR_PREFIX}curvilinear_layout"
"""The stored source dimensions give the mesh column order for curvilinear weights."""
SOURCE_SIZE_ATTR: Final = f"{ATTR_PREFIX}source_size"
SOURCE_UNITS_ATTR: Final = f"{ATTR_PREFIX}source_units"
SOURCE_LOOKS_GLOBAL_ATTR: Final = f"{ATTR_PREFIX}source_looks_global"
MESH_BUILDER_ATTR: Final = f"{ATTR_PREFIX}mesh_builder"
"""Builder of the source mesh the weights were computed on (``regular``, ``curvilinear``, ``unstructured``)."""
MESH_POLICY_VERSION_ATTR: Final = f"{ATTR_PREFIX}mesh_policy_version"
"""``MESH_POLICY`` version of that builder when the weights were computed."""
SOURCE_GEOMETRY_HASH_ATTR: Final = f"{ATTR_PREFIX}source_geometry_hash"
"""Digest of the source geometry alone, before the mesh policy salts it into ``source_hash``."""

OWNED_GLOBAL_ATTRS: Final = frozenset(
    {
        "Conventions",
        METADATA_VERSION_ATTR,
        VERSION_ATTR,
        METHOD_ATTR,
        COARSENED_FROM_ATTR,
        COARSEN_MODE_ATTR,
        MIN_VALID_FRACTION_ATTR,
        SPARSE_ATTR,
        IMPLICIT_COORDS_ATTR,
    }
)
"""Global attributes written by [`HealpixMetadata.apply`][grid_doctor.metadata.HealpixMetadata.apply].

``Conventions`` is listed because it is merged, not copied, so it must
not be passed on verbatim from another dataset."""
