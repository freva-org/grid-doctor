"""Turn the level stores of a flat pyramid into one multiscales datatree.

A fan-out write ([`init_pyramid_store`][grid_doctor.init_pyramid_store])
creates one independent store per level below its path.  Written with
``level_name="level_{level}"``, those stores are laid out exactly like the
level groups of a multiscales datatree; all that is missing is the group
at the pyramid's path that holds them, with the ``multiscales`` layout.
[`write_pyramid_group`][grid_doctor.write_pyramid_group] adds it, so the
pyramid opens as one datatree (``xr.open_datatree(path, engine="zarr")``)
while the workers still write independent stores.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import cast

import xarray as xr
import zarr
from zarr.core.common import JSON

from ..metadata import PyramidMetadata
from ..types import S3Options
from ._fanout import load_manifest
from ._zarr import get_filesystem, get_store

logger = logging.getLogger(__name__)


def write_pyramid_group(
    path: str,
    s3_options: S3Options | None = None,
    *,
    attributes: Mapping[str, JSON] | None = None,
    consolidate: bool = True,
) -> PyramidMetadata:
    """Write the group of a flat pyramid at *path*, so it opens as one datatree.

    Reads the level stores from the manifest that
    [`init_pyramid_store`][grid_doctor.init_pyramid_store] left at *path*,
    writes a zarr group there with the ``multiscales`` layout of the
    levels (their store names as assets) and, by default, consolidates the
    metadata of the whole tree.  The level stores are not changed.

    Call it after the init, or after the last task: consolidated
    metadata is a snapshot, so call it again after a re-init.  Groups
    above *path* (e.g. one root for several pyramids) are not written;
    create them with ``zarr.open_group(..., mode="a")`` and consolidate
    at the root.

    Only pyramids written with ``init_pyramid_store`` have a manifest.
    For a pyramid written in one go, use
    ``save_pyramid(..., structure="multiscales")`` instead.

    Parameters
    ----------
    path:
        Pyramid root, as passed to ``init_pyramid_store``.
    s3_options:
        Options for :class:`s3fs.S3FileSystem` (S3 targets only).
    attributes:
        Extra attributes of the group, e.g. title and licence.  The
        ``multiscales`` attributes take precedence.  They replace the
        attributes of an earlier call.
    consolidate:
        Consolidate the metadata of the group and all levels below it.

    Returns
    -------
    PyramidMetadata
        The layout written to the group.

    Examples
    --------
    ```python
    manifest = gd.init_pyramid_store(pyramid, "/work/out.zarr", split={"time": 24},
                                     zarr_format=3, level_name="level_{level}")
    ...  # write the tasks
    gd.write_pyramid_group("/work/out.zarr")
    tree = xr.open_datatree("/work/out.zarr", engine="zarr")
    ```
    """
    path = path.rstrip("/")
    manifest = load_manifest(path, s3_options)
    fs = get_filesystem(path, s3_options)
    levels = {}
    for spec in manifest.levels:
        # Lazily, without indexes: only the attributes and the grid mapping are read.
        levels[spec.level] = xr.open_zarr(
            get_store(f"{path}/{spec.store}", fs),
            zarr_format=manifest.zarr_format,
            chunks=None,
            decode_times=False,
            create_default_indexes=False,
        )
    metadata = PyramidMetadata.from_pyramid(levels, assets={spec.level: spec.store for spec in manifest.levels})

    store = get_store(path, fs)
    group = zarr.open_group(store, mode="a", zarr_format=manifest.zarr_format)
    # to_attrs() builds plain JSON (str, numbers, lists, dicts), typed loosely as object.
    attrs = {**dict(attributes or {}), **cast(dict[str, JSON], metadata.to_attrs())}
    group.attrs.put(attrs)  # replace, so attributes of an earlier call do not linger
    if consolidate:
        zarr.consolidate_metadata(store, zarr_format=manifest.zarr_format)
    logger.info("Wrote the pyramid group of %d levels at %s", len(levels), path)
    return metadata
