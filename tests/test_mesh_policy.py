"""Mesh policy: a change in how a grid type's mesh is built changes its digest (#150)."""

import hashlib

import numpy as np
import pytest
import xarray as xr

from grid_doctor._geometry.mesh import _mesh_builder
from grid_doctor.weights import MESH_POLICY, describe_source


def _regular() -> xr.Dataset:
    # Rows on the poles: the cells #149 changed
    lat = np.linspace(90.0, -90.0, 7)
    lon = np.arange(0.0, 360.0, 60.0)
    return xr.Dataset(
        {"t": (("lat", "lon"), np.zeros((lat.size, lon.size)))},
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
    )


def _curvilinear() -> xr.Dataset:
    y, x = np.meshgrid(np.linspace(-30.0, 30.0, 4), np.linspace(10.0, 50.0, 5), indexing="ij")
    return xr.Dataset(
        {"t": (("y", "x"), np.zeros(y.shape))},
        coords={
            "lat": (("y", "x"), y + 0.1 * x, {"units": "degrees_north"}),
            "lon": (("y", "x"), x, {"units": "degrees_east"}),
        },
    )


def _unstructured() -> xr.Dataset:
    clon = np.array([0.0, 10.0, 20.0])
    clat = np.array([0.0, 5.0, 0.0])
    clon_v = np.array([[-5.0, 5.0, 0.0], [5.0, 15.0, 10.0], [15.0, 25.0, 20.0]])
    clat_v = np.array([[-5.0, -5.0, 5.0], [0.0, 0.0, 10.0], [-5.0, -5.0, 5.0]])
    return xr.Dataset(
        {"t": (("ncells",), np.zeros(3))},
        coords={
            "clon": ("ncells", clon, {"units": "degrees_east", "bounds": "clon_vertices"}),
            "clat": ("ncells", clat, {"units": "degrees_north", "bounds": "clat_vertices"}),
            "clon_vertices": (("ncells", "vertices"), clon_v),
            "clat_vertices": (("ncells", "vertices"), clat_v),
        },
    )


GRIDS = {"regular": _regular, "curvilinear": _curvilinear, "unstructured": _unstructured}

# The mesh each builder made for the grid above, at its MESH_POLICY version.
# When a builder's mesh changes, this test fails: bump that builder in
# MESH_POLICY (so cached weights stop matching) and record the new hash
# under the new version.
MESH_HASHES = {
    ("regular", 2): "78ace99f158d1f1d59c5d683ab9e2f0b3472b0041c24952f738e01f7f97195e1",
    ("curvilinear", 1): "0913ee607a2293558cf41e7052dd0536cd513a5375f005826351cf8bbb5df016",
    ("unstructured", 1): "6be248aa6685b26d904055178b1a014a87dde7f353865de10a6f90a12a7aaa36",
}


def _mesh_hash(ds: xr.Dataset) -> str:
    mesh = describe_source(ds).source_mesh
    digest = hashlib.sha256()
    for array in (mesh.node_lon, mesh.node_lat, mesh.face_nodes):
        array = np.ascontiguousarray(array)
        if array.dtype.kind == "f":
            array = np.round(array, 9)
        digest.update(f"{array.dtype.str};{array.shape};".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("builder", sorted(GRIDS))
def test_a_changed_mesh_needs_a_policy_bump(builder: str) -> None:
    ds = GRIDS[builder]()
    assert _mesh_builder(describe_source(ds).geometry) == builder
    version = MESH_POLICY[builder]
    assert MESH_HASHES.get((builder, version)) == _mesh_hash(ds), (
        f"The {builder} mesh changed: bump MESH_POLICY[{builder!r}] so cached weights are "
        "recomputed, and record the new hash in MESH_HASHES under the new version."
    )


def test_regular_grids_get_a_new_digest() -> None:
    source = describe_source(_regular())
    assert source.mesh_policy == ("regular", MESH_POLICY["regular"])
    assert MESH_POLICY["regular"] >= 2
    salt = f"{source.geometry_digest};mesh=regular:{MESH_POLICY['regular']}"
    assert source.digest == hashlib.sha256(salt.encode()).hexdigest()
    assert source.digest != source.geometry_digest


@pytest.mark.parametrize("builder", ["curvilinear", "unstructured"])
def test_baseline_policies_keep_the_geometry_digest(builder: str) -> None:
    source = describe_source(GRIDS[builder]())
    assert source.mesh_policy == (builder, 1)
    assert source.digest == source.geometry_digest


def test_mesh_policy_is_read_only() -> None:
    with pytest.raises(TypeError):
        MESH_POLICY["regular"] = 3  # type: ignore[index]
