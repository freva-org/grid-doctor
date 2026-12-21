"""Mesh policy: a change in how a grid type's mesh is built changes its digest (#150)."""

import hashlib
import pickle

import numpy as np
import pytest
import xarray as xr

from grid_doctor.metadata import _keys as keys
from grid_doctor.weights import MESH_POLICY, SourceDescription, describe_source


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
    # Crosses the dateline: x runs from 160 to 200 degrees east
    y, x = np.meshgrid(np.linspace(-30.0, 30.0, 4), np.linspace(160.0, 200.0, 5), indexing="ij")
    return xr.Dataset(
        {"t": (("y", "x"), np.zeros(y.shape))},
        coords={
            "lat": (("y", "x"), y + 0.1 * x, {"units": "degrees_north"}),
            "lon": (("y", "x"), x, {"units": "degrees_east"}),
        },
    )


def _unstructured() -> xr.Dataset:
    # The last two cells have a vertex on the north pole and cross the dateline
    clon = np.array([0.0, 10.0, 20.0, 0.0, 180.0])
    clat = np.array([0.0, 5.0, 0.0, 85.0, 0.0])
    clon_v = np.array(
        [[-5.0, 5.0, 0.0], [5.0, 15.0, 10.0], [15.0, 25.0, 20.0], [-10.0, 10.0, 0.0], [175.0, -175.0, 180.0]]
    )
    clat_v = np.array([[-5.0, -5.0, 5.0], [0.0, 0.0, 10.0], [-5.0, -5.0, 5.0], [80.0, 80.0, 90.0], [-5.0, -5.0, 5.0]])
    return xr.Dataset(
        {"t": (("ncells",), np.zeros(clon.size))},
        coords={
            "clon": ("ncells", clon, {"units": "degrees_east", "bounds": "clon_vertices"}),
            "clat": ("ncells", clat, {"units": "degrees_north", "bounds": "clat_vertices"}),
            "clon_vertices": (("ncells", "vertices"), clon_v),
            "clat_vertices": (("ncells", "vertices"), clat_v),
        },
    )


def _unstructured_without_markers() -> xr.Dataset:
    # 1-D centres on a dimension grid-doctor doesn't know, and no CDI_grid_type attribute
    return _unstructured().rename({"ncells": "face"})


GRIDS = {"regular": _regular, "curvilinear": _curvilinear, "unstructured": _unstructured}

# The mesh each builder made for the grid above, at its MESH_POLICY version.
# When a builder's mesh changes, this test fails: bump that builder in
# MESH_POLICY (so cached weights stop matching) and record the new hash
# under the new version.
MESH_HASHES = {
    ("regular", 2): "78ace99f158d1f1d59c5d683ab9e2f0b3472b0041c24952f738e01f7f97195e1",
    ("curvilinear", 1): "9bd02509f106f4b50b481f5fb7138ebe1ca113eda536add0c8fd6950d90e03cc",
    ("unstructured", 1): "94be6af182077c6962cfeec6dc72136995eaa3232ce6b1ffc527eb1337854137",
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
    assert describe_source(ds).kind == builder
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


def test_an_unrelated_variable_does_not_change_the_builder() -> None:
    ds = _regular().assign(aux=("ncells", np.zeros(4)))
    for source_kind in ("auto", "regular"):
        source = describe_source(ds, source_kind=source_kind)
        assert source.mesh_policy == ("regular", MESH_POLICY["regular"])
        assert source.digest == describe_source(_regular()).digest


def test_unstructured_centres_on_an_unknown_dimension_are_unstructured() -> None:
    ds = _unstructured_without_markers()
    marked = ds.assign(t=ds.t.assign_attrs(CDI_grid_type="unstructured"))
    for source_kind in ("auto", "unstructured"):
        assert describe_source(ds, source_kind=source_kind).mesh_policy == ("unstructured", 1)
        assert describe_source(marked, source_kind=source_kind).mesh_policy == ("unstructured", 1)


def test_the_mesh_is_built_by_the_classified_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    source = describe_source(_unstructured())

    def classify_again(*args: object, **kwargs: object) -> bool:
        raise AssertionError("the source grid was classified again")

    monkeypatch.setattr("grid_doctor._geometry.mesh._is_unstructured", classify_again)
    assert source.source_mesh.face_count == 5
    assert source.digest == source.geometry_digest


def test_a_pickled_description_rebuilds_its_mesh() -> None:
    source = describe_source(_regular())
    assert source.source_mesh.face_count == 42
    restored = pickle.loads(pickle.dumps(source))
    assert "_mesh_and_dims" not in restored.__dict__
    assert "digest" not in restored.__dict__
    assert restored.kind == "regular"
    assert restored.digest == source.digest


def test_the_weight_metadata_records_the_mesh_policy() -> None:
    source = describe_source(_curvilinear(), source_kind="curvilinear")
    assert source.metadata[keys.SOURCE_KIND_ATTR] == "curvilinear"
    assert source.metadata[keys.MESH_BUILDER_ATTR] == "curvilinear"
    assert source.metadata[keys.MESH_POLICY_VERSION_ATTR] == MESH_POLICY["curvilinear"]
    assert source.metadata[keys.SOURCE_GEOMETRY_HASH_ATTR] == source.geometry_digest


@pytest.mark.parametrize(
    ("grid", "kind"),
    [
        # 1-D centres on two dimensions are a regular grid: as curvilinear its
        # longitude seam would be lost, and the cache key would be the regular one.
        (_regular, "curvilinear"),
        # Centres on one shared dimension are cells: as regular they would become
        # an N x N product of unrelated x and y dimensions.
        (lambda: _unstructured_without_markers().assign_coords(x=[0, 1], y=[0, 1]), "regular"),
        (lambda: _unstructured_without_markers().assign_coords(x=[0, 1], y=[0, 1]), "curvilinear"),
        (_curvilinear, "regular"),
    ],
)
def test_an_explicit_kind_the_coordinates_do_not_describe_is_refused(grid, kind) -> None:
    with pytest.raises(ValueError, match=f"source_kind='{kind}' does not fit"):
        describe_source(grid(), source_kind=kind, source_units="deg")


def test_2d_coordinates_are_curvilinear_whatever_markers_the_dataset_carries() -> None:
    plain = describe_source(_curvilinear(), source_units="deg")
    marked = _curvilinear().assign(aux=(("y", "ncells"), np.zeros((4, 2))))
    marked.aux.attrs["CDI_grid_type"] = "unstructured"
    assert describe_source(marked, source_units="deg").mesh_policy == plain.mesh_policy
    on_cells = describe_source(_curvilinear().rename({"x": "ncells"}), source_units="deg")
    assert on_cells.kind == "curvilinear"


def test_unstructured_on_2d_coordinates_is_refused() -> None:
    with pytest.raises(ValueError, match="source_kind='unstructured' does not fit"):
        describe_source(_curvilinear(), source_kind="unstructured", source_units="deg")


def test_an_unrelated_cell_dimension_does_not_make_a_curvilinear_grid_unstructured() -> None:
    plain = describe_source(_curvilinear(), source_units="deg")
    mixed = describe_source(_curvilinear().assign(aux=("ncells", [1, 2])), source_units="deg")
    assert mixed.mesh_policy == plain.mesh_policy == ("curvilinear", MESH_POLICY["curvilinear"])
    assert mixed.source_dims == plain.source_dims


def test_the_cell_dimension_is_the_one_the_centres_share() -> None:
    plain = describe_source(_unstructured_without_markers(), source_units="deg")
    mixed = describe_source(_unstructured_without_markers().assign(aux=("ncells", [7.0])), source_units="deg")
    assert plain.source_dims == mixed.source_dims == ("face",)


def test_a_description_built_directly_with_kind_auto_is_classified() -> None:
    described = describe_source(_regular(), source_units="deg")
    direct = SourceDescription(dataset=described.dataset, geometry=described.geometry, kind="auto")
    assert direct.kind == "regular"
    assert direct.digest == described.digest


def test_a_description_pickled_with_its_cached_mesh_rebuilds_it() -> None:
    source = describe_source(_regular(), source_units="deg")
    fresh_top = source.source_mesh.node_lat.max()
    # An earlier release pickled the whole instance dict, cached values included
    stale = dict(source.__dict__, digest="stale", _mesh_and_dims=("stale mesh", ("y", "x")))
    restored = SourceDescription.__new__(SourceDescription)
    restored.__setstate__(stale)
    assert restored.digest == source.digest
    assert restored.source_mesh.node_lat.max() == fresh_top


def test_a_description_pickled_with_kind_auto_is_classified_when_loaded() -> None:
    source = describe_source(_regular(), source_units="deg")
    restored = SourceDescription.__new__(SourceDescription)
    # An earlier release stored kind="auto" unresolved
    restored.__setstate__({"dataset": source.dataset, "geometry": source.geometry, "kind": "auto"})
    assert restored.kind == "regular"
    assert restored.digest == source.digest
