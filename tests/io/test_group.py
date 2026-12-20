"""Level store names (``level_name``) and the multiscales group over a flat pyramid."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import grid_doctor as gd
from grid_doctor.io import StoreExistsError
from grid_doctor.io._save import level_store_names, save_pyramid
from grid_doctor.metadata import CELL_DIM, HealpixGrid, HealpixMetadata, PyramidMetadata
from grid_doctor.types import ZarrStore

from ..helpers import _weight_file
from ..io.fanout_helpers import _WEIGHTS, MAX_LEVEL, _pyramid, _run_all


@pytest.fixture(autouse=True, scope="module")
def _weights(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Synthetic weights, so the tests do not need ESMPy."""
    _WEIGHTS[:] = [_weight_file(tmp_path_factory.mktemp("weights") / "w.nc")]


class TestLevelName:
    def test_default_names(self) -> None:
        assert level_store_names([10, 9]) == {10: "level_10.zarr", 9: "level_9.zarr"}

    def test_zero_padded(self) -> None:
        assert level_store_names([10, 9], "level_{level:02d}") == {10: "level_10", 9: "level_09"}

    @pytest.mark.parametrize("bad", ["level.zarr", "level_{lvl}", "level_{0}", "../level_{level}", "a/{level}"])
    def test_invalid(self, bad: str) -> None:
        with pytest.raises(ValueError, match="level_name"):
            level_store_names([1, 0], bad)

    @pytest.mark.parametrize(
        ("level_name", "level"),
        [
            ("level.zarr", 0),
            ("level_{level.real}", 0),
            ("level_{level[0]}", 0),
            ("level_{level:0{level.real}d}", 0),
            ("z{level:x}rr.json", 10),
        ],
    )
    def test_invalid_level_store_names(self, tmp_path: Path, level_name: str, level: int) -> None:
        """Reject invalid fields and names reserved for the parent group."""
        dataset = xr.Dataset({"value": (CELL_DIM, da.zeros(12 * 4**level, chunks=192))})
        with pytest.raises(ValueError):
            gd.init_pyramid_store(
                {level: dataset}, str(tmp_path / "pyramid"), zarr_format=3, level_name=level_name, write_coords=False
            )

    def test_init_and_tasks_use_the_names(self, tmp_path: Path) -> None:
        pyramid = _pyramid()
        manifest = gd.init_pyramid_store(
            pyramid, str(tmp_path), split={"time": 2}, zarr_format=3, level_name="level_{level:02d}"
        )
        assert [spec.store for spec in manifest.levels] == [f"level_{n:02d}" for n in range(MAX_LEVEL, -1, -1)]
        _run_all(pyramid, manifest.tasks)
        assert gd.check_pyramid_store(manifest).complete
        for level in pyramid:
            assert (tmp_path / f"level_{level:02d}" / "zarr.json").is_file()
            assert not (tmp_path / f"level_{level}.zarr").exists()

    def test_resume_with_another_name_is_refused(self, tmp_path: Path) -> None:
        pyramid = _pyramid()
        gd.init_pyramid_store(pyramid, str(tmp_path), split={"time": 2}, level_name="level_{level}")
        with pytest.raises(StoreExistsError, match="level_name"):
            gd.init_pyramid_store(pyramid, str(tmp_path), split={"time": 2}, if_exists="resume")
        resumed = gd.init_pyramid_store(
            pyramid, str(tmp_path), split={"time": 2}, if_exists="resume", level_name="level_{level}"
        )
        assert resumed.levels[0].store == f"level_{MAX_LEVEL}"

    def test_multiscales_rejects_level_name(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError, match="level_name"):
            gd.init_pyramid_store(_pyramid(), str(tmp_path), structure="multiscales", level_name="l{level}")

    def test_save_pyramid_flat(self, tmp_path: Path) -> None:
        save_pyramid(_pyramid(), str(tmp_path), mode="w", level_name="level_{level}")
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"level_{n}" for n in range(MAX_LEVEL + 1))


class TestWritePyramidGroup:
    @pytest.mark.parametrize("zarr_format", [2, 3])
    def test_fanout_store_opens_as_datatree(self, tmp_path: Path, zarr_format: int) -> None:
        pyramid = _pyramid()
        path = str(tmp_path / "out.zarr")
        manifest = gd.init_pyramid_store(
            pyramid,
            path,
            split={"time": 2},
            zarr_format=zarr_format,  # type: ignore[arg-type]
            level_name="level_{level}",
        )
        _run_all(pyramid, manifest.tasks)
        metadata = gd.write_pyramid_group(path, attributes={"title": "test"})

        assert [level.asset for level in metadata.levels] == [f"level_{n}" for n in range(MAX_LEVEL, -1, -1)]
        tree = xr.open_datatree(path, engine="zarr", zarr_format=zarr_format)
        assert tree.attrs["title"] == "test"
        assert PyramidMetadata.from_attrs(tree.attrs) == metadata
        for level, ds in pyramid.items():
            stored = tree[f"level_{level}"].to_dataset()
            flat = xr.open_zarr(f"{path}/level_{level}", zarr_format=zarr_format)
            xr.testing.assert_identical(stored.compute(), flat.compute())
            assert set(ds.data_vars) <= set(stored.data_vars)

    def test_derived_from_uses_store_names(self, tmp_path: Path) -> None:
        pyramid = _pyramid()
        manifest = gd.init_pyramid_store(pyramid, str(tmp_path), split={"time": 2}, zarr_format=3)
        _run_all(pyramid, manifest.tasks)
        metadata = gd.write_pyramid_group(str(tmp_path), consolidate=False)
        assets = {level.asset for level in metadata.levels}
        assert assets == {f"level_{n}.zarr" for n in range(MAX_LEVEL + 1)}
        assert all(level.derived_from in assets for level in metadata.levels if level.derived_from)

    def test_write_pyramid_group_without_create_default_indexes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Support xarray releases that cannot disable default indexes."""
        open_zarr = xr.open_zarr

        def open_zarr_legacy(
            store: ZarrStore, *, zarr_format: Literal[2, 3], chunks: None = None, decode_times: bool = True
        ) -> xr.Dataset:
            return open_zarr(store, zarr_format=zarr_format, chunks=chunks, decode_times=decode_times)

        monkeypatch.setattr(xr, "open_zarr", open_zarr_legacy)
        grid = HealpixGrid(level=0)
        dataset = HealpixMetadata(grid).apply(xr.Dataset(coords={"cell": np.arange(grid.npix)}))
        path = str(tmp_path / "pyramid")
        gd.init_pyramid_store({0: dataset}, path, level_name="level_{level}")
        metadata = gd.write_pyramid_group(path, consolidate=False)

        (level,) = metadata.levels
        assert level.asset == "level_0"
        assert level.grid == grid
        assert level.coordinate == "cell"

    @pytest.mark.parametrize("level_name", ["level_{level}.zarr", "scale-{level:02d}"])
    def test_published_pyramid_can_be_saved_from_datatree(self, tmp_path: Path, level_name: str) -> None:
        """Use published level IDs when the filenames differ from DataTree defaults."""
        source = str(tmp_path / "source")
        target = str(tmp_path / "target")
        # Full grids can be saved without CF metadata that identifies their levels.
        pyramid = {level: xr.Dataset({"value": (CELL_DIM, np.arange(12 * 4**level))}) for level in (1, 0)}
        manifest = gd.init_pyramid_store(pyramid, source, level_name=level_name)
        for task in manifest.tasks:
            gd.write_pyramid_task(pyramid, task)
        gd.write_pyramid_group(source)

        with xr.open_datatree(source, engine="zarr") as tree:
            tree.gd.save_store(target, mode="w")
        for level, dataset in pyramid.items():
            with xr.open_zarr(f"{target}/level_{level}.zarr") as saved:
                xr.testing.assert_equal(saved, dataset)

    @pytest.mark.parametrize(("previous_format", "zarr_format"), [(2, 2), (3, 2), (3, 3)])
    def test_published_pyramid_overwrite(
        self, tmp_path: Path, previous_format: Literal[2, 3], zarr_format: Literal[2, 3]
    ) -> None:
        """Publish only replacement levels after changing the name or Zarr format."""
        path = str(tmp_path)
        initial = {0: xr.Dataset({"value": ("cell", [1] * 12)})}
        gd.init_pyramid_store(initial, path, zarr_format=previous_format, materialise=["value"], level_name="level_{level}")
        gd.write_pyramid_group(path, attributes={"title": "initial"})

        unrelated = tmp_path / "notes.txt"
        unrelated.write_text("keep this", encoding="utf-8")
        replacement = xr.Dataset({"value": ("cell", [2] * 12)})
        gd.init_pyramid_store(
            {0: replacement},
            path,
            zarr_format=zarr_format,
            materialise=["value"],
            level_name="level_{level:02d}",
            if_exists="overwrite",
        )
        gd.write_pyramid_group(path, attributes={"title": "replacement"})
        with xr.open_datatree(path, engine="zarr") as tree:
            assert tree.attrs["title"] == "replacement"
            assert list(tree.children) == ["level_00"]
            xr.testing.assert_identical(tree["level_00"].to_dataset().load(), replacement)
        assert unrelated.read_text(encoding="utf-8") == "keep this"
