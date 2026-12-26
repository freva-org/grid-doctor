"""Single-process parts of batch runs: task layout, coarsening chain, setup helpers, CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import grid_doctor as gd
from grid_doctor.batch._setup import drop_geometry, publish_weights, remapped_variables, yac_readable
from grid_doctor.batch._tasks import FieldBlock, TaskLayout, prefetched, source_exchanges
from grid_doctor.batch._writer import Chain
from grid_doctor.batch.cli import get_parser
from grid_doctor.io import WriteTask
from grid_doctor.metadata import HealpixGrid
from grid_doctor.weights import WeightsDescription, WeightsStore, describe_source

from ..helpers import with_healpix_metadata


def _task(region: tuple[tuple[str, int, int], ...] = ()) -> WriteTask:
    return WriteTask(
        task_id="task-000000",
        manifest_id="m",
        path="/tmp/x",
        zarr_format=2,
        variables=("a", "b"),
        region=region,
        levels=(1, 0),
    )


class TestTasks:
    def test_layout_counts_and_split(self) -> None:
        layout = TaskLayout((FieldBlock("a", ("time",), (3,)), FieldBlock("b", ("time", "z"), (3, 2))), 4)
        assert layout.n_fields == 9 and layout.n_exchanges == 3
        received = np.arange(12 * 5, dtype=float).reshape(12, 5)
        (a_block, a), (b_block, b) = layout.split(received)
        assert a.shape == (3, 5) and b.shape == (3, 2, 5)
        np.testing.assert_array_equal(b[0, 1], received[4])

    def test_source_exchanges_masks_and_pads(self) -> None:
        ds = xr.Dataset(
            {
                "a": (("time", "y", "x"), np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)),
                "b": (("x", "time", "y"), np.ones((3, 2, 2))),
            }
        )
        ds["a"][1, 0, 0] = np.nan
        layout = TaskLayout((FieldBlock("a", ("time",), (1,)), FieldBlock("b", ("time",), (1,))), 3)
        task = _task((("time", 1, 2),))
        exchanges = list(source_exchanges(ds, task, layout, ("y", "x")))
        assert len(exchanges) == 1
        values, mask = exchanges[0]
        assert values.shape == mask.shape == (3, 6)
        np.testing.assert_array_equal(values[0], [0.0, 7, 8, 9, 10, 11])  # time 1, NaN -> 0
        np.testing.assert_array_equal(mask[0], [0.0, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(values[1], np.ones(6))  # transposed to (time, y, x)
        np.testing.assert_array_equal(mask[2], np.zeros(6))  # padding is masked

    def test_prefetched_keeps_order(self) -> None:
        assert list(prefetched(iter(range(5)))) == [0, 1, 2, 3, 4]
        assert list(prefetched([])) == []


class TestChain:
    @pytest.mark.parametrize("mode", ["mean", "mode"])
    def test_matches_coarsen_healpix(self, mode: str) -> None:
        rng = np.random.default_rng(0)
        values = rng.integers(0, 3, (2, 12 * 4**3)).astype(float)
        values[:, ::7] = np.nan
        ds = with_healpix_metadata(xr.Dataset({"v": (("time", "cell"), values)}), level=3)
        chain = Chain(values)
        for level in (2, 1, 0):
            chain = chain.coarsen(mode, 0.5)  # type: ignore[arg-type]
            expected = gd.coarsen_healpix(ds, level, coarsen_mode=mode)["v"].values  # type: ignore[arg-type]
            np.testing.assert_array_equal(chain.values, expected)

    def test_rebuild_from_gathered_arrays(self) -> None:
        values = np.random.default_rng(1).random((1, 48))
        one = Chain(values).coarsen("mean", 0.5)
        halves = [Chain(values[:, :24]).coarsen("mean", 0.5), Chain(values[:, 24:]).coarsen("mean", 0.5)]
        gathered = tuple(np.concatenate(parts, axis=-1) for parts in zip(*(h.arrays() for h in halves)))
        rebuilt = halves[0].from_arrays(gathered, 0.5)
        np.testing.assert_array_equal(rebuilt.values, one.values)
        np.testing.assert_array_equal(rebuilt.coarsen("mean", 0.5).values, one.coarsen("mean", 0.5).values)


class TestSetup:
    def test_drop_geometry_and_remapped_variables(self, unstructured_ds: xr.Dataset) -> None:
        ds = unstructured_ds.assign(meta=("time", np.arange(2.0)))
        dropped = drop_geometry(ds)
        assert "clon_vertices" not in dropped and "clat_vertices" not in dropped
        assert remapped_variables(dropped, ("cell",)) == ["temperature", "pressure"]

    @pytest.mark.parametrize("layout", ["esmf", "yac"])
    def test_yac_readable_converts_stored_weights(self, layout: str, tmp_path: Path) -> None:
        from grid_doctor.remap._yac import esmf_to_yac

        esmf = xr.Dataset(
            {"row": ("n_s", [1, 2, 2]), "col": ("n_s", [3, 1, 2]), "S": ("n_s", [1.0, 0.25, 0.75])},
            attrs={"grid_doctor_backend": "esmpy", "grid_doctor_level": 3},
        )
        path = tmp_path / "w.nc"
        (esmf if layout == "esmf" else esmf_to_yac(esmf, src_grid_name="a", dst_grid_name="b")).to_netcdf(path)
        work = tmp_path / "work"
        work.mkdir()
        copy = yac_readable(path, work)
        assert copy.parent == work
        with xr.open_dataset(copy) as ds:
            assert ds.attrs["src_grid_name"] == "grid_doctor_source"
            assert ds.attrs["dst_grid_name"] == "grid_doctor_target"
            assert ds.attrs["grid_doctor_backend"] == "esmpy" and ds.attrs["grid_doctor_level"] == 3
            np.testing.assert_array_equal(ds["src_address"].values, [3, 1, 2])
            np.testing.assert_array_equal(ds["dst_address"].values, [1, 2, 2])


class _BrokenStore:
    def publish(self, desc: WeightsDescription, local_file: Path) -> None:
        raise PermissionError("read-only")

    def url(self, ref: object) -> str:
        return "s3://bucket/weights/x.nc"


class TestPublishWeights:
    @pytest.fixture
    def raw(self, regular_ds: xr.Dataset, tmp_path: Path) -> tuple[WeightsDescription, Path]:
        from grid_doctor.remap._yac import esmf_to_yac

        desc = WeightsDescription(describe_source(regular_ds), HealpixGrid(level=1), "conservative")
        work = tmp_path / "work"
        work.mkdir()
        raw = work / "raw.nc"
        esmf = xr.Dataset({"row": ("n_s", [1, 2]), "col": ("n_s", [1, 2]), "S": ("n_s", [1.0, 1.0])})
        esmf_to_yac(esmf).to_netcdf(raw)
        return desc, raw

    def test_kept_when_the_store_fails(
        self, raw: tuple[WeightsDescription, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        desc, path = raw
        kept = publish_weights(desc, _BrokenStore(), path, keep_dir=tmp_path)  # type: ignore[arg-type]
        assert kept is not None and kept.parent == tmp_path and kept.exists()
        assert str(kept) in caplog.text and "s3://bucket/weights/x.nc" in caplog.text
        with xr.open_dataset(kept) as w:
            assert {"row", "col", "S"} <= set(map(str, w.variables))
            assert w.attrs["grid_doctor_backend"] == "yac"

    def test_out_without_store(self, raw: tuple[WeightsDescription, Path], tmp_path: Path) -> None:
        desc, path = raw
        out = tmp_path / "out" / "w.nc"
        assert publish_weights(desc, None, path, out=out, keep_dir=tmp_path) == out
        with xr.open_dataset(out) as w:
            assert w["row"].values.tolist() == [1, 2]

    def test_published_to_the_store(self, raw: tuple[WeightsDescription, Path], tmp_path: Path) -> None:
        desc, path = raw
        store = WeightsStore(str(tmp_path / "store"))
        assert publish_weights(desc, store, path, keep_dir=tmp_path) is None
        assert store.exists(desc)
        assert not list(tmp_path.glob("weights-*.nc"))


class TestCli:
    def test_defaults(self) -> None:
        args = get_parser().parse_args(["a.nc", "b.nc", "-o", "out"])
        assert args.input == ["a.nc", "b.nc"]
        assert args.method == "conservative" and args.store_weights and args.if_exists == "error"
        assert args.level is None and args.time_chunk == 1 and args.task_size is None
        assert args.weights_out is None

    def test_rejects_zero_collection_size(self) -> None:
        with pytest.raises(SystemExit):
            get_parser().parse_args(["a.nc", "-o", "out", "--collection-size", "0"])
