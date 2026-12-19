"""Chunk and shard sizes (``grid_doctor.io._chunking``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

import grid_doctor as gd
from grid_doctor.io._chunking import MIB, _cell_blocks, chunk_pyramid, healpix_chunks, healpix_shards


def _ncell(level: int) -> int:
    return 12 * 4**level


def _mib(sizes: dict[str, int], itemsize: int = 4) -> float:
    return float(np.prod(list(sizes.values()))) * itemsize / MIB


class TestCellBlocks:
    @pytest.mark.parametrize("level", [0, 1, 5, 12])
    def test_blocks_divide_the_level(self, level: int) -> None:
        blocks = _cell_blocks(level)
        assert blocks == sorted(blocks)
        assert blocks[-1] == _ncell(level)
        assert all(_ncell(level) % b == 0 for b in blocks)


class TestIssueExample:
    """16 time steps, 16 MiB chunks, 256 MiB shards (issue #153)."""

    @pytest.mark.parametrize(
        ("level", "chunk_cells", "shard_cells", "shard_mib"),
        [
            (10, 4**9, 4**11, 256),
            (9, 4**9, _ncell(9), 192),
            (8, 4**9, _ncell(8), 48),
            (7, _ncell(7), _ncell(7), 12),
            (3, _ncell(3), _ncell(3), 12 * 64 * 16 * 4 / MIB),
        ],
    )
    def test_levels(self, level: int, chunk_cells: int, shard_cells: int, shard_mib: float) -> None:
        chunks = healpix_chunks(level, ntime=16)
        shards = healpix_shards(level, chunks, ntime=16)
        assert chunks == {"time": 16, "cell": chunk_cells}
        assert shards == {"time": 16, "cell": shard_cells}
        assert _mib(shards) == pytest.approx(shard_mib)
        assert _mib(chunks) <= 16


class TestHealpixChunks:
    def test_long_series_stops_at_min_cell_block(self) -> None:
        assert healpix_chunks(10, ntime=8760) == {"time": 4096, "cell": 1024}

    def test_min_cell_block_is_configurable(self) -> None:
        assert healpix_chunks(10, ntime=8760, min_cell_block=16) == {"time": 8760, "cell": 256}

    def test_one_step_gives_large_patches(self) -> None:
        assert healpix_chunks(10, ntime=1) == {"time": 1, "cell": 4**11}

    def test_no_time(self) -> None:
        assert healpix_chunks(10) == {"cell": 4**11}

    def test_dtype_and_ratio(self) -> None:
        assert healpix_chunks(10, ntime=16, dtype="float64") == {"time": 16, "cell": 4**8}
        assert healpix_chunks(10, ntime=16, compression_ratio=4) == {"time": 16, "cell": 4**10}

    def test_dimension_names(self) -> None:
        assert healpix_chunks(2, ntime=4, time_dim="t", cell_dim="ncells") == {"t": 4, "ncells": 192}

    def test_min_cell_block_capped_at_level(self) -> None:
        assert healpix_chunks(2, ntime=10**9) == {"time": 16 * MIB // 4 // 192, "cell": 192}

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"level": -1}, "level"),
            ({"level": 4, "ntime": 0}, "ntime"),
            ({"level": 4, "target_mib": 0}, "target size"),
            ({"level": 4, "compression_ratio": 0}, "compression_ratio"),
            ({"level": 4, "min_cell_block": 1000}, "power of 4"),
        ],
    )
    def test_invalid(self, kwargs: dict[str, int], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            healpix_chunks(**kwargs)

    @pytest.mark.parametrize("level", range(0, 16))
    @pytest.mark.parametrize("ntime", [1, 7, 16, 365, 8760])
    def test_chunks_divide_level_and_fit(self, level: int, ntime: int) -> None:
        chunks = healpix_chunks(level, ntime=ntime)
        assert _ncell(level) % chunks["cell"] == 0
        assert 1 <= chunks["time"] <= ntime
        assert _mib(chunks) <= 16 or chunks["time"] == 1


class TestHealpixShards:
    def test_shard_is_whole_chunks(self) -> None:
        chunks = healpix_chunks(12, ntime=24)
        shards = healpix_shards(12, chunks, ntime=24)
        assert shards["cell"] % chunks["cell"] == 0
        assert _ncell(12) % shards["cell"] == 0
        assert shards["time"] == chunks["time"]
        assert _mib(shards) <= 256

    def test_whole_level_grows_along_time(self) -> None:
        chunks = healpix_chunks(5, ntime=24)  # whole level, 24 steps
        assert chunks == {"time": 24, "cell": _ncell(5)}
        shards = healpix_shards(5, chunks, ntime=24 * 100)
        assert shards["cell"] == _ncell(5)
        assert shards["time"] % 24 == 0
        assert 24 < shards["time"] <= 24 * 100
        assert _mib(shards) <= 256

    def test_time_not_grown_without_ntime(self) -> None:
        chunks = healpix_chunks(5, ntime=24)
        assert healpix_shards(5, chunks) == chunks

    def test_chunk_larger_than_target(self) -> None:
        chunks = {"time": 1, "cell": _ncell(10)}  # 48 MiB
        assert healpix_shards(10, chunks, target_mib=16) == chunks

    def test_other_dimensions_keep_their_chunk(self) -> None:
        shards = healpix_shards(10, {"time": 16, "depth": 1, "cell": 4**9}, ntime=16)
        assert shards == {"time": 16, "depth": 1, "cell": 4**11}

    def test_needs_cell(self) -> None:
        with pytest.raises(ValueError, match="no 'cell'"):
            healpix_shards(4, {"time": 4})

    def test_cell_chunk_must_divide_level(self) -> None:
        with pytest.raises(ValueError, match="does not divide"):
            healpix_shards(4, {"cell": 1000})


def _level(level: int, ntime: int = 32, dtype: str = "float32", depth: int | None = None) -> xr.Dataset:
    ncell = _ncell(level)
    rng = np.random.default_rng(level)
    shape: tuple[int, ...] = (ntime, ncell) if depth is None else (ntime, depth, ncell)
    dims = ("time", "cell") if depth is None else ("time", "depth", "cell")
    return xr.Dataset(
        {
            "ta": (dims, rng.random(shape).astype(dtype)),
            "orog": (("cell",), rng.random(ncell).astype("float32")),
            "info": (("time",), np.arange(ntime)),
        },
        coords={"time": np.arange(ntime)},
    )


class TestChunkPyramid:
    def test_encoding_and_dask_chunks(self) -> None:
        pyramid = {lvl: _level(lvl) for lvl in (2, 3)}
        chunked, encoding = chunk_pyramid(pyramid, chunk_mib=0.01, shard_mib=0.04)
        for lvl, ds in chunked.items():
            chunks = healpix_chunks(lvl, ntime=32, target_mib=0.01)
            shards = healpix_shards(lvl, chunks, ntime=32, target_mib=0.04)
            assert encoding[lvl]["ta"] == {
                "chunks": (chunks["time"], chunks["cell"]),
                "shards": (shards["time"], shards["cell"]),
            }
            assert encoding[lvl]["orog"]["chunks"] == (chunks["cell"],)
            assert "info" not in encoding[lvl]
            assert ds["ta"].data.chunksize == (shards["time"], shards["cell"])

    def test_without_shards(self) -> None:
        chunked, encoding = chunk_pyramid({3: _level(3)}, chunk_mib=0.01, shard_mib=None)
        assert "shards" not in encoding[3]["ta"]
        assert chunked[3]["ta"].data.chunksize == encoding[3]["ta"]["chunks"]

    def test_ntime_overrides_length(self) -> None:
        _, encoding = chunk_pyramid({3: _level(3)}, ntime=8, chunk_mib=1)
        assert encoding[3]["ta"]["chunks"] == (8, _ncell(3))

    def test_largest_dtype_sets_the_size(self) -> None:
        _, enc32 = chunk_pyramid({6: _level(6)}, chunk_mib=1)
        _, enc64 = chunk_pyramid({6: _level(6, dtype="float64")}, chunk_mib=1)
        assert enc32[6]["ta"]["chunks"] == (32, 8192)
        assert enc64[6]["ta"]["chunks"] == (32, 4096)

    def test_other_dimensions_get_chunk_one(self) -> None:
        chunked, encoding = chunk_pyramid({3: _level(3, depth=5)}, chunk_mib=1)
        assert encoding[3]["ta"]["chunks"] == (32, 1, _ncell(3))
        assert chunked[3]["ta"].data.chunksize[1] == 1

    def test_level_without_cells_untouched(self) -> None:
        ds = xr.Dataset({"x": (("time",), np.arange(3))})
        chunked, encoding = chunk_pyramid({0: ds})
        assert chunked[0] is ds
        assert encoding[0] == {}


class TestWrite:
    @pytest.mark.parametrize("init", [False, True])
    def test_sharded_store(self, tmp_path: Path, init: bool) -> None:
        pyramid = {lvl: _level(lvl, ntime=8) for lvl in (2, 3)}
        chunked, encoding = chunk_pyramid(pyramid, chunk_mib=0.01, shard_mib=0.04, ntime=8)
        if init:
            manifest = gd.init_pyramid_store(chunked, str(tmp_path), zarr_format=3, encoding=encoding)
            assert manifest is not None
            for task in manifest.tasks:
                gd.write_pyramid_task(chunked, task)
            gd.check_pyramid_store(str(tmp_path)).raise_if_incomplete()
        else:
            gd.save_pyramid(chunked, str(tmp_path), zarr_format=3, encoding=encoding)
        for lvl in pyramid:
            array = zarr.open_group(tmp_path / f"level_{lvl}.zarr")["ta"]
            assert isinstance(array, zarr.Array)
            assert array.chunks == encoding[lvl]["ta"]["chunks"]
            assert array.shards == encoding[lvl]["ta"]["shards"]
            stored = xr.open_zarr(tmp_path / f"level_{lvl}.zarr")["ta"].values
            np.testing.assert_array_equal(stored, pyramid[lvl]["ta"].values)
