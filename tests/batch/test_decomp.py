"""Cell decomposition of batch runs (``grid_doctor.batch._decomp``)."""

from __future__ import annotations

import pytest

from grid_doctor.batch._decomp import decompose, npix


def _check(max_level: int, min_level: int, n_writers: int, chunk: int) -> None:
    chunks = {level: chunk for level in range(min_level, max_level + 1)}
    d = decompose(max_level, min_level, n_writers, chunks)
    assert len(d.ranges) == n_writers
    assert d.ranges[0][0] == 0 and d.ranges[-1][1] == npix(max_level)
    for (_, stop), (start, _) in zip(d.ranges, d.ranges[1:]):
        assert stop == start  # contiguous, in writer order
    assert min_level <= d.local_min_level <= max_level
    for writer in range(n_writers):
        for level in range(d.local_min_level, max_level + 1):
            start, stop = d.cells(writer, level)
            size = min(chunk, npix(level))
            # Every writer starts on a chunk boundary and ends on one or at the end.
            assert start % size == 0
            assert stop % size == 0 or stop == npix(level)
            factor = 4 ** (max_level - level)
            assert start * factor == d.ranges[writer][0] and stop * factor == d.ranges[writer][1]


@pytest.mark.parametrize("max_level", [0, 1, 3, 5])
@pytest.mark.parametrize("n_writers", [1, 2, 3, 7, 64])
@pytest.mark.parametrize("chunk", [4, 16, 64, 4**10])
def test_ranges_are_chunk_aligned(max_level: int, n_writers: int, chunk: int) -> None:
    _check(max_level, 0, n_writers, chunk)


def test_example() -> None:
    d = decompose(4, 0, 3, {level: 64 for level in range(5)})
    assert d.ranges == ((0, 1024), (1024, 2048), (2048, 3072))
    assert d.local_min_level == 2


def test_more_writers_than_cells_leaves_some_idle() -> None:
    d = decompose(1, 0, 20, {0: 4, 1: 4})  # 12 units of 4 cells
    assert d.local_min_level == 1
    assert sum(stop > start for start, stop in d.ranges) == npix(1) // 4
    assert all(start == stop for start, stop in d.ranges[npix(1) // 4 :])


def test_local_levels_stop_at_min_level() -> None:
    d = decompose(5, 4, 1, {4: 16, 5: 16})
    assert d.local_min_level == 4
    with pytest.raises(ValueError, match="not written locally"):
        d.cells(0, 3)


@pytest.mark.parametrize(("args", "match"), [((3, 0, 0), "writer"), ((2, 3, 1), "level range")])
def test_invalid(args: tuple[int, int, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        decompose(*args, {level: 4 for level in range(4)})
