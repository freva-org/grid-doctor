"""Tests for `grid_doctor.remap._sparse`."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from grid_doctor.remap import _sparse
from grid_doctor.remap._sparse import (
    _apply_scipy_batched,
    apply_weights_nd,
    extract_sparse_weights,
)
from grid_doctor.types import ApplyBackend

# ===================================================================
# Fixtures
# ===================================================================


@pytest.fixture()
def simple_matrix() -> csr_matrix:
    """2-target, 3-source weight matrix.

    target 0 = 0.5 * src[0] + 0.5 * src[1]
    target 1 = 1.0 * src[2]
    """
    return csr_matrix(
        np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    )


@pytest.fixture()
def identity_matrix() -> csr_matrix:
    """3×3 identity — pass-through."""
    return csr_matrix(np.eye(3, dtype=np.float64))


# ===================================================================
# extract_sparse_weights
# ===================================================================


class TestExtractSparseWeights:
    def test_one_based_to_zero_based(self) -> None:
        row = np.array([1, 2], dtype=np.int32)
        col = np.array([1, 2], dtype=np.int32)
        vals = np.array([0.25, 0.75], dtype=np.float64)
        matrix, n_target, n_source = extract_sparse_weights(row, col, vals)
        assert n_target == 2
        assert n_source == 2
        np.testing.assert_allclose(matrix.toarray(), np.diag([0.25, 0.75]))

    def test_zero_based_stays(self) -> None:
        row = np.array([0, 1], dtype=np.int32)
        col = np.array([0, 1], dtype=np.int32)
        vals = np.array([1.0, 1.0], dtype=np.float64)
        matrix, n_target, n_source = extract_sparse_weights(row, col, vals)
        assert n_target == 2
        assert n_source == 2
        np.testing.assert_allclose(matrix.toarray(), np.eye(2))

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            extract_sparse_weights(
                np.array([1, 2]), np.array([1]), np.array([1.0, 2.0])
            )

    @pytest.mark.parametrize(("row", "col"), [(1.5, 1.0), (1.0, 1.5), (np.nan, 1.0), (1.0, np.inf)])
    def test_nonintegral_addresses_raise(self, row: float, col: float) -> None:
        with pytest.raises(ValueError, match="finite integers"):
            extract_sparse_weights(np.array([row]), np.array([col]), np.ones(1), n_target=2, n_source=2)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            extract_sparse_weights(
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.float64),
            )

    def test_empty_with_known_shape(self) -> None:
        empty = np.array([], dtype=np.float64)
        matrix, n_target, n_source = extract_sparse_weights(empty, empty, empty, n_target=12, n_source=4)
        assert matrix.nnz == 0
        assert matrix.shape == (n_target, n_source) == (12, 4)

    def test_scrip_style_multiple_entries_per_row(self) -> None:
        row = np.array([1, 1, 2], dtype=np.int32)
        col = np.array([1, 2, 2], dtype=np.int32)
        vals = np.array([0.25, 0.75, 1.0], dtype=np.float64)
        matrix, n_target, n_source = extract_sparse_weights(row, col, vals)
        assert (n_target, n_source) == (2, 2)
        np.testing.assert_allclose(
            matrix.toarray(), np.array([[0.25, 0.75], [0.0, 1.0]])
        )
# ===================================================================
# _apply_scipy_batched
# ===================================================================


class TestApplyScipyBatched:
    def test_clean_data_renormalize(self, simple_matrix: csr_matrix) -> None:
        values = np.array([[2.0, 4.0, 6.0]], dtype=np.float64)
        result = _apply_scipy_batched(simple_matrix, values, "renormalize")
        np.testing.assert_allclose(result, [[3.0, 6.0]])

    def test_clean_data_propagate(self, simple_matrix: csr_matrix) -> None:
        values = np.array([[2.0, 4.0, 6.0]], dtype=np.float64)
        result = _apply_scipy_batched(simple_matrix, values, "propagate")
        np.testing.assert_allclose(result, [[3.0, 6.0]])

    def test_nan_renormalize(self, simple_matrix: csr_matrix) -> None:
        values = np.array([[10.0, np.nan, 3.0]], dtype=np.float64)
        result = _apply_scipy_batched(simple_matrix, values, "renormalize")
        np.testing.assert_allclose(result, [[10.0, 3.0]])

    def test_nan_propagate(self, simple_matrix: csr_matrix) -> None:
        values = np.array([[10.0, np.nan, 3.0]], dtype=np.float64)
        result = _apply_scipy_batched(simple_matrix, values, "propagate")
        assert np.isnan(result[0, 0])
        np.testing.assert_allclose(result[0, 1], 3.0)

    def test_all_nan_source_gives_nan(self, simple_matrix: csr_matrix) -> None:
        values = np.array([[np.nan, np.nan, np.nan]], dtype=np.float64)
        result = _apply_scipy_batched(simple_matrix, values, "renormalize")
        assert np.all(np.isnan(result))

    def test_multi_batch(self, simple_matrix: csr_matrix) -> None:
        values = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64
        )
        result = _apply_scipy_batched(simple_matrix, values, "renormalize")
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result[0], [1.5, 3.0])
        np.testing.assert_allclose(result[1], [4.5, 6.0])

    def test_static_mask_optimisation(self, simple_matrix: csr_matrix) -> None:
        """A mask shared by every slice needs only one support vector."""
        values = np.array(
            [
                [10.0, np.nan, 3.0],
                [20.0, np.nan, 6.0],
            ],
            dtype=np.float64,
        )
        result = _apply_scipy_batched(simple_matrix, values, "renormalize")
        np.testing.assert_allclose(result[:, 0], [10.0, 20.0])
        np.testing.assert_allclose(result[:, 1], [3.0, 6.0])

    def test_varying_mask_across_batch(self, simple_matrix: csr_matrix) -> None:
        """Different NaN patterns per slice should still work."""
        values = np.array(
            [
                [10.0, np.nan, 3.0],
                [np.nan, 20.0, 6.0],
            ],
            dtype=np.float64,
        )
        result = _apply_scipy_batched(simple_matrix, values, "renormalize")
        np.testing.assert_allclose(result[0], [10.0, 3.0])
        np.testing.assert_allclose(result[1], [20.0, 6.0])
# ===================================================================
# apply_weights_nd
# ===================================================================


def _require_backend(backend: ApplyBackend) -> None:
    pytest.importorskip(backend)
    if backend == "cupy" and not _sparse._cupy_available():
        pytest.skip("CUDA device unavailable")


class TestApplyWeightsNd:
    @pytest.mark.parametrize("source_dims", [0, 3])
    def test_invalid_source_dimension_count(self, simple_matrix: csr_matrix, source_dims: int) -> None:
        with pytest.raises(ValueError, match="n_source_dims"):
            apply_weights_nd(np.ones((2, 3)), matrix=simple_matrix, n_source_dims=source_dims)

    def test_empty_batch_preserves_outer_shape(self, simple_matrix: csr_matrix) -> None:
        result = apply_weights_nd(np.empty((4, 0, 3)), matrix=simple_matrix)
        assert result.shape == (4, 0, 2)

    @pytest.mark.parametrize("backend", ["scipy", "numba", "cupy"])
    def test_mask_changes_only_in_middle_slice(
        self, simple_matrix: csr_matrix, backend: ApplyBackend
    ) -> None:
        _require_backend(backend)
        values = np.array([[10.0, 20.0, 3.0], [np.nan, 20.0, np.nan], [10.0, 20.0, 3.0]])
        result = apply_weights_nd(values, matrix=simple_matrix, backend=backend, parallel=False)
        np.testing.assert_allclose(result, [[15.0, 3.0], [20.0, np.nan], [15.0, 3.0]])

    @pytest.mark.parametrize("backend", ["scipy", "numba", "cupy"])
    def test_propagate_requires_nonzero_contributors(self, backend: ApplyBackend) -> None:
        _require_backend(backend)
        # Rows contain opposite-signed weights, an explicit zero and a
        # contributor, no links, and only an explicit zero, respectively.
        matrix = csr_matrix(
            ([0.5, -0.5, 0.0, 0.5, 0.0], [0, 1, 1, 2, 0], [0, 2, 4, 4, 5]),
            shape=(4, 3),
        )
        values = np.array([[np.nan, np.nan, 8.0], [4.0, 6.0, 8.0]])
        result = apply_weights_nd(values, matrix=matrix, missing_policy="propagate", backend=backend, parallel=False)
        np.testing.assert_allclose(result, [[np.nan, 4.0, np.nan, np.nan], [-1.0, 4.0, np.nan, np.nan]])

    @pytest.mark.parametrize("backend", ["scipy", "numba", "cupy"])
    def test_renormalize_signed_weights(self, backend: ApplyBackend) -> None:
        _require_backend(backend)
        matrix = csr_matrix([[1.25, -0.25, 0.0], [1.0, -1.0, 1.0]])
        values = np.array([[np.nan, 20.0, np.nan], [np.nan, 30.0, np.nan], [10.0, 20.0, np.nan]])
        expected = np.array([[20.0, 20.0], [30.0, 30.0], [7.5, np.nan]])
        # Cover the static-mask optimisation and the varying-mask path.
        for batch in (2, 3):
            result = apply_weights_nd(values[:batch], matrix=matrix, backend=backend, parallel=False)
            np.testing.assert_allclose(result, expected[:batch])

    def test_1d_single_slice(self, simple_matrix: csr_matrix) -> None:
        values = np.array([2.0, 4.0, 6.0], dtype=np.float64)
        result = apply_weights_nd(
            values, matrix=simple_matrix, backend="scipy"
        )
        assert result.shape == (2,)
        np.testing.assert_allclose(result, [3.0, 6.0])

    def test_2d_batch(self, simple_matrix: csr_matrix) -> None:
        values = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64
        )
        result = apply_weights_nd(
            values, matrix=simple_matrix, backend="scipy"
        )
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result[0], [1.5, 3.0])
        np.testing.assert_allclose(result[1], [4.5, 6.0])

    def test_3d_multi_batch(self, simple_matrix: csr_matrix) -> None:
        values = np.arange(2 * 3 * 3, dtype=np.float64).reshape(2, 3, 3)
        result = apply_weights_nd(
            values, matrix=simple_matrix, backend="scipy"
        )
        assert result.shape == (2, 3, 2)

    def test_multi_source_dims(self) -> None:
        """n_source_dims=2 should flatten (y, x) into a single source dim."""
        matrix = csr_matrix(np.eye(6, dtype=np.float64))
        values = np.arange(6, dtype=np.float64).reshape(2, 3)
        result = apply_weights_nd(
            values, matrix=matrix, n_source_dims=2, backend="scipy"
        )
        assert result.shape == (6,)
        np.testing.assert_allclose(result, np.arange(6, dtype=np.float64))

    def test_multi_source_dims_with_batch(self) -> None:
        matrix = csr_matrix(np.eye(6, dtype=np.float64))
        values = np.arange(24, dtype=np.float64).reshape(4, 2, 3)
        result = apply_weights_nd(
            values, matrix=matrix, n_source_dims=2, backend="scipy"
        )
        assert result.shape == (4, 6)

    def test_source_size_mismatch_raises(self, simple_matrix: csr_matrix) -> None:
        values = np.array([1.0, 2.0], dtype=np.float64)  # 2 != 3
        with pytest.raises(ValueError, match="does not match"):
            apply_weights_nd(values, matrix=simple_matrix, backend="scipy")

    def test_renormalize_with_nan(self, simple_matrix: csr_matrix) -> None:
        values = np.array([10.0, np.nan, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values,
            matrix=simple_matrix,
            missing_policy="renormalize",
            backend="scipy",
        )
        np.testing.assert_allclose(result, [10.0, 3.0])

    def test_propagate_with_nan(self, simple_matrix: csr_matrix) -> None:
        values = np.array([10.0, np.nan, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values,
            matrix=simple_matrix,
            missing_policy="propagate",
            backend="scipy",
        )
        assert np.isnan(result[0])
        np.testing.assert_allclose(result[1], 3.0)

    def test_identity_passthrough(self, identity_matrix: csr_matrix) -> None:
        values = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values, matrix=identity_matrix, backend="scipy"
        )
        np.testing.assert_allclose(result, values)

    def test_scipy_backend_forced(self, simple_matrix: csr_matrix) -> None:
        values = np.array([2.0, 4.0, 6.0], dtype=np.float64)
        result = apply_weights_nd(
            values, matrix=simple_matrix, backend="scipy"
        )
        np.testing.assert_allclose(result, [3.0, 6.0])


class TestApplyWeightsNdNumba:
    """Tests that run only when Numba is installed."""

    @pytest.fixture(autouse=True)
    def _require_numba(self) -> None:
        pytest.importorskip("numba")

    def test_single_slice_renormalize(self, simple_matrix: csr_matrix) -> None:
        values = np.array([10.0, np.nan, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values,
            matrix=simple_matrix,
            missing_policy="renormalize",
            backend="numba",
        )
        np.testing.assert_allclose(result, [10.0, 3.0])

    def test_single_slice_propagate(self, simple_matrix: csr_matrix) -> None:
        values = np.array([10.0, np.nan, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values,
            matrix=simple_matrix,
            missing_policy="propagate",
            backend="numba",
        )
        assert np.isnan(result[0])
        np.testing.assert_allclose(result[1], 3.0)

    def test_multi_batch_numba(self, simple_matrix: csr_matrix) -> None:
        values = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64
        )
        result = apply_weights_nd(
            values, matrix=simple_matrix, backend="numba"
        )
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result[0], [1.5, 3.0])
        np.testing.assert_allclose(result[1], [4.5, 6.0])

    def test_matches_scipy(self, simple_matrix: csr_matrix) -> None:
        """Numba and SciPy backends should produce identical results."""
        values = np.array(
            [[10.0, np.nan, 3.0], [1.0, 2.0, np.nan]],
            dtype=np.float64,
        )
        scipy_result = apply_weights_nd(
            values, matrix=simple_matrix, backend="scipy"
        )
        numba_result = apply_weights_nd(
            values, matrix=simple_matrix, backend="numba"
        )
        np.testing.assert_allclose(
            numba_result, scipy_result, equal_nan=True
        )


class TestApplyWeightsNdCupy:
    """Tests that run only when CuPy is installed."""

    @pytest.fixture(autouse=True)
    def _require_cupy(self) -> None:
        _require_backend("cupy")

    def test_single_slice(self, simple_matrix: csr_matrix) -> None:
        values = np.array([2.0, 4.0, 6.0], dtype=np.float64)
        result = apply_weights_nd(
            values, matrix=simple_matrix, backend="cupy"
        )
        np.testing.assert_allclose(result, [3.0, 6.0])

    def test_nan_renormalize(self, simple_matrix: csr_matrix) -> None:
        values = np.array([10.0, np.nan, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values,
            matrix=simple_matrix,
            missing_policy="renormalize",
            backend="cupy",
        )
        np.testing.assert_allclose(result, [10.0, 3.0])

    def test_nan_propagate(self, simple_matrix: csr_matrix) -> None:
        values = np.array([10.0, np.nan, 3.0], dtype=np.float64)
        result = apply_weights_nd(
            values,
            matrix=simple_matrix,
            missing_policy="propagate",
            backend="cupy",
        )
        assert np.isnan(result[0])
        np.testing.assert_allclose(result[1], 3.0)

    def test_matches_scipy(self, simple_matrix: csr_matrix) -> None:
        values = np.array(
            [[10.0, np.nan, 3.0], [1.0, 2.0, np.nan]],
            dtype=np.float64,
        )
        scipy_result = apply_weights_nd(
            values, matrix=simple_matrix, backend="scipy"
        )
        cupy_result = apply_weights_nd(
            values, matrix=simple_matrix, backend="cupy"
        )
        np.testing.assert_allclose(
            cupy_result, scipy_result, equal_nan=True
        )


def test_extract_sparse_weights_explicit_shape() -> None:
    """Unused trailing cells (e.g. nearest) must not shrink the matrix."""
    row = np.array([1, 2])
    col = np.array([1, 1])
    vals = np.array([1.0, 1.0])
    matrix, n_target, n_source = extract_sparse_weights(row, col, vals, n_target=4, n_source=3)
    assert (n_target, n_source) == (4, 3)
    assert matrix.shape == (4, 3)


@pytest.mark.parametrize("policy", ["renormalize", "propagate"])
@pytest.mark.parametrize(
    ("backend", "parallel", "batch"),
    [("scipy", True, 3), ("numba", True, 1), ("numba", False, 1), ("numba", False, 3)],
)
def test_float32_sources_are_not_upcast_copied(
    policy: str, backend: str, parallel: bool, batch: int
) -> None:
    """float32 input skips the full-field float64 copy without changing results."""
    from scipy.sparse import random as sparse_random

    from grid_doctor.remap._sparse import apply_weights_nd

    matrix = sparse_random(500, 300, density=0.02, format="csr", random_state=3)
    values = np.random.default_rng(4).normal(size=(batch, 300)).astype(np.float32)
    values[:, ::11] = np.nan
    kwargs: dict[str, Any] = {
        "matrix": matrix,
        "missing_policy": policy,
        "backend": backend,
        "parallel": parallel,
    }
    as32 = apply_weights_nd(values, **kwargs)
    as64 = apply_weights_nd(values.astype(np.float64), **kwargs)
    assert as32.dtype == np.float64
    np.testing.assert_array_equal(as32, as64)


def test_gpu_cache_tracks_device_and_host_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise cache ownership without requiring CUDA in CI.
    device = 0
    runtime = SimpleNamespace(getDevice=lambda: device)
    monkeypatch.setattr(_sparse, "cp", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)), raising=False)
    monkeypatch.setattr(_sparse, "cp_csr_matrix", lambda host: host.copy(), raising=False)

    cache = _sparse._GpuMatrixCache()
    host = csr_matrix(np.eye(2))
    first = weakref.ref(cache.get(host))
    assert cache.get(host) is first()
    device = 1
    second = weakref.ref(cache.get(host))
    assert first() is not second()
    cache.clear()
    assert first() is None and second() is None
    second = weakref.ref(cache.get(host))
    device = 0
    first = weakref.ref(cache.get(host))
    assert first() is not second()
    del host
    gc.collect()
    assert first() is None and second() is None


@pytest.mark.parametrize("error", [None, RuntimeError("CUDA driver unavailable")])
def test_auto_uses_cpu_when_cupy_has_no_device(
    monkeypatch: pytest.MonkeyPatch, simple_matrix: csr_matrix, error: Exception | None
) -> None:
    cp = SimpleNamespace(
        is_available=Mock(return_value=False, side_effect=error),
        cuda=SimpleNamespace(runtime=SimpleNamespace(CUDARuntimeError=RuntimeError)),
    )
    monkeypatch.setattr(_sparse, "cp", cp, raising=False)
    monkeypatch.setattr(_sparse, "_HAS_CUPY", True)
    values = np.array([[2.0, 4.0, 6.0], [1.0, 3.0, 5.0]])
    result = apply_weights_nd(values, matrix=simple_matrix)
    np.testing.assert_array_equal(result, [[3.0, 6.0], [2.0, 5.0]])


def test_gpu_dispatch_and_missing_data_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use CPU arrays at the device boundary to exercise GPU dispatch and weight reuse."""
    cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0))
    array_api = SimpleNamespace(
        cuda=cuda,
        is_available=lambda: True,
        asarray=np.asarray,
        asnumpy=np.asarray,
        float64=np.float64,
        isfinite=np.isfinite,
        where=np.where,
        nan=np.nan,
        array_equal=np.array_equal,
        newaxis=np.newaxis,
    )
    transfer = Mock(side_effect=lambda matrix: matrix.copy())
    monkeypatch.setattr(_sparse, "cp", array_api, raising=False)
    monkeypatch.setattr(_sparse, "cp_csr_matrix", transfer, raising=False)
    monkeypatch.setattr(_sparse, "_HAS_CUPY", True)
    monkeypatch.setattr(_sparse, "_gpu_cache", _sparse._GpuMatrixCache())

    matrix = csr_matrix([[1.25, -0.25], [0.0, 0.0]])
    values = np.array([[10.0, 20.0], [np.nan, 20.0], [10.0, 20.0]])
    with np.errstate(divide="ignore", invalid="ignore"):
        varying = apply_weights_nd(values, matrix=matrix)
        static = apply_weights_nd(values[[1, 1]], matrix=matrix)
        strict = apply_weights_nd(values, matrix=matrix, missing_policy="propagate")
    np.testing.assert_allclose(varying, [[7.5, np.nan], [20.0, np.nan], [7.5, np.nan]])
    np.testing.assert_allclose(static, [[20.0, np.nan], [20.0, np.nan]])
    np.testing.assert_allclose(strict, [[7.5, np.nan], [np.nan, np.nan], [7.5, np.nan]])
    # The original matrix is transferred once; strict mode also needs its unsigned footprint.
    assert transfer.call_count == 2


def test_missing_cupy_falls_back_only_in_auto_mode(monkeypatch: pytest.MonkeyPatch, simple_matrix: csr_matrix) -> None:
    monkeypatch.setattr(_sparse, "_HAS_CUPY", False)
    values = np.array([[2.0, 4.0, 6.0], [1.0, 3.0, 5.0]])
    np.testing.assert_array_equal(apply_weights_nd(values, matrix=simple_matrix), [[3.0, 6.0], [2.0, 5.0]])
    with pytest.raises(RuntimeError, match="CuPy is required"):
        apply_weights_nd(values, matrix=simple_matrix, backend="cupy")


def test_numba_with_jit_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    numba = pytest.importorskip("numba")
    monkeypatch.setattr(numba.config, "DISABLE_JIT", 1)
    monkeypatch.setattr(_sparse, "_NUMBA_KERNELS", False)
    # An explicit zero must ignore the missing source. An empty row stays unmapped.
    matrix = csr_matrix(([0.0, -0.25, 1.0], [0, 1, 0], [0, 2, 3, 3]), shape=(3, 2))
    values = np.array([np.nan, 20.0])
    renormalized = apply_weights_nd(values, matrix=matrix, backend="numba", parallel=False)
    strict = apply_weights_nd(values, matrix=matrix, backend="numba", missing_policy="propagate", parallel=False)
    np.testing.assert_allclose(renormalized, [20.0, np.nan, np.nan])
    np.testing.assert_allclose(strict, [-5.0, np.nan, np.nan])


# ---------------------------------------------------------------------------
# SciPy path memory: same bits as before, fewer full-size copies
# ---------------------------------------------------------------------------


def _reference_apply_scipy(matrix: csr_matrix, values_2d: np.ndarray, missing_policy: str) -> np.ndarray:
    """The SciPy path as it was before the memory changes, kept as the reference."""
    valid = np.isfinite(values_2d)
    filled = np.where(valid, values_2d, 0.0)
    weighted = np.asarray(matrix @ filled.T, dtype=np.float64).T
    if missing_policy == "propagate":
        footprint = _sparse._support_weights(matrix)
        missing = np.asarray(footprint @ (~valid).astype(np.float64).T, dtype=np.float64).T
        weighted[missing > 0.0] = np.nan
        weighted[:, footprint.indptr[:-1] == footprint.indptr[1:]] = np.nan
        return weighted
    n_batch = values_2d.shape[0]
    if n_batch > 1 and np.array_equal(valid.all(axis=0), valid.any(axis=0)):
        support_1d = np.asarray(matrix @ valid[0].astype(np.float64), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            weighted /= support_1d[np.newaxis, :]
        weighted[:, support_1d == 0.0] = np.nan
    else:
        support = np.asarray(matrix @ valid.astype(np.float64).T, dtype=np.float64).T
        with np.errstate(invalid="ignore", divide="ignore"):
            weighted /= support
        weighted[support == 0.0] = np.nan
    return weighted


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("missing_policy", ["renormalize", "propagate"])
def test_scipy_path_is_bit_identical_to_reference(seed: int, missing_policy: str) -> None:
    """The leaner SciPy path returns exactly the bits the old one did."""
    from scipy.sparse import random as sparse_random

    rng = np.random.default_rng(seed)
    n_target, n_source = int(rng.integers(1, 200)), int(rng.integers(1, 800))
    matrix = sparse_random(n_target, n_source, density=rng.uniform(0.002, 0.3), format="csr", random_state=seed)
    if seed % 4 == 0:
        matrix.data -= 0.5  # signed weights
    if seed % 7 == 0:
        matrix = matrix.astype(np.float32)
    for dtype in (np.float32, np.float64):
        for n_batch in (1, 3):
            values = rng.normal(size=(n_batch, n_source)).astype(dtype)
            if seed % 2:
                values[:, rng.random(n_source) < 0.2] = np.nan
            if seed % 5 == 0 and n_batch > 1:
                values[1, 0] = np.inf  # missing in one slice only
            got = _sparse._apply_scipy_batched(matrix, values, missing_policy)
            want = _reference_apply_scipy(matrix, values, missing_policy)
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(("with_nan", "limit"), [(False, 2.5), (True, 3.0)])
def test_scipy_path_extra_memory(with_nan: bool, limit: float) -> None:
    """Peak extra memory stays within a few input sizes (it was 3.5)."""
    import tracemalloc

    from scipy.sparse import eye

    n_target = 4**8
    values = np.ones(12 * n_target, dtype=np.float32)
    if with_nan:
        values[::7] = np.nan
    matrix = eye(n_target, values.size, format="csr")
    apply_weights_nd(values, matrix=matrix, backend="scipy")  # warm the row-sum cache
    tracemalloc.start()
    try:
        apply_weights_nd(values, matrix=matrix, backend="scipy")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < limit * values.nbytes, f"{peak / values.nbytes:.2f} x input size"


def test_row_sums_are_cached_and_released() -> None:
    """Row sums are computed once per matrix and dropped with it."""
    matrix = csr_matrix(np.array([[0.25, 0.75, 0.0], [0.0, 0.0, 0.0]]))
    first = _sparse._row_sums(matrix)
    assert _sparse._row_sums(matrix) is first
    np.testing.assert_array_equal(first, [1.0, 0.0])
    key = id(matrix)
    del matrix
    gc.collect()
    assert key not in _sparse._row_sum_cache
