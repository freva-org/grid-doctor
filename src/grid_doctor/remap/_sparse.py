"""Sparse weight-matrix application engine.

This module provides the numerical core for applying ESMF-style sparse
weight matrices to gridded data.  It is intentionally free of
climate-specific logic (no xarray dataset introspection, no coordinate
name lookups) so that it can be tested and benchmarked in isolation.

Three application strategies are available, selected automatically based
on what is installed and the problem size:

1. **Batched SciPy** (always available) reshapes all field slices into
   a ``(n_source, n_batch)`` matrix and performs a single sparse matmul.
   This is typically 10–50× faster than per-slice application because
   SciPy delegates to BLAS for the dense right-hand side.

2. **Numba fused kernel** (optional, ``numba`` must be installed)
   walks the CSR structure once per target row and computes the weighted
   sum, NaN mask, and renormalization support in a single pass.  Halves
   memory traffic compared to two separate sparse matmuls.  Auto-threads
   across target rows with ``parallel=True``.

3. **CuPy / GPU** (optional, ``cupy`` must be installed) transfers
   the weight matrix and field to the GPU and uses cuSPARSE for the
   batched matmul.  Worthwhile for large target grids (HEALPix level
   10+) with many time steps.
"""

from __future__ import annotations

import logging
import types
import weakref
from collections.abc import Callable
from math import prod
from threading import Lock
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix

from .._optional import is_available, require
from ..types import ApplyBackend, FloatArray, Int64Array, IntArray, MissingPolicy

#: A fused sparse-apply kernel: ``(indptr, indices, data, values, out)``.
_Kernel = Callable[[IntArray, IntArray, FloatArray, FloatArray, FloatArray], None]

if TYPE_CHECKING:
    import numba
    from scipy.sparse import csr_array

logger = logging.getLogger(__name__)


# ===================================================================
# Weight-file extraction
# ===================================================================


def weight_indices(addresses: FloatArray) -> Int64Array:
    """Flatten numeric weight addresses without truncating them or changing their index base."""
    raw = np.asarray(addresses).ravel()
    if raw.dtype.kind in "iuf":
        with np.errstate(invalid="ignore"):
            indices = raw.astype(np.int64, copy=False)
        if np.can_cast(raw.dtype, np.int64) or np.array_equal(raw, indices):
            return indices
    raise ValueError("Weight addresses must be finite integers representable as int64.")


def extract_sparse_weights(
    row: FloatArray,
    col: FloatArray,
    values: FloatArray,
    *,
    n_target: int | None = None,
    n_source: int | None = None,
) -> tuple["csr_array", int, int]:
    """Build a CSR weight matrix from COO triplets.

    One-based indices (as produced by ESMF) are converted to
    zero-based automatically.

    Parameters
    -------
        row: Destination (target) indices.
        col: Source indices.
        values: Weight values.
        n_target: Number of target cells. Inferred from the largest
            index when omitted, which is too small when the last
            target cells receive no weights.
        n_source: Number of source cells. Inferred like *n_target*;
            too small when the last source cells are never used (e.g.
            ``nearest``).

    Returns
    -------
        ``(matrix, n_target, n_source)``.

    Raises
    -------
        ValueError: When the arrays have mismatched lengths or are
            empty without declared source and target sizes.
    """
    row_i = weight_indices(row)
    col_i = weight_indices(col)
    values = np.asarray(values, dtype=np.float64).ravel()

    if row_i.size != values.size or col_i.size != values.size:
        raise ValueError("row, col, and values arrays must have the same length.")
    if row_i.size == 0:
        if n_target is None or n_source is None:
            raise ValueError("Weight arrays are empty; both grid sizes are needed.")
    elif row_i.min() >= 1 and col_i.min() >= 1:
        row_i = row_i - 1
        col_i = col_i - 1

    if n_target is None:
        n_target = int(row_i.max()) + 1
    if n_source is None:
        n_source = int(col_i.max()) + 1
    matrix = coo_matrix(
        (values, (row_i, col_i)),
        shape=(n_target, n_source),
        dtype=np.float64,
    )
    return matrix.tocsr(), n_target, n_source


# ===================================================================
# Optional Numba fused kernel
# ===================================================================

# Numba (``grid-doctor[fast]``) is imported when the kernels are first
# compiled, not with this module: it is large and slow to import.


def _numba_available() -> bool:
    """Tell whether Numba is installed, without importing it."""
    return is_available("numba")


_warned_no_numba = False


def _note_scipy_fallback() -> None:
    """Warn once that the Numba kernel would be faster and leaner."""
    global _warned_no_numba  # noqa: PLW0603
    if not _warned_no_numba:
        _warned_no_numba = True
        logger.warning(
            "Numba is not installed; applying weights with SciPy, which is slower "
            "and needs two to three times the size of each field as extra memory "
            "(over ten times what Numba needs). For high-resolution data, or many "
            "Dask tasks at once, install it with: pip install 'grid-doctor[fast]'"
        )


_HAS_CUPY = False

try:
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix

    _HAS_CUPY = True
except ModuleNotFoundError:  # pragma: no cover
    pass


def _cupy_available() -> bool:
    """Check for a usable CUDA device on the worker running the task."""
    if not _HAS_CUPY:
        return False
    try:
        return bool(cp.is_available())
    except cp.cuda.runtime.CUDARuntimeError:
        # Some CuPy releases raise when the driver is absent or incompatible.
        return False


def _build_numba_kernels() -> dict[tuple[str, bool], _Kernel] | None:
    """JIT-compile the fused Numba kernels on first use.

    Returns
    -------
        Kernels keyed by ``(missing_policy, parallel)``, or ``None``
        when Numba is not available.
    """
    global numba  # noqa: PLW0603
    if not _numba_available():
        return None
    import numba

    def _numba_renormalize(
        indptr: npt.NDArray[np.int32],
        indices: npt.NDArray[np.int32],
        data: FloatArray,
        values: FloatArray,
        out: FloatArray,
    ) -> None:
        """Fused NaN-aware sparse apply with renormalization."""
        n_target = indptr.size - 1
        for i in numba.prange(n_target):
            wsum = 0.0
            sup = 0.0
            for j in range(indptr[i], indptr[i + 1]):
                c = indices[j]
                w = data[j]
                v = values[c]
                if np.isfinite(v):
                    wsum += w * v
                    sup += w
            out[i] = wsum / sup if sup != 0.0 else np.nan

    def _numba_propagate(
        indptr: npt.NDArray[np.int32],
        indices: npt.NDArray[np.int32],
        data: FloatArray,
        values: FloatArray,
        out: FloatArray,
    ) -> None:
        """Fused sparse apply that propagates NaN."""
        n_target = indptr.size - 1
        for i in numba.prange(n_target):
            wsum = 0.0
            has_contributor = False
            for j in range(indptr[i], indptr[i + 1]):
                w = data[j]
                if w == 0.0:
                    continue
                has_contributor = True
                v = values[indices[j]]
                if not np.isfinite(v):
                    wsum = np.nan
                    break
                wsum += w * v
            out[i] = wsum if has_contributor else np.nan

    return {
        (policy, parallel): _compile(func, parallel=parallel)
        for policy, func in (
            ("renormalize", _numba_renormalize),
            ("propagate", _numba_propagate),
        )
        for parallel in (True, False)
    }


def _compile(func: _Kernel, *, parallel: bool) -> _Kernel:
    """JIT *func* with a parallel (OpenMP/TBB) or serial, GIL-free target.

    Serial kernels are for code that already runs in parallel threads
    (dask tasks): parallel kernels there start one thread team per task
    and exhaust the process thread limit.  Each variant gets its own
    name so numba's on-disk cache keeps them apart.
    """
    if not isinstance(func, types.FunctionType):
        raise TypeError(f"cannot compile {func!r}: not a plain function")
    suffix = "parallel" if parallel else "serial"
    variant = types.FunctionType(
        func.__code__,
        func.__globals__,
        f"{func.__name__}_{suffix}",
        func.__defaults__,
        func.__closure__,
    )
    variant.__qualname__ = f"{func.__qualname__}_{suffix}"
    if parallel:
        return cast(_Kernel, numba.njit(parallel=True, cache=True)(variant))
    return cast(_Kernel, numba.njit(nogil=True, cache=True)(variant))


# Lazy singleton, compiled on first call.
_NUMBA_KERNELS: dict[tuple[str, bool], _Kernel] | None | Literal[False] = False


def _get_numba_kernels() -> dict[tuple[str, bool], _Kernel] | None:
    """Return the Numba kernels, compiling on first call."""
    global _NUMBA_KERNELS  # noqa: PLW0603
    if _NUMBA_KERNELS is False:
        _NUMBA_KERNELS = _build_numba_kernels()
    return _NUMBA_KERNELS


# ===================================================================
# Single-slice application (Numba path)
# ===================================================================


def _apply_numba_single(
    matrix: csr_matrix,
    values_1d: FloatArray,
    missing_policy: MissingPolicy,
    parallel: bool = True,
) -> FloatArray:
    """Apply weights to a single 1-D field using the Numba kernel.

    Parameters
    -------
        matrix: CSR weight matrix ``(n_target, n_source)``.
        values_1d: Source field, shape ``(n_source,)``.
        missing_policy: NaN handling strategy.
        parallel: Use the multi-threaded kernel.  Pass ``False`` when
            the caller already runs in parallel threads.

    Returns
    -------
        Remapped field, shape ``(n_target,)``.
    """
    kernels = _get_numba_kernels()
    if kernels is None:
        require("numba", extra="fast", feature="backend='numba'")
        raise RuntimeError("Numba is not available.")  # pragma: no cover

    policy = "propagate" if missing_policy == "propagate" else "renormalize"
    kernel = kernels[(policy, parallel)]
    out = np.empty(matrix.shape[0], dtype=np.float64)
    kernel(matrix.indptr, matrix.indices, matrix.data, values_1d, out)
    return out


# ===================================================================
# Batched SciPy application
# ===================================================================


def _support_weights(matrix: csr_matrix) -> csr_matrix:
    """Return positive contributor weights for missing-data detection."""
    if matrix.nnz and matrix.data.min() <= 0.0:
        # Signed weights can cancel, and stored zeros do not contribute.
        support = abs(matrix)
        support.eliminate_zeros()
        return support
    return matrix


_row_sum_cache: dict[int, FloatArray] = {}
_row_sum_lock = Lock()


def _row_sums(matrix: csr_matrix) -> FloatArray:
    """Return the sum of each row's weights, cached per matrix.

    Computed as ``matrix @ ones`` so the additions happen in the same
    order as in the weighted product: dividing by it gives the same bits
    as dividing by ``matrix @ valid`` when nothing is missing
    (``matrix.sum(axis=1)`` adds in a different order and does not).

    Like the GPU cache, this treats the weight matrix as read-only.  The
    entry is dropped when the matrix is garbage-collected.
    """
    key = id(matrix)
    with _row_sum_lock:
        sums = _row_sum_cache.get(key)
        if sums is None:
            sums = np.asarray(matrix @ np.ones(matrix.shape[1]), dtype=np.float64)
            _row_sum_cache[key] = sums
            weakref.finalize(matrix, _row_sum_cache.pop, key, None)
        return sums


def _apply_scipy_batched(
    matrix: csr_matrix,
    values_2d: FloatArray,
    missing_policy: MissingPolicy,
) -> FloatArray:
    """Apply weights to many slices in one batched sparse matmul.

    Parameters
    -------
        matrix: CSR weight matrix ``(n_target, n_source)``.
        values_2d: Source fields, shape ``(n_batch, n_source)``.
        missing_policy: NaN handling strategy.

    Returns
    -------
        Remapped fields, shape ``(n_batch, n_target)``.
    """
    valid = np.isfinite(values_2d)
    if valid.all():
        # Nothing missing, the usual case: skip the zero-filled copy and the
        # float64 copy of the mask, which together cost about three times
        # the size of the input.  The results are bit-identical.
        del valid
        weighted = np.asarray(matrix @ values_2d.T, dtype=np.float64).T
        if missing_policy == "propagate":
            footprint = _support_weights(matrix)
            weighted[:, footprint.indptr[:-1] == footprint.indptr[1:]] = np.nan
            return weighted
        support_1d = _row_sums(matrix)
        with np.errstate(invalid="ignore", divide="ignore"):
            weighted /= support_1d[np.newaxis, :]
        weighted[:, support_1d == 0.0] = np.nan
        return weighted

    # Fill in the type SciPy computes in, so it does not make a second,
    # upcast copy of the filled values for the product.
    filled = np.zeros(values_2d.shape, dtype=np.result_type(matrix.dtype, values_2d.dtype))
    np.copyto(filled, values_2d, where=valid)

    # Single batched sparse matmul: (n_target, n_source) @ (n_source, n_batch)
    weighted = np.asarray(matrix @ filled.T, dtype=np.float64).T
    del filled  # free it before the mask products below

    if missing_policy == "propagate":
        footprint = _support_weights(matrix)
        missing = np.asarray(footprint @ (~valid).astype(np.float64).T, dtype=np.float64).T
        weighted[missing > 0.0] = np.nan
        weighted[:, footprint.indptr[:-1] == footprint.indptr[1:]] = np.nan
        return weighted

    # A source is either valid in every slice or missing in every slice
    # exactly when its all/any reductions agree.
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


# ===================================================================
# CuPy / GPU application
# ===================================================================


class _GpuMatrixCache:
    """Cache the GPU-side weight matrix to avoid repeated transfers.

    The weight matrix is constant across all slices, so transferring
    it once and reusing it across calls saves significant PCIe
    bandwidth. Each CUDA device gets a separate copy that expires with
    the host-side CSR matrix.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[int, int], cp_csr_matrix] = {}
        self._lock = Lock()

    def get(self, matrix: csr_matrix) -> cp_csr_matrix:
        """Return the GPU-side CSR matrix, transferring if needed.

        Parameters
        -------
            matrix: Host-side SciPy CSR matrix.

        Returns
        -------
            CuPy CSR matrix on the current GPU device.
        """
        key = (cp.cuda.runtime.getDevice(), id(matrix))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = cp_csr_matrix(matrix)
                # Release device memory before the host object ID can be reused.
                weakref.finalize(matrix, self._cache.pop, key, None)
            return self._cache[key]

    def clear(self) -> None:
        """Drop all cached GPU matrices."""
        with self._lock:
            self._cache.clear()


_gpu_cache = _GpuMatrixCache() if _HAS_CUPY else None


def _apply_cupy_batched(
    matrix: csr_matrix,
    values_2d: FloatArray,
    missing_policy: MissingPolicy,
) -> FloatArray:
    """Apply weights using cuSPARSE on the GPU.

    The weight matrix is cached on the GPU across calls.  Input data
    is transferred to the GPU, the sparse matmul runs via cuSPARSE,
    and the result is transferred back to host memory.

    Parameters
    -------
        matrix: Host-side CSR weight matrix
            ``(n_target, n_source)``.
        values_2d: Source fields, shape ``(n_batch, n_source)``.
        missing_policy: NaN handling strategy.

    Returns
    -------
        Remapped fields on the host, shape ``(n_batch, n_target)``.

    Raises
    -------
        RuntimeError: When CuPy is not available.
    """
    if not _HAS_CUPY or _gpu_cache is None:
        raise RuntimeError("CuPy is required for the GPU backend. Install it with: pip install cupy-cuda12x")

    gpu_matrix = _gpu_cache.get(matrix)
    values_gpu = cp.asarray(values_2d, dtype=cp.float64)

    valid_gpu = cp.isfinite(values_gpu)
    filled_gpu = cp.where(valid_gpu, values_gpu, 0.0)

    # Batched sparse matmul on GPU via cuSPARSE.
    weighted_gpu = (gpu_matrix @ filled_gpu.T).T

    if missing_policy == "propagate":
        footprint = _gpu_cache.get(_support_weights(matrix))
        missing_gpu = (footprint @ (~valid_gpu).astype(cp.float64).T).T
        weighted_gpu[missing_gpu > 0.0] = cp.nan
        weighted_gpu[:, footprint.indptr[:-1] == footprint.indptr[1:]] = cp.nan
        return cast(FloatArray, cp.asnumpy(weighted_gpu).astype(np.float64))

    # Renormalize: same static-mask optimisation as SciPy path.
    n_batch = values_2d.shape[0]
    if n_batch > 1 and cp.array_equal(valid_gpu.all(axis=0), valid_gpu.any(axis=0)):
        support_1d = gpu_matrix @ valid_gpu[0].astype(cp.float64)
        weighted_gpu /= support_1d[cp.newaxis, :]
        weighted_gpu[:, support_1d == 0.0] = cp.nan
    else:
        support_gpu = (gpu_matrix @ valid_gpu.astype(cp.float64).T).T
        weighted_gpu /= support_gpu
        weighted_gpu[support_gpu == 0.0] = cp.nan

    return cast(FloatArray, cp.asnumpy(weighted_gpu).astype(np.float64))


# ===================================================================
# N-dimensional entry point
# ===================================================================


def apply_weights_nd(
    values: npt.NDArray[np.floating],
    *,
    matrix: csr_matrix,
    n_source_dims: int = 1,
    missing_policy: MissingPolicy = "renormalize",
    backend: ApplyBackend = "auto",
    parallel: bool = True,
) -> FloatArray:
    """Apply a sparse weight matrix to an N-dimensional array.

    The last *n_source_dims* dimensions are treated as the flattened
    source grid.  All preceding dimensions are batch dimensions that
    are preserved in the output.

    Backend selection (``"auto"``):

    - ``"cupy"`` when CuPy has a usable device: cuSPARSE on the GPU
      with a cached device-side weight matrix.
    - ``"numba"`` for a single slice when Numba is installed: fused
      CSR kernel with zero intermediate arrays.
    - ``"scipy"`` otherwise: batched sparse matmul via BLAS.

    Parameters
    -------
        values: Source data with shape
            ``(*batch_dims, *source_dims)``.
        matrix: CSR weight matrix ``(n_target, n_source)``.
        n_source_dims: Number of trailing dimensions that form the
            source grid.
        missing_policy: NaN handling strategy.
            ``"renormalize"`` skips NaN source cells and rescales
            the remaining weights (target is valid if at least one
            source cell contributed).  ``"propagate"`` sets the
            target to NaN if any contributing source cell is NaN.
        backend: Force a specific application backend.  ``"auto"``
            selects the best available.
        parallel: Let the Numba kernel use its own thread team.  Set
            ``False`` inside dask tasks, which are already parallel.

    Returns
    -------
        Remapped array with shape ``(*batch_dims, n_target)``.
    """
    # float32 sources stay float32: the kernels accumulate in float64
    # anyway (the weights are float64), and converting would copy the
    # whole source field in every task that reads it.
    arr = np.asarray(values)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64)
    n_target, n_source = matrix.shape

    if not 1 <= n_source_dims <= arr.ndim:
        raise ValueError("n_source_dims must specify one or more trailing dimensions of the input.")
    batch_shape = arr.shape[:-n_source_dims]
    source_size = prod(arr.shape[-n_source_dims:])
    if source_size != n_source:
        raise ValueError(
            f"Trailing source size {source_size} does not match weight matrix source dimension {n_source}."
        )

    n_batch = prod(batch_shape)
    if n_batch == 0:
        return np.empty((*batch_shape, n_target), dtype=np.float64)
    flat_2d = arr.reshape(n_batch, n_source)

    # --- Backend dispatch ---
    use_cupy = backend == "cupy" or (backend == "auto" and _cupy_available())
    use_numba = not use_cupy and (backend == "numba" or (backend == "auto" and n_batch == 1 and _numba_available()))
    if backend == "auto" and not use_cupy and n_batch == 1 and not use_numba:
        _note_scipy_fallback()

    if use_cupy:
        result_2d = _apply_cupy_batched(matrix, flat_2d, missing_policy)
    elif use_numba and n_batch == 1:
        result_2d = _apply_numba_single(matrix, flat_2d[0], missing_policy, parallel)[np.newaxis, :]
    elif use_numba and n_batch > 1:
        # Numba is fastest per-slice; loop is still faster than
        # Python-level vectorize because the kernel itself is compiled.
        result_2d = np.empty((n_batch, n_target), dtype=np.float64)
        for i in range(n_batch):
            result_2d[i] = _apply_numba_single(matrix, flat_2d[i], missing_policy, parallel)
    else:
        result_2d = _apply_scipy_batched(matrix, flat_2d, missing_policy)

    return result_2d.reshape(*batch_shape, n_target)
