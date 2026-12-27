"""Reading a cell x gene matrix from memory or disk, and its sums over the cells of every donor and state."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp

from ._backends import accumulate_csr_chunk, csr_accum_disp_tile_zero_copy_cpp


def canonicalize_sparse_checked(Y):
    """Return a canonical, row-subscriptable sparse matrix without mutating caller.

    - Supports all 14 SciPy sparse formats ({csr, csc, coo, bsr, dia, dok, lil} x {matrix, array}).
    - Strictly O(1) zero-copy pass-through (`return Y`) for dense/backed inputs and already-canonical
      CSR/CSC matrices (`hasattr(Y, "has_canonical_format") and Y.has_canonical_format`).
    - For non-canonical matrices, formats lacking `has_canonical_format` (`dia`, `dok`, `lil`), or
      non-row-subscriptable `coo`/`bsr`: validates finite & nonnegative raw entries BEFORE summing
      duplicates (so (+inf, -inf) or (+5, -3) always raise ValueError), copies privately, promotes
      narrow integer dtypes (< 8 bytes) to int64 to prevent wraparound, and calls `sum_duplicates()`.
    """
    if not sp.issparse(Y):
        return Y
    is_coo = sp.isspmatrix_coo(Y) or isinstance(Y, sp.coo_array)
    is_bsr = sp.isspmatrix_bsr(Y) or isinstance(Y, sp.bsr_array)
    has_cf = bool(getattr(Y, "has_canonical_format", False))
    if has_cf and not is_coo and not is_bsr:
        return Y

    # Validate raw entries BEFORE any duplicate summation or format conversion!
    def _check_arr(arr):
        a = np.asarray(arr).ravel()
        for p0 in range(0, a.size, 2_000_000):
            sl = a[p0:p0 + 2_000_000]
            if sl.size == 0:
                continue
            if not np.all(np.isfinite(sl)):
                raise ValueError("Input count matrix contains NaN or Inf values.")
            if float(np.min(sl)) < -1e-9:
                raise ValueError("Isocline requires nonnegative raw counts (found negative values).")

    is_dok = sp.isspmatrix_dok(Y) or isinstance(Y, sp.dok_array)
    is_lil = sp.isspmatrix_lil(Y) or isinstance(Y, sp.lil_array)
    if is_dok:
        vals = list(Y.values())
        if vals:
            _check_arr(np.asarray(vals, dtype=np.float64))
    elif is_lil:
        for row_vals in Y.data:
            if row_vals:
                _check_arr(np.asarray(row_vals, dtype=np.float64))
    elif hasattr(Y, "data"):
        _check_arr(Y.data)

    # Convert / copy privately without mutating caller; promote narrow integer dtypes (< 8B) to int64!
    narrow_int = hasattr(Y, "dtype") and np.issubdtype(Y.dtype, np.integer) and Y.dtype.itemsize < 8
    if is_coo or is_dok or is_lil or sp.isspmatrix_dia(Y) or isinstance(Y, sp.dia_array) or sp.isspmatrix_bsr(Y) or isinstance(Y, sp.bsr_array):
        Y_src = Y.astype(np.int64) if narrow_int else Y
        Y_out = Y_src.tocsr()
        if not Y_out.has_canonical_format:
            Y_out.sum_duplicates()
        return Y_out
    Y_out = Y.copy()
    if narrow_int:
        Y_out.data = Y_out.data.astype(np.int64, copy=False)
    Y_out.sum_duplicates()
    return Y_out


def _count_tiles(Y, chunk_size):
    """Read-only count tiles. Keep CSR values and indices in their original buffers.

    This iterator is private to the two accumulation passes, which only read
    their input. Never expose aliased data to conversion or duplicate removal.
    """
    if not ((sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array)) and Y.has_canonical_format):
        yield from iter_row_chunks(Y, chunk_size)
        return
    n, g = Y.shape
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        if start == 0 and end == n:
            yield start, end, Y
        else:
            a, b = int(Y.indptr[start]), int(Y.indptr[end])
            ptr = Y.indptr[start:end+1] - a
            data, idx = Y.data[a:b], Y.indices[a:b]
            data.flags.writeable = idx.flags.writeable = False
            # Construct the header separately. SciPy's tuple constructor can
            # silently prune (copy) small views even with copy=False.
            tile = sp.csr_matrix((end-start, g), dtype=Y.dtype)
            tile.data, tile.indices, tile.indptr = data, idx, ptr
            tile.has_canonical_format = True
            yield start, end, tile


def read_rows(Y, start, end):
    """Rows of a matrix in memory or on disk (AnnData, h5py, Zarr, Dask): CSR if it is sparse, else an array."""
    if sp.issparse(Y):
        return canonicalize_sparse_checked(Y if Y.format == "csr" and start == 0 and end == Y.shape[0] else Y[start:end].tocsr())
    block = Y[start:end]
    if not isinstance(Y, np.ndarray) and hasattr(block, "compute"):
        block = block.compute()
    return canonicalize_sparse_checked(block.tocsr()) if sp.issparse(block) else np.asarray(block)


def iter_row_chunks(Y, chunk_size: int = 100_000):
    for start in range(0, Y.shape[0], chunk_size):
        end = min(Y.shape[0], start + chunk_size)
        yield start, end, read_rows(Y, start, end)


class _Squares:
    """Sums over the cells of every donor in one state: squared counts, and counts times cell size. States are read in groups of at most LIMIT values each."""

    LIMIT = 16_000_000

    def __init__(self, Y, donor_idx, stratum_idx, ell, shape, chunk_size, backend, packed=None):
        self.Y, self.donor, self.state, self.ell, self.shape, self.chunk, self.backend = Y, donor_idx, stratum_idx, ell, shape, chunk_size, backend
        self.first, self.held, self.packed = 0, None, packed  # packed: C as whole numbers, if Y is a copy on disk in row order

    def __call__(self, k):
        K, D, G = self.shape
        if self.held is not None and self.first <= k < self.first + len(self.held[0]):
            return self.held[0][k - self.first], self.held[1][k - self.first]
        self.held = None
        self.first, n = k, min(max(1, self.LIMIT // max(D * G, 1)), K - k)
        out, side = np.zeros((n, D, G)), np.zeros((n, D, G))
        local = np.where((self.state >= k) & (self.state < k + n), self.state - k, -1).astype(np.int32)
        use = np.ones((n, D), dtype=bool)
        if self.packed is not None:
            at, L, *_ = self.Y.groups(self.donor, local, n, D, self.chunk)
            self.Y.reduce(at, L, self.chunk, self.packed[k:k + n], valid=use, Q=out, T=side)
            self.held = out, side
            return out[0], side[0]
        for s, e, blk in _count_tiles(self.Y, self.chunk):
            if not np.any(local[s:e] >= 0):
                continue
            blk = _csr(blk)
            if self.backend != "numpy":
                fl = blk if blk.data.dtype in (np.float32, np.float64) else blk.astype(np.float64)
                if csr_accum_disp_tile_zero_copy_cpp(fl, self.donor[s:e], local[s:e], self.ell[s:e], use, out, side):
                    continue
            y = blk.astype(np.float64)
            i = np.flatnonzero(local[s:e] >= 0)
            row = local[s:e][i].astype(np.int64) * D + self.donor[s:e][i]
            for a, w, x in ((out, np.ones(i.size), y.power(2)), (side, self.ell[s:e][i], y)):
                a += np.asarray((sp.csr_matrix((w, (row, np.arange(i.size))), shape=(n * D, i.size)) @ x[i]).todense()).reshape(n, D, G)
        self.held = out, side
        return out[0], side[0]


def _csr(blk):
    return blk.tocsr() if sp.issparse(blk) else sp.csr_matrix(np.asarray(blk))


def compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K, D, backend="auto", chunk_size=100_000):
    """Sums over the cells of every donor (D) in every state (K), read in chunks from memory or disk; the input is checked on the way.

    C: counts (K x D x G); L, S2, S3, S4: sums of cell size and its powers; count, full: cells, and cells with a count; ell: size of every cell;
    frac_non_int: share of stored values that are not whole; squares(k): sums of squared counts, and of counts times cell size, of state k."""
    N, G = Y.shape
    donor_idx, stratum_idx = np.asarray(donor_idx), np.asarray(stratum_idx)
    from ._windows import RowWindows

    packed = Y.groups(donor_idx, stratum_idx, K, D, chunk_size) if isinstance(Y, RowWindows) and backend != "numpy" and np.dtype(np.intp).itemsize == 8 else None
    if packed is not None:
        at, L, S2, S3, count = packed
        C = np.zeros((K, D, G), dtype=np.uint32)
        Y.reduce(at, L, chunk_size, C)
        return _sums(Y, donor_idx, stratum_idx, C, L, S2, S3, count, Y.lengths, 0.0, chunk_size, backend, C)
    C, L, S2, S3 = np.zeros((K, D, G)), np.zeros((K, D)), np.zeros((K, D)), np.zeros((K, D))
    count, ell = np.zeros((K, D), dtype=np.int64), np.empty(N)
    part = stored = 0
    for s, e, blk in _count_tiles(Y, chunk_size=chunk_size if sp.issparse(Y) else min(chunk_size, 4096)):
        blk, d = _csr(blk), donor_idx[s:e]
        ell[s:e], fractional, not_finite, negative = accumulate_csr_chunk(blk, d, stratum_idx[s:e], K, D, G, C, L, S2, S3, count, backend=backend)
        if not_finite:
            raise ValueError("Input count matrix contains NaN or Inf values.")
        if negative:
            raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
        part, stored = part + int(np.sum(fractional)), stored + int(blk.indptr[-1])
    return _sums(Y, donor_idx, stratum_idx, C, L, S2, S3, count, ell, part / max(stored, 1), chunk_size, backend)


def _sums(Y, donor_idx, stratum_idx, C, L, S2, S3, count, ell, frac_non_int, chunk_size, backend, packed=None):
    K, D, G = C.shape
    at = (stratum_idx >= 0) & (ell > 0.0)
    group = stratum_idx[at].astype(np.int64) * D + donor_idx[at]
    full, S4 = (np.bincount(group, weights=w, minlength=K * D).reshape(K, D) for w in (None, ell[at] ** 4))
    return {
        "C": C, "L": L, "S2": S2, "S3": S3, "S4": S4, "count": count, "full": full, "ell": ell, "frac_non_int": frac_non_int,
        "squares": _Squares(Y, donor_idx, stratum_idx, ell, (K, D, G), chunk_size, backend, packed) if full.max(initial=0) > 1 else None,
    }
