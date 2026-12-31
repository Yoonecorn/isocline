"""States of cells, found without looking at the arms.

Chart: correlations between genes among the cells of a donor, all donors together. States: a group of cells is cut where single donors leave a gap between two heaps of their cells, along a
direction found on other cells. One criterion finds a cut, tests it and ends the search. Orders of cells, donors and genes, and rotations of the chart, do not matter."""
from __future__ import annotations
import copy
import functools
import math
import numpy as np
from scipy import optimize, sparse as sp, special

from ._windows import _lines, row_store
from .evidence import _even, _lib, _ptr


# ---------------------------------------------------------------------------
# 1. Exact BBP Frobenius-risk edge (theorem: 2*t*(1-c/t^2)/(1+c/t) = t+c+c/t)
# ---------------------------------------------------------------------------
def bbp_risk_boundary(c: float) -> tuple[float, float]:
    """Return (sample_edge, pop_spike) where including a sample spike lowers risk."""
    if c <= 0.0:
        return 0.0, 0.0
    lo = float(np.sqrt(c))

    def gain(t: float) -> float:
        return 2.0 * (t * t - c) / (t + c) - (t + c + c / t)

    hi = lo
    while gain(hi) <= 0.0:
        hi *= 2.0
    t = float(optimize.brentq(gain, lo, hi))
    return t + c + c / t, t


# ---------------------------------------------------------------------------
# 2. Pooled within-donor hollow correlation chart (matrix-free CSR)
# ---------------------------------------------------------------------------
def _above(apply, Q, edge, lib=None, tol=1e-6):
    """Eigenvalues of a symmetric operator from the largest down to the first that is not above `edge`, and their vectors. Block Lanczos from the block Q, every block at right angles to all before
    (Golub & Underwood 1977): a basis that grows until every one of them is right to `tol` (of a residual): states can hang on the fifth digit of an axis.
    A basis cut back to a fixed size has to find again what it lost, the more often the more axes there are."""
    p, m, look = len(Q), 0, 32
    basis, T = np.empty((p, 64), order="F"), np.zeros((64, 64))
    while True:
        b = Q.shape[1]
        if m + b > len(T):
            more = min(p, 2 * len(T))
            wider, taller = np.empty((p, more), order="F"), np.zeros((more, more))
            wider[:, :m], taller[:m, :m] = basis[:, :m], T[:m, :m]
            basis, T = wider, taller
        basis[:, m:m + b] = Q
        W, own, m = apply(Q), basis[:, :m + b], m + b
        for _ in range(2):
            if lib is not None and b == 8:
                part = np.zeros((m, 8))
                W = np.ascontiguousarray(W)
                lib.law_apart_from_c(p, m, p, _ptr(basis.T), _ptr(W), _ptr(part))
            else:
                part = own.T @ W
                W -= own @ part
            T[:m, m - b:m] += part
        Q, R = np.linalg.qr(W)
        size = np.linalg.norm(R, axis=1)
        on = size > 1e-12 * max(1.0, float(np.max(np.abs(np.diag(T)[:m]))))
        last = m >= p or not on.any()
        if last or m >= look:
            u, S = np.linalg.eigh(T[:m, :m], UPLO="U")
            u, S = u[::-1], S[:, ::-1]
            k = int(np.sum(u > edge))
            miss, need = np.linalg.norm(R @ S[m - b:, :k + 1], axis=0), tol * np.maximum(np.abs(u[:k + 1]), 1.0)
            if last or (k < m and np.all(miss[:k] <= need[:k]) and (miss[k] <= need[k] or u[k] + miss[k] <= edge)):
                return u[:k + 1], own @ S[:, :k + 1]
            look = m + max(b, m // 16)
        Q = Q[:, on][:, :p - m]


def pooled_hollow_chart(Y, donor_idx: np.ndarray, D: int, chunk_size: int = 50_000) -> tuple[np.ndarray, dict]:
    """Matrix-free within-donor hollow correlation spectrum + BBP risk-edge projection.

    Supports dense ndarray, scipy.sparse, and backed AnnData h5ad views via chunked streaming.
    Uses only (Y, donor_idx). Automatically returns rank 0 on bulk (N == D) or structureless inputs.
    """
    from .math_core import canonicalize_sparse_checked, iter_row_chunks

    from ._windows import RowWindows
    Y = canonicalize_sparse_checked(Y)
    windows = isinstance(Y, RowWindows)
    n, p = Y.shape
    dense_cs = min(chunk_size, 1024) if not sp.issparse(Y) else chunk_size
    d = np.asarray(donor_idx, dtype=np.int64)
    if p < 2 or n < 2:
        return np.zeros((n, 0), dtype=np.float64), {
            "aspect": 0.0, "boundary": 0.0, "rank": 0, "eigen": np.empty(0), "omitted": 0.0, "nmv": 0,
        }

    # Pass 1: per-cell library sizes L (strictly zero-copy on CSR — avoids scipy's full-data float64 copy!)
    L = np.empty(n, dtype=np.float64)
    if windows and Y.lengths is not None:
        L[:]=Y.lengths
    elif sp.isspmatrix_csr(Y) or isinstance(Y, sp.csr_array):
        ip, da = Y.indptr, Y.data
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            p0, p1 = int(ip[s]), int(ip[e])
            if p1 == p0:
                L[s:e] = 0.0
            else:
                lens = np.diff(ip[s:e + 1])
                nz_r = lens > 0
                L[s:e] = 0.0
                if np.any(nz_r):
                    offs = np.cumsum(lens[nz_r]) - lens[nz_r]
                    L[s:e][nz_r] = np.add.reduceat(da[p0:p1].astype(np.float64, copy=False), offs)
    else:
        for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
            if sp.issparse(blk):
                L[s:e] = np.asarray(blk.sum(axis=1, dtype=np.float64)).ravel()
            else:
                L[s:e] = np.asarray(blk, dtype=np.float64).sum(axis=1)

    N_pair = np.maximum(L - 1.0, 0.0)
    T = np.bincount(d, weights=N_pair, minlength=D)
    valid_d = T > 0.0
    D_act = int(np.sum(valid_d))
    if D_act < 1 or n <= D_act:
        return np.zeros((n, 0), dtype=np.float64), {
            "aspect": 0.0, "boundary": 0.0, "rank": 0, "eigen": np.empty(0), "omitted": 0.0, "nmv": 0,
        }

    d_map = np.full(D, -1, dtype=np.int64)
    d_map[valid_d] = np.arange(D_act, dtype=np.int64)
    row_ok = valid_d[d]
    w_all = np.where(row_ok, N_pair / np.where(row_ok, T[d], 1.0), 0.0)
    t_all = np.where(row_ok & (L > 1.0), (1.0 - w_all) / np.where(row_ok, T[d], 1.0), 0.0)
    inv_L_all = 1.0 / np.where(L > 0.0, L, 1.0)
    wt_sqrt_all = np.sqrt(np.maximum(w_all + t_all, 0.0)) * inv_L_all
    eff = float(np.dot(w_all, w_all)) / float(D_act * D_act)

    # Pass 2: streaming donor means mu, within-donor var, and hollow diagonal (zero-copy OpenMP for any sparse CSR size!)
    mu = np.zeros((D_act, p), dtype=np.float64)
    sq_w = np.zeros((D_act, p), dtype=np.float64)
    sq_wt = np.zeros((D_act, p), dtype=np.float64)
    use_fast_csr = sp.issparse(Y)
    zc_handles = None
    if use_fast_csr:
        from ._backends import csr_donor_moments_zero_copy_cpp
        Y_csr = Y if sp.isspmatrix_csr(Y) else Y.tocsr()
        d_map_row = np.where(row_ok, d_map[d], -1).astype(np.int32)
        wt_all = np.where(row_ok, w_all + t_all, 0.0)
        res_zc = csr_donor_moments_zero_copy_cpp(Y_csr, d_map_row, inv_L_all, np.where(row_ok, w_all, 0.0), wt_all, D_act)
        if res_zc is not None:
            mu, sq_w, sq_wt, zc_handles = res_zc
        else:
            use_fast_csr = False
    if windows:
        Y.moments(np.where(row_ok,d_map[d],-1),inv_L_all,w_all,w_all+t_all,mu,sq_w,sq_wt)
    elif not use_fast_csr:
        for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
            m_b = row_ok[s:e]
            if not np.any(m_b):
                continue
            loc = np.flatnonzero(m_b)
            d_b = d_map[d[s:e][loc]]
            w_b = w_all[s:e][loc]
            t_b = t_all[s:e][loc]
            inv_b = inv_L_all[s:e][loc]
            nb = len(loc)
            B = sp.csr_matrix((np.ones(nb, dtype=np.float64), (d_b, np.arange(nb))), shape=(D_act, nb))
            Bw = B.multiply(w_b[None, :]).tocsr()
            Bwt = B.multiply((w_b + t_b)[None, :]).tocsr()
            if sp.issparse(blk):
                Xb = blk[loc].tocsr().astype(np.float64, copy=True)
                Xb.data *= np.repeat(inv_b, np.diff(Xb.indptr))
                mu += np.asarray((Bw @ Xb).toarray(), dtype=np.float64)
                Xb.data *= Xb.data
                sq_w += np.asarray((Bw @ Xb).toarray(), dtype=np.float64)
                sq_wt += np.asarray((Bwt @ Xb).toarray(), dtype=np.float64)
            else:
                Xb = np.asarray(blk[loc], dtype=np.float64) * inv_b[:, None]
                mu += Bw @ Xb
                Xb *= Xb
                sq_w += Bw @ Xb
                sq_wt += Bwt @ Xb

    var = sq_w - mu * mu
    diag_mat = sq_wt - mu * mu
    norm = var.mean(axis=0)
    ix = norm > 0.0
    n_ix = int(np.sum(ix))
    if n_ix < 2 or eff <= 0.0:
        return np.zeros((n, 0), dtype=np.float64), {
            "aspect": 0.0, "boundary": 0.0, "rank": 0, "eigen": np.empty(0), "omitted": 0.0, "nmv": 0,
        }

    scale = np.where(ix, 1.0 / np.sqrt(np.where(ix, norm, 1.0)), 0.0)
    c = float(n_ix) * eff
    edge, _ = bbp_risk_boundary(c)
    diagonal = diag_mat.sum(axis=0)
    calls = [0]

    # Eight vectors at a time: the matrix is read once for all of them. The first eight do not depend on the order of genes, donors or cells: what all donors express, what they differ in, and
    # where there are fewer donors powers of the diagonal.
    wide = 8
    first = mu.sum(axis=0) * scale
    if float(np.linalg.norm(first)) <= 1e-15:
        first = scale.copy()
    start = [first / max(float(np.linalg.norm(first)), 1e-30)]
    differ = (mu - mu.mean(axis=0, keepdims=True)) * scale[None, :]
    if D_act >= 2:
        G_mu = differ @ differ.T
        e_mu, U_mu = np.linalg.eigh(0.5 * (G_mu + G_mu.T))
        for a in np.argsort(e_mu)[::-1]:
            if len(start) >= wide or e_mu[a] <= 1e-12 * max(float(e_mu[-1]), 1e-30):
                break
            v = differ.T @ U_mu[:, a]
            size = float(np.linalg.norm(v))
            if size > 1e-12:
                start.append(v / size * (-1.0 if float(np.sum(v ** 3)) < 0.0 else 1.0))
    power = np.ones(p)
    for _ in range(wide):
        power = power * diagonal * scale * scale
        size = float(np.linalg.norm(power * scale))
        if len(start) < wide and size > 1e-15:
            start.append(power * scale / size)
    start = np.column_stack(start)
    e_0, U_0 = np.linalg.eigh(start.T @ start)
    on = e_0 > 1e-10 * max(float(e_0[-1]), 1e-30)
    native = _lib("auto") if zc_handles is not None or windows else None
    if zc_handles is not None:
        ptr, index, value = zc_handles[:3]
        cells = _ptr(ptr), index.ctypes.data, index.itemsize, value.ctypes.data, value.itemsize
        line, sums, work = (_lines((k * p, wide)) for k in (1, 1, min(n, 16)))  # the eight numbers of a gene in one line of the cache, not in two

    def apply(V):
        calls[0] += V.shape[1]
        M = scale[:, None] * V
        if zc_handles is not None:
            line[:, :V.shape[1]], line[:, V.shape[1]:] = M, 0.0
            native.law_gram8_c(n, p, *cells, _ptr(wt_sqrt_all), _ptr(line), _ptr(sums), _ptr(work))
            ata = sums[:, :V.shape[1]]
        elif windows:
            ata = Y.gram(wt_sqrt_all, M)
        else:
            ata = np.zeros(M.shape)
            for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
                x = blk if sp.issparse(blk) else np.asarray(blk, dtype=np.float64)
                ata += np.asarray(x.T @ (np.asarray(x @ M, dtype=np.float64) * wt_sqrt_all[s:e, None] ** 2), dtype=np.float64)
        return (ata - mu.T @ (mu @ M) - diagonal[:, None] * M) * (scale[:, None] / float(D_act))

    u, P = _above(apply, (start @ U_0[:, on]) / np.sqrt(e_0[on]), edge, native)
    if zc_handles is not None:
        del line, sums, work

    # Zero-copy handles hold no duplicated float64 matrices; use directly for projection then release.
    active = u > edge
    eig = u[active]
    V = P[:, active].copy()
    V[~ix] = 0.0
    V *= np.where(np.sum(V ** 3, axis=0) < 0.0, -1.0, 1.0)  # the sign of an axis is arbitrary, and could depend on the order of the cells: its heavier tail points up
    upper = float(u[len(eig)]) if len(eig) < len(u) else None
    V_sc = V * scale[:, None]

    r = V_sc.shape[1]
    if r == 0:
        Z = np.zeros((n, 0), dtype=np.float64)
    else:
        shift_mu = mu.mean(axis=0) @ V_sc
        if zc_handles is not None:
            Z = np.empty((n, r))
            native.law_onto_c(n, p, r, *cells, _ptr(inv_L_all), _ptr(np.ascontiguousarray(V_sc)), _ptr(np.ascontiguousarray(shift_mu)), _ptr(Z))
        elif windows:
            Z = Y.project(V_sc)
            Z *= inv_L_all[:, None]
            Z -= shift_mu
        else:
            Z = np.empty((n, r), dtype=np.float64)
            for s, e, blk in iter_row_chunks(Y, chunk_size=dense_cs):
                if sp.issparse(blk):
                    Z[s:e] = np.asarray(blk @ V_sc, dtype=np.float64) * inv_L_all[s:e, None] - shift_mu[None, :]
                else:
                    Z[s:e] = (np.asarray(blk, dtype=np.float64) @ V_sc) * inv_L_all[s:e, None] - shift_mu[None, :]

    diag = {
        "aspect": float(c),
        "boundary": float(edge),
        "rank": int(r),
        "eigen": eig,
        "omitted": upper,
        "nmv": int(calls[0]),
        "L_cell": L,
        "V_sc": V_sc if r > 0 else None,
    }
    return Z, diag

# ---------------------------------------------------------------------------
# States: cuts where single donors leave a gap
#
# Three neighbouring intervals of one width along a direction hold l, M, r cells of a donor. If a donor's cells form one heap there, whatever its shape, a cell that lies in the middle or on the
# thinner side, m = min(l, r), is in the middle with probability 1/2 or more. The likelihood of M and m with that probability uniform below 1/2, over its value at 1/2, has mean 1 or less for every
# such law: it is an e-value. Donors multiply; the share of donors that hold both kinds is unknown and averaged over. A cut found on one half of the cells is judged on the other, and the mean of the
# two e-values is one again. A group is cut if it exceeds one: the cells that did not find the cut speak for two heaps rather than one.
# ---------------------------------------------------------------------------
BINS, MOST, UNIT = 512, 512, 4096.0  # places along a direction; cells of a donor in an interval that the table of evidence knows; its units per nat
WIDTHS = np.unique(np.round(2.0 ** np.arange(1.0, 7.01, 0.5)).astype(np.int64))  # half the middle interval, in bins
LOOK = 131_072  # cells of a group that are looked at, at most, spread over donors and depths
PLACES, STARTS, CLIMBS, KEEP, ROUNDS = 8192, 256, 16, 3, 2  # cells among which starts are looked for, starts, directions climbed, those that molecules refine, and rounds of that
SHARES = (np.arange(64) + 0.5) / 64
LN2 = math.log(2.0)


def _gap(M, m):
    """Log evidence that a donor's cells form two heaps: M cells between them, m in the thinner one."""
    M, m = np.asarray(M, dtype=np.float64), np.asarray(m, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return LN2 + special.betaln(M + 1.0, m + 1.0) + np.log(special.betainc(M + 1.0, m + 1.0, 0.5)) + (M + m) * LN2


@functools.lru_cache(maxsize=1)
def _table():
    """The same for a donor that holds both kinds with probability .15, .4, .7 or .95, for all M, m < MOST, in units of 1/UNIT: what the search adds up."""
    g = np.arange(MOST, dtype=np.float64)
    e, r = _gap(g[:, None], g[None])[..., None], np.array([0.15, 0.4, 0.7, 0.95])
    return np.ascontiguousarray(np.round(UNIT * np.where(e > 690.0, e + np.log(r), np.log1p(r * np.expm1(np.minimum(e, 690.0))))), dtype=np.int32)


def _shared(e):
    """Log likelihood of every share of donors that hold both kinds, given each donor's log evidence."""
    r, e = SHARES[:, None], e[None]
    # log(1-r+r exp(e)), factoring out exp(e) for positive e. A donor with no evidence contributes exactly zero.
    return (np.maximum(e, 0.0) + np.log1p(np.where(e > 0.0, 1.0 - r, r) * np.expm1(-np.abs(e)))).sum(axis=1)


def _log_mean(e, log_weights=None, count=None):
    """Log of a mean of odds. Keep the numerator and denominator identical when every log odds is zero."""
    if log_weights is None:
        values, mass = e, len(e) if count is None else count
    else:
        relative = log_weights - np.max(log_weights)
        values, mass = e + relative, np.exp(relative).sum()
    top = np.max(values)
    if top == -np.inf:
        return -np.inf
    return float(top + np.log(np.exp(values - top).sum() / mass))


class _Cells:
    """Chosen rows of a matrix (see `_windows.row_store`), for sums and weighted means of their molecules; size: molecules of each."""

    def __init__(self, store, rows, size, lib):
        self.store, self.n, self.size, self.lib, self.G = store, len(rows), np.ascontiguousarray(size), lib, store.shape[1]
        self.pages = store.pages(rows)

    def part(self, i):
        """Every second cell, from cell i on."""
        half = copy.copy(self)
        half.size = np.ascontiguousarray(self.size[i::2])
        half.n, half.pages = len(half.size), [(at[on] // 2, rows[on], page) for at, rows, page in self.pages for on in [at % 2 == i]]
        return half

    def _each(self):
        for at, rows, page in self.pages:
            ptr, index, value = self.store.page(page)
            yield at, rows, (_ptr(ptr), index.ctypes.data, value.ctypes.data, index.itemsize, value.itemsize) if self.lib is not None else sp.csr_matrix((value, index, ptr), shape=(len(ptr) - 1, self.G))[rows]

    def sides(self, up):
        """Sums over the cells on the upper side of every cut (up: cells x cuts), and over all."""
        S = np.zeros((self.G, up.shape[1] + 1))
        up = np.ascontiguousarray(up, dtype=np.uint8)
        for at, rows, x in self._each():
            if self.lib is not None:
                self.lib.law_sides_c(len(rows), _ptr(rows), _ptr(at), self.G, *x, up.shape[1], _ptr(up), _ptr(S))
            else:
                S += x.T @ np.column_stack([up[at], np.ones(len(rows))])
        return S

    def place(self, W, lane=None, reach=False):
        """Mean of the weights W (genes x k) over the molecules of every cell; lane: only that column, for every cell. reach: also how far its most telling molecule moves a cell down and up."""
        W, k, one = np.ascontiguousarray(W), W.shape[1], None if lane is None else np.ascontiguousarray(lane, dtype=np.int32)
        x, far = np.empty((self.n, k) if lane is None else self.n), np.empty((self.n, k, 2)) if reach else None
        for at, rows, y in self._each():
            if self.lib is not None:
                self.lib.law_place_c(len(rows), _ptr(rows), _ptr(at), self.G, *y, _ptr(self.size), k, _ptr(W), _ptr(one), _ptr(x), _ptr(far))
                continue
            size, part = self.size[at], np.asarray(y @ W)
            part /= size[:, None]
            x[at] = part if lane is None else part[np.arange(len(rows)), one[at]]
            if reach:
                y.eliminate_zeros()
                low, high = part.copy(), part.copy()
                np.minimum.at(low, np.repeat(np.arange(len(rows)), np.diff(y.indptr)), W[y.indices])
                np.maximum.at(high, np.repeat(np.arange(len(rows)), np.diff(y.indptr)), W[y.indices])
                far[at] = np.stack([high - part, part - low], axis=2) / size[:, None, None]
        return (x, far) if reach else x


def _heap(x, d, D):
    """Cells of every donor counted along the positions x: cumulative counts (places x donors), first place and width; None if all are at one place."""
    lo, hi = x.min(), x.max()
    if not hi > lo:
        return None
    w = (hi - lo) * (1.0 + 1e-9) / BINS
    b = np.clip(((x - lo) / w).astype(np.int64), 0, BINS - 1)
    return np.vstack([np.zeros((1, D), dtype=np.int64), np.cumsum(np.bincount(b * D + d, minlength=BINS * D).reshape(BINS, D), axis=0)]), lo, w


def _deepest(H, widths):
    """Evidence, middle and half width (in bins) of the deepest gap that more than 3 cells speak for."""
    best, table = (-1e300, BINS / 2, 1.0), _table()
    for h in widths:
        c = np.arange(2 * h, BINS - 2 * h + 1, max(1, h // 4))
        a, b, l, r = H[c - h], H[c + h], H[np.maximum(c - 3 * h, 0)], H[np.minimum(c + 3 * h, BINS)]
        M, m = b - a, np.minimum(a - l, r - b)
        on = np.maximum(m - M, 0).sum(axis=1) > 3
        if not on.any():
            continue
        c, M, m = c[on], M[on], m[on]
        most = np.maximum(M, m)
        f = np.where(most >= MOST, most / (MOST - 1.0), 1.0)
        s = np.floor(f[:, :, None] * table[np.minimum((M / f + np.where(f > 1.0, 0.999, 0.0)).astype(np.int64), MOST - 1), (m / f).astype(np.int64)] + 0.5).sum(axis=1) / UNIT
        i, j = np.unravel_index(np.argmax(s), s.shape)
        if s[i, j] > max(best[0], 0.0):
            best = float(s[i, j]), float(c[i]), float(h)
    return best


def _gaps(X, d, D, lib, widths=WIDTHS):
    """The deepest gap along every column of positions X: evidence, middle, half width."""
    out = np.empty((X.shape[1], 3))
    if lib is not None:
        X = np.ascontiguousarray(X)
        lib.law_gaps_c(*X.shape, _ptr(X), _ptr(d), D, len(widths), _ptr(widths), _ptr(_table()), _ptr(out))
        return out
    for k in range(X.shape[1]):
        t = _heap(X[:, k], d, D)
        e, c, h = (-1e300, 0.0, 0.0) if t is None else _deepest(t[0], widths)
        out[k] = (e, 0.0, 0.0) if t is None else (e, t[1] + c * t[2], h * t[2])
    return out


def _nearby(F, cell, near, lib):
    """From the centre of a cloud (the origin) to the mean of the `near` cells nearest to each of the given ones."""
    F, V = np.ascontiguousarray(F), np.empty((len(cell), F.shape[1]))
    if lib is not None:
        lib.law_nearby_c(*F.shape, _ptr(F), len(cell), _ptr(np.ascontiguousarray(cell, dtype=np.int64)), near, _ptr(V))
        return V
    for s, i in enumerate(cell):
        V[s] = F[np.lexsort((np.arange(len(F)), np.sum((F - F[i]) ** 2, axis=1)))[:near]].mean(axis=0)
    return V


def _pursue(F, d, D, V, rounds, lib, widths=WIDTHS):
    """Climbs from every row of V: the deepest gap along it, then the direction between the means of its two sides, until the gap gets no deeper. Directions, and their gaps."""
    F, V, out = np.ascontiguousarray(F), np.array(V, dtype=np.float64), np.empty((len(V), 3))
    if lib is not None:
        lib.law_pursue_c(*F.shape, _ptr(F), _ptr(d), D, len(V), _ptr(V), rounds, len(widths), _ptr(widths), _ptr(_table()), _ptr(out))
        return V, out
    for s in range(len(V)):
        v, best = V[s].copy(), (-1e300, 0.0, 0.0)
        for _ in range(rounds):
            v = v / max(np.linalg.norm(v), 1e-300)
            x = F @ v
            e, c, h = _gaps(x[:, None], d, D, None, widths)[0]
            if e <= max(best[0] * (1.0 + 1e-6), 0.0):
                break
            best, V[s], a, b = (e, c, h), v, x < c - h, x > c + h
            if not a.any() or not b.any():
                break
            v = F[b].mean(axis=0) - F[a].mean(axis=0)
        out[s] = best
    return V, out


def _search(F, d, D, lib):
    """The deepest gaps, and directions across them. Starts are the axes, and places all over the cloud: a small heap lies along no axis, but its cells lie next to each other."""
    n, p = F.shape
    few = np.arange(0, n, max(1, n // PLACES))  # enough to find a start
    S, near = min(STARTS, len(few)), math.ceil(math.sqrt(len(few)))

    def best(V, G, most):  # different directions, the deepest gap first
        keep = []
        for i in np.argsort(-G[:, 0], kind="stable"):
            if G[i, 0] > 0.0 and all(abs(V[i] @ V[j]) < 0.95 for j in keep):
                keep.append(i)
            if len(keep) == most:
                break
        return V[keep], G[keep]

    V, _ = best(*_pursue(F[few], d[few], D, np.vstack([np.eye(p), _nearby(F[few], np.arange(S) * len(few) // S, near, lib)]), 1, lib, WIDTHS[::2].copy()), CLIMBS)
    if len(few) < n:
        V, _ = _pursue(F[few], d[few], D, V, 30, lib)
    return best(*_pursue(F, d, D, V, 30, lib), KEEP)


def _judge(x, reach, d, D, G, lib):
    """Log evidence of given gaps (G: evidence, middle, half width) from cells that did not find them, at places x. A cell counts evenly between its place and where it would be without its most
    telling molecule, towards the gap: 0, 1, 2 ... molecules of one gene leave gaps in every donor, but none is wider than a molecule."""
    n, k = x.shape
    N = np.empty((k, 3, D))  # cells of every donor below, inside, above
    if lib is not None:
        lib.law_between_c(n, k, _ptr(np.ascontiguousarray(x)), _ptr(np.ascontiguousarray(reach)), _ptr(d), D, _ptr(np.ascontiguousarray(G)), _ptr(N))
    else:
        for j, (_, middle, half) in enumerate(G):
            low, high = np.where(x[:, j] > middle, x[:, j] - reach[:, j, 0], x[:, j]), np.where(x[:, j] > middle, x[:, j], x[:, j] + reach[:, j, 1])
            wide, edge = high - low > 1e-9 * half, middle + half * np.array([-3.0, -1.0, 1.0, 3.0])
            for i, (a, b) in enumerate(zip(edge[:-1], edge[1:])):
                N[j, i] = np.bincount(d, np.where(wide, (np.clip(high, a, b) - np.clip(low, a, b)) / np.where(wide, high - low, 1.0), (x[:, j] >= a) & (x[:, j] < b)), D)
    return np.array([_log_mean(_shared(_gap(M, np.minimum(l, r)))) for l, M, r in N])


def _refine(cells, d, D, up, rounds, lib):
    """The same climb with the molecules themselves: every molecule of a gene counts the log ratio of its shares on the two sides, each shrunk to the common share by the spread that the ratios
    really have (one number), and a cell lies at the mean of its molecules. up: cells x cuts. Weights (genes x cuts) and gaps."""
    k = up.shape[1]
    W, out, live = np.zeros((cells.G, k)), np.tile([-1e300, 0.0, 0.0], (k, 1)), np.ones(k, dtype=bool)
    for _ in range(rounds):
        live &= up.any(axis=0) & ~up.all(axis=0)
        on = np.flatnonzero(live)
        if on.size == 0:
            break
        S = cells.sides(up[:, on])
        w = np.empty((cells.G, on.size))
        if lib is not None:
            lib.law_ratios_c(*w.shape, _ptr(S), _ptr(w))
        for i in range(0 if lib is not None else on.size):
            C = np.stack([S[:, -1] - S[:, i], S[:, i]])
            t = C.sum(axis=1, keepdims=True)
            E = t * S[:, -1] / t.sum()
            f = max(float(((C - E) ** 2 - E).sum() / (E ** 2).sum()), 1e-9)
            r = np.log((C + 1.0 / f) / (E + 1.0 / f))
            w[:, i] = r[1] - r[0]
        X = cells.place(w)
        for i, (j, g) in enumerate(zip(on, _gaps(X, d, D, lib))):
            if g[0] <= max(out[j, 0] * (1.0 + 1e-6), 0.0):
                live[j] = False
                continue
            out[j], W[:, j], new = g, w[:, i], X[:, i] > g[1]
            live[j] = not np.array_equal(new, up[:, j])
            up[:, j] = new
    return W, out


def _turn(Z, rows, centre, A, lib):
    """Rows of Z, from the centre, along the columns of A."""
    if lib is None:
        return (Z[rows] - centre) @ A
    A, x = np.ascontiguousarray(A), np.empty((len(rows), A.shape[1]))
    lib.law_turn_c(len(rows), *A.shape, _ptr(Z), _ptr(rows), _ptr(centre), _ptr(A), _ptr(x))
    return x


def _axes(Z, rows, lib):
    """Centre and scaled principal axes of a group of cells (rows of Z), largest first, each pointing to its longer tail; and the cells in them."""
    p = Z.shape[1]
    if lib is None:
        mean = Z[rows].mean(axis=0)
        S = (Z[rows] - mean).T @ (Z[rows] - mean) / len(rows)
    else:
        mean, S = np.empty(p), np.empty((p, p))
        lib.law_cloud_c(len(rows), p, _ptr(Z), _ptr(rows), _ptr(mean), _ptr(S))
    e, V = np.linalg.eigh(S)
    on = e > e[-1] * 1e-12
    A = (V[:, on] / np.sqrt(e[on]))[:, ::-1]
    F = _turn(Z, rows, mean, A, lib)
    turn = np.where(np.einsum("ij,ij->j", F * F, F) < 0.0, -1.0, 1.0)
    F *= turn
    return mean, A * turn, F


def _cut(Z, axes, store, rows, size, donor, lib):
    """The best cut of a group of cells, all or LOOK of which are given (rows). Every second one is one part. Z: chart; axes: its weights of genes, or None; size, donor: of all cells. None, or how to
    place any cell: ("chart", centre, direction) or ("molecules", weights), and the gap."""
    d, size = np.cumsum(np.diff(donor[rows], prepend=donor[rows[:1]]) != 0).astype(np.int32), size[rows]  # cells stand donor by donor
    D, m = int(d[-1]) + 1, len(d)
    if m < 8 or D < 2:
        return None
    mean, A, F = _axes(Z, rows, lib)
    both, found, score = _Cells(*store.near(rows), size, lib), [], []
    halves = [(both.part(i), F[i::2], np.ascontiguousarray(d[i::2])) for i in (0, 1)]
    half = np.empty(halves[0][1].shape, dtype=F.dtype)
    half[:] = halves[0][1]
    for (cells, here, dx), (others, there, dy) in (halves, halves[::-1]):
        X = half[:len(here)]
        V, G = _search(X, dx, D, lib)
        k = len(V)
        up = X @ V.T > G[:, 1] if k else None
        Y = half[:len(there)]
        Y[:] = there
        if k == 0:
            continue
        W, Q = _refine(cells, dx, D, up, ROUNDS, lib)
        W, G = np.column_stack([np.zeros((store.shape[1], k)) if axes is None else axes @ (A @ V.T), W]), np.vstack([G, Q])
        x, reach = others.place(W, reach=True)
        x[:, :k] = Y @ V.T
        on = np.flatnonzero(G[:, 0] > 0.0)
        e = _judge(x, reach, dy, D, G, lib)[on]
        score.append(_log_mean(e, G[on, 0]))  # gaps that are deeper here count more there
        j = on[int(np.argmax(e))]
        found.append((float(np.max(e)), "chart" if j < k else "molecules", V[j] if j < k else W[:, j], G[j, 1]))
    if not found or _log_mean(np.array(score), count=2) <= 0.0:  # an absent proposal contributes zero odds
        return None
    kind = max(found, key=lambda x: x[0])[1]  # found again on both halves together, from where either showed it
    w, place = (np.stack([x[i] for x in found if x[1] == kind]) for i in (2, 3))
    if kind == "chart":
        V, G = _pursue(F, d, D, w, 30, lib)
    else:
        W, G = _refine(both, d, D, both.place(w.T) > place, 10, lib)
    i = int(np.argmax(G[:, 0]))
    return ("chart", mean, A @ V[i]) if kind == "chart" else ("molecules", W[:, i]), G[i]


def find_states(Y, chart, total, donor, axes=None, chunk_size=50_000, native=True):
    """State of every cell, 0, 1, ... by falling number of cells. chart: cells x axes; axes: genes x axes, the weights that make the chart; total: molecules of every cell; donor: those who must
    show a gap (patients, if their samples are not independent)."""
    lib, n, size = _lib("auto" if native else "numpy"), len(donor), np.maximum(np.asarray(total, dtype=np.float64), 1e-300)
    if n == 0 or chart.shape[1] == 0:
        return np.zeros(n, dtype=np.int64), 1
    unit = np.max(np.abs(chart), axis=0)
    chart = np.ascontiguousarray(_even(chart / unit) * unit)  # digits that rounding does not reach
    store = row_store(Y, chunk_size)
    todo, leaves = [np.lexsort((chart[:, 0], size, donor))], []  # donor by donor, by depth, so that every second cell is like the others
    while todo:
        cuts = [_cut(chart, axes, store, t if len(t) <= LOOK else t[np.arange(LOOK) * len(t) // LOOK], size, donor, lib) for t in todo]
        x = [None if c is None or c[0][0] != "chart" else _turn(chart, t, c[0][1], c[0][2][:, None], lib)[:, 0] for t, c in zip(todo, cuts)]
        read = [i for i, c in enumerate(cuts) if c is not None and c[0][0] == "molecules"]
        if read:
            many = [len(todo[i]) for i in read]
            rows = np.concatenate([todo[i] for i in read])
            y = _Cells(store, rows, size[rows], lib).place(np.column_stack([cuts[i][0][1] for i in read]), np.repeat(np.arange(len(read)), many))
            for i, part in zip(read, np.split(y, np.cumsum(many)[:-1])):
                x[i] = part
        groups, todo = todo, []
        for t, c, y in zip(groups, cuts, x):
            up = None if c is None else y > c[1][1]
            if up is None or up.all() or not up.any():
                leaves.append(t)
            else:
                todo += [t[up], t[~up]]
    leaves.sort(key=lambda t: (-len(t), -size[t].sum()))
    state = np.empty(n, dtype=np.int64)
    for k, t in enumerate(leaves):
        state[t] = k
    return state, len(leaves)


def _fits(C, here, lib):
    """How well the molecules of donor d in state k fit state j's donor-centered profile: (D, K, K), -inf where the donor has no cells.
    Removing each donor's multiplicative mean shift across states makes profile scoring invariant to global donor-level factors."""
    K, D, G = C.shape
    if K <= 1:
        return np.full((D, K, K), -np.inf)
    common = C.sum(axis=(0, 1), dtype=np.float64)
    gene = np.flatnonzero(common)
    if gene.size == 0:
        return np.full((D, K, K), -np.inf)
    common, fit = common[gene] / common.sum(), np.full((D, K, K), -np.inf)
    if lib is not None and C.dtype in (np.float64, np.uint32) and C.flags.c_contiguous:
        lib.law_strays_c(K, D, G, gene.size, _ptr(gene), C.ctypes.data, int(C.dtype == np.uint32), _ptr(np.ascontiguousarray(here, dtype=np.uint8)), _ptr(common), _ptr(fit))
        return fit
    whole = C[:, :, gene].sum(axis=1, dtype=np.float64)
    whole_sum = whole.sum(axis=1)

    def others(d):
        A = C[:, d][:, gene].astype(np.float64)
        a_sum = A.sum(axis=1)
        P = (whole - A + gene.size * common) / (whole_sum - a_sum + gene.size)[:, None]
        tot_d = float(a_sum.sum())
        if tot_d > 0.0:
            w_d = a_sum / tot_d
            base_d = (A.sum(axis=0) + gene.size * common) / (tot_d + gene.size)
            shift = base_d / np.maximum(w_d @ P, 1e-300)
            P = P * shift[None, :]
            P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
        return A, P

    over = square = 0.0
    for d in range(D):
        A, P = others(d)
        m = A.sum(axis=1, keepdims=True) * P
        over, square = over + float(((A - m) ** 2 - m).sum()), square + float((m ** 2).sum())
    f = max(over / max(square, 1e-300), 1e-9)
    for d in range(D):
        A, P = others(d)
        for k in np.flatnonzero(here[:, d]):
            m = A[k].sum() * np.maximum(P[here[:, d]], 1e-300)
            fit[d, k, here[:, d]] = (A[k] * (np.log(m) - np.log1p(f * m)) - np.log1p(f * m) / f).sum(axis=1)
    return fit

def strays(st, state, donor, native=True):
    """Cells of a donor in a state that belong elsewhere: all of them go to another state in which the donor has cells, if their molecules, all together, are more likely under that state's
    profile. Profiles are those of the other donors, with one molecule per gene shared out like all molecules; counts scatter around them with the variance that donors have, one number for all.
    st: sums over the cells of every donor and state; they, and the state of every cell, are changed in place."""
    from .math_core import _StatePlanes

    here = np.asarray(st["L"]) > 0.0
    C = st["C"]
    lib, own = _lib("auto" if native else "numpy"), np.arange(len(here))
    projected = isinstance(C, _StatePlanes)
    if projected:
        to = C.destinations(st["L"])
    elif lib is not None and C.dtype in (np.float64, np.uint32) and C.flags.c_contiguous:
        K, D, G = C.shape
        common = C.sum(axis=(0, 1), dtype=np.float64)
        gene = np.flatnonzero(common)
        common = common[gene] / common.sum() if gene.size else common[:0]
        to = np.empty((D, K), dtype=np.int64)
        lib.law_destinations_c(K, D, G, gene.size, _ptr(gene), C.ctypes.data, int(C.dtype == np.uint32), _ptr(np.ascontiguousarray(here, dtype=np.uint8)), _ptr(common), _ptr(to), None, None)
    else:
        fit = _fits(C, here, lib)
        to = np.where(here.T & (fit.max(axis=2) > fit[:, own, own]), fit.argmax(axis=2), own)
    moves = [(d, k, to[d, k]) for d, k in zip(*np.nonzero(to != own))]
    for name in ("C", "L", "S2", "S3", "S4", "count", "full", "Q", "T"):
        if name not in st or (projected and name == "C"):
            continue
        part = [(d, k, j, st[name][k, d].copy()) for d, k, j in moves]
        for d, k, j, x in part:
            st[name][k, d] -= x
            st[name][j, d] += x
    on = state >= 0
    state[on] = to[donor[on], state[on]]
    if projected and moves:
        C.remap()
