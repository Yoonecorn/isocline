"""Axes of cells on all cells (`state_geometry._above` and its kernels), and the threads of the BLAS while native code runs."""
import threading
import numpy as np
import pytest
import scipy.sparse as sp
from isocline import _backends as bk
from isocline import evidence as ev
from isocline import state_geometry as sg

LIB = ev._lib("auto")
native = pytest.mark.skipif(LIB is None, reason="no compiler")


@pytest.mark.parametrize("p,above", [(60, 3), (500, 40), (500, 150)])
def test_v160_axes_are_those_of_the_full_decomposition(p, above):
    rg = np.random.default_rng(above)
    U = np.linalg.qr(rg.normal(size=(p, p)))[0]
    lam = np.sort(np.r_[1.0 + np.geomspace(0.002, 30.0, above), rg.uniform(-1.0, 0.99, p - above)])[::-1]
    products = [0]

    def apply(V):
        products[0] += V.shape[1]
        return U @ (lam[:, None] * (U.T @ V))
    for lib in {None: 0, LIB: 0}:
        u, P = sg._above(apply, np.linalg.qr(rg.normal(size=(p, 8)))[0], 1.0, lib)
        assert np.sum(u > 1.0) == above and u.shape == (above + 1,)  # and the first that is not above the edge
        np.testing.assert_allclose(u[:above], lam[:above], rtol=1e-9)
        for i in range(above):  # neighbours are at least a thousandth apart at the edge
            assert abs(P[:, i] @ U[:, i]) > 1.0 - 1e-6
    assert products[0] <= 4 * (p + 16)


@native
@pytest.mark.parametrize("values", [np.float32, np.float64])
@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_v160_products_match_scipy_on_any_threads(values, index):
    rg = np.random.default_rng(5)
    X = sp.random(3000, 170, 0.1, format="csr", random_state=1, dtype=values)
    X.data = np.ceil(9 * X.data)
    X.indices, ptr = X.indices.astype(index), X.indptr.astype(np.int64)
    w, M, A, shift = rg.random(3000), rg.normal(size=(170, 8)), rg.normal(size=(170, 29)), rg.normal(size=29)
    at = ev._ptr(ptr), X.indices.ctypes.data, X.indices.itemsize, X.data.ctypes.data, X.data.itemsize
    B, Q = np.linalg.qr(rg.normal(size=(3000, 21)))[0], rg.normal(size=(3000, 8))
    seen = []
    for n in (1, 3, 8):
        with bk.scoped_threads(n):
            out, work, Z, q, part = np.empty((170, 8)), np.empty(16 * 170 * 8), np.empty((3000, 29)), Q.copy(), np.ones((21, 8))
            LIB.law_gram8_c(3000, 170, *at, *map(ev._ptr, (w, M, out, work)))
            LIB.law_onto_c(3000, 170, 29, *at, *map(ev._ptr, (w, A, shift, Z)))
            LIB.law_apart_from_c(3000, 21, 3000, *map(ev._ptr, (np.ascontiguousarray(B.T), q, part)))
        seen.append((out, Z, q, part))
    for a, b in zip(seen[0], seen[1]):
        assert np.array_equal(a, b)
    for a, b in zip(seen[0], seen[2]):
        assert np.array_equal(a, b)
    D = X.toarray().astype(float)
    for a, b in zip(seen[0], (D.T @ ((D @ M) * w[:, None] ** 2), (D @ A) * w[:, None] - shift, Q - B @ (B.T @ Q), 1.0 + B.T @ Q)):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


@native
def test_v160_unsorted_rows_are_sorted_and_repeated_columns_are_found():
    rg = np.random.default_rng(2)
    X = sp.random(20000, 300, 0.05, format="csr", random_state=3, dtype=np.float32)
    Y = X.copy()
    for r in range(0, 20000, 3):
        a, z = Y.indptr[r:r + 2]
        o = a + rg.permutation(z - a)
        Y.indices[a:z], Y.data[a:z] = Y.indices[o], Y.data[o]
    Y.has_sorted_indices = Y.has_canonical_format = False
    kept = Y.indices.copy()
    Z = bk.csr_in_order(Y)
    assert np.array_equal(Y.indices, kept) and Z.has_canonical_format
    assert np.array_equal(Z.indices, X.indices) and np.array_equal(Z.data, X.data)
    a = Y.indptr[7]
    Y.indices[a + 1] = Y.indices[a]
    assert bk.csr_in_order(Y) is None
    Y.indices[a] = 300
    with pytest.raises(ValueError, match="out of range"):
        bk.csr_in_order(Y)


@native
def test_v160_blas_gets_its_threads_back():
    quiet = bk._quiet_blas
    with quiet:
        pass
    before = [get() for get, _ in quiet.pools]
    wrong = []

    def work():
        for _ in range(50):
            with quiet:
                wrong.extend(get() for get, _ in quiet.pools if get() != 1)
    with pytest.raises(RuntimeError):
        with bk.scoped_threads(2):
            assert all(get() == 1 for get, _ in quiet.pools)
            raise RuntimeError
    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not wrong and quiet.inside == 0 and [get() for get, _ in quiet.pools] == before


@native
def test_v160_fit_of_a_zero_matches_numpy():
    rg = np.random.default_rng(4)
    G, s2 = 900, np.r_[0.0, np.geomspace(0.01, 30.0, 11)]
    v, E = rg.uniform(0.01, 0.2, G), rg.uniform(0.05, 0.5, G)
    b = rg.normal(size=(G, 1)) * np.sqrt(v + E * rg.choice(s2, G))[:, None]
    far = b[:, 0] ** 2 / v
    for c in (np.zeros(1), np.array([0.3])):
        t = v[:, None] + s2 * E[:, None]
        l = -0.5 * (np.maximum(far * v + c[0] * (c[0] - 2.0 * b[:, 0]), 0.0)[:, None] / t + np.log(t))
        top = l.max(axis=1, keepdims=True)
        L = np.maximum(np.exp(l - top), 1e-35)
        p = ev._most_likely(L, 1e-9, None)
        if p[0] < 0.5:
            p = np.r_[0.5, 0.5 * p[1:] / p[1:].sum()]
        assert abs(LIB.law_zero_fit_c(G, 1, len(s2), *map(ev._ptr, (b, v, far, E, s2, c))) - float(np.sum(top[:, 0] + np.log(L @ p)))) < 0.1


@native
def test_v160_a_matrix_is_scanned_once_within_an_analysis():
    X = sp.random(50, 20, 0.3, format="csr", random_state=1, dtype=np.float32)
    with bk.scanned_once():
        total, found = bk.csr_scan_cpp(X)
        total[:] = -1.0  # a result is the caller's
        again = bk.csr_scan_cpp(X)
        assert again[1] == found and np.allclose(again[0], np.asarray(X.sum(axis=1)).ravel())
        Y = X.copy()
        Y.data[0] = np.inf
        assert not bk.csr_scan_cpp(Y)[1][0]
    X.data[0] = np.inf  # afterwards it may
    assert not bk.csr_scan_cpp(X)[1][0]
