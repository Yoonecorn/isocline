"""Adversarial equivalence cases for the native batched operators."""
import numpy as np
import pytest
import scipy.sparse as sp

from isocline import _backends as be, _scale as api


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('logged', [True, False])
def test_native_umi_matches_row_reference(dtype, logged, monkeypatch):
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    rng = np.random.default_rng(217)
    y = rng.poisson(1.5, (100, 63)).astype(dtype)
    y[:, 0] = 1.
    y[:3] = 0.
    y[1, 0] = 1.
    y[2, :2] = (2., 4.)
    y[3] = 2.
    y[3, 1] = 3.
    z = y * (10000. / np.maximum(1., y.sum(1)))[:, None]
    if logged:
        z = np.log1p(z)
    M = sp.csr_matrix(z)
    checksum = M.data.copy()
    steps, frac = be.umi_rows_cpp(M, logged, api._UMI_TOL)
    for i, (l, r) in enumerate(zip(M.indptr[:-1], M.indptr[1:])):
        values = M.data[l:r].astype(float)
        if logged:
            values = np.expm1(values)
        if values.size == 0:
            assert steps[i] == frac[i] == 0.
            continue
        assert steps[i] == api._row_umi_step_1d(values)
        q = values / steps[i]
        assert frac[i] == np.mean(np.abs(q - np.rint(q)) < np.minimum(.15, .005 + .0005 * np.abs(q)))
    with pytest.warns(UserWarning, match='Detected'):
        fast, accepted = api._maybe_recover_log1p_umi_counts(M)
    assert accepted
    np.testing.assert_array_equal(M.data, checksum)
    with monkeypatch.context() as p:
        p.setattr(api, 'umi_rows_cpp', lambda *a, **kw: None)
        with pytest.warns(UserWarning, match='Detected'):
            twin, ok = api._maybe_recover_log1p_umi_counts(M)
    assert ok
    for part in ('indptr','indices','data'):
        np.testing.assert_array_equal(getattr(fast, part), getattr(twin, part))
    # A single bad final row must veto the complete inversion, not just itself.
    bad = M.copy()
    bad.data[bad.indptr[-2]:] *= rng.uniform(.3, 1.5, bad.indptr[-1] - bad.indptr[-2])
    unchanged, ok = api._maybe_recover_log1p_umi_counts(bad)
    assert not ok and unchanged is bad


def test_native_umi_preserves_row_boundaries_and_input_storage():
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    rng = np.random.default_rng(2881)
    values = np.array([1., 1.0001, 1.0002, 4., *rng.integers(1, 10, size=4031)])
    M = sp.csr_matrix(np.broadcast_to(values, (249, len(values))))
    assert M.nnz > 1_000_000
    M.data.flags.writeable = False
    steps, _ = be.umi_rows_cpp(M, False, api._UMI_TOL)
    np.testing.assert_array_equal(steps, np.full(M.shape[0], api._row_umi_step_1d(values)))
    with pytest.raises(ValueError):
        be.umi_rows_cpp(M, False, api._UMI_TOL, convert=True, steps=steps[:-1])


@pytest.mark.parametrize('logged', [True, False])
def test_native_umi_abort_late_and_never_touch_shared_buffers(logged):
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    # Multiple tiles; near-constant spacing repeated on both sides of a boundary.
    x = np.tile(np.arange(1, 11, dtype=float), (2001, 51))
    x *= 1.e4 / x[0].sum()
    y = sp.csr_matrix(np.log1p(x) if logged else x)
    original = y.copy()
    with pytest.warns(UserWarning, match='Detected'):
        recovered, ok = api._maybe_recover_log1p_umi_counts(y)
    assert ok and y.indices.flags.writeable and recovered.indices.flags.writeable
    assert np.shares_memory(recovered.indices, y.indices)
    assert not np.shares_memory(recovered.data, y.data)
    np.testing.assert_array_equal(recovered.data, np.tile(np.arange(1, 11), 2001*51))
    for key in ('indptr', 'indices', 'data'):
        assert getattr(y, key).flags.writeable
        np.testing.assert_array_equal(getattr(y, key), getattr(original, key))
    y.data[y.indptr[-2]:] += np.linspace(0.05, 0.5, x.shape[1])
    bad, ok = api._maybe_recover_log1p_umi_counts(y)
    assert bad is y and not ok


def test_native_umi_sparse_structural_contract(monkeypatch):
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    rows = np.tile([.1, .2, .3, .4], (10, 1))
    z = sp.csr_matrix(rows)
    z.indptr[1] = -1
    with pytest.raises(ValueError, match='row pointers'):
        be.umi_rows_cpp(z, False, api._UMI_TOL)
    z = sp.csr_matrix(np.log1p(rows))
    def should_not_call(*a, **kw):
        raise AssertionError('Explicit NumPy cannot use previously loaded kernels')
    monkeypatch.setattr(api, 'umi_rows_cpp', should_not_call)
    with pytest.warns(UserWarning, match='Detected'):
        recovered, ok = api._maybe_recover_log1p_umi_counts(z, native=False)
    assert ok
    np.testing.assert_array_equal(recovered.toarray(), np.tile([1, 2, 3, 4], (10, 1)))


def test_native_umi_paired_sums_on_strided_and_wide_rows():
    r = np.random.default_rng(4356)
    for sizes in ([0, 2, 3, 4, 11, 7, 3, 32771], [15157]*7):
        p = np.r_[0, np.cumsum(sizes)]
        x = r.lognormal(1., 10., int(p[-1]) * 2).astype(np.float32)[::2]
        gold = np.array([np.sum(x[a:b].astype(np.float64)) for a, b in zip(p, p[1:]) if b-a >= 3])
        np.testing.assert_array_equal(api._row_totals(x, p, np.diff(p) >= 3), gold)


@pytest.mark.parametrize("logged", [False, True])
def test_spare_csr_capacity_is_not_input(logged):
    if be._load_cpp_lib() is None:
        pytest.skip("requires native library")
    raw = np.tile([1., 2., 3., 4.], (8, 1))
    y = sp.csr_matrix(np.log1p(0.1 * raw) if logged else 0.1 * raw)
    # Legal overallocated CSR: neither the logical row lengths nor the used
    # entries change. Conversion must trim only the *result*, never the input.
    y.indices = np.r_[y.indices, np.zeros(5, dtype=y.indices.dtype)]
    y.data = np.r_[y.data, [3., 1., 4., 1., 5.]]
    assert len(y.data) > y.nnz
    y.data.flags.writeable = y.indices.flags.writeable = False
    steps, counts = be.umi_rows_cpp(y, logged, api._UMI_TOL, convert=True,
                                     certificate=(3, .95))
    assert steps.shape == (len(raw),) and counts.size == y.nnz
    np.testing.assert_array_equal(counts, raw.ravel())
    with pytest.warns(UserWarning, match="Detected"):
        recovered, ok = api._maybe_recover_log1p_umi_counts(y)
    assert ok
    np.testing.assert_array_equal(recovered.toarray(), raw)
    assert y.data.size == y.indices.size == raw.size + 5
    assert not y.indices.flags.writeable and not y.data.flags.writeable
    bad = y.copy()
    bad.indptr[-1] = len(bad.data) + 1
    with pytest.raises(ValueError, match="row pointers"):
        be.umi_rows_cpp(bad, logged, api._UMI_TOL, convert=True)


def test_integer_depth_delays_conversion_until_acceptance(monkeypatch):
    if be._load_cpp_lib() is None:
        pytest.skip("requires native library")
    original = be.umi_rows_cpp
    seen = []
    def trace(*args, **kwargs):
        seen.append((kwargs.get("convert", False), kwargs.get("steps") is not None))
        return original(*args, **kwargs)
    monkeypatch.setattr(api, "umi_rows_cpp", trace)
    y = sp.csr_matrix(np.tile(np.arange(1, 9, dtype=np.float32), (64, 1)))
    unchanged, accepted = api._maybe_recover_log1p_umi_counts(y)
    assert unchanged is y and not accepted
    assert seen == [(False, False)]
    seen.clear()
    with pytest.warns(UserWarning, match="Detected"):
        recovered, ok = api._maybe_recover_log1p_umi_counts(3 * y)
    assert ok and seen == [(False, False), (True, True)]
    np.testing.assert_array_equal(recovered.toarray(), y.toarray())


@pytest.mark.parametrize("ragged", [False, True])
def test_variance_paths_are_independent_of_rejected_neighbors(ragged):
    """A batched gene must keep its own grid, even after lanes are regrouped."""
    from isocline import evidence as ev
    lib = be._load_cpp_lib()
    if lib is None:
        pytest.skip("requires native library")
    rng = np.random.default_rng(4185)
    d, g = 39, 91
    X = np.column_stack((np.ones(d), np.arange(d) % 2, rng.normal(size=d)))
    C = ev.Counts(rng.poisson(np.exp(rng.uniform(-7., 5., (d, g)))).astype(float))
    E = np.exp(rng.uniform(-7., 1., g))
    off = rng.normal(size=(d, g))
    pc = np.exp(rng.uniform(-9., .8, size=(d, g)))
    keep = np.ones((d, g))
    if ragged:
        keep[6:] = rng.random((d - 6, g)) < rng.random(g)
        keep[-1] = 0.
    size = rng.normal(size=d)
    def trace(ids):
        f = ev.Fits(C, size, X, 1, off, keep, pc, ids, lib)
        try:
            f.look(np.linspace(-6., 1., 15))
            f.fit(E[ids])
            result = f.table()
            return f.again, np.stack(result, axis=1)
        finally:
            f.close()
    ids = rng.permutation(g)
    n, batch = trace(ids)
    individual = [trace(ids[i:i + 1]) for i in range(g)]
    assert n == sum(t for t, _ in individual) > 0
    assert np.all(np.isfinite(batch))
    np.testing.assert_array_equal(batch, np.concatenate([a for _, a in individual]))


@pytest.mark.parametrize('q', [1, 3])
def test_terminal_scores_do_not_depend_on_when_neighbors_stop(q):
    """The last jump and the likelihood at that jump belong to the same fit."""
    from isocline import evidence as ev
    lib = be._load_cpp_lib()
    if lib is None:
        pytest.skip('requires native library')
    rng = np.random.default_rng(6708)
    d, g = 43, 29
    X = np.column_stack((np.ones(d), np.arange(d) % 2, rng.normal(size=d)))
    shift = rng.normal(size=q)
    size = rng.normal(size=d)
    counts = rng.poisson(np.exp(size[:, None] + rng.uniform(-6., 4., g)))
    counts[0] += 1
    counts[1::2, ::3] = 0
    C = ev.Counts(counts)
    E = np.exp(rng.uniform(-12., 2., g))
    def trace(ids):
        f = ev.Fits(C, size, X, q, None, None, None, ids, lib)
        try:
            f.fit(E[ids])
            initial = f.scores(E[ids])
            f.shift(X[:, -q:] @ shift, shift)
            after = f.scores(E[ids])
            return np.column_stack([*initial, f.top, *after])
        finally:
            f.close()
    ids = rng.permutation(g)
    batch = trace(ids)
    individual = np.concatenate([trace(ids[i:i + 1]) for i in range(g)])
    assert np.isfinite(batch).all()
    np.testing.assert_array_equal(batch, individual)


@pytest.mark.parametrize('directions', [1, 7, 8, 9, 64])
def test_correlated_sum_measures_only_each_genes_own_rows(directions):
    from isocline import evidence as ev
    if be._load_cpp_lib() is None:
        pytest.skip('requires native library')
    g, d = 7, 5
    nodes = []
    rng = np.random.default_rng(41)
    for q, index in [(2, [5, 0, 1, 2, 4]), (1, [4, 2, 3, 5]), (1, [5, 0, 4])]:
        m = len(index)
        # Deliberately non-contiguous and not in gene order.  An empty gene,
        # a one-node gene and a gene shared by all three occur together.
        roots = np.zeros((m, 2 * len(ev.NOISE)), dtype=np.float32)[:, ::2]
        roots[:] = np.sqrt(rng.uniform(.5, 2., (m, 1))) * ev.NOISE
        nodes.append(dict(q=q, genes=np.array(index), molecules=rng.random(m),
                          evidence=rng.uniform(.5, 2., m), p_own=rng.random(m),
                          residual=np.zeros((m, d), dtype=np.int8), free=d-q,
                          share=rng.random(m), rE=roots, way=np.full((m, q), q ** -.5), here=np.ones(d),
                          contrast=np.eye(d)[:, 1:1 + q], span=np.eye(d)[:, :1 + q]))
    actual, p = ev.summed_pvalues(nodes, g, directions=directions)
    expected, ref = ev.summed_pvalues(nodes, g, directions=directions, backend='numpy')
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_allclose(p, ref, rtol=2e-6, atol=1e-12)
    assert p[6] == 1. and p[3] == nodes[1]['p_own'][2]


@pytest.mark.parametrize('variance', ['none', 'matrix', 'factored'])
def test_final_donor_scores_use_fitted_counts_and_unrounded_variance(monkeypatch, variance):
    from isocline import evidence as ev
    lib = ev._lib('auto')
    if lib is None:
        pytest.skip('requires native library')
    rng = np.random.default_rng(3808)
    d, p, q, g, span = 24, 6, 2, 37, 53
    # Non-bijective views, a partial final batch, heterogeneous exposure
    # and weight, no association between gene order and count storage.
    raw = rng.poisson(2., size=(d + 4, span + 3)).astype(np.uint16)
    C = ev.Counts(raw, rng.integers(d + 4, size=d), rng.integers(span + 3, size=span),
                  np.exp(rng.normal(scale=.4, size=d)))
    at = rng.integers(span, size=g)
    ll = rng.normal(scale=.1, size=d)
    X = np.column_stack((np.ones(d), rng.normal(size=(d, p-1))))
    E = np.exp(rng.normal(-2., .8, g))
    w = rng.uniform(.1, 1., size=(d, span))
    w[7::3, 2::5] = 0.
    off = rng.normal(scale=.25, size=w.shape)
    tau = (rng.random(d), rng.random(span))
    dense = np.log1p(np.outer(*tau))
    cells = dict(none=None, matrix=dense, factored=tau)[variance]
    inputs = (raw, C.rows, C.cols, C.per, at, ll, X, E, w, off, dense, *tau)
    originals = [a.copy() for a in inputs]
    f = ev.Fits(C, ll, X, q, off, w, cells, at, lib)
    change = rng.normal(scale=.1, size=d)
    f.shift(change)
    coef, _ = f.fit(E)
    actual = f.final_variance(span, at, ll + change, coef, E, off, cells, w)[:3]
    assert f.node is None
    f.close()
    for a, b in zip(inputs, originals):
        np.testing.assert_array_equal(a, b)
    # Compare individual robust ratios and residual df before pooling.
    monkeypatch.setattr(ev, '_eb_cr2_scale', lambda *args: args)
    args = (C.take(at).dense(), ll + change, X, q, coef, E, off[:, at],
            None if cells is None else dense[:, at], w[:, at], None)
    direct = ev._cluster_cr2_eb(*args, lib=lib, fwl=False)
    reference = ev._cluster_cr2_eb(*args, fwl=False)
    assert np.all(actual[2])
    for a, native, b in zip(actual, direct, reference):
        np.testing.assert_array_equal(a, native)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
