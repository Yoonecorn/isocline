"""States of cells found without the arms: a group is cut where single donors leave a gap between two heaps of their cells."""
import numpy as np
import pytest
import scipy.sparse as sp

import isocline.state_geometry as sg
from isocline import _backends, _windows


def _same(a, b):
    """Two labelings are the same up to names."""
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))


def _noise(n, seed=0):
    """Counts without structure: only the chart can show heaps."""
    return sp.csr_matrix(np.random.default_rng(seed).poisson(0.5, (n, 40)).astype(np.float32))


def _states(Z, donor, Y=None, **kw):
    Y = _noise(len(Z)) if Y is None else Y
    return sg.find_states(Y, Z, np.asarray(Y.sum(axis=1)).ravel(), donor, **kw)


def _kinds(n=2500, G=900, D=7, K=4, seed=1):
    """Cells of K kinds in different shares per donor, with differences between donors."""
    r = np.random.default_rng(seed)
    base = np.exp(r.normal(0, 1.5, G))
    P = base * np.exp(np.where(r.random((K, G)) < 0.08, r.normal(0, 1.6, (K, G)), 0.0))
    P /= P.sum(axis=1, keepdims=True)
    share, donor = r.dirichlet(np.full(K, 3.0), D), r.integers(0, D, n)
    kind = np.array([r.choice(K, p=share[d]) for d in donor])
    Y = r.poisson(600.0 * np.exp(r.normal(0, 0.4, n))[:, None] * P[kind] * np.exp(r.normal(0, 0.15, (D, G)))[donor])
    return sp.csr_matrix(Y.astype(np.float32)), donor, kind


def test_zero_held_out_information_has_exactly_unit_odds():
    # All held cells lie on the same side. The strict split rule must not turn a rounding error into another state.
    for donors in (8, 9, 10, 11, 24, 25, 40):
        donor = np.arange(donors, dtype=np.int32)
        x = np.full((donors, 3), 2.0)
        reach = np.zeros((*x.shape, 2))
        gaps = np.array([[1.5, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
        for lib in (None, sg._lib("auto")):
            held = sg._judge(x, reach, donor, donors, gaps, lib)
            np.testing.assert_array_equal(held, 0.0)
            assert sg._log_mean(held, gaps[:, 0]) == 0.0
            assert sg._log_mean(held[:1], count=2) == -np.log(2.0)


def test_kinds_are_found_whatever_the_order_of_cells_and_genes():
    Y, donor, kind = _kinds()
    total = np.asarray(Y.sum(axis=1)).ravel()
    states, K = sg.find_states(Y, sg.pooled_hollow_chart(Y, donor, 7)[0], total, donor)
    assert K == 4 and _same(states, kind)
    r = np.random.default_rng(2)
    cells, genes = r.permutation(Y.shape[0]), r.permutation(Y.shape[1])
    Y2 = Y[cells][:, genes].tocsr()
    again, _ = sg.find_states(Y2, sg.pooled_hollow_chart(Y2, donor[cells], 7)[0], total[cells], donor[cells])
    np.testing.assert_array_equal(again, states[cells])


def test_the_chart_does_not_depend_on_the_order_of_the_cells():
    """Not even its signs: they decide which of two cells of one depth comes first, and so which half of the cells it goes to."""
    Y, donor, _ = _kinds()
    chart = sg.pooled_hollow_chart(Y, donor, 7)[0]
    for seed in range(8):
        cells = np.random.default_rng(seed).permutation(Y.shape[0])
        np.testing.assert_allclose(sg.pooled_hollow_chart(Y[cells], donor[cells], 7)[0], chart[cells], atol=1e-6 * np.abs(chart).max())


def test_native_and_numpy_find_the_same_states():
    if _backends._load_cpp_lib() is None:
        pytest.skip("requires the native backend")
    for seed in (3, 4):
        Y, donor, _ = _kinds(1200, 500, 6, 5, seed)
        chart = sg.pooled_hollow_chart(Y, donor, 6)[0]
        np.testing.assert_array_equal(_states(chart, donor, Y)[0], _states(chart, donor, Y, native=False)[0])


@pytest.mark.parametrize("layout", ["windows", "rows left out", "read in pieces"])
def test_states_of_a_file_are_those_of_memory(tmp_path, layout):
    import anndata as ad
    if _backends._load_cpp_lib() is None:
        pytest.skip("requires the native backend")
    Y, donor, _ = _kinds()
    ad.AnnData(Y).write_h5ad(tmp_path / "a.h5ad")
    chart = sg.pooled_hollow_chart(Y, donor, 7)[0]
    keep = np.arange(len(donor)) % 5 > 0 if layout == "rows left out" else np.ones(len(donor), dtype=bool)
    raw = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    try:
        X = raw.X if layout == "read in pieces" else _windows.row_windows(raw.X, 300)
        X = X[keep] if layout == "rows left out" else X
        if layout != "read in pieces":
            assert isinstance(X, _windows.RowWindows)
        got = sg.find_states(X, chart[keep], np.asarray(Y[keep].sum(axis=1)).ravel(), donor[keep], chunk_size=300)[0]
        np.testing.assert_array_equal(got, _states(chart[keep], donor[keep], Y[keep])[0])
    finally:
        raw.file.close()


@pytest.mark.parametrize("n,D", [(600, 6), (2400, 200), (10_000, 200), (20_000, 12)])
def test_one_heap_is_one_state(n, D):
    r = np.random.default_rng(n + D)
    turn = r.uniform(0, 2 * np.pi, n)
    clouds = {
        "normal": r.normal(size=(n, 5)),
        "one long axis of many": r.normal(size=(n, 40)) * np.r_[6.0, np.ones(39)],
        "uniform": r.random((n, 3)),
        "heavy tails": r.standard_t(3, (n, 4)),
        "disc": np.sqrt(r.random(n))[:, None] * np.column_stack([np.cos(turn), np.sin(turn)]),
    }
    for name, Z in clouds.items():
        assert _states(Z, np.arange(n) % D)[1] == 1, name


def test_a_gradient_of_counts_is_one_state():
    r = np.random.default_rng(946591)
    N, D = 10_000, 200
    at, sign = r.triangular(-0.9, 0.0, 0.9, size=N), np.where(np.arange(128) % 2 == 0, -1.0, 1.0)
    Y = sp.csr_matrix(np.vstack([r.multinomial(1024, p) for p in (1.0 + at[:, None] * sign) / 128.0]).astype(np.float32))
    donor = np.repeat(np.arange(D), N // D)
    assert _states(sg.pooled_hollow_chart(Y, donor, D)[0], donor, Y)[1] == 1


def test_states_do_not_depend_on_the_axes_of_the_chart():
    """Four heaps in a square: two directions are exactly alike, or nearly so."""
    for stretch in (1.0, 1.0 + 1e-11):
        r = np.random.default_rng(1234)
        e = r.normal(0.0, 0.5, size=(120, 2))
        e = np.vstack([e, e * np.array([1.0, -1.0])])
        turn = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        Z = np.vstack([e @ turn(a) + 3.5 * np.array([np.cos(a), np.sin(a)]) for a in np.pi / 2 * np.arange(4)]) * np.array([stretch, 1.0])
        donor = np.tile(np.repeat(np.arange(8), 30), 4)
        first, K = _states(Z, donor)
        assert K == 4
        for degree in range(5, 90, 5):
            assert _same(first, _states(Z @ turn(np.deg2rad(degree)), donor)[0])


def test_rare_and_uneven_heaps_are_found():
    r = np.random.default_rng(5202)
    rare = np.arange(10_000) < 600  # 6% of the cells, 200 donors
    Z = r.normal(size=(10_000, 2))
    Z[rare, 0] += 8.0
    states, K = _states(Z, np.arange(10_000) % 200)
    assert K == 2 and np.mean(states == rare) > 0.99
    # two of eight donors hold one heap only, two others almost only the other
    counts = [(74, 268), (45, 923), (14, 660), (11, 809), (16, 2), (8, 4), (119, 0), (400, 0)]
    kind = np.concatenate([np.repeat([0, 1], c) for c in counts])
    donor = np.repeat(np.arange(8), [sum(c) for c in counts])
    Z = r.normal(size=(len(kind), 8))
    Z[:, 0] += 8.0 * kind
    states, K = _states(Z, donor)
    assert K == 2 and max(np.mean(states == kind), np.mean(states != kind)) > 0.99


def test_heaps_within_one_heap_of_a_chart_of_many_axes():
    r = np.random.default_rng(10401)
    kind = np.repeat([0, 1, 2], [1800, 960, 480])
    Z = r.normal(0.0, 0.35, (len(kind), 40))
    Z[kind == 0, 0] += 15.0
    Z[:, 1] += 3.2 * (kind == 1) - 3.2 * (kind == 2)
    Q = np.linalg.qr(r.normal(size=(40, 40)))[0]
    states, K = _states(Z @ Q, np.concatenate([np.arange(k) % 12 for k in (1800, 960, 480)]))
    assert K == 3 and _same(states, kind)


def test_shifts_between_donors_make_no_states():
    r = np.random.default_rng(7)
    donor = np.arange(3000) % 10
    Z = r.normal(size=(3000, 4)) + r.normal(0, 3.0, (10, 4))[donor]
    assert _states(Z, donor)[1] == 1


def test_strays_go_where_their_molecules_belong():
    """A donor without cells of a kind, but with two strays in its state: they return to their own kind. Donors with cells of the kind keep them, however few."""
    from isocline import math_core
    r = np.random.default_rng(3)
    G, D = 1500, 8
    base = np.exp(r.normal(0, 1.5, G))
    P = np.array([base, base * np.exp(np.where(r.random(G) < 0.2, r.normal(0, 1.0, G), 0.0))])
    P /= P.sum(axis=1, keepdims=True)
    donor = np.repeat(np.arange(D), 100)
    kind = np.where(np.arange(len(donor)) % 100 < np.repeat([0, 0, 1, 30, 40, 50, 60, 70], 100), 1, 0)
    Y = sp.csr_matrix(r.poisson(800.0 * P[kind] * np.exp(r.normal(0, 0.2, (D, G)))[donor]).astype(np.float32))
    for native in (True, False):
        state = kind.copy()
        state[[3, 7, 105]] = 1  # strays of the first two donors
        st = math_core.compute_strata_sufficient_stats(Y, donor, state, 2, D)
        a, b = (sg._fits(st["C"], st["L"] > 0, sg._lib(x)) for x in ("auto", "numpy"))
        np.testing.assert_allclose(a, b, rtol=1e-10)
        sg.strays(st, state, donor, native=native)
        np.testing.assert_array_equal(state, kind)
    fresh = math_core.compute_strata_sufficient_stats(Y, donor, kind, 2, D)
    for name in ("C", "L", "S2", "S3", "S4", "count", "full"):
        np.testing.assert_allclose(st[name], fresh[name], rtol=1e-12, atol=1e-6)


def test_profile_envelopes_keep_real_relocations_and_all_molecules():
    """A misplaced donor group is merged once; no likelihood winner or moment changes."""
    from isocline import math_core as mc
    lib = sg._lib("auto")
    if lib is None:
        pytest.skip("native backend unavailable")
    K, D, G = 6, 12, 31
    donor = np.repeat(np.arange(D), K * 2)
    state = np.tile(np.repeat(np.arange(K), 2), D)
    identity = state.copy()
    identity[(donor == 0) & (state == 0)] = 1
    identity[(donor == 1) & (state == 4)] = 3
    values = np.zeros((len(donor), G), dtype=np.float64)
    values[np.arange(len(state)), 3 * identity] = 100
    values[:, -1] = 3
    Y = sp.csr_matrix(values)
    dense = mc.compute_strata_sufficient_stats(Y, donor, state.copy(), K, D, "cpp", 13)
    projected = mc.OrderedCells(Y, donor, state, K, D, lib).collect(Y, 13, "cpp", lib)
    C = projected["C"]
    held = C[0]
    F = sg._fits(dense["C"], dense["L"] > 0, lib)
    bounds = np.empty_like(F)
    to = C.destinations(dense["L"], bounds)
    own = np.eye(K, dtype=bool)[None]
    assert np.all(np.where(own, bounds <= F, bounds >= F))
    winner = np.where(F.max(axis=2) > np.diagonal(F, axis1=1, axis2=2), F.argmax(axis=2), np.arange(K))
    np.testing.assert_array_equal(to, winner)
    sg.strays(projected, state, donor)
    np.testing.assert_array_equal(state, identity)
    np.testing.assert_array_equal(held, dense["C"][0])
    fresh = mc.compute_strata_sufficient_stats(Y, donor, identity, K, D, "cpp", 13)
    for k in range(K):
        np.testing.assert_array_equal(C[k], fresh["C"][k])
        np.testing.assert_array_equal(projected["squares"](k), fresh["squares"](k))
    for key in ("L", "S2", "S3", "S4", "count", "full"):
        np.testing.assert_array_equal(projected[key], fresh[key])


def test_nearest_resolves_float_ties_and_equal_distances_in_row_order():
    lib = _backends._load_cpp_lib()
    if lib is None:
        pytest.skip("requires the native backend")
    e = 2.0 ** -32
    F = np.array([[0., 0.], [1. + e, 0.], [-1., 0.], [1., 0.], [-1. + e, 0.], [-1., 0.]])
    cells = np.array([0, 1, 3, 5, 2])
    for k in (1, 3, len(F)):
        expected = []
        for i in cells:
            order = np.lexsort((np.arange(len(F)), np.sum((F - F[i]) ** 2, axis=1)))
            expected.append(F[np.sort(order[:k])].mean(axis=0))
        np.testing.assert_array_equal(sg._nearby(F, cells, k, lib), expected)


def test_one_pass_gap_replays_ambiguous_bins_and_has_no_zero_rank_split():
    lib = _backends._load_cpp_lib()
    if lib is None:
        pytest.skip("requires the native backend")
    z = np.r_[0., 512., np.repeat([96., 160., 352., 416.], 9)]
    z[2:] *= 1. + 1.e-9
    z[2::2] = np.nextafter(z[2::2], 0.)
    donors = np.repeat(np.arange(32, dtype=np.int32), z.size)
    F = np.tile(z, 32)[:, None]
    axes = np.array([[1.], [-1.], [0.]])
    for cloud, start in ((F, axes), (F[:, :0], axes[:, :0])):
        reference = sg._pursue(cloud, donors, 32, start, 1, None)
        actual = sg._pursue(cloud, donors, 32, start, 1, lib)
        for left, right in zip(actual, reference):
            np.testing.assert_array_equal(left, right)
