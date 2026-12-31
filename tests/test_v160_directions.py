"""The null of evidence summed over cell states, integrated over directions (`evidence._sum_own`), against brute force."""
import numpy as np
import pytest
from isocline import evidence as ev


def _setting(q, N, shared, seed, genes=12, draws=40_000):
    """Genes with tables of evidence that rise with the score, states that share noise, and the brute-force probability of a sum seen in 1 in 3 to 1 in 200 draws."""
    rg = np.random.default_rng(seed)
    dims = np.r_[np.full(N - N // 2, q), np.full(N // 2, max(q - 1, 1))].astype(np.int64)
    row = np.where(rg.random((genes, N)) < 0.9, np.arange(genes)[:, None], -1).astype(np.int64)
    bend = np.where(ev.NOISE < 2.0, 0.5 * ev.NOISE ** 2, ev.NOISE)  # small scores say little
    roots = [(np.sqrt(rg.uniform(0.3, 3.0, (genes, 1))) * bend).astype(np.float32) for _ in range(N)]
    L = np.linalg.cholesky(np.where(np.eye(N) > 0, 1.0, shared))
    z = [rg.normal(size=(draws, N)) @ L.T for _ in range(q)]
    sums = np.zeros((genes, draws))
    for i in range(N):
        far = np.minimum(np.sqrt(sum(z[e][:, i] ** 2 for e in range(dims[i]))), ev.ZMAX)
        a = np.clip(np.searchsorted(ev.NOISE, far, side="right") - 1, 0, len(ev.NOISE) - 2)
        f = (far - ev.NOISE[a]) / (ev.NOISE[a + 1] - ev.NOISE[a])
        sums += np.where(row[:, i:i + 1] >= 0, (roots[i][:, a] + f * (roots[i][:, a + 1] - roots[i][:, a])) ** 2, 0.0)
    T = np.array([np.quantile(s, 1.0 - 10.0 ** -rg.uniform(0.5, 2.3)) for s in sums])
    known = row.max(axis=1) >= 0
    args = roots, row, np.full((genes, N), shared), dims, np.ones((N, N)), np.arange(genes, dtype=np.int64), T
    return args, (sums >= T[:, None]).mean(axis=1), known


@pytest.mark.parametrize("q,N,shared", [(1, 2, 0.5), (1, 6, 0.9), (1, 24, 0.3), (2, 5, 0.6), (3, 8, 0.8)])
def test_v160_directions_give_the_brute_force_probability(q, N, shared):
    args, true, known = _setting(q, N, shared, seed=N)
    lib = ev._lib("auto")
    p = np.array([ev._sum_own(*args, 64, seed, lib) for seed in range(8)])[:, known]
    error = np.log10(p / true[known])
    assert np.sqrt(np.mean(error ** 2)) < 0.07  # a sixth of the probability; brute force itself misses by about 0.02
    assert abs(np.mean(error)) < 0.03


@pytest.mark.parametrize("q,N,shared", [(1, 6, 0.9), (2, 5, 0.6), (3, 8, 0.8)])
def test_v160_directions_are_the_same_in_both_backends(q, N, shared):
    lib = ev._lib("cpp")
    if lib is None:
        pytest.skip("requires native library")
    args, _, _ = _setting(q, N, shared, seed=100 + N, draws=2000)
    np.testing.assert_allclose(ev._sum_own(*args, 64, 5, lib), ev._sum_own(*args, 64, 5, None), rtol=1e-9)
    alone = (*args[:4], None, *args[5:])
    np.testing.assert_allclose(ev._sum_own(*alone, 64, 5, lib), ev._sum_own(*alone, 64, 5, None), rtol=1e-9)


def test_v160_directions_hold_far_out_in_the_tail():
    """Sums of twelve to twenty digits: two sets of directions agree within half of the probability, and it falls as the sum grows."""
    args, _, known = _setting(1, 12, 0.4, seed=7, draws=2000)
    lib, last = ev._lib("auto"), np.ones(int(known.sum()))
    for times in (4.0, 16.0, 40.0):
        p = [ev._sum_own(*args[:6], times * args[6], 64, seed, lib)[known] for seed in (1, 2)]
        assert np.max(np.abs(np.log(p[0] / p[1]))) < 0.5 and np.all(p[0] < last)
        last = p[0]
    assert np.median(last) < 1e-12


def test_v160_directions_end_where_nothing_is_left_to_integrate():
    args, _, _ = _setting(1, 4, 0.5, seed=3, draws=2000)
    p = [ev._sum_own(*args[:6], np.full(len(args[6]), T), 64, 0, ev._lib("auto")) for T in (0.0, 1e9)]
    empty = args[1].max(axis=1) < 0
    assert np.all(p[0] > 0.9) and np.all((p[1] > 0.0) & (p[1] < 1e-250) | empty) and np.all(p[0][empty] == 1.0)
