"""Changes across cell states whose donors carry noise from state to state (`evidence._summed_scores`)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import isocline
from isocline import evidence as ev

D, K, G = 12, 5, 300


def _cohort(shared, seed, lift=0.0, flip=False, states=None):
    """Donor noise of sd 0.4, a part `shared` of its variance common to all states; genes 0-19 change in the last state alone."""
    rg = np.random.default_rng(seed)
    noise = 0.4 * (np.sqrt(shared) * rg.normal(size=(D, 1, G)) + np.sqrt(1.0 - shared) * rg.normal(size=(D, K, G)))
    base, case = np.exp(rg.uniform(0.5, 2.5, G)), np.arange(D) % 2 == 1
    X, o = [], []
    for d in range(D):
        for k in range(K):
            up = np.where(np.arange(G) < 20, lift * (case[d] and k == K - 1), 0.0)
            X.append(rg.poisson(base * np.exp(noise[d, k] + up), (10, G)))
            o += [(f"D{d:02d}", f"S{k if states is None else states[k]}", "case" if case[d] != flip else "ctrl")] * 10
    obs = pd.DataFrame(o, columns=["donor", "ct", "arm"], index=[f"c{i}" for i in range(len(o))])
    obs["arm"] = pd.Categorical(obs["arm"], ["ctrl", "case"])
    return ad.AnnData(np.vstack(X).astype(np.float32), obs=obs, var=pd.DataFrame(index=[f"g{i:03d}" for i in range(G)]))


def _p(a, backend="cpp"):
    return isocline.de(a, "donor", "~ arm", "arm[T.case]", strata_key="ct", backend=backend).table.set_index("gene")["pval"].sort_index().to_numpy()


def test_v160_noise_that_donors_share_does_not_hide_a_change_in_one_state():
    found = {s: np.mean([np.mean(_p(_cohort(s, seed, lift=1.0))[:20] < 1e-3) for seed in range(4)]) for s in (0.0, 0.9)}
    assert found[0.9] >= max(found[0.0], 0.8)


def test_v160_no_change_gives_uniform_or_larger_pvalues_under_shared_noise():
    p = np.concatenate([_p(_cohort(0.9, seed)) for seed in range(20, 28)])
    assert np.mean(p < 0.05) < 0.065 and np.mean(p < 0.01) < 0.016


def test_v160_names_of_states_and_arms_do_not_matter():
    p = _p(_cohort(0.9, 3, lift=1.0))
    np.testing.assert_allclose(_p(_cohort(0.9, 3, lift=1.0, flip=True)), p, rtol=1e-6)
    np.testing.assert_allclose(_p(_cohort(0.9, 3, lift=1.0, states=[4, 2, 0, 1, 3])), p, rtol=1e-6)


def test_v160_backends_agree_on_shared_noise():
    a = _cohort(0.9, 5, lift=1.0)
    np.testing.assert_allclose(_p(a, "numpy"), _p(a), rtol=1e-3)


@pytest.mark.parametrize("q", [1, 2])
def test_v160_independent_scores_are_uncorrelated(q):
    """Scores drawn with the covariance the model states come out independent: their evidence, z squared here, adds up to a chi-square."""
    rg = np.random.default_rng(0)
    n, N, d = 20000, 4, 16
    r = np.full((N, N), 0.8)
    np.fill_diagonal(r, 1.0)
    share, basis = np.full((n, N), 0.9), np.linalg.qr(rg.normal(size=(d, q)))[0]
    C = np.kron(np.where(np.eye(N) > 0, 1.0, 0.9 * r), np.eye(q))
    z = (rg.normal(size=(n, N * q)) @ np.linalg.cholesky(C).T).reshape(n, N, q)
    size = np.linalg.norm(z, axis=2)
    nodes = [dict(q=q, p_own=np.interp(size[:, k], ev.ZFINE, ev.noise_tail(q, ev.ZFINE)), way=z[:, k] / size[:, k][:, None], contrast=basis, rE=np.tile(ev.NOISE.astype(np.float32), (n, 1))) for k in range(N)]
    plain, free = ev._summed_scores(nodes, np.repeat(np.arange(n)[:, None], N, axis=1), share, r, [m["rE"] for m in nodes], None)
    assert abs(free.mean() / (N * q) - 1.0) < 0.03 and abs(free.var() / (2 * N * q) - 1.0) < 0.08
    assert plain.var() > 1.8 * free.var()


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("N,shared", [(2, 0.3), (7, 0.999), (40, 0.5), (40, 0.98), (150, 0.9999)])
def test_v160_native_scores_match_the_exact_root(N, shared, q):
    lib = ev._lib("cpp")
    if lib is None:
        pytest.skip("requires native library")
    rg = np.random.default_rng(N * 10 + q)
    G, d = 90, 24
    F = rg.normal(size=(N, 2))
    r = shared * F @ F.T / np.sqrt(np.outer((F * F).sum(1), (F * F).sum(1))) + (1.0 - shared) * np.eye(N)
    basis = [np.linalg.qr(rg.normal(size=(d, q)) * 0.3 + np.eye(d)[:, :q])[0] for _ in range(N)]
    row = np.where(rg.random((G, N)) < 0.8, np.arange(G)[:, None], -1)
    row[0], row[1, 1:] = -1, -1
    way = rg.normal(size=(N, G, q))
    way /= np.linalg.norm(way, axis=2)[:, :, None]
    roots = [(np.sqrt(rg.uniform(0.5, 2.0, (G, 1))) * ev.NOISE).astype(np.float32) for _ in range(N)]
    nodes = [dict(q=q, p_own=10.0 ** -rg.uniform(0.0, 12.0, G), way=way[k], contrast=basis[k]) for k in range(N)]
    args = nodes, row.astype(np.int64), rg.uniform(0.0 if N < 100 else 0.999, 1.0, (G, N)), r, roots
    exact = ev._summed_scores(*args, None)
    np.testing.assert_allclose(ev._summed_scores(*args, lib), exact, rtol=1e-9, atol=1e-12)
    assert np.all(exact[:, 0] == 0.0) and exact[0, 1] == exact[1, 1]


@pytest.mark.parametrize("backend", ["cpp", "numpy"])
def test_v160_independent_states_need_no_factor(backend):
    """Leaving out the correlation gives the numbers of an identity matrix."""
    rg = np.random.default_rng(3)
    G, N = 40, 6
    row = np.where(rg.random((G, N)) < 0.7, np.arange(G)[:, None], -1).astype(np.int64)
    roots = [(np.sqrt(rg.uniform(0.5, 2.0, (G, 1))) * ev.NOISE).astype(np.float32) for _ in range(N)]
    args = np.arange(G, dtype=np.int64), rg.uniform(0.0, 40.0, G), 17, 0, ev._lib(backend)
    for q in (1, 2):
        p = [ev._sum_own(roots, row, rg.random((G, N)) * 0.0 + 0.5, np.full(N, q, dtype=np.int64), c, *args) for c in (np.eye(N), None)]
        np.testing.assert_allclose(*p, rtol=1e-12)  # compilers that fuse products and sums round the two paths apart
