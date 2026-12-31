"""The common zero point: excess scatter of unchanged genes (`evidence._core_excess`)."""
import numpy as np
import pandas as pd
import isocline
from isocline import evidence as ev


def test_v150_core_excess_finds_scatter_beyond_the_errors_and_nothing_else():
    rg = np.random.default_rng(1)
    n, v = 6000, np.full(6000, 0.04)
    alone, wide = rg.normal(0.0, 0.2, n), rg.normal(0.0, 0.5, n)
    assert ev._core_excess(alone[:, None], v) < 0.1 * 0.04
    assert abs(ev._core_excess(wide[:, None], v) / (0.25 - 0.04) - 1.0) < 0.15
    moved = wide.copy()
    moved[: n // 4] += 6.0  # a quarter of the genes far off on one side does not widen the core much
    assert ev._core_excess(moved[:, None], v) < 1.5 * (0.25 - 0.04)
    two = rg.normal(0.0, 0.2, (n, 2))
    assert ev._core_excess(two, v) < 0.1 * 0.04


def test_v150_core_excess_is_defined_at_every_number_of_genes_and_has_no_orientation():
    rg = np.random.default_rng(2)
    for n in (0, 1, 2, 3, 7, 8, 15, 16, 17, 40):
        for q in (1, 2, 3):
            b, v = rg.normal(0.0, 0.5, (n, q)), rg.uniform(0.01, 0.05, n)
            a = ev._core_excess(b, v)
            assert np.isfinite(a) and a >= 0.0
            s = rg.permutation(n)
            assert ev._core_excess(b[s], v[s]) == a
            assert abs(ev._core_excess(-b, v) - a) <= 1e-12
            assert abs(ev._core_excess(b / 100.0, v / 1e4) * 1e4 - a) <= 1e-9


def _drift(seed):
    """Most genes scatter around no change; a tenth, with most of the molecules and hardly any noise, move together by a little."""
    rg = np.random.default_rng(seed)
    G, D, m = 600, 12, 60
    mu, sd = np.exp(rg.uniform(4.0, 6.0, G)), np.full(G, 0.2)
    mu[:m] *= 30.0
    sd[:m] = 0.03
    eta = np.log(mu)[None] + rg.normal(0.0, 1.0, (D, G)) * sd
    eta[6:] += rg.normal(0.0, 0.15, G)
    eta[6:, :m] += 0.15
    return rg.poisson(np.exp(eta)).astype(np.float64), pd.DataFrame({"arm": pd.Categorical(["a"] * 6 + ["b"] * 6)}), m


def test_v150_few_precise_genes_do_not_set_the_zero(monkeypatch):
    error = []
    for rule in (ev._core_excess, lambda b, v: 0.0):
        monkeypatch.setattr(ev, "_core_excess", rule)
        off = []
        for seed in range(4):
            C, md, m = _drift(seed)
            off.append(abs(float(np.median(isocline.bulk(C, md, "~ arm", "arm[T.b]").table["log2fc"].to_numpy()[m:]))))
        error.append(np.mean(off))
    assert error[0] < 0.9 * error[1]


def test_v150_zero_point_holds_when_most_genes_have_one_molecule_and_changed_ones_a_thousand():
    """Unchanged genes far from the sizes assumed first: their scores there scatter more than their variances say, and must not count as excess."""
    for seed in (33, 44, 55):
        rg = np.random.default_rng(seed)
        G, D, m = 2000, 12, 400
        y = np.arange(G) < m
        mu = np.where(y, 1000.0, 1.0)[None] * np.exp(rg.normal(0.0, 0.1, (D, G)))
        mu[6:, :m] *= 4.0
        t = isocline.bulk(rg.poisson(mu).astype(np.float64), pd.DataFrame({"arm": pd.Categorical(["a"] * 6 + ["b"] * 6)}), "~ arm", "arm[T.b]").table
        called = t["padj"].to_numpy() < 0.05
        assert abs(float(np.median(t["log2fc"].to_numpy()[~y]))) < 0.25
        assert called[y].all() and (called & ~y).sum() <= 0.08 * called.sum()


def test_v150_zero_point_is_the_same_for_either_reference_level():
    rg = np.random.default_rng(5)
    C, md, _ = _drift(11)
    sparse = rg.poisson(np.minimum(C / 400.0, 3.0)).astype(np.float64)  # many ties
    for X in (C, sparse):
        a = isocline.bulk(X, md, "~ arm", "arm[T.b]").table
        md2 = pd.DataFrame({"arm": pd.Categorical(md["arm"].astype(str), ["b", "a"])})
        b = isocline.bulk(X, md2, "~ arm", "arm[T.a]").table
        assert float(np.max(np.abs(a["pval"].to_numpy() - b["pval"].to_numpy()))) < 1e-9
