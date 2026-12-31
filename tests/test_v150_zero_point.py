"""The common zero point in hard but balanced designs."""
import numpy as np
import pandas as pd
import isocline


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


def test_v150_zero_point_holds_when_most_genes_have_one_molecule_and_changed_ones_a_thousand():
    """Unchanged genes far from the sizes assumed first: their scores there scatter more than their variances say, and must not move the zero."""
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
