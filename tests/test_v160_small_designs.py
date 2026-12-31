"""How far moderated statistics are trusted in small designs (`evidence._averaging`): by how many samples carry the contrast, with no residual-df switch."""
import numpy as np
import pandas as pd
from scipy import stats
import isocline
from isocline import evidence as ev


def _two(a, b):
    return np.column_stack([np.ones(a + b), np.r_[np.zeros(a), np.ones(b)]])


def test_v160_averaging_is_one_minus_one_over_d_for_equal_samples():
    for n in (2, 3, 5, 12):
        assert abs(ev._averaging(_two(n, n), 1) - (1.0 - 0.5 / n)) < 1e-12
    pairs = np.column_stack([np.eye(4)[np.arange(8) // 2], np.tile([0.0, 1.0], 4)])
    assert abs(ev._averaging(pairs, 1) - 7.0 / 8.0) < 1e-12
    three = np.eye(3)[np.arange(12) % 3]
    three = np.column_stack([np.ones(12), three[:, 1:]])
    assert abs(ev._averaging(three, 2) - 5.0 / 6.0) < 1e-12  # two contrasts, twelve samples alike: leverage 2 / 12


def test_v160_averaging_vanishes_as_one_sample_carries_the_contrast():
    w = [ev._averaging(_two(1, n), 1) for n in (2, 6, 50, 5000)]
    assert np.all(np.diff(w) < 0.0) and w[-1] < 1e-3
    assert ev._averaging(_two(3, 4), 1) < ev._averaging(_two(4, 4), 1)


def test_v160_averaging_ignores_units_and_order():
    rg = np.random.default_rng(3)
    X = np.column_stack([np.ones(9), rg.normal(size=9), rg.normal(size=9)])
    want = ev._averaging(X, 1)
    assert abs(ev._averaging(X[rg.permutation(9)] * np.array([1.0, 100.0, 1e-3]), 1) - want) < 1e-9
    assert abs(ev._averaging(np.column_stack([X[:, 0], X[:, 1] + 5.0, X[:, 2] - 2.0 * X[:, 1]]), 1) - want) < 1e-9


def _seven_heavy(seed, G=3000):
    rg = np.random.default_rng(31000 + seed)
    mu, lib = np.exp(rg.uniform(2.5, 7.0, G)), np.exp(rg.normal(0.0, 0.3, 7))
    rg.chisquare(4, G)
    e = rg.standard_t(2, (7, G)) * 0.2
    return rg.poisson(np.exp(np.clip(np.log(mu)[None] + np.log(lib)[:, None] + e, -10, 14))).astype(float)


def one_against_six(seeds=range(24)):
    m = pd.DataFrame({"g": pd.Categorical(["a"] + ["b"] * 6, ["a", "b"])})
    return [int((isocline.bulk(_seven_heavy(s), m, "~ g", "g[T.b]", backend="cpp").table["padj"] < 0.05).sum()) for s in seeds]


def test_v160_one_sample_against_six_with_heavy_tails_makes_no_calls():
    assert one_against_six() == [0] * 24


def pairs_rank_agreement(pairs=4, G=3000, seed=0):
    """Four pairs: do p-values order changed genes as effect over error does?"""
    rg = np.random.default_rng(seed)
    D, m = 2 * pairs, 1000
    g = np.tile([0, 1], pairs)
    e = rg.normal(size=(D, G)) * 0.15 * np.sqrt(6.0 / rg.chisquare(6, G)) + np.repeat(rg.normal(0.0, 0.3, (pairs, G)), 2, axis=0)
    e[:, :m] += g[:, None] * rg.uniform(0.3, 3.0, m) * rg.choice([-1.0, 1.0], m)
    Y = rg.poisson(np.exp(rg.uniform(5.0, 8.0, G)) * np.exp(e)).astype(float)
    md = pd.DataFrame({"g": pd.Categorical(np.where(g == 1, "b", "a"), ["a", "b"]), "r": [f"r{i // 2}" for i in range(D)]})
    t = isocline.bulk(Y, md, "~ g + r", "g[T.b]", backend="cpp").table
    z, p = (t["log2fc"].abs() / t["se"]).to_numpy()[:m], t["pval"].to_numpy()[:m]
    return float(stats.spearmanr(z, -np.log(p))[0])


def test_v160_four_pairs_order_genes_by_effect_over_error():
    assert min(pairs_rank_agreement(seed=s) for s in range(4)) > 0.991
