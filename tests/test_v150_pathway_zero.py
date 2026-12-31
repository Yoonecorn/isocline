"""The variance of the common zero point in `evidence._mad_pathway_vzero`: size, monotonicity, small panels and backend parity."""
import tracemalloc
import numpy as np
import pandas as pd
import pytest
import isocline
from isocline import evidence as ev


def _inputs(G, D=12, spread=0.5, v=0.01, shared=0.0, seed=0):
    rg = np.random.default_rng(seed)
    X = np.column_stack([np.ones(D), np.r_[-np.ones(D // 2), np.ones(D - D // 2)] * 0.5])
    z = rg.normal(size=(G, D)) * np.sqrt(1.0 - shared) + rg.normal(size=D)[None] * np.sqrt(shared)
    residual = np.clip(np.rint(16.0 * z), -127, 127).astype(np.int8)
    q = (np.arange(G) + 0.5) / G
    b = spread * (2.0 * q[rg.permutation(G)] - 1.0)
    return dict(residual=residual, order=np.arange(G), unit_in=np.arange(D), X_design=X, cluster_in=None,
                post_w=np.ones((G, 1)), b=b[:, None], v_cal=np.full((G, 1), v), c0=4.0 / D)


def test_v150_pathway_zero_only_when_effects_spread_beyond_their_error():
    assert ev._mad_pathway_vzero(**_inputs(400, spread=0.05)) == 0.0
    wide, wider = (ev._mad_pathway_vzero(**_inputs(400, spread=s)) for s in (0.5, 1.0))
    assert 0.0 < wide < wider


def test_v150_pathway_zero_grows_as_genes_move_together():
    alone, together = (ev._mad_pathway_vzero(**_inputs(400, D=24, shared=s)) for s in (0.0, 0.8))
    assert together > 1.5 * alone > 0.0


def test_v150_pathway_zero_has_no_panel_size_threshold():
    """Small gene panels follow the same law as large ones: the variance of a common zero falls as one over the number of genes, with no size at which it switches on."""
    size = np.arange(12, 72)
    vz = np.array([ev._mad_pathway_vzero(**_inputs(G, spread=1.0)) for G in size])
    assert np.all(vz > 0.0)
    assert (vz * size).max() / (vz * size).min() < 3.0


def test_v150_pathway_zero_does_not_depend_on_gene_order_or_covariate_unit():
    a = _inputs(300)
    ref = ev._mad_pathway_vzero(**a)
    s = np.random.default_rng(1).permutation(300)
    moved = dict(a, order=a["order"][s], b=a["b"][s])
    assert ev._mad_pathway_vzero(**moved) == ref
    unit = 1000.0
    X = a["X_design"].copy()
    X[:, 1] *= unit
    scaled = ev._mad_pathway_vzero(**dict(a, X_design=X, b=a["b"] / unit, v_cal=a["v_cal"] / unit ** 2, c0=a["c0"] / unit ** 2))
    assert abs(scaled * unit ** 2 / ref - 1.0) < 1e-6


def test_v150_pathway_zero_memory_does_not_grow_with_genes_times_donors():
    """No dense genes x donors copy of the residuals: working memory stays well below one."""
    G, D = 20000, 64
    a = _inputs(G, D=D)
    tracemalloc.start()
    try:
        assert ev._mad_pathway_vzero(**a) > 0.0
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.5 * 8 * G * D


def test_v150_pathway_zero_active_end_to_end_with_backend_parity(monkeypatch):
    rg = np.random.default_rng(1501)
    D, G = 12, 300
    arm = pd.Categorical(["ctrl"] * 6 + ["case"] * 6, ["ctrl", "case"])
    eta = np.log(rg.uniform(200.0, 3000.0, G))[None] + rg.normal(0.0, 0.05, (D, G))
    eta[6:] += rg.normal(0.0, 0.4, G)
    C = rg.poisson(np.exp(eta)).astype(np.float64)
    seen, rule = [], ev._mad_pathway_vzero
    monkeypatch.setattr(ev, "_mad_pathway_vzero", lambda *a, **k: seen.append(rule(*a, **k)) or seen[-1])
    p = [isocline.bulk(C, pd.DataFrame({"arm": arm}), "~ arm", "arm[T.case]", backend=b).table["pval"].to_numpy() for b in ("cpp", "numpy")]
    assert len(seen) >= 2 and min(seen) > 0.0
    assert float(np.max(np.abs(p[0] - p[1]))) < 1e-6


def _module_panel(G=900, D=12, seed=5):
    rg = np.random.default_rng(seed)
    case = np.arange(D) >= D // 2
    shift = np.where(np.arange(G) < G // 6, np.where(np.arange(G) % 2, 0.7, -0.7), 0.0)
    noise = rg.normal(0.0, 0.35, (D, 5))[:, rg.integers(0, 5, G)] * 0.6 + rg.normal(0.0, 0.12, (D, G))
    Y = rg.poisson(np.exp(rg.uniform(4.5, 7.5, G)) * np.exp(noise + case[:, None] * shift)).astype(float)
    return Y, pd.DataFrame({"g": pd.Categorical(np.where(case, "b", "a"), ["a", "b"])})


@pytest.mark.parametrize("backend", ["cpp", "numpy"])
def test_v150_a_fold_change_threshold_starts_where_the_plain_test_is(backend, monkeypatch):
    """The uncertainty of the zero and the moderated test hold at every threshold: next to 0 nothing jumps, and a higher threshold never gives more calls."""
    Y, m = _module_panel()
    seen, keep = [], ev._mad_pathway_vzero
    monkeypatch.setattr(ev, "_mad_pathway_vzero", lambda *a, **k: seen.append(keep(*a, **k)) or seen[-1])
    t = [isocline.bulk(Y, m, "~ g", "g[T.b]", backend=backend, lfc_threshold=d).table for d in (0.0, 1e-12, 0.01, 0.3)]
    assert len(seen) == 4 and min(seen) > 0.0 and max(seen) == min(seen)
    lp = [np.log(x["pval"].to_numpy()) for x in t]
    assert np.max(np.abs(lp[1] - lp[0])) < 1e-6
    assert np.max(np.abs(lp[2] - lp[0])) < 0.5
    calls = [int((x["padj"] < 0.05).sum()) for x in t]
    assert calls[0] == calls[1] >= calls[2] >= calls[3] > 0
