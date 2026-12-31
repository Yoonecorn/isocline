"""Tests for Benjamini-Heller (2008) signed Fisher r=2/k partial conjunction in meta_de."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import stats
import isocline


def _mk(b, se, p):
    return SimpleNamespace(
        table=pd.DataFrame({
            "gene": [f"G{i}" for i in range(len(b))],
            "log2fc": b,
            "se": se,
            "pval": p,
            "padj": p,
        })
    )


def test_v150_meta_two_studies_k2_exact_identity_and_opposite_sign_zero():
    rg = np.random.default_rng(2026)
    G = 400
    b1, b2 = rg.normal(0, 1.5, G), rg.normal(0, 1.5, G)
    se1, se2 = rg.uniform(0.2, 0.6, G), rg.uniform(0.2, 0.6, G)
    p1 = 2.0 * stats.norm.sf(np.abs(b1 / se1))
    p2 = 2.0 * stats.norm.sf(np.abs(b2 / se2))
    res = isocline.meta_de([_mk(b1, se1, p1), _mk(b2, se2, p2)])
    pp1 = np.where(b1 > 0, 0.5 * p1, 1.0 - 0.5 * p1)
    pp2 = np.where(b2 > 0, 0.5 * p2, 1.0 - 0.5 * p2)
    pn1 = np.where(b1 < 0, 0.5 * p1, 1.0 - 0.5 * p1)
    pn2 = np.where(b2 < 0, 0.5 * p2, 1.0 - 0.5 * p2)
    ref = np.minimum(1.0, 2.0 * np.minimum(np.maximum(pp1, pp2), np.maximum(pn1, pn2)))
    tab = res.table.set_index("gene").loc[[f"G{i}" for i in range(G)]]
    assert np.max(np.abs(tab["pval_two_studies"].to_numpy() - ref)) < 1e-12
    # Pure 2-study opposite-sign spikes: strictly 0 / 150!
    se = np.full(150, 0.25)
    o1, o2 = np.full(150, 2.0), np.full(150, -2.0)
    ro = isocline.meta_de([_mk(o1, se, 2.0 * stats.norm.sf(np.abs(o1 / se))), _mk(o2, se, 2.0 * stats.norm.sf(np.abs(o2 / se)))]).table
    assert int((ro["padj_two_studies"] < 0.05).sum()) == 0


def test_v150_meta_four_studies_replication_vs_opposite_and_single_spike():
    rg = np.random.default_rng(2026)
    G = 2000
    studies = []
    for s in range(4):
        se = np.full(G, 0.25)
        mu = np.zeros(G)
        mu[:200] = 0.85
        mu[200:350] = 1.5 if s == 0 else (-1.5 if s == 1 else 0.0)
        if s == 0:
            mu[350:500] = 2.0
        b = rg.normal(mu, se)
        p = 2.0 * stats.norm.sf(np.abs(b / se))
        studies.append(_mk(b, se, p))
    tab = isocline.meta_de(studies).table.set_index("gene").loc[[f"G{i}" for i in range(G)]]
    sig = tab["padj_two_studies"].to_numpy() < 0.05
    tp = int(sig[:200].sum())
    fp = int(sig[200:].sum())
    assert tp >= 186
    assert fp / max(tp + fp, 1) < 0.05
    assert int(sig[200:350].sum()) <= 3
    assert int(sig[350:500].sum()) <= 3


def test_v150_meta_four_studies_single_study_spike_null_calibrated():
    fps = []
    for seed in range(20):
        rg = np.random.default_rng(700 + seed)
        studies = []
        for s in range(4):
            b = rg.normal(0, 0.25, 1000)
            if s == 0:
                b[:200] += 2.5
            p = 2.0 * stats.norm.sf(np.abs(b / 0.25))
            studies.append(_mk(b, np.full(1000, 0.25), p))
        tab = isocline.meta_de(studies).table
        fps.append(int((tab["padj_two_studies"] < 0.05).sum()))
    assert sum(1 for x in fps if x > 0) <= 2
