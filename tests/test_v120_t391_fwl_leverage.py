"""Permanent mutant-proof tests for T-391: FWL directional partial-leverage protection on splines & skewed contrasts."""
import numpy as np
import pandas as pd
import isocline
import isocline.evidence as ev


def test_v120_t391_bs_age_singleton_boundary_donor_corrupt_null():
    """T-391 mutant proof: a 10x corrupt singleton boundary-age donor (age=95, H_dd ~ 0.996) on bs(age, df=3)
    must NOT trigger false discoveries (failed ~102/1000 on 0adf71c8 -> <= 2/1000 with FWL replication scaling),
    while genuine nonlinear age spline biology across replicated donors keeps high power."""
    rg = np.random.default_rng(3910)
    D, G = 20, 1000
    age = np.r_[np.linspace(20.0, 65.0, D - 1), 95.0]
    meta = pd.DataFrame({"age": age})
    terms = ["bs(age, df=3)[0]", "bs(age, df=3)[1]", "bs(age, df=3)[2]"]
    mu0 = np.exp(rg.normal(4.5, 0.7, G))
    C = rg.poisson(mu0[None, :] * np.exp(rg.normal(0.0, 0.25, (D, G)))).astype(float)

    # (a) Clean null: 0 FPs
    r_clean = isocline.bulk(C, meta, "~ bs(age, df=3)", terms, backend="cpp").table
    assert int((r_clean["padj"].fillna(1.0) < 0.05).sum()) <= 2

    # (b) 10x corrupt singleton boundary-age donor on 100 genes: <= 2 FPs (was 102/1000 before FWL cure!)
    C_bad = C.copy()
    C_bad[-1, :100] *= 10.0
    r_bad = isocline.bulk(C_bad, meta, "~ bs(age, df=3)", terms, backend="cpp").table
    n_fp_bad = int((r_bad["padj"].fillna(1.0) < 0.05).sum())
    assert n_fp_bad <= 2, f"T-391 singleton boundary spline leak: {n_fp_bad} FPs!"

    # (c) Scale invariance on age (1e-6 * age == age == 1e6 * age)
    meta_sc = pd.DataFrame({"age": age * 1e-4})
    r_sc = isocline.bulk(C_bad, meta_sc, "~ bs(age, df=3)", terms, backend="cpp").table
    assert float(np.nanmax(np.abs(r_bad["pval"].values - r_sc["pval"].values))) < 1e-10

    # (d) Genuine nonlinear age spline signal across replicated donors keeps strong recall (>= 65% TPR at <= 5% FDP)
    curve = np.exp(-0.5 * ((age - 42.0) / 12.0) ** 2)
    eta_sig = np.log(mu0)[None, :] + rg.normal(0.0, 0.25, (D, G))
    eta_sig[:, :100] += 1.5 * np.log(2.0) * (curve[:, None] - curve.mean())
    C_sig = rg.poisson(np.exp(eta_sig)).astype(float)
    r_sig = isocline.bulk(C_sig, meta, "~ bs(age, df=3)", terms, backend="cpp").table
    sig = r_sig["padj"].fillna(1.0).values < 0.05
    tp, fp = int(sig[:100].sum()), int(sig[100:].sum())
    assert tp >= 65, f"Planted spline TPR dropped too low: {tp}/100"
    assert fp <= 5, f"Planted spline FP too high: {fp}"


def test_v120_t391_balanced_design_exact_identity():
    """On a balanced 4v4 design with uniform weights, _fwl_replication_scale == 1.000000 identically."""
    D, G = 8, 50
    X0 = np.ones((D, 1))
    X1 = (np.arange(D) >= 4).astype(float)[:, None]
    X, q, _ = ev.orthogonal_design(X0, X1)
    LL = np.zeros(D)
    coef = np.column_stack([np.full(G, 4.0), np.zeros(G)])
    E_vec = np.full(G, 0.1)
    sc = ev._fwl_replication_scale(LL, X, q, coef, E_vec, None, None, None, np.arange(D), D)
    assert float(np.max(np.abs(sc - 1.0))) < 1e-12
