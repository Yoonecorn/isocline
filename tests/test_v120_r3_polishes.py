"""Tests for v1.2.0 numerical edge cases and SIMD parity."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import isocline
import isocline.evidence as ev


def test_v120_per_donor_begin_m_lt_3_cpp_numpy_exact_parity():
    """law_per_donor_scan_c returns NaN for m < 3, keeping exact C++/NumPy parity in copies_per_molecule."""
    import ctypes
    lib = ev._lib("cpp")
    assert lib is not None
    D, G = 4, 20
    C = np.zeros((1, D, G), dtype=np.float64)
    C[0, :, :2] = 5.0  # only 2 active genes -> m < 3 -> must return NaN!
    L = np.full((1, D), 100.0)
    n = np.full((1, D), 10.0)
    S2 = (L / n) ** 2 * n * 1.1
    S3 = (L / n) ** 3 * n * 1.2
    y2 = C[0] * C[0] / 5.0 + C[0] * 1.5
    yl = C[0] * 10.0
    st = {"C": C, "L": L, "S2": S2, "S3": S3, "S4": (L / n) ** 4 * n * 1.3, "full": n, "frac_non_int": 0.5, "squares": lambda k: (y2, yl)}
    counts, Z = ev.Counts(C[0], list(range(D))), ev._cells(st, 0, list(range(D)))
    out_k = np.zeros(D, dtype=np.float64)
    lib.law_per_donor_scan_c(*counts.shape, counts.source.ctypes.data_as(ctypes.c_void_p), counts.source.itemsize,
                             ev._ptr(counts.rows), ev._ptr(y2), ev._ptr(yl), ev._ptr(Z), ev._ptr(out_k))
    assert np.all(np.isnan(out_k)), f"Expected all NaN for m<3, got {out_k}"
    c_cpp = ev.copies_per_molecule(dict(st), 0, lib=lib)
    c_npy = ev.copies_per_molecule(dict(st), 0, lib=None)
    np.testing.assert_array_equal(c_cpp, c_npy)

def test_v120_multistate_small_df_extreme_biomarker_cpp_numpy_parity():
    """Polish (c): _inv_tail_at in evidence.py cal_t ensures backend='numpy' matches C++ on K>=2 small-df extreme biomarkers."""
    rg = np.random.default_rng(17)
    D, K, G = 10, 2, 120
    n_cell = 6
    rows, d_id, s_id, cond = [], [], [], []
    base = np.exp(rg.normal(1.5, 0.5, G))
    for k in range(K):
        for d in range(D):
            arm = "dis" if d >= 7 else "ctrl"
            sd = np.where(np.arange(G) < 40, 0.85 if arm == "dis" else 0.10, 0.15)
            mu = base * np.exp(rg.normal(0.0, sd))
            if arm == "dis":
                mu[:3] *= 64.0  # extreme biomarker in small-df regime
            for _ in range(n_cell):
                rows.append(rg.poisson(mu))
                d_id.append(f"d{d}"); s_id.append(f"s{k}"); cond.append(arm)
    adata = ad.AnnData(
        X=sp.csr_matrix(np.vstack(rows).astype(np.float32)),
        obs=pd.DataFrame({"d": d_id, "s": s_id, "c": pd.Categorical(cond, ["ctrl", "dis"])}, index=[f"c{i}" for i in range(len(rows))]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(G)]),
    )
    tc = isocline.de(adata, "d", "~ c", "c[T.dis]", strata_key="s", backend="cpp").table
    tn = isocline.de(adata, "d", "~ c", "c[T.dis]", strata_key="s", backend="numpy").table
    lp_c = np.log10(np.clip(tc["pval"].values, 1e-300, 1.0))
    lp_n = np.log10(np.clip(tn["pval"].values, 1e-300, 1.0))
    assert float(np.nanmax(np.abs(lp_c - lp_n))) < 1e-5
    assert float(tc["pval"].values[:3].max()) < 1e-6


def test_v120_p7_p8_hold_simd_exact_numpy_parity():
    """Hold<7> and Hold<8> register-resident SIMD unrolling match backend='numpy' to floating-point precision."""
    rg = np.random.default_rng(23)
    for p_cov in (5, 6):  # total p = 7 (1 + 1 + 5) and p = 8 (1 + 1 + 6)
        D, G = 28, 120
        C = rg.poisson(80.0 * np.exp(rg.normal(0.0, 0.25, (D, G)))).astype(float)
        C[14:, :15] *= 2.5
        meta = pd.DataFrame({"c": pd.Categorical(["ctrl"] * 14 + ["dis"] * 14, ["ctrl", "dis"])})
        for j in range(p_cov):
            meta[f"z{j}"] = rg.normal(0, 1, D)
        form = "~ c + " + " + ".join(f"z{j}" for j in range(p_cov))
        tc = isocline.bulk(C, meta, form, "c[T.dis]", backend="cpp").table
        tn = isocline.bulk(C, meta, form, "c[T.dis]", backend="numpy").table
        assert float(np.nanmax(np.abs(tc["log2fc"].values - tn["log2fc"].values))) < 1e-4
        assert float(np.nanmax(np.abs(tc["pval"].values - tn["pval"].values))) < 1e-4


def test_v130_q32_contrast_no_shift_ub():
    """Guard dc >= 32 in _core_cpp.cpp (std::ldexp(0.5 / n, -2 * dc) avoids 1ULL << 64 UB)."""
    rg = np.random.default_rng(13032)
    q = 32
    D = 66
    G = 40
    grp = np.repeat(np.arange(q + 1), 2)[:D]
    meta = pd.DataFrame({"g": pd.Categorical([f"L{i}" for i in grp], [f"L{i}" for i in range(q + 1)])})
    Y = rg.poisson(80.0 * np.exp(rg.normal(0.0, 0.2, (D, G)))).astype(float)
    Y[grp < 10, :5] *= 4.0
    terms = [f"g[T.L{i}]" for i in range(1, q + 1)]
    res = isocline.bulk(Y, meta, "~ g", terms, backend="cpp").table
    assert np.all(np.isfinite(res["pval"].values))
    assert float(res["pval"].values[:5].max()) < 0.05
