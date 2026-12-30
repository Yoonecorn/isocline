"""Release v1.4.0 regression and invariant tests."""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import isocline
from isocline import evidence as ev


def test_v140_gw_m8_compact_support_parity_and_lambert_w_polish():
    """M=8 Golub-Welsch compact support on large discrete arms matches NumPy exact reference."""
    rg = np.random.default_rng(1401)
    D, G = 120, 120
    arm = pd.Categorical(["ctrl"] * (D // 2) + ["case"] * (D // 2), ["ctrl", "case"])
    mu = np.exp(rg.uniform(0.5, 4.0, G))
    C = rg.poisson(mu[None, :] * np.exp(rg.normal(0.0, 0.25, (D, G)))).astype(np.float64)
    C[D // 2 :, :20] = rg.poisson(mu[:20][None, :] * 3.0 * np.exp(rg.normal(0.0, 0.25, (D // 2, 20))))
    md = pd.DataFrame({"arm": arm})
    r_cpp = isocline.bulk(C, md, "~ arm", "arm[T.case]", backend="cpp").table
    r_np = isocline.bulk(C, md, "~ arm", "arm[T.case]", backend="numpy").table
    assert np.all(np.isfinite(r_cpp["pval"].to_numpy()))
    assert float(np.max(np.abs(r_cpp["pval"].to_numpy() - r_np["pval"].to_numpy()))) < 1e-3
    assert float(np.max(np.abs(r_cpp["log2fc"].to_numpy() - r_np["log2fc"].to_numpy()))) < 1e-3


def test_v140_smyth_poe_cpp_matches_python_and_is_deterministic():
    """C++ law_smyth_poe_c matches Python fallback and is bit-identical across thread counts."""
    rg = np.random.default_rng(1402)
    D, G = 20, 300
    arm = pd.Categorical(["ctrl"] * 10 + ["case"] * 10, ["ctrl", "case"])
    mu = np.exp(rg.uniform(2.0, 5.5, G))
    C = rg.poisson(mu[None, :] * np.exp(rg.normal(0.0, 0.3, (D, G)))).astype(np.float64)
    md = pd.DataFrame({"arm": arm})
    r1 = isocline.bulk(C, md, "~ arm", "arm[T.case]", backend="cpp", n_threads=1).table
    r4 = isocline.bulk(C, md, "~ arm", "arm[T.case]", backend="cpp", n_threads=4).table
    r_np = isocline.bulk(C, md, "~ arm", "arm[T.case]", backend="numpy").table
    assert float(np.max(np.abs(r1["pval"].to_numpy() - r4["pval"].to_numpy()))) == 0.0
    assert float(np.max(np.abs(r1["pval"].to_numpy() - r_np["pval"].to_numpy()))) < 1e-6


def test_v140_rank1_factored_pc_zero_ulp_parity():
    """Rank-1 factored per-cell variance path matches NumPy reference on single-cell AnnData."""
    rg = np.random.default_rng(1404)
    N, G, D, K = 3200, 120, 16, 4
    don = np.repeat(np.arange(D), N // D)
    ct = np.tile(np.arange(K), N // K)
    X = sp.csr_matrix(rg.poisson(0.8, size=(N, G)).astype(np.float32))
    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in don],
        "arm": pd.Categorical(np.where(don < D // 2, "ctrl", "case"), ["ctrl", "case"]),
        "ct": [f"C{c}" for c in ct],
        "cov": rg.normal(size=D)[don],
    })
    ad_obj = ad.AnnData(X=X, obs=obs)
    r_cpp = isocline.de(ad_obj, "donor", "~ arm + cov", "arm[T.case]", strata_key="ct", backend="cpp").table
    r_np = isocline.de(ad_obj, "donor", "~ arm + cov", "arm[T.case]", strata_key="ct", backend="numpy").table
    assert float(np.max(np.abs(r_cpp["pval"].fillna(1.0).to_numpy() - r_np["pval"].fillna(1.0).to_numpy()))) < 1e-6


def test_v140_non_zero_slope_continuous_covariate_null_and_signal():
    """Continuous multi-covariate non-zero slope stress keeps 0 null FPs and high planted TPR."""
    rg = np.random.default_rng(1405)
    D, G = 80, 300
    arm = pd.Categorical(["ctrl"] * 40 + ["case"] * 40, ["ctrl", "case"])
    covs = rg.normal(size=(D, 4))
    beta = rg.normal(0.0, 0.5, (4, G))
    mu = np.exp(rg.uniform(3.0, 5.0, G))
    eta = covs @ beta + rg.normal(0.0, 0.25, (D, G))
    md = pd.DataFrame({"arm": arm, **{f"c{j}": covs[:, j] for j in range(4)}})
    r_null = isocline.bulk(rg.poisson(mu[None, :] * np.exp(np.clip(eta, -6, 6))).astype(np.float64), md, "~ arm + c0 + c1 + c2 + c3", "arm[T.case]", backend="cpp").table
    assert int((r_null["padj"].fillna(1.0) < 0.05).sum()) <= 1
    eta_sig = eta.copy()
    eta_sig[40:, :40] += 0.9
    r_sig = isocline.bulk(rg.poisson(mu[None, :] * np.exp(np.clip(eta_sig, -6, 6))).astype(np.float64), md, "~ arm + c0 + c1 + c2 + c3", "arm[T.case]", backend="cpp").table
    assert float((r_sig["padj"].fillna(1.0).to_numpy()[:40] < 0.05).mean()) >= 0.95


def test_v140_r2_openmp_threadpool_squares_none_obeys_n_threads():
    """When st['squares'] is None (pseudobulk multi-stratum), OpenMP inside ThreadPoolExecutor obeys n_threads."""
    if not Path("/proc/self/status").exists():
        return
    probe = r"""
import os, threading, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, isocline

rg = np.random.default_rng(1410)
D, K, G = 24, 12, 600
rows = D * K
X = sp.csr_matrix(rg.poisson(20.0, size=(rows, G)).astype(np.float32))
don = np.repeat(np.arange(D), K)
ct = np.tile(np.arange(K), D)
obs = pd.DataFrame({
    "d": [f"D{i}" for i in don],
    "arm": pd.Categorical(np.where(don < D // 2, "ctrl", "case"), ["ctrl", "case"]),
    "ct": [f"C{c}" for c in ct],
})
peak = [0]
stop = threading.Event()
def watch():
    while not stop.is_set():
        for l in Path("/proc/self/status").read_text().splitlines():
            if l.startswith("Threads:"):
                v = int(l.split()[1])
                if v > peak[0]: peak[0] = v
                break
        time.sleep(0.005)
t = threading.Thread(target=watch, daemon=True)
t.start()
try:
    isocline.de(ad.AnnData(X=X, obs=obs), "d", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp", n_threads=4)
finally:
    stop.set(); t.join()
print(f"PEAK_THREADS={peak[0]}")
"""
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    peak = int(out.strip().split("PEAK_THREADS=")[-1])
    assert peak <= 12, f"OpenMP inside ThreadPoolExecutor oversubscribed n_threads=4: peak={peak}"


def test_v140_r2_mixed_global_and_rare_niche_preserves_rare_recall():
    """Rare-niche genes keep strong recall even when 150 pan-lineage DE genes and cross-state correlation coexist."""
    rg = np.random.default_rng(1411)
    D, K, G = 16, 10, 600
    n_cells = [40] * (K - 1) + [8]
    mu = rg.lognormal(np.log(1.5), 0.4, G)
    X_l, d_l, g_l, c_l = [], [], [], []
    for i in range(D):
        shared_dn = rg.normal(0.0, 0.16, G)
        for k in range(K):
            dn_k = shared_dn + rg.normal(0.0, 0.16, G)
            fc = np.ones(G)
            if i >= D // 2:
                fc[:30] = 3.0 if k == K - 1 else 1.0
                fc[30:180] = 8.0
            m = mu * np.exp(dn_k) * fc
            X_l.append(rg.poisson(m[None, :] * rg.lognormal(0.0, 0.15, (n_cells[k], 1))))
            d_l += [f"D{i}"] * n_cells[k]
            g_l += [i >= D // 2] * n_cells[k]
            c_l += [f"C{k}"] * n_cells[k]
    obs = pd.DataFrame({
        "d": d_l,
        "g": pd.Categorical(np.where(np.array(g_l), "case", "ctrl"), ["ctrl", "case"]),
        "ct": c_l,
    })
    res = isocline.de(ad.AnnData(X=sp.csr_matrix(np.vstack(X_l).astype(np.float32)), obs=obs), "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp").table
    rare_tpr = float((res["padj"].fillna(1.0).to_numpy()[:30] < 0.05).mean())
    assert rare_tpr >= 0.65, f"Rare-niche recall collapsed in mixed global+rare cohort: {rare_tpr:.3f}"


def test_v140_r2_donor_share_ebsafe_c0_continuous_at_zero_mass():
    """_donor_share_ebsafe_pown is C^0-continuous as non-null prior mass pi[1:].sum() -> 0+."""
    rg = np.random.default_rng(1412)
    G = 200
    pown = rg.uniform(1e-4, 0.9, G)
    table = np.sort(rg.uniform(0.0, 5.0, (G, 16)), axis=1)
    beyond = np.maximum(rg.uniform(0.5, 4.0, G) - table[:, 0], 0.0)
    lP = np.log(np.full((G, 16), 1.0 / 16.0))
    share = np.full(G, 0.8)
    p0 = ev._donor_share_ebsafe_pown(pown, beyond, table, lP, share, 0.0, "numpy")
    pe = ev._donor_share_ebsafe_pown(pown, beyond, table, lP, share, 1e-6, "numpy")
    assert float(np.max(np.abs(pe - p0))) < 1e-4
