"""Lock T-361: appending 2,000 all-zero genes must cause 0.0 drift on expressed genes in bulk() and de()."""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import isocline


def test_v120_t361_bulk_plus_2000_all_zero_genes_exact_invariance():
    rg = np.random.default_rng(361)
    D, G = 12, 600
    Y = rg.poisson(120.0 * np.exp(rg.normal(0.0, 0.25, (D, G)))).astype(float)
    Y[6:, :60] = rg.poisson(240.0 * np.exp(rg.normal(0.0, 0.25, (6, 60)))).astype(float)
    meta = pd.DataFrame({"c": pd.Categorical(["ctrl"] * 6 + ["trt"] * 6, ["ctrl", "trt"])})
    t_a = isocline.bulk(pd.DataFrame(Y, columns=[f"g{j}" for j in range(G)]), meta, "~ c", "c[T.trt]", backend="cpp").table.set_index("gene")
    Yz = np.hstack([Y, np.zeros((D, 2000), dtype=float)])
    t_b = isocline.bulk(pd.DataFrame(Yz, columns=[f"g{j}" for j in range(G + 2000)]), meta, "~ c", "c[T.trt]", backend="cpp").table.set_index("gene").loc[t_a.index]
    for col in ("log2fc", "se", "pval"):
        assert float(np.nanmax(np.abs(t_a[col].values - t_b[col].values))) == 0.0, f"bulk {col} drifted!"


def test_v120_t361_sc_de_plus_2000_all_zero_genes_exact_invariance():
    rg = np.random.default_rng(362)
    D, nc, G = 10, 40, 200
    N = D * nc
    don = np.repeat(np.arange(D), nc)
    mu = np.exp(rg.normal(-0.5, 0.8, G))[None, :] * np.exp(rg.normal(0.0, 0.2, (N, 1)))
    mu[don >= 5, :20] *= 3.0
    Y = rg.poisson(mu).astype(np.float32)
    obs = pd.DataFrame({"d": [f"D{i}" for i in don], "g": pd.Categorical(["a" if i < 5 else "b" for i in don], ["a", "b"]), "ct": "S0"}, index=[f"c{i}" for i in range(N)])
    a1 = ad.AnnData(X=sp.csr_matrix(Y), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(G)]))
    a2 = ad.AnnData(X=sp.hstack([sp.csr_matrix(Y), sp.csr_matrix((N, 2000), dtype=np.float32)], format="csr"), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(G + 2000)]))
    t1 = isocline.de(a1, "d", "~ g", "g[T.b]", strata_key="ct", backend="cpp").table.set_index("gene")
    t2 = isocline.de(a2, "d", "~ g", "g[T.b]", strata_key="ct", backend="cpp").table.set_index("gene").loc[t1.index]
    for col in ("log2fc", "se", "pval", "pval_disp"):
        ok = np.isfinite(t1[col].values)
        assert float(np.max(np.abs(t1[col].values[ok] - t2[col].values[ok]))) == 0.0, f"de {col} drifted!"


def test_v120_zero_covariate_invariance():
    """T-383: appending 50 all-zero nuisance columns to X0 changes orthogonal_design + fit_node by exact 0.0,
    and passing an identically zero covariate column in a Patsy formula raises ValueError cleanly."""
    import pandas as pd
    import pytest
    import isocline
    import isocline.evidence as ev

    rg = np.random.default_rng(7)
    D, G = 16, 400
    C = rg.poisson(120.0 * np.exp(rg.normal(0.0, 0.25, (D, G)))).astype(float)
    C[8:, :40] *= 2.0
    L = C.sum(1)
    X0 = np.column_stack([np.ones(D), rg.normal(0.0, 1.0, D)])
    X0_z = np.column_stack([X0, np.zeros((D, 50))])
    X1 = (np.arange(D) >= 8).astype(float)[:, None]
    X_a, q_a, _ = ev.orthogonal_design(X0, X1)
    X_b, q_b, _ = ev.orthogonal_design(X0_z, X1)
    na = ev.fit_node(C, np.log(L), X_a, q_a, backend="cpp")
    nb = ev.fit_node(C, np.log(L), X_b, q_b, backend="cpp")
    assert float(np.nanmax(np.abs(na["effect"] - nb["effect"]))) == 0.0
    assert float(np.nanmax(np.abs(np.sqrt(na["var"]) - np.sqrt(nb["var"])))) == 0.0
    assert float(np.nanmax(np.abs(na["p_own"] - nb["p_own"]))) == 0.0

    meta = pd.DataFrame({"c": pd.Categorical(["ctrl"] * 8 + ["case"] * 8, ["ctrl", "case"]), "z0": X0[:, 1], "zero_0": 0.0})
    with pytest.raises(ValueError, match="identically zero column"):
        isocline.bulk(C, meta, "~ c + z0 + zero_0", "c[T.case]", backend="cpp")
