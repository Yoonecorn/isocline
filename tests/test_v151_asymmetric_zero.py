"""Many genes that all change in the same direction must not carry the common zero with them."""
import numpy as np
import pandas as pd
import pytest
import isocline


def _one_way(seed, n, share, G=10000):
    """Median count 25, genes of very unequal precision (counts log-normal with sd 2, dispersion falling with the mean); a share of the genes goes up 2.7-fold."""
    rg = np.random.default_rng(seed * 100 + n)
    mu = np.exp(rg.normal(3.2, 2.0, G))
    case, up = np.arange(2 * n) >= n, np.zeros(G, dtype=bool)
    up[rg.choice(G, int(share * G), replace=False)] = True
    disp = (0.05 + 3.0 / np.maximum(mu, 1.0)) * rg.gamma(4.0, 0.25, G)
    M = np.exp(np.log(mu) + np.outer(case, up)) * np.exp(rg.normal(0.0, 0.3, 2 * n))[:, None]
    return rg.poisson(M * rg.gamma(1.0 / disp, disp, M.shape)).astype(np.float64), pd.DataFrame({"arm": pd.Categorical(np.where(case, "b", "a"))}), up


@pytest.mark.parametrize("share,n,most_false,most_shift", [(0.10, 6, 0.055, 0.05), (0.25, 3, 0.055, 0.28), (0.25, 6, 0.055, 0.12), (0.40, 6, 0.055, 0.26), (0.40, 12, 0.055, 0.09)])
def test_v151_genes_changing_one_way_do_not_move_the_zero(share, n, most_false, most_shift):
    true = false = 0
    shift = []
    for seed in range(3):
        C, md, up = _one_way(seed, n, share)
        t = isocline.bulk(C, md, "~ arm", "arm[T.b]").table
        called = t["padj"].to_numpy() <= 0.05
        true, false = true + int((called & up).sum()), false + int((called & ~up).sum())
        shift.append(float(np.nanmedian(t["log2fc"].to_numpy()[~up & (C.mean(axis=0) > 20.0)])))
    assert abs(np.mean(shift)) < most_shift
    assert true > 0 and false <= most_false * (true + false)
