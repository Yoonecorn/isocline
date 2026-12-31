"""States fitted side by side, and memory given back between steps: same numbers, threads as asked, nothing of the caller's changed."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import anndata as ad
import isocline
from isocline import _backends


def _cohort(seed=3, N=4800, G=150, D=16, K=6):
    rg = np.random.default_rng(seed)
    don, ct = np.repeat(np.arange(D), N // D), rg.integers(0, K, N)
    rate = rg.lognormal(0.0, 0.8, G)[None] * np.exp(rg.normal(0.0, 0.25, (D, G)))[don] * np.exp(rg.normal(0.0, 0.3, (K, G)))[ct]
    rate[(don >= D // 2) & (ct < 3), :20] *= 2.5
    X = sp.csr_matrix(rg.poisson(rate * rg.lognormal(0.0, 0.3, (N, 1))).astype(np.float32))
    obs = pd.DataFrame({"donor": [f"D{i}" for i in don], "arm": pd.Categorical(np.where(don < D // 2, "ctrl", "case"), ["ctrl", "case"]),
                        "ct": [f"C{c}" for c in ct], "batch": [f"B{i % 4}" for i in don], "x": rg.normal(size=D)[don]})
    return ad.AnnData(X=X, obs=obs)


def _numbers(r):
    out = [r.table.select_dtypes("number").to_numpy(dtype=np.float64)]
    out += [np.asarray(getattr(r, k), dtype=np.float64) for k in ("stratum_log2fc", "stratum_se", "stratum_pval", "stratum_lfsr")]
    return out + [r.to_long_df().select_dtypes("number").to_numpy(dtype=np.float64)]


def _same(a, b):
    for x, y in zip(_numbers(a), _numbers(b)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("formula", ["~ arm", "~ arm + x", "~ arm + batch"])
def test_v150_side_by_side_equals_one_after_the_other(formula):
    a = _cohort()
    one = isocline.de(a, "donor", formula, "arm[T.case]", strata_key="ct", backend="cpp", n_threads=1)
    for n in (4, 16):
        _same(one, isocline.de(a, "donor", formula, "arm[T.case]", strata_key="ct", backend="cpp", n_threads=n))


def test_v150_results_survive_the_release_of_buffers(tmp_path):
    a = _cohort()
    X, obs = a.X.copy(), a.obs.copy()
    r = isocline.de(a, "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    before = _numbers(r)
    isocline.de(_cohort(seed=9), "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")  # reuses what the first call gave back
    for x, y in zip(before, _numbers(r)):
        np.testing.assert_array_equal(x, y)
    assert (a.X != X).nnz == 0
    pd.testing.assert_frame_equal(a.obs, obs)
    out = r.to_anndata(a, inplace=False)
    out.write_h5ad(tmp_path / "r.h5ad")
    assert ad.read_h5ad(tmp_path / "r.h5ad").shape == a.shape


def test_v150_calls_from_several_threads_at_once_agree():
    data = [_cohort(seed=s, N=2400) for s in (3, 4, 5)]
    run = lambda a: isocline.de(a, "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp", n_threads=4)
    alone = [run(a) for a in data]
    with ThreadPoolExecutor(3) as ex:
        for a, b in zip(alone * 2, ex.map(run, data * 2)):
            _same(a, b)


def test_v150_side_by_side_fits_change_no_process_wide_thread_count():
    """Overlapping calls used to be able to restore each other's reduced count last, and leave it."""
    lib = _backends._load_cpp_lib()
    if lib is None:
        pytest.skip("needs the native library")
    before, data = lib.pql_workers_c(), [_cohort(seed=s, N=1600) for s in (3, 4, 5)]
    seen = []
    with ThreadPoolExecutor(3) as ex:
        jobs = [ex.submit(isocline.de, a, "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp") for a in data * 2]
        while not all(j.done() for j in jobs):
            seen.append(lib.pql_workers_c())
            time.sleep(0.001)
        [j.result() for j in jobs]
    assert set(seen) | {lib.pql_workers_c()} == {before}


def test_v150_abundance_columns_match_the_plain_formulas_with_stored_zeros_and_repeated_entries():
    a = _cohort(N=1600)
    clean = a.X.tocsr()
    coo = clean.tocoo()
    row = np.r_[coo.row, coo.row[:500], np.arange(300)]
    col = np.r_[coo.col, coo.col[:500], np.arange(300) % clean.shape[1]]
    val = np.r_[coo.data, np.ones(500, dtype=np.float32), np.zeros(300, dtype=np.float32)]
    order = np.argsort(row, kind="stable")
    odd = sp.csr_matrix((val[order], col[order], np.r_[0, np.cumsum(np.bincount(row, minlength=clean.shape[0]))]), shape=clean.shape)
    kept = [x.copy() for x in (odd.data, odd.indices, odd.indptr)]
    b = ad.AnnData(X=odd, obs=a.obs.copy())
    t = isocline.de(b, "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp").table
    for x, y in zip(kept, (odd.data, odd.indices, odd.indptr)):
        np.testing.assert_array_equal(x, y)
    Y = odd.toarray().astype(np.float64)
    C = np.stack([Y[(a.obs["donor"] == d).to_numpy()].sum(axis=0) for d in a.obs["donor"].unique()])
    size = C.sum(axis=1)
    np.testing.assert_array_equal(t["pct_expressed"].to_numpy(), np.mean(Y > 0.0, axis=0))
    np.testing.assert_array_equal(t["n_donors_detected"].to_numpy(), np.sum(C > 0.0, axis=0))
    np.testing.assert_allclose(t["baseMean"].to_numpy(), np.mean(C / (size / size.mean())[:, None], axis=0), rtol=1e-12)
    np.testing.assert_allclose(t["AveExpr"].to_numpy(), np.mean(np.log2(C * (1e6 / size)[:, None] + 0.5), axis=0), rtol=1e-12)


def test_v150_states_read_from_disk_in_blocks_are_added_up_once(tmp_path, monkeypatch):
    """Many small states are added up in one pass over the file; releasing one must not throw away the others."""
    from isocline import math_core
    a = _cohort(N=3200, G=60, K=12)
    a.write_h5ad(tmp_path / "c.h5ad")
    b = ad.read_h5ad(tmp_path / "c.h5ad", backed="r")
    counted = []
    call = math_core._Squares.__call__

    def watched(self, k):
        if self.held is None or not self.first <= k < self.first + len(self.held[0]):
            counted.append(k)
        return call(self, k)

    monkeypatch.setattr(math_core._Squares, "__call__", watched)
    isocline.de(b, "donor", "~ arm", "arm[T.case]", strata_key="ct", backend="cpp")
    b.file.close()
    assert len(counted) <= 3


def test_v150_thread_count_holds_with_single_cells_behind_the_sums():
    lib = _backends._load_cpp_lib()
    if lib is None or not lib.law_has_openmp_c() or not Path("/proc/self/status").exists():
        pytest.skip("needs OpenMP and /proc")
    probe = r"""
import sys, threading, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from test_v150_side_by_side import _cohort
import isocline
a, peak, stop = _cohort(N=9600, G=400), [0], threading.Event()
def watch():
    while not stop.is_set():
        peak[0] = max(peak[0], int(next(l for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("Threads:")).split()[1]))
        time.sleep(0.002)
t = threading.Thread(target=watch, daemon=True); t.start()
isocline.de(a, "donor", "~ arm + x", "arm[T.case]", strata_key="ct", backend="cpp", n_threads=4)
stop.set(); t.join(); print("PEAK", peak[0])
"""
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([str(Path(isocline.__file__).parents[1]), env.get("PYTHONPATH", "")]))
    out = subprocess.check_output([sys.executable, "-c", probe, str(Path(__file__).parent)], env=env, text=True)
    assert int(out.split("PEAK")[-1]) <= 12
