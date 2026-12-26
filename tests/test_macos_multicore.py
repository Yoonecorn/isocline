"""Regression & correctness tests for Isocline's portable C++17 multi-threading layer.

Covers:
1. Zero external OpenMP / Homebrew library linkage on macOS (otool -L).
2. OMP_NUM_THREADS & ISOCLINE_NUM_THREADS parsing (OpenMP syntax, invalid values, dynamic env).
3. Thread-local pql_worker_init_c() capping.
4. Strict 0-ULP bitwise thread-count invariance across 1 / 2 / 4 / 8 threads
   (all v0.11.0 kernels, core QLF/Hodge/proposals/RowWindows kernels, and end-to-end de()/bulk()).
5. POSIX os.fork() safety after parallel C++ calls (pthread_atfork + PID guard + child teardown).
6. Repeated spin/sleep cycles and concurrent Python threads calling C++ simultaneously.
7. Co-import safety with numpy, scipy, scikit-learn (bundled libomp), and optional torch.
8. Zero background worker threads spawned when OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import glob
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import isocline
import isocline._backends as bk


def _repo_src_root() -> str:
    return str(pathlib.Path(isocline.__file__).resolve().parents[1])


def _run_py(code: str, env_overrides: dict[str, str | None] | None = None, timeout: int = 120):
    env = dict(os.environ)
    env["PYTHONPATH"] = _repo_src_root()
    env.pop("ISOCLINE_NUM_THREADS", None)
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _assert_bitwise_equal(a: np.ndarray, b: np.ndarray, label: str = ""):
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"{label}: dtype mismatch {a.dtype} vs {b.dtype}"
    if np.issubdtype(a.dtype, np.floating):
        na, nb = np.isnan(a), np.isnan(b)
        assert np.array_equal(na, nb), f"{label}: NaN mask mismatch"
        fin = ~na
        u_type = np.uint64 if a.dtype == np.float64 else np.uint32
        assert np.array_equal(a[fin].view(u_type), b[fin].view(u_type)), (
            f"{label}: bitwise float mismatch (max abs diff={np.max(np.abs(a[fin] - b[fin])):.3e})"
        )
    else:
        assert np.array_equal(a, b), f"{label}: exact mismatch"


def _native_lib_path() -> str | None:
    lib = bk._load_cpp_lib()
    if lib is None:
        return None
    name = getattr(lib, "_name", None)
    if name and os.path.exists(name):
        return name
    here = os.path.dirname(os.path.abspath(bk.__file__))
    for pat in ("_native*.so", "_native*.pyd", "_native*.dylib"):
        matches = sorted(glob.glob(os.path.join(here, pat)))
        if matches:
            return matches[0]
    return None


def _native_links_openmp() -> bool:
    """Return True iff the loaded native extension links an OpenMP runtime (libgomp/libomp/libiomp/vcomp)."""
    path = _native_lib_path()
    if not path:
        return False
    if sys.platform == "darwin":
        proc = subprocess.run(["otool", "-L", path], capture_output=True, text=True, check=True)
        out = proc.stdout.lower()
        return any(tok in out for tok in ("libgomp", "libomp", "libiomp"))
    if sys.platform == "win32":
        try:
            with open(path, "rb") as f:
                raw = f.read().lower()
            return any(tok in raw for tok in (b"vcomp", b"libomp", b"libiomp", b"libgomp"))
        except OSError:
            return False
    for cmd in (["ldd", path], ["readelf", "-d", path]):
        if shutil.which(cmd[0]):
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                out = proc.stdout.lower()
                return any(tok in out for tok in ("libgomp", "libomp", "libiomp"))
    return False


def test_macos_zero_external_openmp_linkage():
    """On macOS, compiled _native*.so must have zero libomp / Homebrew / @rpath linkage."""
    if sys.platform != "darwin":
        pytest.skip("macOS-specific linkage check")
    lib = bk._load_cpp_lib()
    assert lib is not None
    here = os.path.dirname(os.path.abspath(bk.__file__))
    matches = sorted(glob.glob(os.path.join(here, "_native*.so")))
    assert matches, f"Expected prebuilt _native*.so in {here}"
    proc = subprocess.run(["otool", "-L", matches[0]], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines()[1:] if ln.strip()]
    deps = [ln.split(" (", 1)[0] for ln in lines]
    for bad in ("libomp", "libiomp", "libgomp", "/opt/homebrew", "/usr/local", "@rpath"):
        assert not any(bad in d for d in deps), f"Unexpected external linkage {bad!r} in {deps}"
    assert set(deps).issubset({"/usr/lib/libc++.1.dylib", "/usr/lib/libSystem.B.dylib"}), (
        f"Unexpected macOS dylib dependencies: {deps}"
    )


def test_omp_num_threads_and_isocline_num_threads_parsing(monkeypatch):
    """pql_workers_c() must honor OMP_NUM_THREADS, ISOCLINE_NUM_THREADS (incl. nested '3,1'), and ignore invalid values."""
    ncpu = os.cpu_count() or 1
    uses_openmp = _native_links_openmp()
    probe = "import isocline._backends as bk; lib = bk._load_cpp_lib(); print(lib.pql_workers_c())"

    cases = [
        ({"OMP_NUM_THREADS": "1"}, 1),
        ({"OMP_NUM_THREADS": "2"}, min(2, ncpu)),
        ({"OMP_NUM_THREADS": "4"}, min(4, ncpu)),
        ({"OMP_NUM_THREADS": "1", "ISOCLINE_NUM_THREADS": "2"}, min(2, ncpu)),
        ({"OMP_NUM_THREADS": "4", "ISOCLINE_NUM_THREADS": "1"}, 1),
        ({"OMP_NUM_THREADS": "1", "ISOCLINE_NUM_THREADS": "3,1"}, min(3, ncpu)),
        ({"OMP_NUM_THREADS": "1", "ISOCLINE_NUM_THREADS": " 2 "}, min(2, ncpu)),
    ]
    # OpenMP 3.0+ comma-separated lists & padded whitespace in OMP_NUM_THREADS are
    # handled by our built-in parser and libgomp, whereas MSVC /openmp (OpenMP 2.0)
    # only parses plain integers for OMP_NUM_THREADS.
    if not (sys.platform == "win32" and uses_openmp):
        cases.extend([
            ({"OMP_NUM_THREADS": "3,1"}, min(3, ncpu)),
            ({"OMP_NUM_THREADS": " 2 "}, min(2, ncpu)),
        ])
    for env_ov, expected in cases:
        proc = _run_py(probe, env_ov)
        assert proc.returncode == 0, proc.stderr
        got = int(proc.stdout.strip().splitlines()[-1])
        assert got == expected, f"env={env_ov}: expected pql_workers_c()={expected}, got {got}"

    # Invalid/empty ISOCLINE_NUM_THREADS must be ignored cleanly (falling back to OMP_NUM_THREADS) on all OSes.
    expected_fb = min(2, ncpu)
    for bad_val in ("", "   ", "0", "-3", "abc", "4xyz", ",2"):
        proc = _run_py(probe, {"OMP_NUM_THREADS": "2", "ISOCLINE_NUM_THREADS": bad_val})
        assert proc.returncode == 0, f"ISOCLINE_NUM_THREADS={bad_val!r}: {proc.stderr}"
        got = int(proc.stdout.strip().splitlines()[-1])
        assert got == expected_fb, f"ISOCLINE_NUM_THREADS={bad_val!r}: expected fallback {expected_fb}, got {got}"

    # Invalid/empty OMP_NUM_THREADS must fall back cleanly to >= 1 (and == ncpu on non-OpenMP pool)
    for bad_val in ("", "   ", "0", "-3", "abc", "4xyz", ",2"):
        proc = _run_py(probe, {"OMP_NUM_THREADS": bad_val})
        assert proc.returncode == 0, f"OMP_NUM_THREADS={bad_val!r}: {proc.stderr}"
        got = int(proc.stdout.strip().splitlines()[-1])
        if not uses_openmp:
            assert got == ncpu, f"OMP_NUM_THREADS={bad_val!r}: expected fallback {ncpu}, got {got}"
        else:
            assert 1 <= got <= ncpu

    # Dynamic in-process env updates: ISOCLINE_NUM_THREADS on all builds; OMP_NUM_THREADS on non-OpenMP pool
    lib = bk._load_cpp_lib()
    assert lib is not None
    for t in (1, min(2, ncpu), min(4, ncpu), 1):
        monkeypatch.setenv("ISOCLINE_NUM_THREADS", str(t))
        assert lib.pql_workers_c() == t
    monkeypatch.delenv("ISOCLINE_NUM_THREADS", raising=False)
    if not uses_openmp:
        for t in (1, min(2, ncpu), min(4, ncpu), 1):
            monkeypatch.setenv("OMP_NUM_THREADS", str(t))
            assert lib.pql_workers_c() == t


def test_pql_worker_init_thread_local_only():
    """pql_worker_init_c() must cap pql_workers_c() to 1 ONLY on the calling thread."""
    if (os.cpu_count() or 1) < 2:
        pytest.skip("Requires >= 2 CPUs")
    code = r"""
import threading
import numpy as np
import isocline._backends as bk

lib = bk._load_cpp_lib()
assert lib is not None
main_before = lib.pql_workers_c()
assert main_before >= 2, f"expected >=2, got {main_before}"

rng = np.random.default_rng(123)
bv = rng.normal(0.0, 0.3, 512)
sv = rng.uniform(0.05, 0.4, 512)
wv = rng.uniform(0.2, 1.0, 512)
ref = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=40, backend="cpp")

res = {}
def worker():
    lib.pql_worker_init_c()
    res["worker_cap"] = lib.pql_workers_c()
    res["em"] = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=40, backend="cpp")

th = threading.Thread(target=worker)
th.start()
th.join(timeout=30)
assert not th.is_alive(), "worker hung"
assert res["worker_cap"] == 1, f"expected worker cap 1, got {res['worker_cap']}"
assert lib.pql_workers_c() == main_before, "pql_worker_init_c clobbered main thread!"
assert res["em"][0] == ref[0] and np.array_equal(res["em"][2], ref[2])
"""
    proc = _run_py(code, {"OMP_NUM_THREADS": "4"})
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_bitwise_thread_count_invariance_1_2_4_8():
    """All C++ kernels and end-to-end bulk()/de() must be 0-ULP bit-identical across 1, 2, 4, 8 threads."""
    worker_script = r"""
import ctypes, sys
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import isocline
import isocline._backends as bk

out_path = sys.argv[1]
lib = bk._load_cpp_lib()
assert lib is not None

rng = np.random.default_rng(20261226)
out = {}

# 1. v0.11.0 F/chi2 kernels
df_u = rng.uniform(0.6, 250.0, 400)
c2, fm = bk.smyth_eb_f_med(df_u, 6.5, backend="cpp")
out["c2"] = c2; out["fm"] = fm
fr = np.exp(rng.normal(0.5, 1.5, 1200))
dfv = rng.uniform(1.0, 150.0, 1200)
out["logsf"] = bk.smyth_eb_f_logsf(fr, dfv, 6.5, backend="cpp")
out["fsf"] = bk.f_sf_vec(fr, 1.0, dfv, backend="cpp")
lpe = np.log(np.linspace(0.001, 0.45, 1200))
out["bisect"] = bk.smyth_eb_robust_bisect(fr, dfv, lpe, 6.5, backend="cpp")

# 2. sym_cmr_em & ash_squarem (both M=12 < 16 cache-line check and M=24; sized > grain so multi-threaded!)
bv = rng.normal(0.04, 0.35, 20_000)
sv = rng.uniform(0.05, 0.45, 20_000)
wv = rng.uniform(0.2, 1.0, 20_000)
d_o, c_o, wg_o, p_o, l_o = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), -0.01, n_iter=60, backend="cpp")
out["cmr_scalars"] = np.array([d_o, c_o, p_o, l_o], dtype=np.float64)
out["cmr_wg"] = wg_o

L12 = np.exp(rng.normal(-2.0, 1.0, (20_000, 12)))
L24 = np.exp(rng.normal(-2.0, 1.0, (20_000, 24)))
out["ash12"] = bk.ash_squarem(L12, max_iter=80, backend="cpp")
out["ash24"] = bk.ash_squarem(L24, max_iter=80, backend="cpp")

# 3. row_medians, geff_gram_frob2, residual_u2_u4, project_weighted_residuals, pairwise_shifts_star
W = rng.uniform(0.1, 10.0, (40, 1000))
out["rmed"] = bk.row_medians(W, backend="cpp")
E = rng.normal(0.0, 1.0, (36, 1000))
E /= np.linalg.norm(E, axis=0, keepdims=True)
out["geff"] = np.array([bk.geff_gram_frob2(E, backend="cpp")], dtype=np.float64)
E_u = rng.normal(0.0, 1.0, (40, 20_000))
inv_sdp_u = rng.uniform(1.0, 1.5, 40)
u2, u4 = bk.residual_u2_u4(E_u, inv_sdp_u, None, backend="cpp")
out["u2"] = u2; out["u4"] = u4
Q_w, _ = np.linalg.qr(rng.normal(size=(36, 3)))
R_out, cn = bk.project_weighted_residuals(E, W[:36], Q_w, want_norms=True, backend="cpp")
out["proj_R"] = R_out; out["proj_cn"] = cn

Da, Gs = 36, 600
La = rng.uniform(5e3, 2e4, Da)
ka = rng.uniform(1.0, 1.4, Da)
Ca = rng.poisson(La[:, None] * np.exp(rng.normal(-8.0, 1.2, Gs))[None, :]).astype(np.float64)
phia = rng.uniform(0.05, 0.3, (Da, Gs))
ds, cs = bk.pairwise_shifts_star(Ca, La, ka, phia, None, backend="cpp")
out["star_d"] = ds; out["star_c"] = cs

# 4. proposals_search_batch (both n_dirs=1 and n_dirs=10, bimodal so directions converge)
n_p, r_p, D_p = 4096, 4, 8
F_raw = rng.normal(size=(n_p, r_p))
F_raw[: n_p // 2, 0] -= 3.0
F_raw[n_p // 2 :, 0] += 3.0
F_p, _ = np.linalg.qr(F_raw)
d_p = np.tile(np.arange(D_p, dtype=np.int64), n_p // D_p)
U1 = np.ascontiguousarray(F_p[:, :1].T)
U10 = np.vstack([F_p.T, rng.normal(size=(6, n_p)) + 2.0 * F_p[:, :1].T])
sc1, h1, sz1, lb1 = bk.proposals_search_batch_cpp(F_p, U1, d_p, D_p)
sc10, h10, sz10, lb10 = bk.proposals_search_batch_cpp(F_p, U10, d_p, D_p)
# Only converged directions (isfinite score) write labels_out; non-converged rows are unused np.empty.
lb1_masked = np.where(np.isfinite(sc1)[:, None], lb1, np.uint8(0))
lb10_masked = np.where(np.isfinite(sc10)[:, None], lb10, np.uint8(0))
assert np.isfinite(sc1).any() and np.isfinite(sc10).sum() >= 4
out["prop1_sc"] = sc1; out["prop1_h"] = h1; out["prop1_sz"] = sz1; out["prop1_lb"] = lb1_masked
out["prop10_sc"] = sc10; out["prop10_h"] = h10; out["prop10_sz"] = sz10; out["prop10_lb"] = lb10_masked

# 5. iso_reduce_counts pass 0 stress test with amp pre-seeded above 2^53
# (verifies exact uint64_t chunk reduction before single float64 add is invariant to thread count!)
N_rc, G_rc, K_rc, D_rc = 256, 64, 4, 8
X_rc = sp.random(N_rc, G_rc, density=0.3, format="csr", random_state=42)
X_rc.data = rng.integers(1, 50, size=X_rc.nnz).astype(np.uint16)
X_rc.indices = X_rc.indices.astype(np.uint16)
ptr_rc = np.ascontiguousarray(X_rc.indptr, dtype=np.int64)
cols_rc = np.ascontiguousarray(X_rc.indices, dtype=np.uint16)
vals_rc = np.ascontiguousarray(X_rc.data, dtype=np.uint16)
pages = (bk._RowPage * 1)(bk._RowPage(ptr_rc.ctypes.data, cols_rc.ctypes.data, vals_rc.ctypes.data, 2))
keys = np.arange(N_rc, dtype=np.int64) % (K_rc * D_rc)
rows_ord = np.argsort(keys, kind="stable").astype(np.int64)
beg = np.ascontiguousarray(np.r_[0, np.cumsum(np.bincount(keys, minlength=K_rc * D_rc), dtype=np.int64)], dtype=np.int64)
C_rc = np.zeros((K_rc, D_rc, G_rc), dtype=np.uint32)
# Seed amp at 2^53 + 1 so non-associative double additions would diverge across thread counts!
amp_rc = np.full(G_rc, float(2**53), dtype=np.float64)
seen_rc = np.zeros(G_rc, dtype=np.int64)
ell_rc = np.ones(N_rc, dtype=np.float64)
L_rc = np.ones((K_rc, D_rc), dtype=np.float64)
call = lib.iso_reduce_counts
call(
    *map(ctypes.c_int64, (G_rc, K_rc, D_rc, 0, N_rc, 0, 0)),
    *bk._arguments(call, (pages, beg, rows_ord, ell_rc, L_rc, None, C_rc, None, None, amp_rc, seen_rc, None, None)),
)
out["rc_C"] = C_rc; out["rc_amp"] = amp_rc; out["rc_seen"] = seen_rc

# 6. End-to-end bulk() (unpaired + paired block="patient") and de() (auto + strata_key)
D_b, G_b = 16, 400
mu_b = np.exp(rng.normal(4.0, 1.0, G_b))
lfc_b = np.zeros(G_b); lfc_b[:40] = 1.2 * np.log(2.0)
cond_b = np.array(["A"] * (D_b // 2) + ["B"] * (D_b // 2))
pat_b = np.array([f"P{i % (D_b // 2)}" for i in range(D_b)])
Y_b = rng.poisson(mu_b[None, :] * np.exp((cond_b == "B")[:, None] * lfc_b[None, :] + rng.normal(0, 0.2, (D_b, G_b)))).astype(float)
df_b = pd.DataFrame(Y_b, index=[f"S{i}" for i in range(D_b)], columns=[f"G{j}" for j in range(G_b)])
md_b = pd.DataFrame({"cond": pd.Categorical(cond_b, ["A", "B"]), "pat": pat_b}, index=df_b.index)
rb_u = isocline.bulk(df_b, md_b, "~ cond", "cond[T.B]", backend="cpp").table
rb_p = isocline.bulk(df_b, md_b, "~ cond", "cond[T.B]", block="pat", backend="cpp").table
for tag, tbl in (("bulk_u", rb_u), ("bulk_p", rb_p)):
    for col in ("log2fc", "log2fc_shrunk", "se", "stat", "pval", "padj", "lfsr"):
        out[f"{tag}_{col}"] = tbl[col].to_numpy(dtype=np.float64)

D_sc, nc_sc, G_sc = 12, 60, 400
mu_sc = np.exp(rng.normal(0.4, 0.7, G_sc))
rows_sc, dons_sc, grps_sc, cts_sc = [], [], [], []
for d in range(D_sc):
    is_case = d >= D_sc // 2
    for ct_i, ct_name in enumerate(("T0", "T1")):
        m = mu_sc.copy()
        m[ct_i * 40:(ct_i + 1) * 40] *= 6.0
        if is_case:
            m[120:160] *= 2.0
        rows_sc.append(rng.poisson(m[None, :] * np.exp(rng.normal(0, 0.12, (nc_sc // 2, G_sc)))).astype(np.float32))
        dons_sc.extend([f"D{d}"] * (nc_sc // 2))
        grps_sc.extend(["case" if is_case else "ctrl"] * (nc_sc // 2))
        cts_sc.extend([ct_name] * (nc_sc // 2))
obs_sc = pd.DataFrame({"d": dons_sc, "g": pd.Categorical(grps_sc, ["ctrl", "case"]), "ct": cts_sc})
adata = ad.AnnData(X=sp.csr_matrix(np.vstack(rows_sc)), obs=obs_sc)
r_auto = isocline.de(adata, "d", "~ g", "g[T.case]", basis="auto", backend="cpp").table
r_str = isocline.de(adata, "d", "~ g", "g[T.case]", strata_key="ct", backend="cpp").table
for tag, tbl in (("sc_auto", r_auto), ("sc_strata", r_str)):
    for col in ("log2fc", "log2fc_shrunk", "se", "stat", "pval", "padj", "lfsr", "pval_global", "pval_smooth", "pval_rare"):
        if col in tbl.columns:
            out[f"{tag}_{col}"] = tbl[col].to_numpy(dtype=np.float64)

np.savez(out_path, **out)
"""
    with tempfile.TemporaryDirectory() as td:
        script_p = os.path.join(td, "run_inv.py")
        with open(script_p, "w") as f:
            f.write(worker_script)
        results = {}
        for nt in (1, 2, 4, 8):
            npz_p = os.path.join(td, f"out_t{nt}.npz")
            env = dict(os.environ)
            env["PYTHONPATH"] = _repo_src_root()
            env.pop("ISOCLINE_NUM_THREADS", None)
            env["OMP_NUM_THREADS"] = str(nt)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["VECLIB_MAXIMUM_THREADS"] = "1"
            proc = subprocess.run(
                [sys.executable, script_p, npz_p],
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            assert proc.returncode == 0, f"nt={nt} failed:\n{proc.stdout}\n{proc.stderr}"
            with np.load(npz_p) as z:
                results[nt] = {k: z[k] for k in z.files}

        ref = results[1]
        for nt in (2, 4, 8):
            cand = results[nt]
            assert set(ref.keys()) == set(cand.keys())
            for k in sorted(ref.keys()):
                _assert_bitwise_equal(ref[k], cand[k], label=f"t1 vs t{nt} [{k}]")


def test_posix_fork_safety_after_parallel_calls():
    """os.fork() after parallel C++ calls must never hang or corrupt state in parent or child."""
    if os.name == "nt" or not hasattr(os, "fork"):
        pytest.skip("POSIX os.fork() required")
    if _native_links_openmp():
        pytest.skip("OpenMP runtimes (libgomp/libomp) do not support os.fork() after parallel regions")
    code = r"""
import os, sys
import numpy as np
import isocline._backends as bk

lib = bk._load_cpp_lib()
assert lib is not None

rng = np.random.default_rng(777)
bv = rng.normal(0.03, 0.3, 12_000)
sv = rng.uniform(0.05, 0.4, 12_000)
wv = rng.uniform(0.2, 1.0, 12_000)
L = np.exp(rng.normal(-2.0, 1.0, (12_000, 16)))
df_u = rng.uniform(1.0, 100.0, 300)
E = rng.normal(0.0, 1.0, (24, 500))

def run_suite():
    r_cmr = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=60, backend="cpp")
    r_ash = bk.ash_squarem(L, max_iter=80, backend="cpp")
    c2, fm = bk.smyth_eb_f_med(df_u, 5.0, backend="cpp")
    gf = bk.geff_gram_frob2(E, backend="cpp")
    return r_cmr[0], r_cmr[2], r_ash, c2, fm, gf

# Warm up worker pool in parent BEFORE fork!
p_before = run_suite()

pid = os.fork()
if pid == 0:
    # Child must cleanly re-create its own worker pool and match parent bit-identically.
    c_res = run_suite()
    assert c_res[0] == p_before[0]
    assert np.array_equal(c_res[1].view(np.uint64), p_before[1].view(np.uint64))
    assert np.array_equal(c_res[2].view(np.uint64), p_before[2].view(np.uint64))
    assert np.array_equal(c_res[3].view(np.uint64), p_before[3].view(np.uint64))
    assert np.array_equal(c_res[4].view(np.uint64), p_before[4].view(np.uint64))
    assert c_res[5] == p_before[5]
    # Normal sys.exit(0) exercises child atexit pool shutdown!
    sys.exit(0)

_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child exited abnormally: status={status}"

# Parent pool must remain completely functional after child exits!
p_after = run_suite()
assert p_after[0] == p_before[0]
assert np.array_equal(p_after[1].view(np.uint64), p_before[1].view(np.uint64))
assert np.array_equal(p_after[2].view(np.uint64), p_before[2].view(np.uint64))
"""
    proc = _run_py(code, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_repeated_and_concurrent_python_threads_no_deadlock():
    """Repeated spin/sleep cycles and concurrent Python threads calling C++ must never hang or drift."""
    code = r"""
import threading, time
import numpy as np
import isocline._backends as bk

rng = np.random.default_rng(4242)
bv = rng.normal(0.02, 0.3, 12_000)
sv = rng.uniform(0.05, 0.4, 12_000)
wv = rng.uniform(0.2, 1.0, 12_000)
L = np.exp(rng.normal(-2.0, 1.0, (12_000, 16)))

ref_cmr = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=30, backend="cpp")
ref_ash = bk.ash_squarem(L, max_iter=40, backend="cpp")

# 30 repeated calls with periodic sleep > 1ms to exercise spin -> cv.wait() -> notify_all() cycles
for it in range(30):
    if it % 10 == 5:
        time.sleep(0.002)
    r = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=30, backend="cpp")
    p = bk.ash_squarem(L, max_iter=40, backend="cpp")
    assert r[0] == ref_cmr[0] and np.array_equal(r[2].view(np.uint64), ref_cmr[2].view(np.uint64))
    assert np.array_equal(p.view(np.uint64), ref_ash.view(np.uint64))

# 4 concurrent Python threads calling C++ simultaneously (exercises dispatch_mtx serialization)
errs = []
def runner(idx):
    try:
        for _ in range(8):
            r = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=30, backend="cpp")
            p = bk.ash_squarem(L, max_iter=40, backend="cpp")
            assert r[0] == ref_cmr[0]
            assert np.array_equal(p.view(np.uint64), ref_ash.view(np.uint64))
    except BaseException as exc:
        errs.append((idx, exc))

threads = [threading.Thread(target=runner, args=(i,)) for i in range(4)]
for t in threads: t.start()
for t in threads: t.join(timeout=60)
assert all(not t.is_alive() for t in threads), "concurrent Python thread hung!"
assert not errs, f"concurrent errors: {errs}"
"""
    proc = _run_py(code, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_coimport_numpy_scipy_sklearn_torch_safety():
    """Co-importing numpy, scipy, sklearn (bundled libomp on macOS), optional torch, and isocline must never crash."""
    code = r"""
import numpy as np
import pandas as pd
import scipy.linalg
import sklearn.decomposition
try:
    import torch  # noqa: F401
except ImportError:
    pass
import isocline

rng = np.random.default_rng(999)
X = rng.normal(size=(80, 30))
_ = sklearn.decomposition.PCA(n_components=5).fit_transform(X)
_ = scipy.linalg.svd(X, full_matrices=False)

D, G = 12, 300
Y = rng.poisson(np.exp(rng.normal(3.5, 0.8, G))[None, :], size=(D, G)).astype(float)
df = pd.DataFrame(Y, index=[f"S{i}" for i in range(D)], columns=[f"G{j}" for j in range(G)])
md = pd.DataFrame({"g": pd.Categorical(["A"] * 6 + ["B"] * 6, ["A", "B"])}, index=df.index)
res = isocline.bulk(df, md, "~ g", "g[T.B]", backend="cpp")
assert res.diagnostics["backend"] == "cpp"
assert res.table["pval"].notna().any()
_ = sklearn.decomposition.PCA(n_components=3).fit_transform(X)
"""
    proc = _run_py(code, {"OMP_NUM_THREADS": "4"})
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_zero_background_threads_when_single_threaded():
    """With OMP_NUM_THREADS=1, importing isocline and running C++ kernels must spawn 0 pool threads."""
    code = r"""
import os, subprocess, sys
import numpy as np
import isocline._backends as bk

def thread_count():
    if sys.platform == "darwin":
        out = subprocess.check_output(["ps", "-M", "-p", str(os.getpid())], text=True)
        return max(0, len([ln for ln in out.splitlines() if ln.strip()]) - 1)
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("Threads:"):
                    return int(ln.split()[1])
    return -1

lib = bk._load_cpp_lib()
assert lib is not None
assert lib.pql_workers_c() == 1
t_before = thread_count()

rng = np.random.default_rng(55)
bv = rng.normal(0.0, 0.3, 1000)
sv = rng.uniform(0.05, 0.4, 1000)
wv = rng.uniform(0.2, 1.0, 1000)
L = np.exp(rng.normal(-2.0, 1.0, (1000, 12)))
_ = bk.sym_cmr_em(bv, sv, wv, float(wv.sum()), 0.0, n_iter=30, backend="cpp")
_ = bk.ash_squarem(L, max_iter=40, backend="cpp")
_ = bk.smyth_eb_f_med(rng.uniform(1.0, 50.0, 200), 5.0, backend="cpp")

t_after = thread_count()
if t_before > 0 and t_after > 0:
    assert t_after <= t_before, f"Thread count grew under OMP_NUM_THREADS=1: {t_before} -> {t_after}"
"""
    proc = _run_py(code, {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
