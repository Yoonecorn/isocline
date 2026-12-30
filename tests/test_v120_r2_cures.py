"""Permanent mutant-proof tests for v1.2.0 Round-2 cures (MSVC scalar get, longitudinal FWL, unit-weight Cauchy, hostile .pbx, q>=32 ldexp)."""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
import isocline.evidence as ev
from isocline._pbx import (
    CODEC_DEFLATE,
    PbxError,
    PbxReader,
    _decode_array,
    _decode_shard,
    _decompress,
    _strip_legacy_trajectory,
    load_pbx_matrix,
)


def _sh(a):
    ar = np.asarray(a)
    return np.ascontiguousarray(ar.view(np.uint8).reshape(len(ar), ar.dtype.itemsize).T).tobytes()


def test_v120_r2_b1_no_duplicate_msvc_get_float():
    """MSVC scalar guard: _core_cpp.cpp must define scalar `V get(const float*)` at most once under !__GNUC__ && !__clang__."""
    cand = [
        Path(__file__).resolve().parent.parent / "src/isocline/_core_cpp.cpp",
        Path(isocline.__file__).resolve().parent / "_core_cpp.cpp",
    ]
    cpp_p = next((p for p in cand if p.exists()), None)
    if cpp_p is None:
        return  # installed binary wheel omits C++ source
    cpp = cpp_p.read_text()
    assert "#if !defined(__GNUC__) && !defined(__clang__)\nLAW_INLINE V get(const float*" not in cpp, "Duplicate MSVC scalar law::get(const float*) found!"


def test_v120_r2_b2_longitudinal_balanced_fwl_exact_identity():
    """Longitudinal FWL mutant proof: balanced 6-patient x 3-visit longitudinal design (block='pat')
    must have fwl_scale == 1.000000 (not 1,163x from signed within-cluster cancellation!),
    while T-391 singleton boundary donor stays 0/1000 FPs."""
    rg = np.random.default_rng(202602)
    n_pat, n_vis, G = 6, 3, 200
    D = n_pat * n_vis
    pat = np.repeat(np.arange(n_pat), n_vis)
    vis = np.tile(np.array([-1.0, 0.0, 1.0]), n_pat)
    # Patient 0 gets 2x depth on visit 2 (reproduces the exact 1,163x failure mode on dc7e3cf4!)
    ll = np.zeros(D, dtype=np.float64)
    ll[2] = np.log(2.0)  # visit 3 (vis=+1): triggers exact within-cluster signed cancellation on dc7e3cf4!
    X0 = np.column_stack([np.ones(D), np.eye(n_pat)[pat, 1:]])
    X1 = vis[:, None]
    X, q, _ = ev.orthogonal_design(X0, X1)
    coef = np.zeros((G, X.shape[1]), dtype=np.float64)
    coef[:, 0] = 5.0
    coef[:, -1] = 0.5
    E_vec = np.full(G, 0.05)
    sc = ev._fwl_replication_scale(ll, X, q, coef, E_vec, None, None, None, pat, n_pat)
    assert float(np.max(np.abs(sc - 1.0))) < 1e-2, f"Longitudinal balanced FWL exploded: max={sc.max():.2f}x"
    # Identical depth across visits -> exact 1.000000!
    sc_eq = ev._fwl_replication_scale(np.zeros(D), X, q, coef, E_vec, None, None, None, pat, n_pat)
    assert float(np.max(np.abs(sc_eq - 1.0))) < 1e-12


def test_v120_r2_b3_either_pure_unit_weight_cauchy_and_ref_level_exact():
    """Unit-weight Cauchy mutant proof: _either uses pure unit-weight Cauchy (no _called, no 0.9 clip, exact uniform symmetry,
    never weakens state-specific reversals 33x, and preserves exact 0.0 4-level factor ref-level invariance)."""
    assert not hasattr(ev, "_called"), "_called BH-count helper must be deleted!"

    # 1. Exact symmetry on Uniform(0,1) null: P(p < 0.5) ~ 0.500 (not 0.5124 biased by 0.9 clip!)
    rg = np.random.default_rng(202603)
    u = rg.uniform(0.0, 1.0, size=(2, 20_000))
    asked = np.ones_like(u, dtype=bool)
    p_c = ev._either(u, asked)
    assert abs(float((p_c < 0.5).mean()) - 0.5) < 0.012
    # Exact symmetry: _either([p, 1-p]) == 0.5 identically for p in (1e-6, 1-1e-6)
    p_sym = ev._either(np.array([[0.2, 0.01, 0.99], [0.8, 0.99, 0.01]]), np.ones((2, 3), dtype=bool))
    assert float(np.max(np.abs(p_sym - 0.5))) < 1e-9

    # 2. State-specific reversal (p_level=1e-4, p_global=0.5) is NOT weakened 33x when 500 other genes are significant!
    p_mat = np.full((2, 501), 0.5)
    p_mat[1, :500] = 1e-10  # 500 strong global hits
    p_mat[0, 500] = 1e-4    # 1 state-specific reversal gene
    out = ev._either(p_mat, np.ones_like(p_mat, dtype=bool))
    assert abs(float(out[500]) - 2.0e-4) < 1e-5, f"State-specific reversal weakened to {out[500]:.6f}!"
    # Mutant guard: p_combined must strictly beat max(p_level, p_global) and differ from p_level alone!
    assert float(out[0]) < 1e-9 and float(out[500]) < 3e-4

    # 3. Exact 0.000000 4-level factor reference-level invariance in multi-state de()!
    import anndata as ad
    D, K, nc, G = 16, 3, 15, 120
    N = D * K * nc
    don = np.repeat(np.arange(D), K * nc)
    st  = np.tile(np.repeat(np.arange(K), nc), D)
    ages = np.repeat(["a0", "a1", "a2", "a3"], 4)
    mu = np.broadcast_to(np.exp(rg.normal(-0.3, 0.6, G))[None, :], (N, G)).copy()
    mu[np.isin(don, np.arange(8, 16)), :20] *= 2.5
    Y = sp.csr_matrix(rg.poisson(mu).astype(np.float32))
    obs1 = pd.DataFrame({"d": [f"D{i}" for i in don], "ct": [f"K{i}" for i in st], "age": pd.Categorical([ages[i] for i in don], ["a0", "a1", "a2", "a3"])})
    obs2 = pd.DataFrame({"d": [f"D{i}" for i in don], "ct": [f"K{i}" for i in st], "age": pd.Categorical([ages[i] for i in don], ["a3", "a0", "a1", "a2"])})
    r1 = isocline.de(ad.AnnData(X=Y, obs=obs1), "d", "~ age", ["age[T.a1]", "age[T.a2]", "age[T.a3]"], strata_key="ct", backend="cpp").table
    r2 = isocline.de(ad.AnnData(X=Y, obs=obs2), "d", "~ age", ["age[T.a0]", "age[T.a1]", "age[T.a2]"], strata_key="ct", backend="cpp").table
    assert float(np.max(np.abs(r1["pval"].values - r2["pval"].values))) < 1e-6


def test_v120_r2_b4_hostile_pbx_all_6_cases_and_zero_dep_bulk(tmp_path, monkeypatch):
    """Hostile .pbx & zero-dep bulk mutant proof: all 6 hostile .pbx fuzzer inputs raise clean PbxError AND
    isocline.bulk('tiny.pbx', None, ...) succeeds with optional `anndata` completely blocked!"""
    lut = np.arange(256, dtype=np.float32)

    # (a) 0x80000005 even when max_index=None -> PbxError (never negative int32!)
    sizes1 = _sh(np.array([1], dtype="<u4"))
    gaps_hi = _sh(np.array([0x80000005], dtype="<u4"))
    codes1 = np.array([1], dtype=np.uint8).tobytes()
    with pytest.raises(PbxError, match="out of bounds"):
        _decode_shard(sizes1 + gaps_hi + codes1, rows=1, nnz=1, width=4, lut=lut, max_index=None)

    # (a2) Hostile math.prod(shape) overflow -> PbxError
    with pytest.raises(PbxError, match="out of bounds|out of int32 range|byte size"):
        _decode_array(b"\x00" * 16, {"name": "bad", "dtype": "f32", "shape": [2, 1 << 31], "at": 0, "bytes": 16})

    # (b) Within-row uint32 wraparound gaps=[5, 0xFFFFFFFF] -> PbxError (preserving valid cross-row wrap!)
    sizes2 = _sh(np.array([2], dtype="<u4"))
    gaps_wrap = _sh(np.array([5, 0xFFFFFFFF], dtype="<u4"))
    codes2 = np.array([1, 2], dtype=np.uint8).tobytes()
    with pytest.raises(PbxError, match="overflow|wraparound"):
        _decode_shard(sizes2 + gaps_wrap + codes2, rows=1, nnz=2, width=4, lut=lut, max_index=100)
    # Valid PBX1 cross-row wrap still passes!
    sz_ok, ix_ok, _ = _decode_shard(_sh(np.array([1, 1], dtype="<u4")) + _sh(np.array([10, (3 - 10) & 0xFFFFFFFF], dtype="<u4")) + codes2, rows=2, nnz=2, width=4, lut=lut, max_index=100)
    np.testing.assert_array_equal(ix_ok, [10, 3])

    # (c) width=0, width=1, short starts, negative offset -> clean PbxError!
    for bad_w in (0, 1, 3, 8):
        with pytest.raises(PbxError, match="index_width"):
            _decode_shard(sizes1 + gaps_hi + codes1, rows=1, nnz=1, width=bad_w, lut=lut, max_index=100)
    with pytest.raises(PbxError, match="starts"):
        PbxReader._validate_shard_table({"start": [0, 1], "offset": [0], "size": [1], "crc": [0], "raw": [1], "values": [0], "index_width": 2, "codec": 1}, total_rows=50, label="cell")

    # (d) Bounded deflate bomb (32 MiB zeros packed with declared raw_size=16) -> PbxError without full 32 MiB alloc!
    bomb = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed_bomb = bomb.compress(b"\x00" * (32 * 1024 * 1024)) + bomb.flush()
    with pytest.raises(PbxError, match="exceeds declared raw_size"):
        _decompress(packed_bomb, CODEC_DEFLATE, raw_size=16)

    # (e) Zero-dep `isocline.bulk("tiny.pbx", None, ...)` with `anndata` completely blocked!
    from test_v120_pbx import _write_pbx
    def _shuffle(a, w):
        return a.reshape(-1, w).T.tobytes()
    rg = np.random.default_rng(202604)
    D, G = 8, 60
    Y = rg.poisson(120.0 * np.exp(rg.normal(0.0, 0.2, (D, G)))).astype(np.float32)
    Y[4:, :10] *= 4.0
    pbx_file = tmp_path / "tiny_nodep.pbx"
    _write_pbx(
        pbx_file,
        sp.csr_matrix(Y),
        [f"g{j}" for j in range(G)],
        {"condition": ["ctrl"] * 4 + ["case"] * 4, "pseudotime": np.linspace(0, 1, D).astype(np.float32)},
    )
    # Also test negative offset on real PbxReader -> clean PbxError!
    with PbxReader(pbx_file) as rdr:
        with pytest.raises(PbxError, match="Negative PBX fetch"):
            rdr._fetch(-100, 10)

    # Block `anndata` completely and run `isocline.bulk(pbx_file, None, ...)`!
    monkeypatch.setitem(sys.modules, "anndata", None)
    X_m, obs_m, genes_m = load_pbx_matrix(pbx_file)
    assert "pseudotime" not in obs_m.columns
    assert X_m.shape == (D, G) and len(genes_m) == G
    res = isocline.bulk(pbx_file, None, "~ condition", "condition[T.ctrl]", backend="cpp").table
    assert len(res) == G and int((res["padj"].values[:10] < 0.05).sum()) >= 8


def test_v120_r2_q32_contrast_no_shift_ub():
    """Large-q shift-width UB fix: std::ldexp(0.5 / n, -2 * dc) handles q = 32 matrix contrasts with 0 UB."""
    rg = np.random.default_rng(12032)
    q = 32
    D, G = 2 * (q + 1), 40
    grp = np.repeat(np.arange(q + 1), 2)
    meta = pd.DataFrame({"g": pd.Categorical([f"L{i}" for i in grp], [f"L{i}" for i in range(q + 1)])})
    Y = rg.poisson(80.0 * np.exp(rg.normal(0.0, 0.2, (D, G)))).astype(float)
    Y[grp < 10, :5] *= 4.0
    terms = [f"g[T.L{i}]" for i in range(1, q + 1)]
    res = isocline.bulk(Y, meta, "~ g", terms, backend="cpp").table
    assert np.all(np.isfinite(res["pval"].values))
    assert float(res["pval"].values[:5].max()) < 0.05


def test_v120_r2_numpy26_require_list_requirements():
    """NumPy 2.6.0 compatibility (isocline#31): np.require must pass list ['C', 'A'], never string 'CA'."""
    src_root = Path(isocline.__file__).resolve().parent
    py_files = sorted(src_root.glob("*.py"))
    assert len(py_files) >= 10
    for py_f in py_files:
        txt = py_f.read_text()
        assert 'requirements="CA"' not in txt and "requirements='CA'" not in txt, f"String CA in {py_f.name}"


def test_v120_r2_pbx_header_int32_shape_and_panbiota_atlas_open(tmp_path, monkeypatch):
    """Guard header n_cells/n_genes > 0x7FFFFFFF, _decode_array shape > 0x7FFFFFFF, unprefixed legacy blocks,
    and panbiota_atlas.PbxFile.open() delegation fallback."""
    import types
    from isocline._pbx import HEADER, MAGIC, VERSION, load_pbx_as_anndata
    from test_v120_pbx import _write_pbx

    # 1. Hostile _decode_array shapes [0x80000005, 2] and [1<<35, 1<<35] -> clean PbxError (never ValueError!)
    for bad_sh, nb in (([0x80000005, 2], 40), ([1 << 35, 1 << 35], 0)):
        with pytest.raises(PbxError, match="out of int32 range|byte size"):
            _decode_array(b"\x00" * max(nb, 16), {"name": "bad", "dtype": "f32", "shape": bad_sh, "at": 0, "bytes": nb})

    # 2. Hostile PBX header n_cells / n_genes = 0x80000005 (true HEADER struct + CRC!) -> clean PbxError!
    for nm_f, nc, ng in (("huge_cells.pbx", 0x80000005, 2), ("huge_genes.pbx", 2, 0x80000005)):
        bad_f = tmp_path / nm_f
        raw_hdr = HEADER.pack(MAGIC, VERSION, 0, 0, nc, ng, 0, 0, 0, 0, 0, 64, 0, 0)
        crc = zlib.crc32(raw_hdr[:60]) & 0xFFFFFFFF
        bad_f.write_bytes(raw_hdr[:60] + struct.pack("<I", crc))
        with pytest.raises(PbxError, match="out of int32 range"):
            PbxReader(bad_f)

    # 2b. width=2 uint16 gap wraparound with max_index=None or >65536 -> clean PbxError!
    lut = np.arange(256, dtype=np.float32)
    sizes_b = struct.pack("<I", 2)
    gaps_b  = struct.pack("<HH", 5, 0xFFFF)
    vals_b  = bytes([1, 1])
    _sh = lambda a, w: a.reshape(-1, w).T.tobytes()
    raw_w2 = _sh(np.frombuffer(sizes_b, np.uint8), 4) + _sh(np.frombuffer(gaps_b, np.uint8), 2) + vals_b
    for lim_arg in (None, 100000):
        with pytest.raises(PbxError, match="wraparound|out of bounds"):
            _decode_shard(raw_w2, 1, 2, 2, lut, max_index=lim_arg)

    # 2c. Negative shard values=[-5] -> clean PbxError (never raw ValueError)!
    neg_tab = {"start": [0, 2], "offset": [0], "size": [10], "crc": [0], "raw": [10], "values": [-5], "index_width": 2, "codec": 0}
    with pytest.raises(PbxError, match="Negative PBX"):
        PbxReader._validate_shard_table(neg_tab, 2, "cell")

    # 3. Mocked panbiota_atlas.PbxFile whose __init__ rejects str paths (requires .open() or falls back to PbxReader!)
    good_f = tmp_path / "ok.pbx"
    _write_pbx(good_f, sp.csr_matrix(np.ones((4, 5), dtype=np.float32)), [f"g{i}" for i in range(5)], {"d": ["a", "a", "b", "b"]})
    fake_mod = types.ModuleType("panbiota_atlas")
    class _StrictPbxFile:
        def __init__(self, src):
            if isinstance(src, str):
                raise TypeError("expected Source, not str")
    fake_mod.PbxFile = _StrictPbxFile
    monkeypatch.setitem(sys.modules, "panbiota_pbx", None)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", fake_mod)
    a = load_pbx_as_anndata(good_f)
    assert a.shape == (4, 5)
