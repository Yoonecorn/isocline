"""Self-contained tests for zero-dependency PBX v1 (.pbx) ingestion in isocline.de() and isocline.bulk()."""
from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import isocline
from isocline._pbx import (
    CODEC_DEFLATE,
    ESCAPE,
    HEADER,
    HEADER_LENGTH,
    MAGIC,
    PbxError,
    PbxReader,
    VERSION,
    is_pbx_input,
    load_pbx_as_anndata,
)


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).reshape(-1).tobytes()


def _deflate_raw(data: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(data) + co.flush()


def _encode_shard(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, lut_map: dict[float, int], width: int) -> bytes:
    rows = len(indptr) - 1
    sizes = np.diff(indptr).astype("<u4")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx_u = indices.astype(dt)
    gaps = np.empty_like(idx_u)
    if idx_u.size:
        gaps[0] = idx_u[0]
        if idx_u.size > 1:
            gaps[1:] = idx_u[1:] - idx_u[:-1]
    codes = np.empty(data.size, dtype=np.uint8)
    esc_vals = []
    for k, v in enumerate(data.astype(np.float32)):
        fv = float(v)
        if fv in lut_map:
            codes[k] = lut_map[fv]
        else:
            codes[k] = ESCAPE
            esc_vals.append(fv)
    parts = [_shuffle(sizes), _shuffle(gaps), codes.tobytes()]
    if esc_vals:
        parts.append(_shuffle(np.asarray(esc_vals, dtype="<f4")))
    return b"".join(parts)


def _write_pbx(
    path: Path,
    X: sparse.csr_matrix,
    gene_names: list[str],
    obs: dict[str, list | np.ndarray],
    barcodes: list[str] | None = None,
    meta: dict | None = None,
) -> Path:
    """Write a valid spec-compliant PBX1 v1 binary file (deflate-raw blocks, gene shards, & cell chunks)."""
    X_csr = sparse.csr_matrix(X, dtype=np.float32)
    X_csr.sort_indices()
    X_csc = X_csr.tocsc()
    n_cells, n_genes = X_csr.shape
    barcodes = barcodes or [f"cell_{i}" for i in range(n_cells)]

    # Build dictionary of up to 254 common count values
    uniq_vals = np.unique(X_csr.data) if X_csr.nnz else np.array([], dtype=np.float32)
    lut_vals = uniq_vals[:254].astype("<f4")
    lut_map = {float(v): i for i, v in enumerate(lut_vals)}

    payload = bytearray()
    blocks: list[dict] = []

    def _add_block(name: str, btype: str, arr_specs: list[tuple[str, str, list[int], bytes]], extra: dict | None = None):
        while len(payload) % 8:
            payload.append(0)
        raw = bytearray()
        arrays = []
        for aname, adtype, ashape, abytes in arr_specs:
            at = len(raw)
            raw.extend(abytes)
            arrays.append({"name": aname, "dtype": adtype, "shape": ashape, "at": at, "bytes": len(abytes)})
        packed = _deflate_raw(bytes(raw))
        off = len(payload)
        payload.extend(packed)
        blk = {
            "name": name, "type": btype, "codec": CODEC_DEFLATE,
            "offset": off, "size": len(packed), "raw": len(raw),
            "crc": zlib.crc32(packed) & 0xFFFFFFFF, "arrays": arrays,
        }
        if extra:
            blk.update(extra)
        blocks.append(blk)

    _add_block("cell/barcode", "meta", [("barcode", "utf8", [n_cells], "\n".join(barcodes).encode("utf-8"))])
    _add_block("gene/name", "gene", [("name", "utf8", [n_genes], "\n".join(gene_names).encode("utf-8"))])
    for col, vals in obs.items():
        arr = np.asarray(vals)
        if arr.dtype.kind in ("U", "S", "O"):
            cats, codes = np.unique(arr.astype(str), return_inverse=True)
            code_arr = codes.astype("<u2")
            _add_block(f"cell/{col}", "meta", [(col, "u16", [n_cells], code_arr.tobytes())], extra={"categories": cats.tolist()})
        else:
            f_arr = arr.astype("<f4")
            _add_block(f"cell/{col}", "meta", [(col, "f32", [n_cells], f_arr.tobytes())])

    # Gene shards (CSC, deflate-raw)
    g_width = 2 if n_cells < 65536 else 4
    while len(payload) % 8:
        payload.append(0)
    g_raw = _encode_shard(X_csc.indptr, X_csc.indices, X_csc.data, lut_map, g_width)
    g_packed = _deflate_raw(g_raw)
    g_off = len(payload)
    payload.extend(g_packed)

    # Cell chunks (CSR, deflate-raw)
    c_width = 2 if n_genes < 65536 else 4
    while len(payload) % 8:
        payload.append(0)
    c_raw = _encode_shard(X_csr.indptr, X_csr.indices, X_csr.data, lut_map, c_width)
    c_packed = _deflate_raw(c_raw)
    c_off = len(payload)
    payload.extend(c_packed)

    directory = {
        "format": "pbx", "version": 1, "meta": meta or {"accession": path.stem},
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(lut_vals.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": {
                "codec": CODEC_DEFLATE, "index_width": g_width, "start": [0, n_genes],
                "offset": [g_off], "size": [len(g_packed)], "raw": [len(g_raw)],
                "values": [int(X_csc.nnz)], "crc": [zlib.crc32(g_packed) & 0xFFFFFFFF],
            },
            "cells": {
                "codec": CODEC_DEFLATE, "index_width": c_width, "start": [0, n_cells],
                "offset": [c_off], "size": [len(c_packed)], "raw": [len(c_raw)],
                "values": [int(X_csr.nnz)], "crc": [zlib.crc32(c_packed) & 0xFFFFFFFF],
            },
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = ((dir_offset + len(dir_packed) + 7) // 8) * 8
    pad = b"\x00" * (data_offset - (dir_offset + len(dir_packed)))
    file_length = data_offset + len(payload)
    front_length = min(file_length, data_offset)
    hdr_no_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length,
    )
    hdr_crc = zlib.crc32(hdr_no_crc) & 0xFFFFFFFF
    header = hdr_no_crc + struct.pack("<I", hdr_crc)
    assert len(header) == HEADER_LENGTH
    path.write_bytes(header + dir_packed + pad + bytes(payload))
    return path


def _make_synth_cohort(seed: int = 42, D: int = 10, G: int = 80, n_per: int = 12):
    rg = np.random.default_rng(seed)
    rows, donors, conds, strata = [], [], [], []
    base = np.exp(rg.normal(1.0, 0.5, G))
    for d in range(D):
        arm = "case" if d >= D // 2 else "ctrl"
        for s in ("T", "B"):
            mu = base * (1.4 if s == "B" else 0.8) * np.exp(rg.normal(0.0, 0.2, G))
            if arm == "case":
                mu[:8] *= 3.0
            for _ in range(n_per):
                rows.append(rg.poisson(mu))
                donors.append(f"d{d}")
                conds.append(arm)
                strata.append(s)
    X = sparse.csr_matrix(np.vstack(rows).astype(np.float32))
    genes = [f"G{j:03d}" for j in range(G)]
    obs = {"donor": donors, "cond": conds, "ct": strata}
    return X, genes, obs


def test_v120_pbx_single_file_de_exact_parity_and_file_url(tmp_path):
    """Single .pbx (Path & file:// URL) produces exact 0.0 bit-parity vs in-memory AnnData for both basis='auto' and strata_key."""
    X, genes, obs = _make_synth_cohort(seed=42)
    p = _write_pbx(tmp_path / "cohort.pbx", X, genes, obs)
    assert is_pbx_input(p) and is_pbx_input(p.as_uri())

    # Verify gene-shard fallback matches cell-chunk read bit-for-bit!
    with PbxReader(p) as r:
        x_cell = r.read_counts_csr(force_gene_fallback=False)
        x_gene = r.read_counts_csr(force_gene_fallback=True)
        assert (x_cell != x_gene).nnz == 0

    adata_ref = ad.AnnData(
        X=X,
        obs=pd.DataFrame(obs, index=[f"cell_{i}" for i in range(X.shape[0])]),
        var=pd.DataFrame(index=genes),
    )
    for kw in ({"basis": "auto"}, {"strata_key": "ct"}):
        t_ref = isocline.de(adata_ref, "donor", "~ cond", ("cond", "case", "ctrl"), backend="cpp", **kw).table
        t_pbx = isocline.de(p, "donor", "~ cond", ("cond", "case", "ctrl"), backend="cpp", **kw).table
        t_uri = isocline.de(p.as_uri(), "donor", "~ cond", ("cond", "case", "ctrl"), backend="cpp", **kw).table
        assert float(np.nanmax(np.abs(t_ref["pval"].values - t_pbx["pval"].values))) == 0.0
        assert float(np.nanmax(np.abs(t_ref["log2fc"].values - t_pbx["log2fc"].values))) == 0.0
        assert float(np.nanmax(np.abs(t_ref["pval"].values - t_uri["pval"].values))) == 0.0


def test_v120_pbx_multi_file_identical_and_subset_reordered_genes(tmp_path):
    """Multi-.pbx list supports both identical gene panels and reordered/subsetted panels via deterministic gene/name intersection."""
    X, genes, obs = _make_synth_cohort(seed=77)
    n1 = X.shape[0] // 2
    obs1 = {k: v[:n1] for k, v in obs.items()}
    obs2 = {k: v[n1:] for k, v in obs.items()}
    obs2["extra_col"] = ["only_in_2"] * (X.shape[0] - n1)

    # (a) Identical gene panel
    p1 = _write_pbx(tmp_path / "part1.pbx", X[:n1], genes, obs1)
    p2 = _write_pbx(tmp_path / "part2.pbx", X[n1:], genes, obs2)
    adata_ref = ad.AnnData(
        X=X,
        obs=pd.DataFrame(obs, index=[f"cell_{i}" for i in range(X.shape[0])]),
        var=pd.DataFrame(index=genes),
    )
    t_ref = isocline.de(adata_ref, "donor", "~ cond", ("cond", "case", "ctrl"), strata_key="ct", backend="cpp").table
    t_mul = isocline.de([p1, p2], "donor", "~ cond", ("cond", "case", "ctrl"), strata_key="ct", backend="cpp").table
    assert float(np.nanmax(np.abs(t_ref["pval"].values - t_mul["pval"].values))) == 0.0

    # (b) Reordered + different extra genes in part2 -> aligns cleanly on deterministic common intersection in file-1 order!
    keep_idx = np.arange(0, len(genes) - 10)  # first 70 genes shared
    perm2 = np.random.default_rng(9).permutation(len(keep_idx))
    X2_sub = sparse.hstack([X[n1:, keep_idx[perm2]], sparse.csr_matrix((X.shape[0] - n1, 5), dtype=np.float32)], format="csr")
    genes2 = [genes[i] for i in keep_idx[perm2]] + [f"EXTRA_{k}" for k in range(5)]
    p2_diff = _write_pbx(tmp_path / "part2_diff.pbx", X2_sub, genes2, obs2)

    a_comb = load_pbx_as_anndata([p1, p2_diff])
    assert list(a_comb.var_names) == [genes[i] for i in keep_idx]
    assert a_comb.obs["extra_col"].isna().sum() == n1
    adata_sub = adata_ref[:, keep_idx].copy()
    t_sub_ref = isocline.de(adata_sub, "donor", "~ cond", ("cond", "case", "ctrl"), strata_key="ct", backend="cpp").table
    t_sub_pbx = isocline.de([p1, p2_diff], "donor", "~ cond", ("cond", "case", "ctrl"), strata_key="ct", backend="cpp").table
    assert float(np.nanmax(np.abs(t_sub_ref["pval"].values - t_sub_pbx["pval"].values))) == 0.0


def test_v120_pbx_bulk_ingestion_and_crc_error(tmp_path):
    """isocline.bulk() ingests .pbx directly (with metadata=None or explicit metadata) and corrupted CRC-32 raises PbxError."""
    rg = np.random.default_rng(123)
    D, G = 12, 60
    C = rg.poisson(80.0 * np.exp(rg.normal(0.0, 0.25, (D, G)))).astype(np.float32)
    C[6:, :8] *= 3.0
    genes = [f"BG{j:03d}" for j in range(G)]
    cond = ["ctrl"] * 6 + ["case"] * 6
    p = _write_pbx(tmp_path / "bulk.pbx", sparse.csr_matrix(C), genes, {"cond": cond})

    meta = pd.DataFrame({"cond": pd.Categorical(cond, ["ctrl", "case"])})
    t_ref = isocline.bulk(C.astype(float), meta, "~ cond", ("cond", "case", "ctrl"), gene_names=genes, backend="cpp").table
    t_pbx_none = isocline.bulk(p, None, "~ cond", ("cond", "case", "ctrl"), backend="cpp").table
    t_pbx_meta = isocline.bulk(p, meta, "~ cond", ("cond", "case", "ctrl"), backend="cpp").table
    assert float(np.nanmax(np.abs(t_ref["pval"].values - t_pbx_none["pval"].values))) == 0.0
    assert float(np.nanmax(np.abs(t_ref["pval"].values - t_pbx_meta["pval"].values))) == 0.0

    # Corrupt a byte in the header -> PbxError (CRC-32 mismatch!)
    raw = bytearray(p.read_bytes())
    raw[20] ^= 0xFF
    p_bad = tmp_path / "corrupt.pbx"
    p_bad.write_bytes(bytes(raw))
    with pytest.raises(PbxError, match="CRC-32"):
        load_pbx_as_anndata(p_bad)


def test_v120_pbx_td349_5point_hardening(tmp_path):
    """TD-349 5-point hardening: (a) OOB uint32 index -> PbxError, (b) gene/svg category decode,
    (c) case-insensitive HTTP(S) detection + truncated short-EOF -> PbxError, (d) proteomics NaN preservation,
    (e) sliced n_umis sync on multi-.pbx gene intersection."""
    assert is_pbx_input("HTTPS://example.org/atlas/RUN1.PBX")
    assert is_pbx_input("HTTP://example.org/atlas/RUN1.pbx?sig=abc")
    X, genes, obs = _make_synth_cohort(seed=99, D=6, G=20, n_per=4)
    p_ok = _write_pbx(tmp_path / "ok.pbx", X, genes, obs)
    p_trunc = tmp_path / "trunc.pbx"
    p_trunc.write_bytes(p_ok.read_bytes()[:-16])
    with pytest.raises(PbxError, match="Truncated"):
        load_pbx_as_anndata(p_trunc)

    from isocline._pbx import _decode_shard
    bad_indptr = np.array([0, 1], dtype=np.int64)
    bad_indices = np.array([999], dtype=np.uint32)
    bad_data = np.array([1.0], dtype=np.float32)
    lut = np.array([1.0], dtype=np.float32)
    bad_raw = _encode_shard(bad_indptr, bad_indices, bad_data, {1.0: 0}, width=4)
    with pytest.raises(PbxError, match="out of bounds"):
        _decode_shard(bad_raw, rows=1, nnz=1, width=4, lut=lut, max_index=20)

    Xp = sparse.csr_matrix(np.array([[1.5, np.nan, 3.0], [np.nan, 2.0, 4.0]], dtype=np.float32))
    p_prot = _write_pbx(tmp_path / "prot.pbx", Xp, ["P1", "P2", "P3"], {"cond": ["a", "b"]})
    with PbxReader(p_prot) as r:
        xc = r.read_counts_csr(force_gene_fallback=False).toarray()
        xg = r.read_counts_csr(force_gene_fallback=True).toarray()
        assert np.isnan(xc[0, 1]) and np.isnan(xc[1, 0])
        assert np.isnan(xg[0, 1]) and np.isnan(xg[1, 0])
        np.testing.assert_allclose(np.nan_to_num(xc), np.nan_to_num(xg), atol=0.0)

    with PbxReader(p_ok) as r:
        d = dict(r.directory)
        old_data = p_ok.read_bytes()[r.data_offset:]
        payload = bytearray(old_data)
        while len(payload) % 8:
            payload.append(0)
        svg_q = np.linspace(0.01, 0.9, len(genes)).astype("<f4").tobytes()
        svg_c = (np.arange(len(genes)) % 2).astype("<u1").tobytes()
        svg_raw = svg_q + svg_c
        svg_packed = _deflate_raw(svg_raw)
        off_svg = len(payload)
        payload.extend(svg_packed)
        d["blocks"].append({
            "name": "gene/svg", "type": "gene", "codec": CODEC_DEFLATE,
            "offset": off_svg, "size": len(svg_packed), "raw": len(svg_raw),
            "crc": zlib.crc32(svg_packed) & 0xFFFFFFFF,
            "categories": ["non_svg", "spatial_svg"],
            "arrays": [
                {"name": "qval", "dtype": "f32", "shape": [len(genes)], "at": 0, "bytes": len(svg_q)},
                {"name": "category", "dtype": "u8", "shape": [len(genes)], "at": len(svg_q), "bytes": len(svg_c)},
            ],
        })
        dir_raw = json.dumps(d).encode("utf-8")
        dir_packed = _deflate_raw(dir_raw)
        data_offset = ((HEADER_LENGTH + len(dir_packed) + 7) // 8) * 8
        pad = b"\x00" * (data_offset - (HEADER_LENGTH + len(dir_packed)))
        hdr_no = struct.pack(
            "<8sHHIQIIIIIIQI", MAGIC, VERSION, HEADER_LENGTH, 0, r.n_cells, r.n_genes,
            HEADER_LENGTH, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
            data_offset, data_offset + len(payload), min(data_offset, data_offset + len(payload)),
        )
        p_svg = tmp_path / "with_svg.pbx"
        p_svg.write_bytes(hdr_no + struct.pack("<I", zlib.crc32(hdr_no) & 0xFFFFFFFF) + dir_packed + pad + bytes(payload))
    a_svg = load_pbx_as_anndata(p_svg)
    assert list(a_svg.var["svg_category"].cat.categories) == ["non_svg", "spatial_svg"]
    assert list(a_svg.var["svg_category"][:2]) == ["non_svg", "spatial_svg"]

    n1 = X.shape[0] // 2
    obs1 = {k: v[:n1] for k, v in obs.items()}
    obs2 = {k: v[n1:] for k, v in obs.items()}
    obs1["n_umis"] = np.asarray(X[:n1].sum(axis=1)).ravel().astype(np.float32)
    obs2["n_umis"] = np.asarray(X[n1:].sum(axis=1)).ravel().astype(np.float32)
    pa = _write_pbx(tmp_path / "slice_a.pbx", X[:n1], genes, obs1)
    pb = _write_pbx(tmp_path / "slice_b.pbx", X[n1:, :10], genes[:10], obs2)
    a_sl = load_pbx_as_anndata([pa, pb])
    expected_umis = np.asarray(a_sl.X.sum(axis=1)).ravel().astype(np.float32)
    np.testing.assert_allclose(a_sl.obs["n_umis"].values, expected_umis, rtol=1e-6, atol=1e-5)


def test_v120_pbx_td354_contract_rules(tmp_path):
    """TD-354: strip 7 legacy trajectory blocks, match genes by name/id, never floor EM counts, honor pbx-manifest/v1 cell_mask."""
    import json
    from isocline import _pbx
    rg = np.random.default_rng(354)
    N, G = 40, 20
    X = sparse.csr_matrix(rg.poisson(2.0, (N, G)).astype(np.float32) + np.float32(0.15))
    obs = {
        "donor": [f"d{i % 4}" for i in range(N)],
        "cond": ["ctrl" if (i % 4) < 2 else "case" for i in range(N)],
        "pseudotime": rg.uniform(0, 1, N).astype(np.float32),
        "flow": rg.uniform(0, 1, N).astype(np.float32),
        "branch": rg.integers(0, 3, N).astype(np.int32),
        "fates": rg.uniform(0, 1, N).astype(np.float32),
        "fate_entropy": rg.uniform(0, 1, N).astype(np.float32),
        "cyclic_phase": rg.uniform(0, 1, N).astype(np.float32),
        "growth_rate": rg.uniform(0, 1, N).astype(np.float32),
    }
    p1 = tmp_path / "em_run.pbx"
    _write_pbx(p1, X, [f"G{i}" for i in range(G)], obs)
    a1 = _pbx.load_pbx_as_anndata(p1)
    for bad in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        assert bad not in a1.obs.columns, f"Legacy trajectory column {bad} leaked into obs!"
    np.testing.assert_allclose(a1.X.toarray(), X.toarray(), rtol=0, atol=1e-6)
    X_small = sparse.csr_matrix(np.array([[0.3, 0.3, 1.0]], dtype=np.float32))
    assert float(np.max(np.abs(_pbx.safe_round_em_counts(X_small).toarray() - X_small.toarray()))) == 0.0
    X_near_int = sparse.csr_matrix(np.array([[0.1, 100.0, 99.9]], dtype=np.float32))
    np.testing.assert_array_equal(_pbx.safe_round_em_counts(X_near_int).toarray(), np.array([[0.0, 100.0, 100.0]], dtype=np.float32))
    mask = np.zeros(N, dtype=bool); mask[::2] = True
    mp = tmp_path / "passed.bin"
    mp.write_bytes(np.packbits(mask, bitorder="big").tobytes())
    man = tmp_path / "runs.json"
    man.write_text(json.dumps({
        "schema": "pbx-manifest/v1",
        "runs": [{
            "acc": "SRR_TEST", "uri": "em_run.pbx", "n_cells": N, "n_genes": G,
            "study_id": "PRJ_TEST", "modality": "rna",
            "cell_mask": {"uri": "passed.bin", "offset": 0, "kept": int(mask.sum())},
        }],
    }))
    assert _pbx.is_pbx_input(man)
    am = _pbx.load_pbx_as_anndata(man)
    assert am.n_obs == int(mask.sum()) and am.n_vars == G
    assert (am.obs["acc"] == "SRR_TEST").all() and (am.obs["study_id"] == "PRJ_TEST").all()
    np.testing.assert_allclose(am.X.toarray(), X[mask].toarray(), rtol=0, atol=1e-6)


def test_v130_pbx_t425_fractional_em_sample_ids_and_td370_dup_genes(tmp_path):
    """T-425 fractional-EM counts (frac_nonint ~ 0.9999), sample_ids donor guard, & TD-370 duplicate gene_ids."""
    import warnings
    from isocline._pbx import PbxError, load_pbx_matrix

    # (a) Fractional-EM `.pbx` (99.99% non-integer values from 1e-12 up to ~600, matching STARsolo/salmon EM!)
    rng = np.random.default_rng(42501)
    N, G, D = 240, 80, 8
    raw = rng.gamma(shape=1.4, scale=8.0, size=(N, G)).astype(np.float32)
    mask = rng.random((N, G)) < 0.55
    raw = np.where(mask, raw, 0.0).astype(np.float32)
    raw[0, 0] = np.float32(1e-12)
    raw[1, 0] = np.float32(512.37)
    X_em = sparse.csr_matrix(raw)
    assert float(np.mean(np.abs(X_em.data - np.rint(X_em.data)) > 1e-4)) > 0.99

    donors = [f"S{i % D}" for i in range(N)]
    conds = ["ctrl" if (i % D) < (D // 2) else "trt" for i in range(N)]
    genes = [f"ENSG{g:06d}" for g in range(G)]
    p_em = tmp_path / "em_frac.pbx"
    _write_pbx(p_em, X_em, genes, {"sample_ids": donors, "cond": conds})

    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always")
        X_loaded, obs_loaded, g_loaded = load_pbx_matrix(p_em)
        # Verify exact bit-for-bit preservation of fractional EM counts (ZERO floor/int truncation!)
        np.testing.assert_array_equal(X_loaded.toarray(), X_em.toarray())
        res_de = isocline.de(p_em, "sample_ids", "~ cond", "cond[T.trt]")
        assert len(res_de.table) == G
        assert np.isfinite(res_de.table["pval"]).all()
        # Pseudobulk fractional EM through `isocline.bulk()` directly on `.pbx`!
        pb_em = np.vstack([np.asarray(X_loaded[obs_loaded["sample_ids"].to_numpy() == f"S{d}"].sum(axis=0)).ravel() for d in range(D)])
        p_bulk = tmp_path / "em_bulk.pbx"
        _write_pbx(p_bulk, sparse.csr_matrix(pb_em.astype(np.float32)), genes, {"cond": ["ctrl"] * (D // 2) + ["trt"] * (D // 2)})
        res_bk = isocline.bulk(p_bulk, None, "~ cond", "cond[T.trt]")
        assert len(res_bk.table) == G
        assert np.isfinite(res_bk.table["pval"]).all()
    # Zero false log1p-recovery warnings on true linear-scale fractional EM counts!
    assert not any("log" in str(w.message).lower() for w in wlog), [str(w.message) for w in wlog]

    # (b) `sample_ids` single-donor `.pbx` must raise clean ValueError (cannot run DE on 1 donor),
    #     while multi-`.pbx` across multiple `sample_ids` succeeds cleanly!
    p_1d = tmp_path / "one_sample.pbx"
    _write_pbx(p_1d, X_em[:30], genes, {"sample_ids": ["S0"] * 30, "cond": ["ctrl"] * 30})
    with pytest.raises(ValueError):
        isocline.de(p_1d, "sample_ids", "~ cond", "cond[T.trt]")

    multi_ps = []
    for d in range(6):
        pd_f = tmp_path / f"sample_{d}.pbx"
        sub = X_em[d * 30 : (d + 1) * 30]
        _write_pbx(pd_f, sub, genes, {"sample_ids": [f"S{d}"] * 30, "cond": ["ctrl" if d < 3 else "trt"] * 30})
        multi_ps.append(pd_f)
    res_m = isocline.de(multi_ps, "sample_ids", "~ cond", "cond[T.trt]")
    assert len(res_m.table) == G and np.isfinite(res_m.table["pval"]).all()

    # (c) TD-370 duplicate `gene_ids`: single-file disambiguates cleanly; differing-panel multi-`.pbx` raises clean PbxError!
    dup_genes = ["G0", "G0"] + [f"G{i}" for i in range(2, G)]
    p_dup1 = tmp_path / "dup_panel1.pbx"
    p_dup2 = tmp_path / "dup_panel2.pbx"
    _write_pbx(p_dup1, X_em, dup_genes, {"sample_ids": donors, "cond": conds})
    _write_pbx(p_dup2, X_em[:, :-2], dup_genes[:-2], {"sample_ids": donors, "cond": conds})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        res_dup = isocline.de(p_dup1, "sample_ids", "~ cond", "cond[T.trt]")
        assert len(res_dup.table) == G and np.isfinite(res_dup.table["pval"]).all()
    with pytest.raises(PbxError, match="Duplicate gene identifiers"):
        isocline.de([p_dup1, p_dup2], "sample_ids", "~ cond", "cond[T.trt]")


def test_v130_pbx_rfc1951_and_nnz_prealloc_dos_guards(tmp_path):
    """#128 pre-allocation DoS guards: reject impossible raw_size (>1032x deflate) and impossible nnz before allocation."""
    import json, struct, zlib
    from isocline._pbx import CODEC_DEFLATE, CODEC_NONE, PbxError, PbxReader, _decompress

    # 1. Direct _decompress RFC-1951 1032x physical limit rejects 100 GiB declared raw_size on tiny payload with PbxError (never MemoryError!)
    tiny_comp = zlib.compressobj(level=1, wbits=-15)
    tiny_blob = tiny_comp.compress(b"A" * 64) + tiny_comp.flush()
    with pytest.raises(PbxError, match="1032x"):
        _decompress(tiny_blob, CODEC_DEFLATE, 100 * (1 << 30))
    with pytest.raises(PbxError, match="Uncompressed"):
        _decompress(b"abcd", CODEC_NONE, 100 * (1 << 30))

    # 2. Crafted .pbx directory declaring nnz_i = 10**11 (800 GB pre-alloc!) inside a 200-byte file must raise PbxError BEFORE np.empty!
    def _write_crafted(path, *, raw_i, nnz_i, codec=CODEC_DEFLATE):
        from isocline._pbx import HEADER, HEADER_LENGTH, MAGIC, VERSION
        payload = tiny_blob if codec == CODEC_DEFLATE else b"A" * 64
        directory = {
            "counts": {
                "dictionary": "",
                "cells": {
                    "start": [0, 4],
                    "offset": [0],
                    "size": [len(payload)],
                    "crc": [zlib.crc32(payload) & 0xFFFFFFFF],
                    "raw": [raw_i],
                    "values": [nnz_i],
                    "index_width": 2,
                    "codec": codec,
                }
            },
            "blocks": [],
        }
        dir_raw = json.dumps(directory).encode("utf-8")
        c = zlib.compressobj(level=1, wbits=-15)
        dir_comp = c.compress(dir_raw) + c.flush()
        hdr_body = struct.pack(
            HEADER.format[:-1],
            MAGIC, VERSION, HEADER_LENGTH, 0, 4, 10,
            HEADER_LENGTH, len(dir_comp), len(dir_raw),
            zlib.crc32(dir_comp) & 0xFFFFFFFF,
            HEADER_LENGTH + len(dir_comp),
            0, 0,
        )
        hdr = hdr_body + struct.pack("<I", zlib.crc32(hdr_body) & 0xFFFFFFFF)
        path.write_bytes(hdr + dir_comp + payload)

    p_nnz = tmp_path / "craft_nnz.pbx"
    _write_crafted(p_nnz, raw_i=64, nnz_i=10**11)
    with PbxReader(p_nnz) as r:
        with pytest.raises(PbxError, match="impossible for raw_size"):
            r.read_counts_csr()

    p_raw = tmp_path / "craft_raw.pbx"
    _write_crafted(p_raw, raw_i=10**12, nnz_i=10**11)
    with PbxReader(p_raw) as r:
        with pytest.raises(PbxError, match="1032x"):
            r.read_counts_csr()


def test_v130_pbx_t450_50k_cell_barcode_and_csr_decode_speed_and_parity(tmp_path):
    """T-450 guard: 50,000-cell .pbx decodes barcodes + CSR counts + obs/var in << 5s with 0-diff parity."""
    import time
    from isocline import _pbx
    rng = np.random.default_rng(450)
    n_cells, n_genes, nnz_per_cell = 50_000, 256, 8
    indptr = np.arange(0, (n_cells + 1) * nnz_per_cell, nnz_per_cell, dtype=np.int64)
    cols = np.concatenate([np.sort(rng.choice(n_genes, size=nnz_per_cell, replace=False)) for _ in range(50)])
    indices = np.tile(cols, n_cells // 50).astype(np.int32)
    data = rng.integers(1, 9, size=n_cells * nnz_per_cell).astype(np.float32)
    X = sparse.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes))
    barcodes = [f"CELL_{i:06d}-1" for i in range(n_cells)]
    obs_dict = {
        "donor": [f"D{i % 10}" for i in range(n_cells)],
        "arm": ["case" if (i % 10) >= 5 else "ctrl" for i in range(n_cells)],
    }
    p = tmp_path / "fast_50k.pbx"
    _write_pbx(p, X, [f"G{j}" for j in range(n_genes)], obs_dict, barcodes=barcodes)

    t0 = time.perf_counter()
    with _pbx.PbxReader(str(p)) as rd:
        tbl = rd.to_table()
    dt = time.perf_counter() - t0
    assert dt < 5.0, f"50k-cell .pbx decode regressed to {dt:.2f}s (must stay < 5.0s)"
    assert tbl.shape == (n_cells, n_genes)
    assert tbl.X.nnz == X.nnz
    assert int(np.sum(np.abs((tbl.X - X).data))) == 0
    assert list(tbl.obs.index[:3]) == barcodes[:3]
    assert list(tbl.obs.index[-3:]) == barcodes[-3:]
    a = _pbx.read_pbx(str(p))
    assert a.shape == (n_cells, n_genes)
