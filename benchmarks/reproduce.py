#!/usr/bin/env python3
"""Self-contained open reproducibility suite for Isocline.

Usage:
    python3 benchmarks/reproduce.py --quick
    python3 benchmarks/reproduce.py --all --data-dir ./data --out results.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import isocline


PUBLIC_DATASETS = {
    "airway": {
        "description": "Himes et al. 2014 human airway smooth muscle dexamethasone bulk RNA-seq (GSE52778, 4 paired donors)",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE52nnn/GSE52778/suppl/GSE52778_All_Sample_Tophat_Counts.txt.gz",
        "filename": "GSE52778_All_Sample_Tophat_Counts.txt.gz",
    },
    "kang_2018": {
        "description": "Kang et al. 2018 IFN-beta stimulated human PBMCs (GSE96583, 8 paired donors, 10x scRNA-seq)",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_RAW.tar",
        "filename": "GSE96583_RAW.tar",
    },
    "haber_2017": {
        "description": "Haber et al. 2017 mouse small intestinal epithelium scRNA-seq (GSE92332)",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92332/suppl/GSE92332_SalmHelm_UMIcounts.txt.gz",
        "filename": "GSE92332_SalmHelm_UMIcounts.txt.gz",
    },
    "seqc_taqman": {
        "description": "SEQC/MAQC-III TaqMan RT-PCR ground truth + RNA-seq counts (GSE49712)",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE49nnn/GSE49712/suppl/GSE49712_HTSeq.txt.gz",
        "filename": "GSE49712_HTSeq.txt.gz",
    },
    "schurch_2016": {
        "description": "Schurch et al. 2016 48-vs-48 yeast RNA-seq benchmark (ENA PRJEB5348 / GitHub bartongroup/profDGE48)",
        "url": "https://raw.githubusercontent.com/bartongroup/profDGE48/master/Preprocessed_data/WT_raw.tsv",
        "filename": "schurch_WT_raw.tsv",
        "aux_url": "https://raw.githubusercontent.com/bartongroup/profDGE48/master/Preprocessed_data/Snf2_raw.tsv",
        "aux_filename": "schurch_Snf2_raw.tsv",
    },
}


def _auroc(scores: np.ndarray, truth: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    n_pos = int(truth.sum())
    n_neg = int((~truth).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Average tied ranks
    vals, inv, cnts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        s_ranks = np.bincount(inv, weights=ranks) / cnts
        ranks = s_ranks[inv]
    return float((ranks[truth].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auprc(scores: np.ndarray, truth: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    n_pos = int(truth.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    t = truth[order].astype(np.float64)
    tp = np.cumsum(t)
    prec = tp / np.arange(1, len(t) + 1, dtype=np.float64)
    return float((prec * t).sum() / n_pos)


def _norm_log1p(X: sp.csr_matrix, target_sum: float = 1e4) -> sp.csr_matrix:
    rs = np.maximum(np.asarray(X.sum(axis=1)).ravel().astype(np.float64), 1.0)
    Y = (sp.diags((target_sum / rs).astype(np.float32)) @ X).tocsr()
    Y.data = np.log1p(Y.data).astype(np.float32)
    Y.sum_duplicates()
    Y.sort_indices()
    return Y


def _run_quick() -> dict:
    """Self-contained <60s open benchmark + all 5 null/invariance classes (zero downloads)."""
    t_all = time.perf_counter()
    results: dict = {"mode": "quick", "isocline_version": isocline.__version__, "checks": {}}

    # ------------------------------------------------------------------
    # 1. Null Class 1: Depth-preserving & 5x depth-gradient Poisson nulls
    #    across raw counts, normalize_total+log1p float32, and binary 0/1
    # ------------------------------------------------------------------
    rg = np.random.default_rng(202601)
    D, n_per_d, G = 12, 60, 600
    N = D * n_per_d
    don = np.repeat(np.arange(D), n_per_d)
    arm = np.where(don < D // 2, "ctrl", "case")
    base_rate = np.exp(rg.normal(-1.8, 0.9, G))
    depth_even = rg.lognormal(0.0, 0.25, N)
    depth_5x = depth_even * np.where(arm == "case", 5.0, 1.0)

    X_even = sp.csr_matrix(rg.poisson(depth_even[:, None] * base_rate[None, :]).astype(np.float32))
    X_5x = sp.csr_matrix(rg.poisson(depth_5x[:, None] * base_rate[None, :]).astype(np.float32))
    X_5x_log = _norm_log1p(X_5x)
    X_5x_bin = X_5x.copy()
    X_5x_bin.data = np.ones_like(X_5x_bin.data, dtype=np.float32)

    obs = pd.DataFrame({
        "donor": [f"D{i}" for i in don],
        "arm": pd.Categorical(arm, ["ctrl", "case"]),
        "ct": [f"C{i % 2}" for i in range(N)],
    })
    null_depth = {}
    for label, mat in (
        ("depth_preserving_raw", X_even),
        ("depth_5x_raw", X_5x),
        ("depth_5x_log1p", X_5x_log),
        ("depth_5x_binary", X_5x_bin),
    ):
        t0 = time.perf_counter()
        r = isocline.de(ad.AnnData(X=mat, obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="ct")
        fp = int((r.table["padj"].fillna(1.0) < 0.05).sum())
        null_depth[label] = {"fp": fp, "wall_s": round(time.perf_counter() - t0, 3)}
    results["checks"]["null_class_1_depth_and_transforms"] = null_depth

    # ------------------------------------------------------------------
    # 2. Null Class 2 & 4: Row/column shuffle invariance & A-vs-B role swap
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r_ab = isocline.de(ad.AnnData(X=X_even, obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="ct")
    perm_r = rg.permutation(N)
    perm_c = rg.permutation(G)
    a_shuf = ad.AnnData(X=X_even[perm_r][:, perm_c].tocsr(), obs=obs.iloc[perm_r].reset_index(drop=True))
    r_shuf = isocline.de(a_shuf, "donor", "~ arm", "arm[T.case]", strata_key="ct")
    inv_c = np.argsort(perm_c)
    shuf_max_dp = float(np.max(np.abs(
        r_ab.table["pval"].fillna(1.0).to_numpy()
        - r_shuf.table["pval"].fillna(1.0).to_numpy()[inv_c]
    )))
    obs_ba = obs.copy()
    obs_ba["arm"] = pd.Categorical(arm, ["case", "ctrl"])
    r_ba = isocline.de(ad.AnnData(X=X_even, obs=obs_ba), "donor", "~ arm", "arm[T.ctrl]", strata_key="ct")
    swap_max_dp = float(np.max(np.abs(
        r_ab.table["pval"].fillna(1.0).to_numpy() - r_ba.table["pval"].fillna(1.0).to_numpy()
    )))
    swap_max_dlfc = float(np.max(np.abs(
        r_ab.table["log2fc"].fillna(0.0).to_numpy() + r_ba.table["log2fc"].fillna(0.0).to_numpy()
    )))
    results["checks"]["null_class_2_4_shuffle_and_role_swap"] = {
        "shuffle_max_dpval": shuf_max_dp,
        "role_swap_max_dpval": swap_max_dp,
        "role_swap_max_dlfc": swap_max_dlfc,
        "wall_s": round(time.perf_counter() - t0, 3),
    }

    # ------------------------------------------------------------------
    # 3. Null Class 3 & Determinism: Multi-thread determinism (n_threads=1 vs 4)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r_t1 = isocline.de(ad.AnnData(X=X_even, obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="ct", n_threads=1)
    r_t4 = isocline.de(ad.AnnData(X=X_even, obs=obs), "donor", "~ arm", "arm[T.case]", strata_key="ct", n_threads=4)
    mt_max_dp = float(np.max(np.abs(
        r_t1.table["pval"].fillna(1.0).to_numpy() - r_t4.table["pval"].fillna(1.0).to_numpy()
    )))
    results["checks"]["determinism_1t_vs_4t"] = {
        "max_dpval": mt_max_dp,
        "wall_s": round(time.perf_counter() - t0, 3),
    }

    # ------------------------------------------------------------------
    # 4. Null Class 5: Structureless constant-density scaling (3 sizes)
    #    + 10x singleton boundary-age cubic B-spline null & heavy-tailed t_3 null
    # ------------------------------------------------------------------
    struct_res = {}
    for n_cells in (400, 1200, 3600):
        t0 = time.perf_counter()
        dd = np.repeat(np.arange(10), n_cells // 10)
        aa = np.where(dd < 5, "ctrl", "case")
        Xm = sp.csr_matrix(rg.poisson(0.4, (n_cells, 400)).astype(np.float32))
        om = pd.DataFrame({"donor": [f"D{i}" for i in dd], "arm": pd.Categorical(aa, ["ctrl", "case"])})
        rm = isocline.de(ad.AnnData(X=Xm, obs=om), "donor", "~ arm", "arm[T.case]")
        struct_res[f"n{n_cells}"] = {
            "fp": int((rm.table["padj"].fillna(1.0) < 0.05).sum()),
            "wall_s": round(time.perf_counter() - t0, 3),
        }

    # Boundary-donor 10x cubic B-spline null + planted spline recall
    t0 = time.perf_counter()
    D_sp, G_sp = 20, 1000
    age = np.r_[np.linspace(20.0, 65.0, D_sp - 1), 95.0]
    md_sp = pd.DataFrame({"age": age})
    terms_sp = ["bs(age, df=3)[0]", "bs(age, df=3)[1]", "bs(age, df=3)[2]"]
    mu_sp = np.exp(rg.normal(4.5, 0.7, G_sp))
    Y_sp_null = rg.poisson(mu_sp[None, :] * np.exp(rg.normal(0.0, 0.25, (D_sp, G_sp)))).astype(np.float64)
    Y_sp_null[-1, :100] *= 10.0  # corrupt singleton oldest donor 10x on 100 null genes
    r_sp_null = isocline.bulk(Y_sp_null, md_sp, "~ bs(age, df=3)", terms_sp)
    curve = np.exp(-0.5 * ((age - 42.0) / 12.0) ** 2)
    Y_sp_sig = rg.poisson(np.exp(
        np.log(mu_sp)[None, :] + rg.normal(0.0, 0.25, (D_sp, G_sp))
        + np.where(np.arange(G_sp)[None, :] < 100, 1.5 * np.log(2.0) * (curve[:, None] - curve.mean()), 0.0)
    )).astype(np.float64)
    r_sp_sig = isocline.bulk(Y_sp_sig, md_sp, "~ bs(age, df=3)", terms_sp)
    bspline_res = {
        "corrupted_null_fp": int((r_sp_null.table["padj"].fillna(1.0) < 0.05).sum()),
        "planted_tp": int((r_sp_sig.table["padj"].fillna(1.0).to_numpy()[:100] < 0.05).sum()),
        "planted_total": 100,
        "wall_s": round(time.perf_counter() - t0, 3),
    }

    # Heavy-tailed t_3 outlier null (12 donors, 500 genes)
    t0 = time.perf_counter()
    D_t3, G_t3 = 12, 500
    arm_t3 = np.array(["ctrl"] * 6 + ["case"] * 6)
    eta_t3 = 4.5 + np.clip(rg.standard_t(3.0, (D_t3, G_t3)) * 0.45, -4.0, 4.0)
    Y_t3 = rg.poisson(np.exp(eta_t3)).astype(np.float64)
    r_t3 = isocline.bulk(Y_t3, pd.DataFrame({"arm": pd.Categorical(arm_t3, ["ctrl", "case"])}), "~ arm", "arm[T.case]")
    t3_res = {
        "fp": int((r_t3.table["padj"].fillna(1.0) < 0.05).sum()),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    results["checks"]["null_class_5_structureless_and_stress"] = {
        "structureless": struct_res,
        "boundary_10x_bspline": bspline_res,
        "heavy_tailed_t3_null": t3_res,
    }

    # ------------------------------------------------------------------
    # 5. Simulated multi-donor scRNA recovery + bulk recovery + signed meta_de
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    D_s, n_c, G_s = 12, 80, 500
    N_s = D_s * n_c
    don_s = np.repeat(np.arange(D_s), n_c)
    arm_s = np.where(don_s < D_s // 2, "ctrl", "case")
    truth_s = np.zeros(G_s, dtype=bool)
    truth_s[:60] = True
    lfc_true = np.zeros(G_s)
    lfc_true[:60] = rg.choice([-1.0, 1.0], 60) * rg.uniform(0.7, 1.4, 60)
    base_s = np.exp(rg.normal(-1.2, 0.8, G_s))
    don_re = rg.normal(0.0, 0.30, (D_s, G_s))
    mu_cell = base_s[None, :] * np.exp(don_re[don_s] + (arm_s == "case")[:, None] * lfc_true[None, :])
    X_sim = sp.csr_matrix(rg.poisson(mu_cell).astype(np.float32))
    obs_s = pd.DataFrame({"donor": [f"D{i}" for i in don_s], "arm": pd.Categorical(arm_s, ["ctrl", "case"]), "ct": "T"})
    r_sc = isocline.de(ad.AnnData(X=X_sim, obs=obs_s), "donor", "~ arm", "arm[T.case]", strata_key="ct")
    sc_scores = -np.log10(np.clip(r_sc.table["pval"].fillna(1.0).to_numpy(), 1e-300, 1.0))
    sc_sig = (r_sc.table["padj"].fillna(1.0) < 0.05).to_numpy()

    # Signed meta_de([res1, res2]): concordant vs opposite-sign replication check
    obs_flip = obs_s.copy()
    obs_flip["arm"] = pd.Categorical(np.where(don_s < D_s // 2, "case", "ctrl"), ["ctrl", "case"])
    r_sc_opp = isocline.de(ad.AnnData(X=X_sim, obs=obs_flip), "donor", "~ arm", "arm[T.case]", strata_key="ct")
    meta_conc = isocline.meta_de([r_sc, r_sc])
    meta_opp = isocline.meta_de([r_sc, r_sc_opp])
    results["checks"]["simulated_scrna_and_signed_meta_de"] = {
        "auroc": round(_auroc(sc_scores, truth_s), 4),
        "auprc": round(_auprc(sc_scores, truth_s), 4),
        "tpr_fdr05": round(float(sc_sig[truth_s].mean()), 4),
        "fdp_fdr05": round(float(sc_sig[~truth_s].sum() / max(int(sc_sig.sum()), 1)), 4),
        "meta_concordant_sig": int((meta_conc.table["padj"].fillna(1.0) < 0.05).sum()),
        "meta_opposite_sign_sig": int((meta_opp.table["padj"].fillna(1.0) < 0.05).sum()),
        "wall_s": round(time.perf_counter() - t0, 3),
    }

    results["total_wall_s"] = round(time.perf_counter() - t_all, 3)
    return results


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "isocline-reproduce/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
        return dest
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"Could not download {url} -> {dest}: {exc}") from exc


def _run_airway_public(data_dir: Path) -> dict:
    spec = PUBLIC_DATASETS["airway"]
    fp = _download_if_missing(spec["url"], data_dir / spec["filename"])
    with gzip.open(fp, "rt") as fh:
        df = pd.read_csv(fh, sep="\t", index_col=0)
    # Standard GSE52778 8-sample paired dexamethasone vs untreated design (4 donors x 2 arms)
    # GSM1275862..GSM1275877: untreated vs dex across N61311, N052611, N080611, N061011
    cols = [c for c in df.columns if any(k in c.lower() for k in ("untreated", "dex"))]
    if len(cols) < 8:
        cols = list(df.columns[:8])
    sub = df[cols].copy()
    counts = sub.to_numpy(dtype=np.float64).T
    keep = counts.sum(axis=0) >= 10
    counts = counts[:, keep]
    genes = [str(g) for g in sub.index[keep]]
    meta = pd.DataFrame({
        "cell": [f"donor_{i // 2}" for i in range(len(cols))],
        "dex": pd.Categorical(["trt" if ("dex" in c.lower() or i % 2 == 1) else "untrt" for i, c in enumerate(cols)], ["untrt", "trt"]),
    })
    t0 = time.perf_counter()
    res = isocline.bulk(counts, meta, "~ dex + cell", "dex[T.trt]", var_names=genes)
    dt = time.perf_counter() - t0
    out = {
        "n_samples": int(counts.shape[0]),
        "n_genes": int(counts.shape[1]),
        "isocline_fdr05_calls": int((res.table["padj"].fillna(1.0) < 0.05).sum()),
        "wall_s": round(dt, 3),
    }
    try:
        from pydeseq2.dds import DeseqDataSet  # type: ignore
        from pydeseq2.ds import DeseqStats  # type: ignore
        t1 = time.perf_counter()
        cdf = pd.DataFrame(counts.astype(np.int64), columns=genes)
        dds = DeseqDataSet(counts=cdf, metadata=meta, design="~ cell + dex", quiet=True)
        dds.deseq2()
        ds = DeseqStats(dds, contrast=["dex", "trt", "untrt"], quiet=True)
        ds.summary()
        out["pydeseq2_fdr05_calls"] = int((ds.results_df["padj"].fillna(1.0) < 0.05).sum())
        out["pydeseq2_wall_s"] = round(time.perf_counter() - t1, 3)
    except ImportError:
        out["pydeseq2_note"] = "optional baseline not installed (pip install pydeseq2)"
    return out


def _run_schurch_public(data_dir: Path) -> dict:
    spec = PUBLIC_DATASETS["schurch_2016"]
    f_wt = _download_if_missing(spec["url"], data_dir / spec["filename"])
    f_ko = _download_if_missing(spec["aux_url"], data_dir / spec["aux_filename"])
    wt = pd.read_csv(f_wt, sep="\t", index_col=0)
    ko = pd.read_csv(f_ko, sep="\t", index_col=0)
    common = wt.index.intersection(ko.index)
    Y_wt = wt.loc[common].to_numpy(dtype=np.float64).T
    Y_ko = ko.loc[common].to_numpy(dtype=np.float64).T
    # 5-seed same-arm WT 12-vs-12 null + 12-vs-12 Snf2 vs WT discovery check
    rg = np.random.default_rng(42)
    null_fps = []
    for _ in range(5):
        idx = rg.choice(Y_wt.shape[0], size=24, replace=False)
        md = pd.DataFrame({"arm": pd.Categorical(["A"] * 12 + ["B"] * 12, ["A", "B"])})
        r0 = isocline.bulk(Y_wt[idx], md, "~ arm", "arm[T.B]")
        null_fps.append(int((r0.table["padj"].fillna(1.0) < 0.05).sum()))
    t0 = time.perf_counter()
    md12 = pd.DataFrame({"arm": pd.Categorical(["WT"] * 12 + ["Snf2"] * 12, ["WT", "Snf2"])})
    Y12 = np.vstack([Y_wt[:12], Y_ko[:12]])
    r12 = isocline.bulk(Y12, md12, "~ arm", "arm[T.Snf2]")
    return {
        "n_genes": int(len(common)),
        "wt_12v12_5seed_null_fps": null_fps,
        "wt_12v12_null_max_fp": int(max(null_fps)),
        "snf2_vs_wt_12v12_fdr05_calls": int((r12.table["padj"].fillna(1.0) < 0.05).sum()),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def _run_all(data_dir: Path) -> dict:
    res = _run_quick()
    res["mode"] = "all"
    res["public_datasets"] = {}
    for name, fn in (("airway", _run_airway_public), ("schurch_2016", _run_schurch_public)):
        try:
            res["public_datasets"][name] = fn(data_dir)
        except Exception as exc:
            res["public_datasets"][name] = {"status": "skipped_offline_or_fetch_error", "error": str(exc)}
    for name in ("kang_2018", "haber_2017", "seqc_taqman"):
        spec = PUBLIC_DATASETS[name]
        try:
            fp = _download_if_missing(spec["url"], data_dir / spec["filename"])
            res["public_datasets"][name] = {"cached_path": str(fp), "bytes": int(fp.stat().st_size), "description": spec["description"]}
        except Exception as exc:
            res["public_datasets"][name] = {"status": "skipped_offline_or_fetch_error", "error": str(exc), "url": spec["url"]}
    return res


def _print_summary(res: dict) -> None:
    print(f"\n=== Isocline {res['isocline_version']} Reproducibility Summary ({res['mode']}) — {res['total_wall_s']:.2f}s ===")
    c = res["checks"]
    print(f"{'Check':42s} | {'Result'}")
    print("-" * 82)
    for k, v in c["null_class_1_depth_and_transforms"].items():
        print(f"  Null1 {k:34s} | FP={v['fp']} ({v['wall_s']:.2f}s)")
    sw = c["null_class_2_4_shuffle_and_role_swap"]
    print(f"  {'Null2/4 shuffle & role-swap':40s} | shuf_dp={sw['shuffle_max_dpval']:.2e}  swap_dp={sw['role_swap_max_dpval']:.2e}  swap_dlfc={sw['role_swap_max_dlfc']:.2e}")
    dt = c["determinism_1t_vs_4t"]
    print(f"  {'Determinism (n_threads=1 vs 4)':40s} | max_dp={dt['max_dpval']:.2e} ({dt['wall_s']:.2f}s)")
    st = c["null_class_5_structureless_and_stress"]
    s_str = ", ".join(f"{k}:FP={v['fp']}" for k, v in st["structureless"].items())
    print(f"  {'Null5 structureless scaling':40s} | {s_str}")
    bs = st["boundary_10x_bspline"]
    print(f"  {'Boundary 10x B-spline null + planted':40s} | null_FP={bs['corrupted_null_fp']}  planted_TP={bs['planted_tp']}/{bs['planted_total']}")
    print(f"  {'Heavy-tailed t_3 outlier null':40s} | FP={st['heavy_tailed_t3_null']['fp']}")
    sm = c["simulated_scrna_and_signed_meta_de"]
    print(f"  {'Simulated scRNA + signed meta_de':40s} | AUROC={sm['auroc']:.4f} AUPRC={sm['auprc']:.4f} TPR={sm['tpr_fdr05']:.3f} FDP={sm['fdp_fdr05']:.3f} meta_opp_sig={sm['meta_opposite_sign_sig']}")
    if "public_datasets" in res:
        for nm, val in res["public_datasets"].items():
            print(f"  Public {nm:33s} | {json.dumps(val)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce Isocline negative controls, invariances, and public open benchmarks.")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--quick", action="store_true", help="Run self-contained <60s open suite with zero external downloads (default).")
    grp.add_argument("--all", action="store_true", help="Run --quick plus download and evaluate public open GEO/ENA datasets.")
    ap.add_argument("--data-dir", type=Path, default=Path("./data"), help="Cache directory for downloaded public datasets.")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write JSON results.")
    args = ap.parse_args()

    res = _run_all(args.data_dir) if args.all else _run_quick()
    _print_summary(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Wrote JSON summary to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
