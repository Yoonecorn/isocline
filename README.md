# Isocline

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/42aa9c49-63d6-4386-b755-67e4f73e2cb3

**Donor-replicated differential expression for single-cell and bulk RNA-seq with nothing to tune.**

Isocline treats each donor as the unit of biological replication while modeling how expression changes across cellular states. It controls false discoveries under donor heterogeneity, unequal sequencing depth, and compositional shifts without manual clustering or dataset-specific tuning.

![Isocline accuracy, false-positive control, scaling, and workflow](figures/isocline_overview.png)

## Install

```bash
pip install isocline
```

Requires Python 3.10 or later with NumPy, SciPy, pandas, patsy, and statsmodels (`anndata` is optional and needed only for `AnnData` inputs). Prebuilt C++ extensions run in parallel on Linux (with automatic AVX2 and AVX-512 dispatch), macOS (native C++ threads, no OpenMP setup needed), and Windows.

## Quick Start

### Single-cell RNA-seq (`AnnData`, backed `.h5ad`, or `.pbx`)

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("cohort.h5ad")
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + sex",
    contrast="condition[T.disease]",
)
print(res.table[["gene", "log2fc", "padj", "padj_disp"]].head())
```

Pass `strata_key="cell_type"` to use existing cell-type labels, `block="patient_id"` for paired or repeated-measures designs, or `basis="X_pca"` when resolving continuous gradients without discrete marker gaps. Both `isocline.de` and `isocline.bulk` also read `.pbx` files directly (local paths, URLs, lists of files, or manifest files with cell masks) without installing extra packages.

```python
res = isocline.de(
    ["study_a.pbx", "study_b.pbx"],
    donor_key="donor",
    formula="~ condition",
    contrast="condition[T.case]",
)
```

### Bulk RNA-seq and cross-study meta-analysis

```python
# Bulk count matrix (samples x genes) with sample metadata DataFrame
bulk_res = isocline.bulk(counts, metadata, formula="~ condition + batch", contrast="condition[T.treated]")

# Cross-study meta-analysis across cohorts with partial or non-overlapping gene panels
meta_res = isocline.meta_de([res_study_1, res_study_2])
```

## Why Use Isocline

- **Calibrated when per-cell tests fail:** Models each donor as an independent replicate with empirical-Bayes variance calibration, staying near the nominal error rate across real donor shuffles, library-size shifts, and skewed covariates (zero false calls across six of nine null suites in the figure above; unstratified mouse-muscle shuffles where arms differ in age average 71 calls, dropping to zero when balanced for age and sex).
- **Strong ranking across single-cell and bulk data:** Reaches 0.566 mean top-500 agreement with pseudobulk `edgeR-QLF` across five real multi-donor single-cell cohorts (0.584 on the cell-state average), 0.93 AUPRC on simulated multi-donor cells, and matches `limma-voom` on small bulk cohorts (0.584 vs 0.583 AUPRC across 24 draws).
- **Mean and variance shifts in one pass:** Alongside standard differential expression (`padj`), single-cell contrasts with four or more donors report biological variance shifts (`padj_disp`) that catch bimodal or split-state genes whose average expression stays flat.
- **Handles real-world inputs cleanly:** Automatically recovers raw molecule counts from library-normalized or `log1p`-transformed matrices, handles binary `0/1` matrices, and supports arbitrary design formulas, splines, multi-row contrasts, and nullable pandas columns.
- **Scales to million-cell atlases on CPU:** Uses every cell without subsampling, running a real human gut cohort in 11.7 seconds, streaming backed disk files in 0.5 GiB of memory, and fitting 2 million simulated cells (40 genes per cell, 500 donors, 50 states, 6 covariates) in 3.6 minutes and 4.0 GiB on 16 CPU threads.

## How It Works

Isocline first builds an arm-blind cellular state partition from expression alone, keeping the test contrast hidden so clustering cannot create false discoveries. Within each state and across the cell-state average, it fits a donor-replicated log-normal-Poisson model that separates sequencing shot noise from between-donor biological variance. It then calibrates each gene against its own finite-sample null using robust leverage-adjusted variance estimates, and combines per-state and global evidence without dataset-specific tuning.

## Scope and Notes

- **Single-replicate arms:** Because leverage-adjusted calibration protects against a single donor driving a contrast, comparing one treated donor against many controls is intentionally conservative; replicated designs (two or more donors per arm) keep full power.
- **Dispersion testing:** `pval_disp` and `padj_disp` are computed for single-cell single-degree-of-freedom contrasts with at least four donors and return `NaN` for bulk data or smaller cohorts.
- **Full history and detailed tradeoffs:** See [CHANGELOG.md](CHANGELOG.md) for every past release, historical benchmark tables, and detailed tradeoff notes.

## Citation and License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{tarashansky2026isocline,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {Isocline: Zero-Tuning Donor-Aware Continuous Single-Cell and Bulk Differential Expression},
  year    = {2026},
  url     = {https://github.com/openevidence/isocline},
  note    = {Corresponding author: OpenEvidence}
}
```
