"""Joint directional meta-analysis across independent studies or fitted IsoclineResult objects.

Supports:
1. Combining fitted `IsoclineResult` objects directly: `meta_de([res1, res2])` or `meta_de({"s1": res1, "s2": res2})`.
2. Jointly fitting independent `dict[str, AnnData]` studies with automatic symbol matching (`links=None`),
   explicit cross-vocabulary locus correspondence (`links={...}` / DataFrame), or strictly private unlinked
   features (`links={}`).
3. Signed directional meta-analysis (signed Stouffer + inverse-variance fixed effects + DerSimonian-Laird
   random effects + Cochran's Q, I^2, tau^2, directional concordance, and signed 2-study partial conjunction),
   so opposite-sign studies never falsely pass directional replication.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import special
from scipy import sparse, stats

from .api import IsoclineResult, _resolve_adata_layer, _stat_from_pval_and_wald, de
from ._backends import resolve_backend, scoped_threads
from ._scale import linear_scale


@dataclass
class MetaResult:
    """One row per shared/private gene unit, a complete feature map, and the independent study fits."""
    table: pd.DataFrame
    feature_map: pd.DataFrame
    studies: dict[str, IsoclineResult]


def _key(study, loci):
    return json.dumps([study, *loci], ensure_ascii=False, separators=(',', ':'))


def _plan(panels, links, *, bare_when_singleton_locus: bool = False):
    """Union overlapping locus sets without assigning a molecule to two units."""
    parent, size, atoms = {}, {}, {}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = root(a), root(b)
        if a == b:
            return
        if size[b] > size[a]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    for study, local in panels.items():
        if len(set(local)) != len(local) or not all(isinstance(x, str) and x for x in local):
            raise ValueError('Each study needs distinct, nonempty string feature IDs')
        for name in local:
            key = study, name
            ids = links.get(key)
            if ids is None:
                atoms[key] = ()
                continue
            ids = (ids,) if isinstance(ids, str) else tuple(ids)
            if not ids or not all(isinstance(x, str) and x for x in ids):
                raise ValueError(f'Expected nonempty locus IDs for {key!r}')
            ids = atoms[key] = tuple(sorted(set(ids)))
            for x in ids:
                parent.setdefault(x, x)
                size.setdefault(x, 1)
                join(x, ids[0])
    unknown = set(links).difference(atoms)
    if unknown:
        raise ValueError(f'Unknown study or feature in links: {next(iter(unknown))!r}')

    present, family = defaultdict(set), defaultdict(list)
    for (s, _), ids in atoms.items():
        if ids:
            present[s, root(ids[0])].update(ids)
    for x in parent:
        family[root(x)].append(x)

    def _fmt(loci_list):
        if bare_when_singleton_locus and len(loci_list) == 1:
            return loci_list[0]
        return _key(None, loci_list)

    support = {k: _fmt(sorted(v)) for k, v in present.items()}
    members = {k: _fmt(sorted(v)) for k, v in family.items()}
    answer = []
    for (s, f), ids in atoms.items():
        if ids:
            r = root(ids[0])
            group, unit = members[r], support[s, r]
        else:
            group = unit = _key(s, [f])
        answer.append((s, f, ids, group, unit))
    return pd.DataFrame(answer, columns=['study', 'feature', 'loci', 'family', 'gene'])


def _coarsen(X, labels):
    """Every raw column contributes once. Do not create a zero-padded union."""
    if not hasattr(X, 'shape') or len(X.shape) != 2 or X.shape[1] != len(labels):
        raise ValueError('Each matrix needs one column per feature')
    if sparse.issparse(X):
        a = X.tocoo(copy=False)
        values = a.data
    else:
        values = a = np.asarray(X)
    if values.dtype.kind not in 'biuf' or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Use nonnegative counts before coarsening')
    is_int = bool(np.all(values == np.rint(values)))
    if not is_int:
        raise ValueError('Use raw nonnegative integer counts before coarsening')
    a = a.astype(np.float64, copy=False)
    depth = np.asarray(a.sum(axis=1)).ravel()
    if np.any(depth >= 2 ** (np.finfo(np.float64).nmant + 1)):
        raise ValueError('A row total is too large for exact float64 arithmetic')
    codes, keys = pd.factorize(labels, sort=True)
    H = sparse.csr_matrix((np.ones(len(codes)), codes, np.arange(len(codes) + 1)), shape=(len(codes), len(keys)))
    Y = (a.tocsr() @ H).tocsr() if sparse.issparse(a) else (H.T @ a.T).T
    if sparse.issparse(Y):
        Y.sort_indices()
    if not np.array_equal(depth, np.asarray(Y.sum(axis=1)).ravel()):
        raise ArithmeticError('Feature coarsening changed molecule totals')
    return Y, np.asarray(keys)


def _bh(x: np.ndarray) -> np.ndarray:
    use = np.isfinite(x)
    y = x.copy()
    if use.any():
        y[use] = stats.false_discovery_control(np.clip(x[use], 0.0, 1.0), method='bh')
    return y


def _combine(fits: dict[str, IsoclineResult]) -> pd.DataFrame:
    """Signed directional meta-analysis (Stouffer + IVW fixed & DerSimonian-Laird random effects + Q/I2/concordance)."""
    parts = []
    for s, f in fits.items():
        df = f.table.copy()
        df['study'] = s
        parts.append(df)
    rows = pd.concat(parts, ignore_index=True)
    code, keys = pd.factorize(rows['gene'].astype(str), sort=True)
    g = len(keys)
    seen = np.bincount(code, minlength=g)

    se_all = rows['se'].to_numpy(dtype=np.float64)
    p_all = rows['pval'].to_numpy(dtype=np.float64)
    b_all = rows['log2fc'].to_numpy(dtype=np.float64)
    ev_all = rows['evidence'].to_numpy(dtype=np.float64) if 'evidence' in rows.columns else None
    ok = np.isfinite(se_all) & (se_all > 0.0) & np.isfinite(p_all) & (p_all >= 0.0) & (p_all <= 1.0) & np.isfinite(b_all)
    p, b, se, j = p_all[ok], b_all[ok], se_all[ok], code[ok]
    ev = ev_all[ok] if ev_all is not None else None

    def total(x):
        return np.bincount(j, weights=x, minlength=g)

    times = np.bincount(j, minlength=g)
    active, repeated = times > 0, times >= 2

    # 1. Exact per-study signed z-scores (unclamped even at p < 1e-300!)
    z_i = _stat_from_pval_and_wald(p, b, se, ev, q=1)
    z_i = np.where(np.isfinite(z_i), z_i, 0.0)

    # 2. Signed Stouffer combined directional p-value (singleton recovers exact study pval!)
    z_stouffer = np.full(g, np.nan)
    z_stouffer[active] = total(z_i)[active] / np.sqrt(times[active].astype(np.float64))
    p_stouffer = np.full(g, np.nan)
    p_stouffer[active] = np.clip(2.0 * stats.norm.sf(np.abs(z_stouffer[active])), 0.0, 1.0)
    single = times[j] == 1
    p_stouffer[j[single]] = p[single]

    # 3. Inverse-variance fixed effects (FE) & DerSimonian-Laird random effects (RE) + Q, I2, tau2
    w = 1.0 / (se * se)
    sum_w = total(w)
    sum_w2 = total(w * w)
    fe_b = np.full(g, np.nan)
    fe_se = np.full(g, np.nan)
    fe_b[active] = total(w * b)[active] / sum_w[active]
    fe_se[active] = 1.0 / np.sqrt(sum_w[active])

    resid2 = np.where(active[j], (b - fe_b[j]) ** 2, 0.0)
    Q = total(w * resid2)
    df = np.maximum(times - 1, 0).astype(np.float64)
    I2 = np.zeros(g, dtype=np.float64)
    has_q = repeated & (Q > 0.0)
    I2[has_q] = np.clip((Q[has_q] - df[has_q]) / Q[has_q], 0.0, 1.0)
    I2[~active] = np.nan
    Q[~active] = np.nan

    denom_dl = sum_w - np.where(sum_w > 0.0, sum_w2 / np.where(sum_w > 0.0, sum_w, 1.0), 0.0)
    tau2 = np.zeros(g, dtype=np.float64)
    re_ok = repeated & (denom_dl > 0.0)
    tau2[re_ok] = np.maximum(0.0, (Q[re_ok] - df[re_ok]) / denom_dl[re_ok])
    tau2[~active] = np.nan

    w_re = 1.0 / (se * se + np.where(np.isfinite(tau2[j]), tau2[j], 0.0))
    sum_wre = total(w_re)
    re_b = np.full(g, np.nan)
    re_se = np.full(g, np.nan)
    re_p = np.full(g, np.nan)
    re_b[active] = total(w_re * b)[active] / sum_wre[active]
    re_se[active] = 1.0 / np.sqrt(sum_wre[active])
    re_p[active] = np.clip(2.0 * stats.norm.sf(np.abs(re_b[active]) / np.maximum(re_se[active], 1e-300)), 0.0, 1.0)
    re_p[j[single]] = p[single]

    # 4. Signed directional partial-conjunction p-value (Benjamini-Heller 2008 Fisher r=2/k):
    #    Drop the single smallest one-sided p-value per direction and combine the remaining (k - 1)
    #    one-sided p-values via Fisher's chi2_{2(k-1)} survival. At k == 2 this reduces identically
    #    to the 2nd-smallest directional p-value; at k >= 3 it recovers shared signals across >= 2
    #    studies without letting a single-study spike or opposite-sign pair pass.
    p_pos = np.clip(np.where(b > 0.0, 0.5 * p, np.where(b < 0.0, 1.0 - 0.5 * p, 0.5)), 1e-300, 1.0)
    p_neg = np.clip(np.where(b < 0.0, 0.5 * p, np.where(b > 0.0, 1.0 - 0.5 * p, 0.5)), 1e-300, 1.0)
    rep = np.full(g, np.nan)
    if np.any(repeated):
        starts = np.cumsum(times) - times
        idx1 = starts[repeated]
        ord_pos = np.lexsort((p_pos, j))
        ord_neg = np.lexsort((p_neg, j))
        f_pos_all = total(-2.0 * np.log(p_pos))[repeated]
        f_neg_all = total(-2.0 * np.log(p_neg))[repeated]
        f_pos_rem = np.maximum(f_pos_all - (-2.0 * np.log(p_pos[ord_pos[idx1]])), 0.0)
        f_neg_rem = np.maximum(f_neg_all - (-2.0 * np.log(p_neg[ord_neg[idx1]])), 0.0)
        df_rem = 2.0 * (times[repeated] - 1.0)
        r_pos = special.chdtrc(df_rem, f_pos_rem)
        r_neg = special.chdtrc(df_rem, f_neg_rem)
        rep[repeated] = np.minimum(1.0, 2.0 * np.minimum(r_pos, r_neg))

    pos = total((b > 0.0).astype(np.float64)).astype(int)
    neg = total((b < 0.0).astype(np.float64)).astype(int)
    concordant = np.zeros(g, dtype=bool)
    concordant[active] = (pos[active] == times[active]) | (neg[active] == times[active])

    return pd.DataFrame(dict(
        gene=keys,
        n_studies=seen,
        measured=seen,
        tested=times,
        positive=pos,
        negative=neg,
        concordant=concordant,
        log2fc=fe_b,
        se=fe_se,
        mean_log2fc=fe_b,
        log2fc_re=re_b,
        se_re=re_se,
        Q=Q,
        I2=I2,
        tau2=tau2,
        stat=z_stouffer,
        pval=p_stouffer,
        padj=_bh(p_stouffer),
        pval_re=re_p,
        padj_re=_bh(re_p),
        pval_two_studies=rep,
        padj_two_studies=_bh(rep),
    ))


def _normalize_links(links):
    if links is None:
        return None
    if isinstance(links, pd.DataFrame):
        cols = list(links.columns)
        if not {'study', 'feature', 'locus'}.issubset(cols):
            raise ValueError("DataFrame links must contain columns 'study', 'feature', and 'locus'")
        out = defaultdict(list)
        for s, f, loc in zip(links['study'], links['feature'], links['locus']):
            out[(str(s), str(f))].append(str(loc))
        return {k: tuple(v) for k, v in out.items()}
    return links


def _is_result_obj(obj) -> bool:
    return isinstance(obj, IsoclineResult) or (hasattr(obj, 'table') and isinstance(getattr(obj, 'table'), pd.DataFrame) and {'gene', 'log2fc', 'se', 'pval'}.issubset(getattr(obj, 'table').columns))


def _oriented_fit(obj, donor_key, formula, contrast, block, strata_key, lfc_threshold, backend, n_threads=None):
    factor, numerator, denominator = contrast
    levels = pd.Categorical(obj.obs[factor]).categories.astype(str)
    if not levels.is_unique:
        raise ValueError('Contrast levels must be distinguishable by their string labels')
    i, j = levels.get_indexer([numerator, denominator])
    if min(i, j) < 0:
        raise ValueError('Both contrast levels must occur in every study')
    reverse = i < j
    direction = (factor, denominator, numerator) if reverse else contrast
    fit = de(obj, donor_key, formula, direction, block=block, strata_key=strata_key, lfc_threshold=lfc_threshold, backend=backend, n_threads=n_threads)
    if reverse:
        for c in ('log2fc', 'log2fc_shrunk', 'peak_log2fc', 'stat'):
            if c in fit.table.columns:
                fit.table[c] = -fit.table[c]
        if fit.stratum_log2fc is not None:
            fit.stratum_log2fc = -fit.stratum_log2fc
            if fit.stratum_log2fc_shrunk is not None:
                fit.stratum_log2fc_shrunk = -fit.stratum_log2fc_shrunk
        fit.diagnostics['contrast_cols'] = [f'{factor}:{numerator}_vs_{denominator}']
    return fit


def _meta_from_results(studies_map: dict[str, IsoclineResult], links) -> MetaResult:
    for s, res in sorted(studies_map.items()):
        diag = getattr(res, 'diagnostics', None) or {}
        ccols = diag.get('contrast_cols')
        if isinstance(ccols, (list, tuple)) and len(ccols) > 1:
            raise ValueError(
                f"Directional meta_de requires scalar (q == 1) contrasts, but study {s!r} "
                f"has a multi-df contrast with {len(ccols)} columns ({list(ccols)!r})."
            )
        tab_chk = res.table
        if len(tab_chk) > 0:
            p_fin = np.isfinite(pd.to_numeric(tab_chk['pval'], errors='coerce').to_numpy(dtype=np.float64))
            b_fin = np.isfinite(pd.to_numeric(tab_chk['log2fc'], errors='coerce').to_numpy(dtype=np.float64))
            se_fin = np.isfinite(pd.to_numeric(tab_chk['se'], errors='coerce').to_numpy(dtype=np.float64))
            if np.any(p_fin) and not np.any(b_fin & se_fin):
                raise ValueError(
                    f"Directional meta_de requires scalar (q == 1) contrasts with finite log2fc and se, "
                    f"but study {s!r} has no finite scalar (log2fc, se) entries (multi-df contrast)."
                )
    norm_links = _normalize_links(links)
    panels = {s: [str(g) for g in res.table['gene']] for s, res in sorted(studies_map.items())}
    if norm_links is None:
        auto_links = {(s, f): f for s, cols in panels.items() for f in cols}
        bridge = _plan(panels, auto_links, bare_when_singleton_locus=True)
        return MetaResult(_combine(studies_map), bridge, studies_map)
    bridge = _plan(panels, norm_links, bare_when_singleton_locus=False)
    remapped = {}
    for s, rows in bridge.groupby('study', sort=True):
        f_to_g = dict(zip(rows['feature'], rows['gene']))
        res = studies_map[s]
        tab = res.table.copy()
        tab['gene'] = tab['gene'].astype(str).map(f_to_g)
        dups = tab.loc[tab['gene'].duplicated(keep=False), 'gene'].unique().tolist()
        if dups:
            raise ValueError(
                f"Within-study many-to-one links in study {s!r} map multiple pre-fitted features to the same "
                f"locus ({dups[0]!r}); pass raw AnnData studies to meta_de(..., links=...) so paralog counts "
                f"are pooled before fitting, or supply at most one feature per locus per study."
            )
        remapped[s] = SimpleNamespace(table=tab)
    return MetaResult(_combine(remapped), bridge, studies_map)


def meta_de(
    studies,
    donor_key: str | None = None,
    formula: str | None = None,
    contrast=None,
    *,
    links=None,
    block: str | None = None,
    strata_key: str | None = None,
    layer: str | None = None,
    lfc_threshold: float = 0.0,
    backend: str = 'auto',
    n_threads: int | None = None,
) -> MetaResult:
    """Signed directional meta-analysis across fitted `IsoclineResult`s or independent AnnData studies.

    Call either:
    - `isocline.meta_de([res1, res2, ...])` or `isocline.meta_de({"s1": res1, "s2": res2})` to combine
      already-fitted `IsoclineResult` objects directly; or
    - `isocline.meta_de({"s1": ad1, "s2": ad2}, donor_key, formula, contrast, ...)` to fit independent
      studies and combine them.

    When `links=None` (default), identical gene symbols are matched automatically across studies.
    Pass `links={}` to keep unlinked features strictly private, or a dict/DataFrame mapping `(study, feature)`
    to shared locus IDs for cross-vocabulary / cross-species correspondence.
    """
    # Mode 1: Sequence or dict of already-fitted IsoclineResult objects!
    if isinstance(studies, (list, tuple)):
        if not studies or not all(_is_result_obj(r) for r in studies):
            raise ValueError('When passing a sequence to meta_de, supply one or more fitted IsoclineResult objects')
        studies_map = {f'study_{i}': r for i, r in enumerate(studies)}
        return _meta_from_results(studies_map, links)
    if isinstance(studies, dict) and studies and all(_is_result_obj(v) for v in studies.values()):
        if not all(isinstance(s, str) and s for s in studies):
            raise ValueError('Supply nonempty string study names')
        return _meta_from_results(dict(studies), links)

    # Mode 2: dict[str, AnnData] raw/layer count studies
    if not isinstance(studies, dict) or not studies or not all(isinstance(s, str) and s for s in studies):
        raise ValueError('Supply named studies (dict[str, AnnData]) or fitted IsoclineResult objects')
    if donor_key is None or formula is None or contrast is None:
        raise TypeError("meta_de() requires 'donor_key', 'formula', and 'contrast' when given AnnData studies")
    if not (isinstance(contrast, tuple) and len(contrast) == 3 and all(isinstance(x, str) for x in contrast)):
        raise ValueError('Use an oriented (factor, numerator, denominator) contrast')
    if contrast[1] == contrast[2]:
        raise ValueError('Identical contrast levels')

    b = resolve_backend(backend)
    order = sorted(studies)
    resolved_mats = {}
    panels = {}
    for s in order:
        raw_x, gnames = _resolve_adata_layer(studies[s], layer)
        resolved_mats[s] = raw_x
        panels[s] = gnames

    norm_links = _normalize_links(links)
    if norm_links is None:
        auto_links = {(s, f): f for s, cols in panels.items() for f in cols}
        bridge = _plan(panels, auto_links, bare_when_singleton_locus=True)
    else:
        bridge = _plan(panels, norm_links, bare_when_singleton_locus=False)

    owners = set()
    for s in order:
        ids = studies[s].obs[donor_key if block is None else block]
        if ids.isna().any():
            raise ValueError('Every donor needs an ID')
        here = set(ids.astype(str))
        if owners.intersection(here):
            raise ValueError('A donor ID occurs in multiple studies; independence is required')
        owners.update(here)

    results = {}
    with scoped_threads(n_threads):
        for s, rows in bridge.groupby('study', sort=True):
            a = studies[s]
            x_mat = resolved_mats[s]
            # If 1-to-1 gene map with no merging (e.g. links=None), pass straight to linear_scale -> _oriented_fit
            # (supporting raw, log1p, or library-normalized counts cleanly!); if columns merge, coarsen raw counts!
            needs_merge = rows['gene'].nunique() < len(rows)
            if needs_merge:
                x_c, var = _coarsen(x_mat, rows['gene'])
            else:
                x_c = linear_scale(x_mat, native=b != 'numpy', single_cells=a.obs[donor_key].duplicated().any())
                var = np.asarray(rows['gene'].tolist())
            obj = SimpleNamespace(X=x_c, obs=a.obs, obs_names=a.obs.index, var_names=var, n_vars=len(var))
            results[s] = _oriented_fit(obj, donor_key, formula, contrast, block, strata_key, lfc_threshold, backend, n_threads=n_threads)
    return MetaResult(_combine(results), bridge, results)
