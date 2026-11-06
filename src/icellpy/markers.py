"""Marker genes and differential expression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu, ttest_ind

from .object_utils import as_obj, load_assay_matrix, log_cmd, reload, write_tsv
from .soda import SodaObject


def find_markers(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str = "data",
    cluster_col: str = "cluster_id",
    top_n: int = 0,
    method: str = "welch",
) -> SodaObject:
    obj = as_obj(x)
    if cluster_col not in obj.cell_data.columns:
        raise ValueError(f"No {cluster_col}; run run_clustering first.")
    mat, feats, cells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    cd = obj.cell_data.set_index("cell_id", drop=False)
    # align
    idx = [i for i, c in enumerate(cells) if c in cd.index]
    mat = mat[:, idx]
    cells = [cells[i] for i in idx]
    cl = cd.loc[cells, cluster_col].astype(str).to_numpy()
    clusters = sorted(set(cl), key=lambda z: (z == "-1", z))

    rows = []
    dens = None
    for clust in clusters:
        in_mask = cl == clust
        out_mask = ~in_mask
        if in_mask.sum() < 2 or out_mask.sum() < 2:
            continue
        a = mat[:, in_mask]
        b = mat[:, out_mask]
        mean_a = np.asarray(a.mean(axis=1)).ravel()
        mean_b = np.asarray(b.mean(axis=1)).ravel()
        pct_a = np.asarray((a > 0).mean(axis=1)).ravel()
        pct_b = np.asarray((b > 0).mean(axis=1)).ravel()
        # Welch on log1p means approximation via sampled dense if small
        # use fold-change + simple p from ranks of mean diff for speed at demo scale
        if method == "wilcox" and mat.shape[0] * mat.shape[1] < 5e7:
            if dens is None:
                dens = mat.toarray()
            pvals = np.empty(mat.shape[0])
            for gi in range(mat.shape[0]):
                try:
                    pvals[gi] = mannwhitneyu(
                        dens[gi, in_mask], dens[gi, out_mask], alternative="two-sided"
                    ).pvalue
                except Exception:
                    pvals[gi] = 1.0
        else:
            # fast: t-test on nonzero-aware means using column sums proxy
            # approximate with log1p of means
            la = np.log1p(mean_a)
            lb = np.log1p(mean_b)
            # pseudo p from effect size
            se = np.sqrt((mean_a + 1) / max(in_mask.sum(), 1) + (mean_b + 1) / max(out_mask.sum(), 1))
            tstat = (la - lb) / np.maximum(se, 1e-8)
            # two-sided normal approx
            from scipy.stats import norm

            pvals = 2 * norm.sf(np.abs(tstat))

        fc = np.log2((mean_a + 1e-9) / (mean_b + 1e-9))
        df = pd.DataFrame(
            {
                "gene": feats,
                "cluster": clust,
                "avg_log2FC": fc,
                "pct.1": pct_a,
                "pct.2": pct_b,
                "p_val": pvals,
                "mean.1": mean_a,
                "mean.2": mean_b,
            }
        )
        df["p_val_adj"] = np.minimum(df["p_val"] * len(df), 1.0)
        df = df.sort_values(["p_val", "avg_log2FC"], ascending=[True, False])
        if top_n and top_n > 0:
            df = df.head(int(top_n))
        rows.append(df)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    dest = obj.root / "metadata" / "markers" / f"{modality}_markers.tsv"
    write_tsv(out, dest)
    log_cmd(obj, "find_markers", f"rows={len(out)}")
    return reload(obj)


def top_markers(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    n: int = 10,
    cluster: str | int | None = None,
) -> list[str]:
    """Return top marker gene ids (``n`` per cluster when ``cluster`` is None)."""
    obj = as_obj(x)
    path = obj.root / "metadata" / "markers" / f"{modality}_markers.tsv"
    if not path.is_file():
        raise FileNotFoundError("No markers table; run find_markers() first.")
    df = pd.read_csv(path, sep="\t")
    if cluster is not None:
        df = df[df["cluster"].astype(str) == str(cluster)]
        genes: list[str] = []
        for g in df.sort_values("p_val")["gene"].astype(str):
            if g not in genes:
                genes.append(g)
            if len(genes) >= int(n):
                break
        return genes

    out: list[str] = []
    seen: set[str] = set()
    for cl, sub in df.groupby(df["cluster"].astype(str), sort=True):
        taken = 0
        for g in sub.sort_values("p_val")["gene"].astype(str):
            if g in seen:
                continue
            out.append(g)
            seen.add(g)
            taken += 1
            if taken >= int(n):
                break
    return out


def run_diff_exp(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str = "data",
    compare: str = "cluster_id",
    group_1: str | int,
    group_2: str | int | None = None,
) -> SodaObject:
    """Two-group DE; if group_2 is None, compare group_1 vs rest."""
    obj = as_obj(x)
    mat, feats, cells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    cd = obj.cell_data.set_index("cell_id", drop=False)
    idx = [i for i, c in enumerate(cells) if c in cd.index]
    mat = mat[:, idx]
    cells = [cells[i] for i in idx]
    labs = cd.loc[cells, compare].astype(str).to_numpy()
    m1 = labs == str(group_1)
    m2 = (~m1) if group_2 is None else (labs == str(group_2))
    if m1.sum() < 2 or m2.sum() < 2:
        raise ValueError("Need ≥2 cells per group.")
    a = mat[:, m1]
    b = mat[:, m2]
    mean_a = np.asarray(a.mean(axis=1)).ravel()
    mean_b = np.asarray(b.mean(axis=1)).ravel()
    fc = np.log2((mean_a + 1e-9) / (mean_b + 1e-9))
    from scipy.stats import norm

    se = np.sqrt((mean_a + 1) / m1.sum() + (mean_b + 1) / m2.sum())
    tstat = (np.log1p(mean_a) - np.log1p(mean_b)) / np.maximum(se, 1e-8)
    pvals = 2 * norm.sf(np.abs(tstat))
    df = pd.DataFrame(
        {
            "gene": feats,
            "avg_log2FC": fc,
            "mean.1": mean_a,
            "mean.2": mean_b,
            "p_val": pvals,
            "group.1": str(group_1),
            "group.2": str(group_2) if group_2 is not None else "rest",
        }
    )
    df["p_val_adj"] = np.minimum(df["p_val"] * len(df), 1.0)
    df = df.sort_values("p_val")
    dest = obj.root / "metadata" / "diffexp" / f"{modality}_de_{group_1}_vs_{group_2 or 'rest'}.tsv"
    write_tsv(df, dest)
    log_cmd(obj, "run_diff_exp", str(dest.name))
    return reload(obj)


def clust_avg_exp(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str = "data",
    cluster_col: str = "cluster_id",
    conds_to_avg: list[str] | None = None,
) -> SodaObject:
    """Per-cluster mean expression. ``conds_to_avg=None`` uses every cell.

    Pass condition ids to average one group, for example ``conds_to_avg=["WT"]``.
    """
    obj = as_obj(x)
    mat, feats, cells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    cd = obj.cell_data.set_index("cell_id", drop=False)
    idx = [i for i, c in enumerate(cells) if c in cd.index]
    if conds_to_avg is not None:
        if "condition_id" not in cd.columns:
            raise ValueError("conds_to_avg was set but cell_data has no condition_id.")
        wanted = {str(c) for c in conds_to_avg}
        idx = [i for i in idx if str(cd.loc[cells[i], "condition_id"]) in wanted]
    mat = mat[:, idx]
    cells = [cells[i] for i in idx]
    if not cells:
        raise ValueError("No cells left after conds_to_avg.")
    cl = cd.loc[cells, cluster_col].astype(str).to_numpy()
    clusters = sorted(set(cl))
    cols = {}
    for c in clusters:
        m = cl == c
        cols[c] = np.asarray(mat[:, m].mean(axis=1)).ravel()
    avg = pd.DataFrame(cols)
    avg.insert(0, "feature_id", feats)
    write_tsv(avg, obj.root / "metadata" / f"{modality}_clust_avg_exp.tsv")
    log_cmd(obj, "clust_avg_exp")
    return reload(obj)


def i_score(
    x: SodaObject | str | Path,
    genes: dict[str, list[str]],
    *,
    modality: str = "rna",
    assay_name: str = "data",
    method: str = "mean",
    assignment_thr: float = 50,
    cov_thr: float = 10,
) -> SodaObject:
    """Streamed gene-set scores. ``genes`` is ``{set_name: [gene, ...]}``.

    Methods: ``mean`` (default), ``sum``. ``tirosh`` is the R default
    (``iCellR2 i.score``); this Python path uses ``mean`` if ``tirosh`` is asked.
    Writes ``cell_data`` score columns and ``metadata/scoring/scores.tsv``.
    """
    import h5py

    from .object_utils import assay_h5_paths, persist_cell_data

    if method == "tirosh":
        method = "mean"
    if method not in ("mean", "sum"):
        raise ValueError("Python i_score supports mean and sum. Use R for tirosh or zscore.")
    if len(genes) < 2:
        raise ValueError("Need at least two gene sets.")

    obj = as_obj(x)
    paths = assay_h5_paths(obj, modality, assay_name)
    if not paths:
        raise FileNotFoundError(f"No {assay_name} assay HDF5.")

    parts = []
    for path in paths:
        with h5py.File(path, "r") as h5:
            g = h5["counts"] if "counts" in h5 else h5[next(iter(h5.keys()))]
            feat = [z.decode() if isinstance(z, bytes) else str(z) for z in g["rownames"][:]]
            cells = [z.decode() if isinstance(z, bytes) else str(z) for z in g["colnames"][:]]
            fmap = {n.lower(): i for i, n in enumerate(feat)}
            sets = []
            for name, glist in genes.items():
                rows = [fmap[gg.lower()] for gg in glist if gg.lower() in fmap]
                if not rows:
                    raise ValueError(f"No genes matched for set {name}")
                sets.append((name, rows))
            indptr = np.asarray(g["p"][:], dtype=np.int64)
            i_ds, x_ds = g["i"], g["x"]
            n = len(cells)
            acc = np.zeros((n, len(sets)), dtype=np.float64)
            step = 20000
            for c0 in range(0, n, step):
                c1 = min(c0 + step, n)
                s, e = int(indptr[c0]), int(indptr[c1])
                if s == e:
                    continue
                idx = np.asarray(i_ds[s:e])
                val = np.asarray(x_ds[s:e], dtype=np.float64)
                for j, (_name, rows) in enumerate(sets):
                    want = np.isin(idx, rows)
                    if not want.any():
                        continue
                    # map nnz positions back to cells
                    pos = np.arange(s, e)[want]
                    cell = np.searchsorted(indptr, pos, side="right") - 1
                    np.add.at(acc[:, j], cell, val[want])
                    if method == "mean":
                        pass
            if method == "mean":
                for j, (_name, rows) in enumerate(sets):
                    acc[:, j] /= max(len(rows), 1)
            names = [nm for nm, _ in sets]
            parts.append(pd.DataFrame(acc, index=cells, columns=names))

    tab = pd.concat(parts)
    total = tab.sum(axis=1).to_numpy()
    top = tab.to_numpy().max(axis=1)
    which = tab.columns[tab.to_numpy().argmax(axis=1)]
    pct = np.divide(top, total, out=np.zeros_like(top), where=total > 0) * 100
    tab["score_assignment"] = which
    tab["score_percent"] = pct
    low = total < (total.mean() / float(cov_thr))
    tab["score_call"] = np.where(pct >= float(assignment_thr), "good.assignment", "unsure")
    tab.loc[low, "score_call"] = "low.cov"

    cd = obj.cell_data.copy()
    cd["cell_id"] = cd["cell_id"].astype(str)
    m = tab.copy()
    m.index = m.index.astype(str)
    for col in m.columns:
        key = col if col.startswith("score_") else f"score_{col}"
        cd[key] = cd["cell_id"].map(m[col])
    obj.cell_data = cd
    persist_cell_data(obj)
    out = obj.root / "metadata" / "scoring"
    out.mkdir(parents=True, exist_ok=True)
    m.insert(0, "cell_id", m.index)
    m.to_csv(out / "scores.tsv", sep="\t", index=False)
    log_cmd(obj, "i_score", method)
    return reload(obj)
