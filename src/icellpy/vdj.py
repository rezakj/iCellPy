"""V(D)J contigs on an RNA SODA object. Cell counts, not row/2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .object_utils import as_obj, log_cmd, persist_cell_data, reload
from .soda import SodaObject

_WANT = [
    "barcode", "cell_id", "chain", "locus", "productive",
    "raw_clonotype_id", "clonotype_id", "clone_id",
    "cdr3", "junction_aa", "cdr3_nt", "junction",
    "v_gene", "v_call", "j_gene", "j_call", "c_gene", "c_call",
    "umis", "duplicate_count", "is_cell", "high_confidence",
]
_ALIAS = {
    "cell_id": "barcode",
    "locus": "chain",
    "junction_aa": "cdr3",
    "junction": "cdr3_nt",
    "clone_id": "raw_clonotype_id",
    "v_call": "v_gene",
    "j_call": "j_gene",
    "c_call": "c_gene",
    "duplicate_count": "umis",
}


def prep_vdj(vdj_data, cond_name: str | None = None, productive_only: bool = True):
    """Filter contigs and return ``(contigs, cells)``."""
    df = _read_vdj(vdj_data)
    df = _alias(df)
    if "barcode" not in df.columns:
        raise ValueError("VDJ table needs a barcode (or cell_id) column.")
    idcol = "raw_clonotype_id" if "raw_clonotype_id" in df.columns else "clonotype_id"
    if idcol not in df.columns:
        raise ValueError("VDJ table needs raw_clonotype_id or clonotype_id.")
    df["barcode"] = df["barcode"].astype(str)
    df = df[df["barcode"].ne("") & df["barcode"].ne("nan")]
    if "is_cell" in df.columns:
        ok = df["is_cell"].astype(str).str.lower().isin(["true", "t", "yes", "1"])
        if ok.any():
            df = df.loc[ok]
    if productive_only and "productive" in df.columns:
        ok = df["productive"].astype(str).str.lower().isin(["true", "t", "yes", "1"])
        if ok.any():
            df = df.loc[ok]
    clon = df[idcol].astype(str)
    bad = clon.isna() | clon.str.lower().isin(["none", "nan", "na", ""])
    df = df.loc[~bad].copy()
    if df.empty:
        raise ValueError("No productive contigs with a clonotype id.")
    df["raw_clonotype_id"] = df[idcol].astype(str)
    if "umis" not in df.columns:
        df["umis"] = 1
    df["umis"] = pd.to_numeric(df["umis"], errors="coerce").fillna(1).astype(int)
    if "chain" not in df.columns:
        df["chain"] = ""
    if "cdr3" not in df.columns:
        df["cdr3"] = ""
    df["chain"] = df["chain"].fillna("").astype(str)
    df["cdr3"] = df["cdr3"].fillna("").astype(str)

    pair = df[["barcode", "raw_clonotype_id"]].drop_duplicates()
    freq = pair.groupby("raw_clonotype_id")["barcode"].nunique()
    n_cells = int(pair["barcode"].nunique())
    df["clonotype_freq"] = df["raw_clonotype_id"].map(freq).astype(int)
    df["proportion"] = df["clonotype_freq"] / n_cells

    df = df.sort_values(["barcode", "umis"], ascending=[True, False])
    cells = df.drop_duplicates("barcode")[
        ["barcode", "raw_clonotype_id", "clonotype_freq", "proportion"]
    ].rename(columns={"raw_clonotype_id": "clonotype_id"})
    sub = df[df["chain"].ne("")].drop_duplicates(["barcode", "chain"])
    if not sub.empty:
        sub = sub.copy()
        sub["lab"] = sub["chain"] + ":" + sub["cdr3"]
        cdr = sub.groupby("barcode")["lab"].agg(";".join)
        ch = sub.groupby("barcode")["chain"].agg(lambda s: ";".join(pd.unique(s)))
        cells["vdj_chain"] = cells["barcode"].map(ch)
        cells["vdj_cdr3"] = cells["barcode"].map(cdr)
    else:
        cells["vdj_chain"] = pd.NA
        cells["vdj_cdr3"] = pd.NA
    cells["vdj_paired"] = cells["vdj_chain"].map(_paired)
    cells["vdj_expand"] = _expand(cells["clonotype_freq"].to_numpy())
    if cond_name and cond_name != "NULL":
        cells["sample_id"] = cond_name
    cells = cells.reset_index(drop=True)
    return df, cells


def add_vdj(
    x,
    input=None,
    vdj_data=None,
    cond_name: str | None = None,
    productive_only: bool = True,
    **kwargs,
) -> SodaObject:
    """Attach contigs to ``modalities/vdj`` and one clonotype per RNA cell."""
    obj = as_obj(x)
    src = input if input is not None else vdj_data if vdj_data is not None else kwargs.get("vdj.data")
    contigs, cells = prep_vdj(src, cond_name=cond_name or kwargs.get("cond.name"), productive_only=productive_only)
    cell_ids = _cell_ids(obj)
    sample_id = cond_name or kwargs.get("cond.name")
    if "sample_id" in cells.columns and (sample_id is None or sample_id == "NULL"):
        sample_id = str(cells["sample_id"].iloc[0])
    hit = _match(cells["barcode"].astype(str).tolist(), cell_ids, None if sample_id in (None, "NULL") else str(sample_id))
    n_hit = int(np.sum(~np.isnan(hit)))
    if n_hit < 1:
        raise ValueError("No VDJ barcodes matched cell_data.")

    vdir = obj.root / "modalities" / "vdj"
    vdir.mkdir(parents=True, exist_ok=True)
    contigs.to_csv(vdir / "contigs.tsv", sep="\t", index=False)
    cells.to_csv(vdir / "cells.tsv", sep="\t", index=False)

    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    for col in ("clonotype_id", "vdj_chain", "vdj_cdr3", "vdj_freq", "vdj_prop", "vdj_expand", "vdj_paired"):
        cd[col] = pd.NA
    ok = ~np.isnan(hit)
    sub = cells.loc[ok].copy()
    sub["cell_id"] = [cell_ids[int(i)] for i in hit[ok]]
    sub = sub.drop_duplicates("cell_id").set_index("cell_id")
    cd = cd.set_index(cd["cell_id"].astype(str), drop=False)
    cd.loc[sub.index, "clonotype_id"] = sub["clonotype_id"].to_numpy()
    cd.loc[sub.index, "vdj_chain"] = sub["vdj_chain"].to_numpy()
    cd.loc[sub.index, "vdj_cdr3"] = sub["vdj_cdr3"].to_numpy()
    cd.loc[sub.index, "vdj_freq"] = sub["clonotype_freq"].to_numpy()
    cd.loc[sub.index, "vdj_prop"] = sub["proportion"].to_numpy()
    cd.loc[sub.index, "vdj_expand"] = sub["vdj_expand"].to_numpy()
    cd.loc[sub.index, "vdj_paired"] = sub["vdj_paired"].to_numpy()
    obj.cell_data = cd.reset_index(drop=True)
    persist_cell_data(obj)
    log_cmd(obj, "add_vdj", f"contigs={len(contigs)} cells={n_hit}")
    return reload(obj)


def vdj_stats(x, plot: bool = False, out_name: str | None = None) -> SodaObject | pd.DataFrame:
    """Per-chain expansion counts. Writes ``modalities/vdj/stats.tsv``."""
    obj = None
    if isinstance(x, (SodaObject, str, Path)) and not _looks_like_table(x):
        obj = as_obj(x)
        cells = pd.read_csv(obj.root / "modalities" / "vdj" / "cells.tsv", sep="\t")
        cpath = obj.root / "modalities" / "vdj" / "contigs.tsv"
        contigs = pd.read_csv(cpath, sep="\t") if cpath.is_file() else None
    else:
        contigs, cells = prep_vdj(x)
    stats = _chain_stats(cells, contigs)
    if obj is not None:
        path = obj.root / "modalities" / "vdj" / "stats.tsv"
        stats.to_csv(path, sep="\t", index=False)
        log_cmd(obj, "vdj_stats", f"rows={len(stats)}")
        if plot and out_name:
            _plot_stats(stats, out_name)
        return reload(obj)
    if plot and out_name:
        _plot_stats(stats, out_name)
    return stats


def clono_plot(
    x,
    clono: str | None = None,
    plot_type: str = "umap",
    max_cells: int = 200000,
    out_name: str | None = None,
) -> str:
    """Highlight a clonotype on the stored embedding. Background is sampled."""
    import matplotlib.pyplot as plt

    from .object_utils import read_dense_h5

    obj = as_obj(x)
    if "clonotype_id" not in obj.cell_data.columns:
        raise ValueError("No clonotype_id. Run add_vdj first.")
    emb_path = obj.root / "reductions" / plot_type / "cell_embeddings.h5"
    reds = (obj.modalities.get("rna") or {}).get("reductions") or {}
    if (reds.get(plot_type) or {}).get("embeddings"):
        emb_path = Path(reds[plot_type]["embeddings"])
    if not emb_path.is_file():
        raise ValueError(f"No {plot_type} embedding. Run the reduction first.")
    emb, rows, _cols = read_dense_h5(emb_path)
    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    cd = cd.set_index(cd["cell_id"].astype(str), drop=False)
    common = [r for r in rows if r in cd.index]
    if len(common) < 2:
        raise ValueError("Embedding cells do not match cell_data.")
    pos = {r: i for i, r in enumerate(rows)}
    take = [pos[r] for r in common]
    emb = emb[take, :2]
    meta = cd.loc[common]
    if clono:
        group = np.where(meta["clonotype_id"].astype(str).eq(str(clono)), "clonotype", "other")
    else:
        group = meta["vdj_expand"].fillna("no VDJ").astype(str).to_numpy()
    idx = np.arange(len(common))
    if len(idx) > max_cells:
        rng = np.random.default_rng(1)
        if clono:
            hit = np.flatnonzero(group == "clonotype")
            rest = np.setdiff1d(idx, hit)
            n_rest = max(0, max_cells - len(hit))
            if len(rest) > n_rest:
                rest = rng.choice(rest, n_rest, replace=False)
            idx = np.sort(np.concatenate([hit, rest]))
        else:
            idx = np.sort(rng.choice(idx, max_cells, replace=False))
    emb = emb[idx]
    group = group[idx]
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in pd.unique(group):
        m = group == name
        color = "#c23b22" if name == "clonotype" else "#E45756" if name == "Q3" else "0.75"
        ax.scatter(emb[m, 0], emb[m, 1], s=3, c=color, label=name, linewidths=0)
    ax.legend(markerscale=3, frameon=False)
    ax.set_title(plot_type if not clono else f"{plot_type} · {clono}")
    dest = out_name or str(obj.root / "plots" / f"clono_{plot_type}.png")
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def _read_vdj(vdj_data):
    if isinstance(vdj_data, pd.DataFrame):
        return vdj_data.copy()
    path = Path(vdj_data)
    if not path.is_file():
        raise FileNotFoundError(path)
    line = path.open().readline()
    sep = "\t" if "\t" in line and "," not in line else ","
    hdr = pd.read_csv(path, sep=sep, nrows=0)
    use = [c for c in _WANT if c in hdr.columns]
    if not use:
        raise ValueError(f"No VDJ columns in {path.name}")
    return pd.read_csv(path, sep=sep, usecols=use, low_memory=False)


def _alias(df: pd.DataFrame) -> pd.DataFrame:
    for src, dest in _ALIAS.items():
        if src in df.columns and dest not in df.columns:
            df = df.rename(columns={src: dest})
    return df


def _paired(chain) -> bool:
    if not isinstance(chain, str):
        return False
    parts = set(chain.split(";"))
    return ("TRA" in parts and "TRB" in parts) or ("IGH" in parts and bool(parts & {"IGK", "IGL"}))


def _expand(freq: np.ndarray) -> np.ndarray:
    freq = np.asarray(freq, dtype=float)
    out = np.array(["Mid"] * len(freq), dtype=object)
    out[freq <= 1] = "singleton"
    out[freq == 2] = "doubleton"
    big = freq > 2
    if np.any(big):
        u = np.unique(freq[big])
        q1, q3 = np.quantile(u, [0.25, 0.75])
        out[big & (freq < q1)] = "Q1"
        out[big & (freq >= q1) & (freq <= q3)] = "Mid"
        out[big & (freq > q3)] = "Q3"
    return out


def _cell_ids(obj: SodaObject) -> list[str]:
    cd = obj.cell_data
    if "cell_id" in cd.columns:
        return [str(c) for c in cd["cell_id"].tolist()]
    return [str(c) for c in cd.index.tolist()]


def _match(barcodes: list[str], cell_ids: list[str], sample_id: str | None) -> np.ndarray:
    pos = {c: i for i, c in enumerate(cell_ids)}
    out = np.array([pos.get(b, np.nan) for b in barcodes], dtype=float)
    if sample_id:
        miss = np.isnan(out)
        for i, b in enumerate(barcodes):
            if miss[i] and f"{sample_id}_{b}" in pos:
                out[i] = pos[f"{sample_id}_{b}"]
    if np.any(np.isnan(out)):
        suf_owner: dict[str, int] = {}
        dup: set[str] = set()
        for i, cid in enumerate(cell_ids):
            if "_" not in cid:
                continue
            suf = cid.split("_", 1)[1]
            if suf in suf_owner:
                dup.add(suf)
            else:
                suf_owner[suf] = i
        for s in dup:
            suf_owner.pop(s, None)
        for i, b in enumerate(barcodes):
            if np.isnan(out[i]) and b in suf_owner:
                out[i] = suf_owner[b]
    return out


def _looks_like_table(x) -> bool:
    if isinstance(x, pd.DataFrame):
        return True
    if isinstance(x, (str, Path)):
        p = Path(x)
        return p.suffix.lower() in {".csv", ".tsv", ".txt"} and p.is_file() and not str(p).endswith(".soda")
    return False


def _chain_stats(cells: pd.DataFrame, contigs: pd.DataFrame | None) -> pd.DataFrame:
    bins = ["singleton", "doubleton", "Q1", "Mid", "Q3"]
    chains = ["TRA", "TRB", "TRG", "TRD", "IGH", "IGK", "IGL"]
    rows = []

    def add(chain, sub: pd.DataFrame):
        if sub.empty:
            return
        tab = sub["vdj_expand"].value_counts()
        rows.append({
            "chain": chain,
            "n_cells": int(len(sub)),
            "n_clonotypes": int(sub["clonotype_id"].nunique()),
            **{b: int(tab.get(b, 0)) for b in bins},
        })

    if contigs is not None and "chain" in contigs.columns:
        for ch in [c for c in chains if c in set(contigs["chain"].astype(str))]:
            bc = set(contigs.loc[contigs["chain"].astype(str).eq(ch), "barcode"].astype(str))
            add(ch, cells[cells["barcode"].astype(str).isin(bc)])
    else:
        for ch in chains:
            add(ch, cells[cells["vdj_chain"].fillna("").astype(str).str.contains(ch, regex=False)])
    chain_s = cells["vdj_chain"].fillna("").astype(str)
    add("TCR", cells[chain_s.str.contains("TRA") | chain_s.str.contains("TRB")])
    add("BCR", cells[chain_s.str.contains("IGH")])
    paired = cells[cells["vdj_paired"].map(lambda v: str(v).lower() in {"true", "t", "1"})]
    add("paired", paired)
    return pd.DataFrame(rows)


def _plot_stats(stats: pd.DataFrame, out_name: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(stats))
    x = np.arange(len(stats))
    for col, color in zip(
        ["singleton", "doubleton", "Q1", "Mid", "Q3"],
        ["#4C78A8", "#72B7B2", "#F2CF5B", "#F58518", "#E45756"],
    ):
        if col not in stats.columns:
            continue
        val = stats[col].to_numpy(dtype=float)
        ax.bar(x, val, bottom=bottom, color=color, label=col)
        bottom = bottom + val
    ax.set_xticks(x)
    ax.set_xticklabels(stats["chain"].tolist())
    ax.legend(frameon=False)
    fig.savefig(out_name, dpi=150)
    plt.close(fig)
