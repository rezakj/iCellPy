"""Gene stats, variable genes, scaling."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .benchmark import ToolClock
from .io_h5 import write_csc_hdf5
from .object_utils import (
    as_obj,
    load_assay_matrix,
    reload,
    write_json,
    write_tsv,
)
from .soda import SodaObject


def _gene_stats_stream(
    obj: SodaObject,
    *,
    modality: str,
    assay_name: str,
    apply_lazy: bool,
    chunk_size: int,
) -> tuple[list[str], int, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate per-gene sum / sumsq / nnz over column chunks (kept cells only)."""
    from .io_h5 import iter_tenx_col_chunks, peek_tenx_h5, resolve_tenx_source
    from .lazy_norm import assay_size_factors
    from .object_utils import assay_h5_paths
    from .types import clean_name

    paths = assay_h5_paths(obj, modality, assay_name)
    if not paths:
        raise FileNotFoundError(f"No assay HDF5 for modality={modality} assay={assay_name}")

    keep = None
    if not obj.cell_data.empty and "cell_id" in obj.cell_data.columns:
        keep = set(obj.cell_data["cell_id"].astype(str))

    sf = assay_size_factors(obj, modality, assay_name) if apply_lazy else None

    feats0: list[str] | None = None
    sum_x: np.ndarray | None = None
    sum_sq: np.ndarray | None = None
    nnz: np.ndarray | None = None
    n_cells = 0

    for p in paths:
        src = resolve_tenx_source(p)
        feats, barcodes, shape = peek_tenx_h5(src)
        feats = [clean_name(f) for f in feats]
        barcodes = [clean_name(c) for c in barcodes]
        # Infer sample prefix from SODA layout
        sample_id = src.stem
        assay_root = obj.root / "modalities" / modality / "assays" / (
            "counts" if assay_name in ("data", "counts") else assay_name
        )
        # Prefer counts folder for lazy data
        counts_root = obj.root / "modalities" / modality / "assays" / "counts"
        for root in (counts_root, assay_root):
            if not root.is_dir():
                continue
            for sub in root.iterdir():
                if not sub.is_dir():
                    continue
                ptr = sub / "tenx_pointer.json"
                local = sub / f"{sub.name}.h5"
                try:
                    if ptr.is_file() and resolve_tenx_source(ptr).resolve() == src.resolve():
                        sample_id = sub.name
                        break
                    if local.is_file() and local.resolve() == src.resolve():
                        sample_id = sub.name
                        break
                except FileNotFoundError:
                    continue
        pref = [f"{sample_id}_{c}" for c in barcodes]
        if keep is not None:
            n_pref = sum(1 for c in pref if c in keep)
            n_raw = sum(1 for c in barcodes if c in keep)
            ids = pref if n_pref >= n_raw else list(barcodes)
            keep_idx = [i for i, c in enumerate(ids) if c in keep]
        else:
            ids = pref
            keep_idx = list(range(len(ids)))

        if feats0 is None:
            feats0 = feats
            n_genes = len(feats0)
            sum_x = np.zeros(n_genes, dtype=np.float64)
            sum_sq = np.zeros(n_genes, dtype=np.float64)
            nnz = np.zeros(n_genes, dtype=np.int64)
        elif feats != feats0:
            raise ValueError("Feature mismatch across assay files; re-run make_obj.")

        keep_set = set(keep_idx)
        for start, end, block in iter_tenx_col_chunks(src, chunk_size=chunk_size):
            local = [i for i in range(start, end) if i in keep_set]
            if not local:
                continue
            cols = [i - start for i in local]
            sub = block[:, cols]
            if sf:
                scale = np.asarray(
                    [1.0 / float(sf.get(ids[i], 1.0)) for i in local], dtype=float
                )
                sub = sub @ sparse.diags(scale)
            sum_x += np.asarray(sub.sum(axis=1)).ravel()
            sum_sq += np.asarray(sub.power(2).sum(axis=1)).ravel()
            nnz += np.asarray((sub > 0).sum(axis=1)).ravel()
            n_cells += len(local)

    if feats0 is None or sum_x is None or sum_sq is None or nnz is None:
        raise RuntimeError("gene_stats: no cells accumulated")
    return feats0, n_cells, sum_x, sum_sq, nnz


def gene_stats(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    use_raw: bool = True,
    chunk_size: int = 200_000,
) -> SodaObject:
    """Per-gene mean / variance / detection (default: raw ``counts``).

    Parameters
    ----------
    use_raw
        If True (default), summarize ``counts`` with no size-factor scaling.
        If False, use ``data``: apply lazy size factors only when that assay
        is still lazy (not materialized); materialized ``data`` is used as-is.
    assay_name
        Explicit assay override; default follows ``use_raw``.
    chunk_size
        Cells per disk chunk when streaming 10x / CSC assays.
    """
    obj = as_obj(x)
    clock = ToolClock.start(obj, "gene_stats")
    if assay_name is None:
        assay_name = "counts" if use_raw else "data"
    # Lazy SF only when requesting normalized data that is still lazy
    apply_lazy = False
    if not use_raw:
        from .lazy_norm import assay_is_lazy_norm

        apply_lazy = assay_is_lazy_norm(obj, modality, assay_name)

    # Prefer streaming for large on-disk assays; fall back to full load for tiny CSC
    try:
        feats, n_cells, sum_x, sum_sq, nnz = _gene_stats_stream(
            obj,
            modality=modality,
            assay_name=assay_name,
            apply_lazy=apply_lazy,
            chunk_size=int(chunk_size),
        )
        mean = sum_x / max(n_cells, 1)
        mean_sq = sum_sq / max(n_cells, 1)
        var = np.maximum(mean_sq - mean**2, 0.0)
    except Exception:
        mat, feats, _cells = load_assay_matrix(
            obj,
            modality,
            assay_name,
            use_cell_data=True,
            apply_lazy_norm=apply_lazy,
        )
        n_cells = int(mat.shape[1])
        mean = np.asarray(mat.mean(axis=1)).ravel()
        mean_sq = np.asarray(mat.power(2).mean(axis=1)).ravel()
        var = np.maximum(mean_sq - mean**2, 0.0)
        nnz = np.asarray((mat > 0).sum(axis=1)).ravel()
    clock.n_cells = int(n_cells)
    pct = nnz / max(n_cells, 1)
    sds = np.sqrt(var)
    # Portable columns match iCellR2 gene.stats TSV; extras help Python make_gene_model
    gs = pd.DataFrame(
        {
            "genes": feats,
            "feature_id": feats,
            "numberOfCells": np.asarray(nnz).astype(int),
            "totalNumberOfCells": n_cells,
            "percentOfCells": pct * 100.0,
            "meanExp": mean,
            "SDs": sds,
            "mean": mean,
            "variance": var,
            "dispersion": np.divide(var, mean, out=np.zeros_like(var), where=mean > 0),
            "pct_cells": pct,
            "condition": "all",
        }
    )
    path = obj.root / "metadata" / f"{modality}_gene_stats.tsv"
    write_tsv(gs, path)
    clock.finish(f"features={len(feats)}")
    return reload(obj)


def make_gene_model(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    gate_mode: str = "classic",
    dispersion_limit: float = 1.5,
    mean_limit: float | None = None,
    base_mean_rank: int = 500,
    gene_num_max: int = 2000,
    n_genes: int | None = None,
    no_mito_model: bool = True,
    no_cell_cycle: bool = True,
) -> SodaObject:
    """Select HVGs using the classic iCellR2 gate (default) or top-N fallback.

    Classic gate (matches R ``make.gene.model``):
    genes with detection count above the ``base_mean_rank``-th mean rank,
    **or** high ``SDs`` with lower detection; then rank by ``SDs`` and cap
    at ``gene_num_max``.

    If ``n_genes`` is set, uses a simple top-N-by-dispersion list instead
    (legacy Python shortcut).
    """
    obj = as_obj(x)
    clock = ToolClock.start(obj, "make_gene_model")
    stats_path = obj.root / "metadata" / f"{modality}_gene_stats.tsv"
    if not stats_path.is_file():
        obj = gene_stats(obj, modality=modality, assay_name=assay_name)
        # gene_stats reloads; re-bind path
        stats_path = obj.root / "metadata" / f"{modality}_gene_stats.tsv"
    gs = pd.read_csv(stats_path, sep="\t")
    if "condition" in gs.columns:
        sub = gs[gs["condition"].astype(str) == "all"]
        if len(sub):
            gs = sub
    gene_col = "genes" if "genes" in gs.columns else (
        "feature_id" if "feature_id" in gs.columns else gs.columns[0]
    )
    genes = gs[gene_col].astype(str).to_numpy()
    me = gs["meanExp"].to_numpy(dtype=float) if "meanExp" in gs.columns else np.zeros(len(gs))
    nc = (
        gs["numberOfCells"].to_numpy(dtype=float)
        if "numberOfCells" in gs.columns
        else np.zeros(len(gs))
    )
    sd = gs["SDs"].to_numpy(dtype=float) if "SDs" in gs.columns else np.zeros(len(gs))

    if n_genes is not None:
        # Legacy: top N by variance/mean dispersion if present, else SDs
        if "dispersion" in gs.columns:
            score = gs["dispersion"].to_numpy(dtype=float)
        else:
            score = sd
        order = np.argsort(-score)
        top = [genes[i] for i in order[: int(n_genes)]]
    else:
        gate_mode = str(gate_mode).lower()
        if mean_limit is None or not np.isfinite(mean_limit):
            mean_limit = float(2**0.5 - 1)
        ord_mean = np.argsort(-me)
        k = min(max(1, int(base_mean_rank)), len(ord_mean))
        cell_count_limit = float(nc[ord_mean[k - 1]]) if len(ord_mean) else float("inf")
        if not np.isfinite(cell_count_limit):
            cell_count_limit = float("inf")

        if gate_mode == "mean":
            sel_mask = np.isfinite(sd) & np.isfinite(me) & (sd >= dispersion_limit) & (
                me >= mean_limit
            )
        else:
            # classic: high detection OR (high SD & low detection)
            sel_mask = nc > cell_count_limit
            sel_mask = sel_mask | ((sd > dispersion_limit) & (nc < cell_count_limit))

        sel = genes[sel_mask].tolist()
        if no_mito_model:
            mito = {g for g in sel if re.match(r"^mt[-.]", g, flags=re.IGNORECASE)}
            sel = [g for g in sel if g not in mito]
        if no_cell_cycle:
            cc = _load_cell_cycle_genes()
            if cc:
                cc_u = {c.upper() for c in cc}
                sel = [g for g in sel if g.upper() not in cc_u]
        # rank by SDs and cap
        if sel:
            idx = {g: i for i, g in enumerate(genes)}
            sel = sorted(sel, key=lambda g: sd[idx[g]] if g in idx else -1.0, reverse=True)
            sel = sel[: int(gene_num_max)]
        top = list(dict.fromkeys(sel))

    model_path = obj.root / "metadata" / f"{modality}_gene_model.tsv"
    write_tsv(pd.DataFrame({"feature_id": top}), model_path)
    write_json(
        {
            "modality": modality,
            "n_genes": len(top),
            "path": str(model_path),
            "gate_mode": "top_n" if n_genes is not None else gate_mode,
            "dispersion_limit": dispersion_limit,
            "base_mean_rank": base_mean_rank,
            "gene_num_max": gene_num_max if n_genes is None else int(n_genes),
        },
        obj.root / "metadata" / f"{modality}_gene_model.json",
    )
    clock.finish(f"n={len(top)}")
    return reload(obj)


def _load_cell_cycle_genes() -> list[str]:
    """Optional S/G2M lists shipped beside the package (same idea as iCellR2)."""
    out: list[str] = []
    base = Path(__file__).resolve().parent
    for name in (
        "s.phase.txt",
        "g2m.phase.txt",
        "S.txt",
        "G2M.txt",
        "extdata/s.phase.txt",
        "extdata/g2m.phase.txt",
        "extdata/S.txt",
        "extdata/G2M.txt",
    ):
        p = base / name
        if p.is_file():
            out.extend(
                ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")
            )
    # also try iCellR2 install path for shared lists when developing side-by-side
    if not out:
        r_ex = Path(__file__).resolve().parents[3] / "iCellR2" / "inst" / "extdata"
        for name in ("s.phase.txt", "g2m.phase.txt", "S.txt", "G2M.txt"):
            p = r_ex / name
            if p.is_file():
                out.extend(
                    ln.strip()
                    for ln in p.read_text().splitlines()
                    if ln.strip() and not ln.startswith("#")
                )
    return out



def data_scale(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str = "data",
    new_assay_name: str = "scale.data",
    genes: list[str] | None = None,
    overwrite: bool = True,
) -> SodaObject:
    """Z-score genes (rows) for variable genes; write sparse-ish dense CSC of scaled values."""
    obj = as_obj(x)
    clock = ToolClock.start(obj, "data_scale")
    mat, feats, cells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    clock.n_cells = len(cells)
    if genes is None:
        mp = obj.root / "metadata" / f"{modality}_gene_model.tsv"
        if mp.is_file():
            genes = pd.read_csv(mp, sep="\t")["feature_id"].astype(str).tolist()
        else:
            genes = feats
    fmap = {f: i for i, f in enumerate(feats)}
    rows = [fmap[g] for g in genes if g in fmap]
    genes = [feats[i] for i in rows]
    sub = mat[rows, :].tocsc().astype(np.float64)
    # log1p then scale
    sub = sub.copy()
    sub.data = np.log1p(sub.data)
    dens = sub.toarray()
    mu = dens.mean(axis=1, keepdims=True)
    sd = dens.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    dens = (dens - mu) / sd
    # store as CSC float
    out = sparse.csc_matrix(dens.astype(np.float32))
    dest = obj.root / "modalities" / modality / "assays" / new_assay_name / f"{new_assay_name}.h5"
    write_csc_hdf5(out, dest, feature_ids=genes, cell_ids=cells, overwrite=overwrite)
    clock.finish(f"genes={len(genes)} path={dest}")
    return reload(obj)


def load_gene_model(obj: SodaObject, modality: str = "rna") -> list[str]:
    """Load variable-gene list from portable TSV (R/Python SODA)."""
    mp = obj.root / "metadata" / f"{modality}_gene_model.tsv"
    if not mp.is_file():
        return []
    df = pd.read_csv(mp, sep="\t")
    for col in ("feature_id", "genes", "gene"):
        if col in df.columns:
            return df[col].astype(str).tolist()
    # single unlabeled column
    if df.shape[1] >= 1:
        return df.iloc[:, 0].astype(str).tolist()
    return []
