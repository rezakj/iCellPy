"""QC, filtering, downsampling."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .benchmark import ToolClock
from .io_h5 import iter_tenx_col_chunks, peek_tenx_h5, resolve_tenx_source
from .object_utils import as_obj, assay_h5_paths, persist_cell_data, reload
from .soda import SodaObject
from .types import clean_name


def _qc_from_chunks(
    path: Path,
    *,
    sample_id: str | None,
    mito_pattern: str,
    chunk_size: int,
) -> pd.DataFrame:
    """Stream column chunks from a 10x H5 → per-cell QC (R qc.stats parity)."""
    feats, barcodes, shape = peek_tenx_h5(path)
    feats = [clean_name(f) for f in feats]
    barcodes = [clean_name(c) for c in barcodes]
    mito_mask = pd.Series(feats).str.contains(mito_pattern, regex=True, na=False).to_numpy()
    n_cells = int(shape[1])
    umis = np.zeros(n_cells, dtype=float)
    n_genes = np.zeros(n_cells, dtype=float)
    mito_umis = np.zeros(n_cells, dtype=float)
    for start, end, block in iter_tenx_col_chunks(path, chunk_size=chunk_size):
        umis[start:end] = np.asarray(block.sum(axis=0)).ravel()
        n_genes[start:end] = np.asarray((block > 0).sum(axis=0)).ravel()
        if mito_mask.any():
            mito_umis[start:end] = np.asarray(block[mito_mask, :].sum(axis=0)).ravel()
    mito_pct = np.divide(mito_umis, umis, out=np.zeros_like(umis), where=umis > 0)
    if sample_id:
        cell_ids = [f"{clean_name(sample_id)}_{c}" for c in barcodes]
    else:
        cell_ids = list(barcodes)
    return pd.DataFrame(
        {
            "cell_id": cell_ids,
            "UMIs": umis,
            "nGenes": n_genes,
            "mito.percent": mito_pct,
        }
    )


def qc_stats(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    mito_pattern: str = r"^MT[-.]|^mt[-.]",
    chunk_size: int = 200_000,
    update_object: bool = True,
) -> SodaObject | pd.DataFrame:
    """Per-cell QC. Streams 10x H5 in column chunks (no full matrix in RAM)."""
    obj = as_obj(x)
    clock = ToolClock.start(obj, "qc_stats")
    assay = assay_name or "counts"
    paths = assay_h5_paths(obj, modality, assay)
    if not paths:
        raise FileNotFoundError(f"No assay HDF5 for modality={modality} assay={assay}")

    from .object_utils import resolve_assay_sample_id

    parts: list[pd.DataFrame] = []
    for p in paths:
        src = resolve_tenx_source(p)
        sample_id = resolve_assay_sample_id(obj, modality, src, assay)
        parts.append(
            _qc_from_chunks(
                src,
                sample_id=sample_id,
                mito_pattern=mito_pattern,
                chunk_size=int(chunk_size),
            )
        )
    qc = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    # Align to existing cell_data order when present
    if not obj.cell_data.empty and "cell_id" in obj.cell_data.columns:
        order = obj.cell_data["cell_id"].astype(str).tolist()
        qmap = qc.set_index("cell_id")
        # Prefer SODA cell_ids; fall back to barcode-only matches
        if set(order).issubset(set(qmap.index.astype(str))):
            qc = qmap.reindex(order).reset_index()
        else:
            # Retry without sample prefix if make_obj used prefix and path stem mismatched
            pass
    cells = qc["cell_id"].astype(str).tolist()
    clock.n_cells = len(cells)
    if not update_object:
        return qc

    cd = obj.cell_data.copy()
    if cd.empty:
        cd = pd.DataFrame({"cell_id": cells})
    cd = cd.reset_index(drop=True)
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cells[: len(cd)] if len(cells) >= len(cd) else cd.index.astype(str)
    cd["cell_id"] = cd["cell_id"].astype(str)
    qc["cell_id"] = qc["cell_id"].astype(str)
    for col in ("UMIs", "nGenes", "mito.percent"):
        if col in cd.columns:
            cd = cd.drop(columns=[col])
    cd = cd.merge(qc, on="cell_id", how="left")
    cd = cd.set_index("cell_id", drop=False)
    obj.cell_data = cd
    persist_cell_data(obj)
    clock.finish(
        f"cells={len(cells)}",
        arguments={
            "modality": modality,
            "assay_name": assay,
            "chunk_size": int(chunk_size),
        },
        outputs={"Saved": str((obj.root / "metadata" / "cell_data.tsv").resolve())},
        banner=[
            f"Modality: {modality} | Assay: {assay}",
            f"Cells: {len(cells):,}",
            f"Mode: chunked stream ({int(chunk_size):,} cells/chunk)",
        ],
    )
    return reload(obj)


def cell_filter(
    x: SodaObject | str | Path,
    *,
    min_mito: float = 0.0,
    max_mito: float = 1.0,
    min_genes: float = 0,
    max_genes: float = np.inf,
    min_umis: float = 0,
    max_umis: float = np.inf,
    max_doublet_score: float | None = None,
    remove_called_doublets: bool = False,
    filter_by_cell_id: Sequence[str] | None = None,
    keep_cell_id: Sequence[str] | None = None,
) -> SodaObject:
    """Filter cells by QC (+ optional doublet gates; iCellR2 ``cell.filter``)."""
    obj = as_obj(x)
    clock = ToolClock.start(obj, "cell_filter")
    cd = obj.cell_data.copy()
    if cd.empty:
        raise ValueError("cell_data is empty; run qc_stats / make_obj first.")
    if "cell_id" not in cd.columns:
        cd = cd.copy()
        cd["cell_id"] = cd.index.astype(str)

    if filter_by_cell_id is not None and keep_cell_id is not None:
        raise ValueError("Set only one of 'filter_by_cell_id' or 'keep_cell_id'.")

    # Optional doublet gates — auto-merge sidecar TSV when columns missing
    remove_called_doublets = bool(remove_called_doublets)
    use_score_gate = max_doublet_score is not None
    if use_score_gate or remove_called_doublets:
        need_score = use_score_gate and "doublet.score" not in cd.columns
        need_call = remove_called_doublets and "doublet" not in cd.columns
        if need_score or need_call:
            from .doublets import ensure_doublet_cols

            obj, loaded, _path = ensure_doublet_cols(obj, persist=True)
            cd = obj.cell_data.copy()
            if "cell_id" not in cd.columns:
                cd["cell_id"] = cd.index.astype(str)

    mask = pd.Series(True, index=cd.index)
    if "mito.percent" in cd.columns:
        mask &= (cd["mito.percent"] >= min_mito) & (cd["mito.percent"] <= max_mito)
    if "nGenes" in cd.columns:
        mask &= (cd["nGenes"] >= min_genes) & (cd["nGenes"] <= max_genes)
    if "UMIs" in cd.columns:
        mask &= (cd["UMIs"] >= min_umis) & (cd["UMIs"] <= max_umis)

    if use_score_gate:
        thr = float(max_doublet_score)
        if not np.isfinite(thr):
            raise ValueError("'max_doublet_score' must be a finite numeric when not None.")
        if "doublet.score" not in cd.columns:
            raise ValueError(
                "cell_data$doublet.score is missing and metadata/qc/doublets.tsv "
                "was not found. Run run_doublets() first before filtering with "
                "max_doublet_score."
            )
        scores = pd.to_numeric(cd["doublet.score"], errors="coerce")
        mask &= scores.notna() & (scores <= thr)

    if remove_called_doublets:
        if "doublet" not in cd.columns:
            raise ValueError(
                "cell_data$doublet is missing and metadata/qc/doublets.tsv "
                "was not found. Run run_doublets() first before "
                "remove_called_doublets=True."
            )
        calls = cd["doublet"].astype(str).str.strip().str.lower()
        mask &= calls != "doublet"

    if filter_by_cell_id is not None:
        drop = set(map(str, filter_by_cell_id))
        mask &= ~cd["cell_id"].astype(str).isin(drop)
    if keep_cell_id is not None:
        keep = set(map(str, keep_cell_id))
        mask &= cd["cell_id"].astype(str).isin(keep)

    n0 = len(cd)
    obj.cell_data = cd.loc[mask].copy()
    persist_cell_data(obj)
    # Match R: modalities/<mod>/filters/kept_cell_ids.*
    filt = obj.root / "modalities" / "rna" / "filters"
    filt.mkdir(parents=True, exist_ok=True)
    kept = obj.cell_data["cell_id"].astype(str).tolist()
    clock.n_cells = len(kept)
    (filt / "kept_cell_ids.tsv").write_text("\n".join(kept) + ("\n" if kept else ""))
    # Keep lazy-norm size factors aligned with filtered cell_data
    try:
        from .lazy_norm import subset_size_factors_to_cells

        subset_size_factors_to_cells(obj, "rna", kept)
    except Exception:
        pass
    clock.finish(
        f"kept={obj.n_cells}/{n0}",
        arguments={
            "min_mito": min_mito,
            "max_mito": max_mito,
            "min_genes": min_genes,
            "min_umis": min_umis,
            "max_doublet_score": max_doublet_score,
            "remove_called_doublets": remove_called_doublets,
        },
        outputs={
            "Kept IDs": str((filt / "kept_cell_ids.tsv").resolve()),
            "Metadata": str((obj.root / "metadata" / "cell_data.tsv").resolve()),
        },
        banner=[
            f"Cells in: {n0:,}",
            f"Keep: {obj.n_cells:,} / {n0:,}  ({n0 - obj.n_cells} removed)",
        ],
    )
    return reload(obj)


def down_sample(
    x: SodaObject | str | Path,
    *,
    n: int = 1000,
    seed: int = 1,
    by: str | None = None,
) -> SodaObject:
    obj = as_obj(x)
    clock = ToolClock.start(obj, "down_sample")
    cd = obj.cell_data.copy()
    rng = np.random.default_rng(seed)
    if by and by in cd.columns:
        parts = []
        for _, g in cd.groupby(by, sort=False):
            take = min(int(n), len(g))
            idx = rng.choice(g.index.to_numpy(), size=take, replace=False)
            parts.append(cd.loc[idx])
        cd = pd.concat(parts)
    else:
        take = min(int(n), len(cd))
        idx = rng.choice(cd.index.to_numpy(), size=take, replace=False)
        cd = cd.loc[idx]
    obj.cell_data = cd
    persist_cell_data(obj)
    clock.n_cells = len(cd)
    clock.finish(f"n={len(cd)}")
    return reload(obj)
