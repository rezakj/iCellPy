"""QC, filtering, downsampling."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .benchmark import ToolClock
from .object_utils import as_obj, load_assay_matrix, persist_cell_data, reload
from .soda import SodaObject


def qc_stats(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    mito_pattern: str = r"^MT[-.]|^mt[-.]",
    update_object: bool = True,
) -> SodaObject | pd.DataFrame:
    obj = as_obj(x)
    clock = ToolClock.start(obj, "qc_stats")
    mat, feats, cells = load_assay_matrix(obj, modality, assay_name or "counts", use_cell_data=False)
    clock.n_cells = len(cells)
    feats_arr = np.asarray(feats)
    mito_mask = pd.Series(feats_arr).str.contains(mito_pattern, regex=True, na=False).to_numpy()

    umis = np.asarray(mat.sum(axis=0)).ravel()
    n_genes = np.asarray((mat > 0).sum(axis=0)).ravel()
    mito_umis = np.asarray(mat[mito_mask, :].sum(axis=0)).ravel() if mito_mask.any() else np.zeros_like(umis)
    mito_pct = np.divide(mito_umis, umis, out=np.zeros_like(umis, dtype=float), where=umis > 0)

    qc = pd.DataFrame(
        {
            "cell_id": cells,
            "UMIs": umis,
            "nGenes": n_genes,
            "mito.percent": mito_pct,
        }
    )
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
        arguments={"modality": modality, "assay_name": assay_name or "counts"},
        outputs={"Saved": str((obj.root / "metadata" / "cell_data.tsv").resolve())},
        banner=[
            f"Modality: {modality} | Assay: {assay_name or 'counts'}",
            f"Cells: {len(cells):,}",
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
    filter_by_cell_id: Sequence[str] | None = None,
    keep_cell_id: Sequence[str] | None = None,
) -> SodaObject:
    obj = as_obj(x)
    clock = ToolClock.start(obj, "cell_filter")
    cd = obj.cell_data.copy()
    if cd.empty:
        raise ValueError("cell_data is empty; run qc_stats / make_obj first.")
    if "cell_id" not in cd.columns:
        cd = cd.copy()
        cd["cell_id"] = cd.index.astype(str)

    mask = pd.Series(True, index=cd.index)
    if "mito.percent" in cd.columns:
        mask &= (cd["mito.percent"] >= min_mito) & (cd["mito.percent"] <= max_mito)
    if "nGenes" in cd.columns:
        mask &= (cd["nGenes"] >= min_genes) & (cd["nGenes"] <= max_genes)
    if "UMIs" in cd.columns:
        mask &= (cd["UMIs"] >= min_umis) & (cd["UMIs"] <= max_umis)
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
    clock.finish(
        f"kept={obj.n_cells}/{n0}",
        arguments={
            "min_mito": min_mito,
            "max_mito": max_mito,
            "min_genes": min_genes,
            "min_umis": min_umis,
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
