"""Lazy normalization helpers (shared SODA contract with iCellR2).

Size-factor-only assays (``aggregation = "lazy_norm"``) keep raw counts on
disk and apply scaling on read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse

Transform = Literal["none", "log2p1", "log1p", "auto"]


def read_size_factors(path: str | Path | None) -> dict[str, float] | None:
    """Read ``cell_id``, ``size_factor`` TSV → dict (or None)."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    df = pd.read_csv(p, sep="\t")
    if df.empty:
        return None
    id_col = "cell_id" if "cell_id" in df.columns else df.columns[0]
    if "size_factor" in df.columns:
        sf_col = "size_factor"
    elif df.shape[1] >= 2:
        sf_col = df.columns[1]
    else:
        raise ValueError(f"size_factors table needs a size_factor column: {p}")
    return {
        str(i): float(v)
        for i, v in zip(df[id_col].astype(str), df[sf_col].astype(float))
    }


def assay_info(obj: Any, modality: str, assay_name: str) -> dict[str, Any]:
    mod = (obj.modalities or {}).get(modality) or {}
    assays = mod.get("assays") or {}
    info = assays.get(assay_name) or {}
    return info if isinstance(info, dict) else {}


def assay_is_lazy_norm(obj: Any, modality: str, assay_name: str) -> bool:
    info = assay_info(obj, modality, assay_name)
    if str(info.get("aggregation") or info.get("aggregation_type") or "") == "lazy_norm":
        return True
    # Disk fallback: size_factors.tsv present, no assay HDF5
    root = Path(obj.root)
    assay_dir = root / "modalities" / modality / "assays" / assay_name
    sf = assay_dir / "size_factors.tsv"
    if not sf.is_file():
        return False
    h5s = list(assay_dir.rglob("*.h5")) + list(assay_dir.rglob("*.hdf5"))
    return len(h5s) == 0


def size_factors_path(obj: Any, modality: str, assay_name: str) -> Path | None:
    info = assay_info(obj, modality, assay_name)
    p = info.get("size_factors_path")
    if p:
        cand = Path(p)
        if cand.is_file():
            return cand
    default = Path(obj.root) / "modalities" / modality / "assays" / assay_name / "size_factors.tsv"
    return default if default.is_file() else None


def assay_size_factors(obj: Any, modality: str, assay_name: str) -> dict[str, float] | None:
    if not assay_is_lazy_norm(obj, modality, assay_name):
        return None
    return read_size_factors(size_factors_path(obj, modality, assay_name))


def lazy_source_assay(obj: Any, modality: str, assay_name: str) -> str:
    info = assay_info(obj, modality, assay_name)
    src = info.get("source_assay") or "counts"
    return str(src)


def scale_cols_by_sf(
    mat: sparse.spmatrix,
    cell_ids: list[str],
    size_factors: dict[str, float] | None,
) -> sparse.csc_matrix:
    """Divide columns (cells) by size factors; features × cells CSC."""
    out = mat.tocsc().astype(np.float64, copy=False)
    if not size_factors:
        return out.tocsc()
    sf = np.asarray([float(size_factors.get(c, np.nan)) for c in cell_ids], dtype=float)
    if np.any(~np.isfinite(sf) | (sf <= 0)):
        bad = int(np.sum(~np.isfinite(sf) | (sf <= 0)))
        raise ValueError(f"Missing or non-positive size factors for {bad} cells.")
    return (out @ sparse.diags(1.0 / sf)).tocsc()


def transform_sparse(
    mat: sparse.spmatrix,
    transform: Transform = "none",
) -> sparse.csc_matrix:
    """Apply log transforms to nonzero entries only."""
    out = mat.tocsc().astype(np.float64, copy=True)
    if transform in (None, "none", "auto"):
        return out
    if transform == "log1p":
        out.data = np.log1p(out.data)
    elif transform == "log2p1":
        out.data = np.log2(out.data + 1.0)
    else:
        raise ValueError(f"Unknown transform: {transform!r}")
    return out


def resolve_transform(transform: Transform, assay_name: str | None) -> str:
    if transform == "auto" or transform is None:
        if assay_name == "scale.data":
            return "none"
        return "log2p1"
    return transform
