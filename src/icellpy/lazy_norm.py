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


def _barcode_aliases(barcode: str) -> list[str]:
    """10x gem suffix variants: ``AAA-1`` ↔ ``AAA.1`` (SODA ``clean_name``).

    Only pass the barcode segment — never a full ``sample_barcode`` id (``clean_name``
    would turn the sample/barcode ``_`` separator into ``.``).
    """
    from .types import clean_name

    b = str(barcode)
    out = [b]
    cleaned = clean_name(b)
    if cleaned not in out:
        out.append(cleaned)
    if "-" in b:
        dotted = b.replace("-", ".")
        if dotted not in out:
            out.append(dotted)
    if "." in b:
        dashed = b.replace(".", "-")
        if dashed not in out:
            out.append(dashed)
    return out


def _resolve_sf_vector(
    cell_ids: list[str],
    size_factors: dict[str, float],
) -> np.ndarray:
    """Map cell_ids → size factors with barcode / sample-prefix fallbacks.

    Pointer loads sometimes emit raw 10x barcodes (``…-1``) while SF keys are
    ``{sample}_{clean_name(barcode)}`` (``….1``). Prefer exact matches, then
    unique barcode-suffix / dash–dot aliases.
    """
    n = len(cell_ids)
    sf = np.full(n, np.nan, dtype=float)
    # exact
    for i, c in enumerate(cell_ids):
        v = size_factors.get(c)
        if v is not None:
            sf[i] = float(v)
    missing = np.where(~np.isfinite(sf) | (sf <= 0))[0]
    if missing.size == 0:
        return sf

    # Index SF keys by full id and by barcode-segment aliases (not full-id clean_name)
    by_barcode: dict[str, list[str]] = {}
    for k in size_factors:
        by_barcode.setdefault(k, []).append(k)
        bc = k.rsplit("_", 1)[-1] if "_" in k else k
        for alias in _barcode_aliases(bc):
            by_barcode.setdefault(alias, []).append(k)

    for i in missing.tolist():
        c = cell_ids[i]
        cand = by_barcode.get(c)
        if not cand:
            bc = c.rsplit("_", 1)[-1] if "_" in c else c
            for alias in _barcode_aliases(bc):
                cand = by_barcode.get(alias)
                if cand:
                    break
        if not cand:
            continue
        # unique match only
        uniq = list(dict.fromkeys(cand))
        if len(uniq) == 1:
            sf[i] = float(size_factors[uniq[0]])
    return sf


def scale_cols_by_sf(
    mat: sparse.spmatrix,
    cell_ids: list[str],
    size_factors: dict[str, float] | None,
) -> sparse.csc_matrix:
    """Divide columns (cells) by size factors; features × cells CSC."""
    out = mat.tocsc().astype(np.float64, copy=False)
    if not size_factors:
        return out.tocsc()
    sf = _resolve_sf_vector(list(cell_ids), size_factors)
    if np.any(~np.isfinite(sf) | (sf <= 0)):
        bad = int(np.sum(~np.isfinite(sf) | (sf <= 0)))
        raise ValueError(f"Missing or non-positive size factors for {bad} cells.")
    return (out @ sparse.diags(1.0 / sf)).tocsc()


def subset_size_factors_to_cells(
    obj: Any,
    modality: str,
    kept_cell_ids: list[str] | set[str],
) -> None:
    """Rewrite lazy-norm size_factors.tsv rows to the kept cell universe.

    After ``cell_filter``, SF tables may still list dropped barcodes. Subsetting
    keeps pointer / lazy-norm reads aligned with ``cell_data``.
    """
    modality = modality.lower()
    keep = {str(c) for c in kept_cell_ids}
    if not keep:
        return
    mod = (obj.modalities or {}).get(modality) or {}
    assays = mod.get("assays") or {}
    for aname, info in list(assays.items()):
        if not isinstance(info, dict):
            continue
        agg = str(info.get("aggregation") or info.get("aggregation_type") or "")
        path = size_factors_path(obj, modality, aname)
        if path is None or not path.is_file():
            continue
        if agg and agg != "lazy_norm" and not assay_is_lazy_norm(obj, modality, aname):
            # Still trim SF sidecar if present next to a lazy data assay
            if aname not in ("data",) and "size_factor" not in path.name:
                continue
        df = pd.read_csv(path, sep="\t")
        if df.empty:
            continue
        id_col = "cell_id" if "cell_id" in df.columns else df.columns[0]
        before = len(df)
        df = df.loc[df[id_col].astype(str).isin(keep)].copy()
        if len(df) == before:
            continue
        df.to_csv(path, sep="\t", index=False)
        info["n_cells"] = int(len(df))
        assays[aname] = info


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
