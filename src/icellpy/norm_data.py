"""Normalize assays — materialized HDF5 or lazy size-factor-only (iCellR2 parity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse

from .benchmark import ToolClock
from .io_h5 import read_csc_hdf5, write_csc_hdf5
from .object_utils import unlink_rds
from .soda import SodaObject, open_soda

NormMethod = Literal[
    "global.glsf", "rpm", "LogNormalize", "ranked.glsf", "deseq", "no.norm"
]


def _load_counts_handles(obj: SodaObject, modality: str, assay_name: str):
    from .object_utils import assay_h5_paths

    mod = obj.modalities.get(modality) or {}
    assays = mod.get("assays") or {}
    info = assays.get(assay_name)
    if not info:
        if not assays:
            raise KeyError(f"No assays for modality {modality}")
        assay_name = next(iter(assays))
        info = assays[assay_name]
    paths = [str(p) for p in assay_h5_paths(obj, modality, assay_name)]
    if not paths:
        paths = info.get("paths") or ([] if not info.get("path") else [info["path"]])
    if not paths:
        root = obj.root / "modalities" / modality / "assays" / assay_name
        paths = [str(p) for p in root.rglob("*.h5")]
        for ptr in root.rglob("tenx_pointer.json"):
            try:
                from .io_h5 import resolve_tenx_source

                paths.append(str(resolve_tenx_source(ptr)))
            except FileNotFoundError:
                pass
    if not paths:
        raise FileNotFoundError(f"No HDF5 assays found for {modality}/{assay_name}")
    return paths, assay_name


def _merge_counts(
    obj: SodaObject,
    paths: list[str],
    *,
    use_cell_data: bool,
) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    mats = []
    all_feats = None
    all_cells: list[str] = []
    keep = (
        set(obj.cell_data["cell_id"].astype(str))
        if use_cell_data and not obj.cell_data.empty and "cell_id" in obj.cell_data.columns
        else None
    )

    for p in paths:
        mat, feats, cells = read_csc_hdf5(p)
        sid = Path(p).stem
        prefixed = [f"{sid}_{c}" for c in cells]
        if keep is not None:
            use_pref = sum(1 for c in prefixed if c in keep) >= sum(
                1 for c in cells if c in keep
            )
            ids = prefixed if use_pref else list(cells)
            idx = [i for i, c in enumerate(ids) if c in keep]
            if idx:
                mat = mat[:, idx]
                ids = [ids[i] for i in idx]
            else:
                ids = prefixed
        else:
            ids = prefixed
        if all_feats is None:
            all_feats = feats
        else:
            if feats != all_feats:
                fmap = {f: i for i, f in enumerate(feats)}
                rows = [fmap[f] for f in all_feats if f in fmap]
                if len(rows) != len(all_feats):
                    universe = list(dict.fromkeys(list(all_feats) + list(feats)))

                    def align(m, fsrc, funiv):
                        idxmap = {f: i for i, f in enumerate(fsrc)}
                        out = sparse.csc_matrix((len(funiv), m.shape[1]), dtype=np.float32)
                        for r, f in enumerate(funiv):
                            if f in idxmap:
                                out[r, :] = m[idxmap[f], :]
                        return out

                    mat = align(mat, feats, universe)
                    mats = [align(m, all_feats, universe) for m in mats]
                    all_feats = universe
                else:
                    mat = mat[rows, :]
        mats.append(mat)
        all_cells.extend(ids)

    merged = sparse.hstack(mats, format="csc") if len(mats) > 1 else mats[0]
    return merged.tocsc().astype(np.float32, copy=False), list(all_feats or []), all_cells


def _library_sizes_from_qc(
    cell_ids: list[str],
    cell_data: pd.DataFrame | None,
) -> np.ndarray | None:
    """Return UMIs aligned to cell_ids, or None if incomplete."""
    if cell_data is None or cell_data.empty or "UMIs" not in cell_data.columns:
        return None
    cd = cell_data
    if "cell_id" in cd.columns:
        m = pd.Series(pd.to_numeric(cd["UMIs"], errors="coerce").to_numpy(), index=cd["cell_id"].astype(str))
    else:
        m = pd.Series(pd.to_numeric(cd["UMIs"], errors="coerce").to_numpy(), index=cd.index.astype(str))
    try:
        umi = m.reindex(list(cell_ids)).to_numpy(dtype=float)
    except Exception:
        return None
    if umi.shape[0] != len(cell_ids):
        return None
    if not np.all(np.isfinite(umi) & (umi > 0)):
        return None
    return umi


def _deseq_size_factors(merged: sparse.csc_matrix) -> np.ndarray:
    """DESeq2-style median-of-ratios with poscounts geometric means."""
    m = merged.tocsc().astype(float)
    n_genes, n_cells = m.shape
    # Poscounts: geo mean over positive counts only
    sum_log = np.zeros(n_genes, dtype=float)
    n_pos = np.zeros(n_genes, dtype=np.int64)
    # Iterate CSC columns' nonzeros
    indptr, indices, data = m.indptr, m.indices, m.data
    for j in range(n_cells):
        start, end = indptr[j], indptr[j + 1]
        if start == end:
            continue
        rows = indices[start:end]
        vals = data[start:end]
        pos = vals > 0
        if not np.any(pos):
            continue
        rows = rows[pos]
        lx = np.log(vals[pos].astype(float))
        np.add.at(sum_log, rows, lx)
        np.add.at(n_pos, rows, 1)

    loggeomeans = np.full(n_genes, -np.inf, dtype=float)
    ok = n_pos > 0
    loggeomeans[ok] = sum_log[ok] / n_pos[ok]
    if not np.any(np.isfinite(loggeomeans)):
        raise ValueError("DESeq size factors: no gene with positive counts.")

    geo = np.exp(loggeomeans)
    sf = np.full(n_cells, np.nan, dtype=float)
    finite = np.isfinite(loggeomeans)
    for j in range(n_cells):
        start, end = indptr[j], indptr[j + 1]
        if start == end:
            continue
        rows = indices[start:end]
        vals = data[start:end].astype(float)
        mask = (vals > 0) & finite[rows]
        if not np.any(mask):
            continue
        ratios = vals[mask] / geo[rows[mask]]
        sf[j] = float(np.median(ratios))

    # Fall back to library size for failed cells
    lib = np.asarray(m.sum(axis=0)).ravel()
    bad = ~np.isfinite(sf) | (sf <= 0)
    sf[bad] = np.maximum(lib[bad], 1.0)
    mu = float(np.mean(sf))
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("Invalid mean DESeq size factor.")
    return sf / mu


def _compute_size_factors(
    merged: sparse.csc_matrix,
    *,
    norm_method: NormMethod,
    top_rank: int,
    rpm_factor: float,
    scale_factor: float,
    cell_ids: list[str] | None = None,
    cell_data: pd.DataFrame | None = None,
) -> tuple[np.ndarray, str]:
    """Return (size_factors, library_size_source)."""
    n = merged.shape[1]
    sf = np.ones(n, dtype=float)
    if norm_method == "no.norm":
        return sf, "none"
    if norm_method == "deseq":
        return _deseq_size_factors(merged), "deseq"

    umi = None
    if cell_ids is not None and len(cell_ids) == n:
        umi = _library_sizes_from_qc(cell_ids, cell_data)

    if norm_method in ("global.glsf", "rpm", "LogNormalize"):
        if umi is not None:
            lib = umi
            src = "UMIs"
        else:
            lib = np.asarray(merged.sum(axis=0)).ravel()
            lib[lib <= 0] = 1.0
            src = "colSums"
        if norm_method == "rpm":
            return lib / float(rpm_factor), src
        if norm_method == "LogNormalize":
            return lib / float(scale_factor), src
        return lib / lib.mean(), src

    # ranked.glsf
    means = np.asarray(merged.mean(axis=1)).ravel()
    top = np.argsort(means)[::-1][: max(1, int(top_rank))]
    sub = merged[top, :]
    sf = np.asarray(sub.sum(axis=0)).ravel()
    bad = sf <= 0
    if np.any(bad):
        if umi is not None:
            sf[bad] = umi[bad]
            src = "ranked+UMIs"
        else:
            lib = np.asarray(merged.sum(axis=0)).ravel()
            lib[lib <= 0] = 1.0
            sf[bad] = lib[bad]
            src = "ranked+colSums"
    else:
        src = "ranked.top"
    sf[sf <= 0] = 1.0
    return sf / sf.mean(), src


def norm_data(
    obj: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    new_assay_name: str = "data",
    norm_method: NormMethod = "global.glsf",
    top_rank: int = 500,
    rpm_factor: float = 1e4,
    scale_factor: float = 10000,
    use_cell_data: bool = True,
    merge: bool | None = None,
    materialize: bool = True,
    overwrite: bool = True,
) -> SodaObject:
    """Normalize counts (iCellR2 ``norm.data`` parity).

    Parameters
    ----------
    norm_method
        ``global.glsf`` (default), ``rpm`` (``rpm_factor=1e4``),
        ``LogNormalize`` (``scale_factor=10000``, natural ``log1p`` on
        materialize), ``ranked.glsf``, ``deseq``, or ``no.norm``.
        Library-size methods reuse QC ``UMIs`` when present.
    materialize
        If ``True`` (default), write a full normalized sparse HDF5 assay
        (10x: fast copy + in-place scale). If ``False``, write size factors
        only and register a lazy ``data`` assay over raw counts.
    """
    if not isinstance(obj, SodaObject):
        obj = open_soda(obj)
    clock = ToolClock.start(obj, "norm_data")
    modality = modality.lower()
    if assay_name is None:
        assay_name = (obj.modalities.get(modality) or {}).get("active_assay") or "counts"

    paths, assay_name = _load_counts_handles(obj, modality, assay_name)
    if merge is None:
        merge = len(paths) > 1

    # Lazy + library-size methods: size factors from QC UMIs (no full matrix load)
    lazy_from_qc = (
        not materialize
        and norm_method in ("global.glsf", "rpm", "LogNormalize", "no.norm")
        and use_cell_data
        and not obj.cell_data.empty
        and "cell_id" in obj.cell_data.columns
        and (norm_method == "no.norm" or "UMIs" in obj.cell_data.columns)
    )
    merged = None
    if lazy_from_qc:
        all_cells = obj.cell_data["cell_id"].astype(str).tolist()
        # Feature count from feature_data when present
        fd = obj.root / "metadata" / f"{modality}_feature_data.tsv"
        if fd.is_file():
            all_feats = pd.read_csv(fd, sep="\t")["feature_id"].astype(str).tolist()
        else:
            all_feats = []
        n = len(all_cells)
        if norm_method == "no.norm":
            sf = np.ones(n, dtype=float)
            lib_src = "none"
        else:
            umi = _library_sizes_from_qc(all_cells, obj.cell_data)
            if umi is None:
                lazy_from_qc = False
            else:
                if norm_method == "rpm":
                    sf = umi / float(rpm_factor)
                elif norm_method == "LogNormalize":
                    sf = umi / float(scale_factor)
                else:
                    sf = umi / umi.mean()
                lib_src = "UMIs"
    if not lazy_from_qc:
        merged, all_feats, all_cells = _merge_counts(
            obj, paths, use_cell_data=use_cell_data
        )
        sf, lib_src = _compute_size_factors(
            merged,
            norm_method=norm_method,
            top_rank=top_rank,
            rpm_factor=rpm_factor,
            scale_factor=scale_factor,
            cell_ids=list(all_cells),
            cell_data=obj.cell_data,
        )

    dest_dir = obj.root / "modalities" / modality / "assays" / new_assay_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    sf_path = dest_dir / "size_factors.tsv"
    sf_df = pd.DataFrame({"cell_id": list(all_cells), "size_factor": np.asarray(sf).ravel()})
    sf_df.to_csv(sf_path, sep="\t", index=False)
    unlink_rds(dest_dir / "size_factors.rds")

    dest = None
    if materialize:
        if merged is None:
            merged, all_feats, all_cells = _merge_counts(
                obj, paths, use_cell_data=use_cell_data
            )
            sf, lib_src = _compute_size_factors(
                merged,
                norm_method=norm_method,
                top_rank=top_rank,
                rpm_factor=rpm_factor,
                scale_factor=scale_factor,
                cell_ids=list(all_cells),
                cell_data=obj.cell_data,
            )
            sf_df = pd.DataFrame(
                {"cell_id": list(all_cells), "size_factor": np.asarray(sf).ravel()}
            )
            sf_df.to_csv(sf_path, sep="\t", index=False)
        if norm_method == "no.norm":
            out = merged
        else:
            out = merged @ sparse.diags(1.0 / sf)
            if norm_method == "LogNormalize":
                out = out.tocsc(copy=True)
                out.data = np.log1p(out.data)
        # Match iCellR2: single merged file assay_source.h5
        dest = dest_dir / "assay_source.h5"
        write_csc_hdf5(
            out,
            dest,
            feature_ids=list(all_feats),
            cell_ids=list(all_cells),
            overwrite=overwrite,
        )
        clock.n_cells = int(out.shape[1])
        shape_note = f"{out.shape[0]}x{out.shape[1]}"
        assay_entry = {
            "active": True,
            "aggregation": "single",
            "path": str(dest.resolve()),
            "size_factors_path": str(sf_path.resolve()),
            "materialize": True,
            "lazy_norm": False,
        }
    else:
        # Remove stale materialized assay if re-running lazy
        stale = dest_dir / "assay_source.h5"
        if stale.is_file() and overwrite:
            stale.unlink()
        clock.n_cells = int(len(all_cells) if merged is None else merged.shape[1])
        shape_note = f"{len(all_feats)}x{len(all_cells)} (lazy)"
        assay_entry = {
            "active": True,
            "aggregation": "lazy_norm",
            "aggregation_type": "lazy_norm",
            "source_assay": assay_name,
            "size_factors_path": str(sf_path.resolve()),
            "n_cells": len(all_cells),
            "n_features": len(all_feats),
            "materialize": False,
            "lazy_norm": True,
            "path": None,
        }

    man_path = obj.root / "soda.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text())
        mods = man.setdefault("modalities", {})
        m = mods.setdefault(modality, {})
        m["active_assay"] = new_assay_name
        assays = m.setdefault("assays", {})
        assays[new_assay_name] = assay_entry
        # keep params.normalization for R/Python reopen
        params = man.setdefault("params", {})
        norm_params = params.setdefault("normalization", {})
        norm_params[modality] = {
            "assay.name": assay_name,
            "new.assay.name": new_assay_name,
            "norm.method": norm_method,
            "merge": bool(merge),
            "materialize": bool(materialize),
            "lazy_norm": not bool(materialize),
            "top.rank": int(top_rank) if norm_method == "ranked.glsf" else None,
            "rpm.factor": float(rpm_factor) if norm_method == "rpm" else None,
            "scale.factor": float(scale_factor) if norm_method == "LogNormalize" else None,
            "preferred_transform": "log1p" if norm_method == "LogNormalize" else None,
            "n_cells": len(all_cells),
            "size_factors_path": str(sf_path.resolve()),
        }
        man_path.write_text(json.dumps(man, indent=2))

    # Also write metadata/params.json twin (portable)
    try:
        from .object_utils import write_json

        params_path = obj.root / "metadata" / "params.json"
        params_obj = {}
        if params_path.is_file():
            params_obj = json.loads(params_path.read_text())
        params_obj.setdefault("normalization", {})[modality] = {
            "assay.name": assay_name,
            "new.assay.name": new_assay_name,
            "norm.method": norm_method,
            "materialize": bool(materialize),
            "lazy_norm": not bool(materialize),
            "size_factors_path": str(sf_path.resolve()),
        }
        write_json(params_obj, params_path)
    except Exception:
        pass

    clock.finish(
        f"method={norm_method} lib={lib_src} assay={new_assay_name} "
        f"materialize={materialize} shape={shape_note} sf={sf_path}"
        + (f" path={dest}" if dest else "")
    )
    return open_soda(obj.root)
