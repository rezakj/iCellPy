"""Shared helpers: coerce object, persist tables, load assays, write reductions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .io_h5 import read_csc_hdf5, write_csc_hdf5
from .soda import SodaObject, open_soda


def as_obj(x: SodaObject | str | Path) -> SodaObject:
    if isinstance(x, SodaObject):
        return x
    return open_soda(x)


def assay_cell_ids(sample_id: str, barcodes: list[str] | tuple[str, ...]) -> list[str]:
    """Build ``{sample}_{barcode}`` ids the same way as ``make_obj`` / ``qc_stats``.

    10x H5 barcodes keep the gem suffix as ``-1``; SODA cell_data and lazy
    size-factor keys use ``clean_name`` (``-`` → ``.``). Callers that prefix
    raw H5 barcodes without cleaning never match ``cell_data`` / SF tables.
    """
    from .types import clean_name

    sid = clean_name(sample_id)
    return [f"{sid}_{clean_name(c)}" for c in barcodes]


def unlink_rds(*paths: str | Path) -> None:
    """Remove forbidden legacy ``.rds`` twins from SODA (iCellR2 parity)."""
    for p in paths:
        path = Path(p)
        if path.suffix.lower() != ".rds":
            # also accept stem without extension → stem.rds
            path = path if path.suffix else Path(str(path) + ".rds")
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if out.index.name or (out.index.dtype == object and "cell_id" not in out.columns):
        if "cell_id" not in out.columns and out.index.name == "cell_id":
            out = out.reset_index()
        elif "cell_id" not in out.columns and not isinstance(out.index, pd.RangeIndex):
            out = out.copy()
            out.insert(0, "cell_id", out.index.astype(str))
    out.to_csv(path, sep="\t", index=False)
    unlink_rds(Path(str(path).rsplit(".", 1)[0] + ".rds"))


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str)
    if str(path).lower().endswith(".json"):
        unlink_rds(Path(str(path)[:-5] + ".rds"))


def persist_cell_data(obj: SodaObject) -> None:
    path = obj.root / "metadata" / "cell_data.tsv"
    write_tsv(obj.cell_data, path)
    # drop legacy (forbidden in SODA)
    for ext in (".rds", ".parquet"):
        p = obj.root / "metadata" / f"cell_data{ext}"
        if p.exists():
            p.unlink()


def persist_sample_data(obj: SodaObject) -> None:
    write_tsv(obj.sample_data, obj.root / "metadata" / "sample_data.tsv")


def log_cmd(
    obj: SodaObject,
    name: str,
    msg: str = "",
    *,
    wall: float | None = None,
    cpu: float | None = None,
    n_cells: int | None = None,
) -> None:
    """Append to ``iCellPy.log``. If wall is set, also update ``benchmark.txt``."""
    if wall is not None:
        from .benchmark import record_tool

        record_tool(
            obj,
            name,
            wall=float(wall),
            cpu=float(cpu or 0.0),
            n_cells=n_cells,
            msg=msg,
        )
        return
    from .soda_layout import ICELLPY_LOG_NAME

    log = obj.root / ICELLPY_LOG_NAME
    with log.open("a") as f:
        f.write(f"{name} {msg}\n".rstrip() + "\n")


def resolve_assay_sample_id(
    obj: SodaObject,
    modality: str,
    src: str | Path,
    assay_name: str | None = None,
) -> str:
    """Map an on-disk assay H5 (or pointer target) to the SODA sample folder name.

    External 10x pointers resolve to files like ``filtered_feature_bc_matrix.h5``;
    cell_ids / size factors use the sample folder (e.g. ``e18_brain``), not the
    file stem. Match ``tenx_pointer.json`` / local ``<sample>.h5`` under counts
    (and the requested assay) the same way as streamed QC / gene_stats / PCA.
    """
    from .io_h5 import resolve_tenx_source

    modality = modality.lower()
    try:
        src_r = Path(src).resolve()
    except OSError:
        src_r = Path(src)
    roots: list[Path] = []
    counts_root = Path(obj.root) / "modalities" / modality / "assays" / "counts"
    roots.append(counts_root)
    if assay_name and assay_name not in ("counts", "data"):
        roots.append(Path(obj.root) / "modalities" / modality / "assays" / assay_name)
    elif assay_name == "data":
        roots.append(Path(obj.root) / "modalities" / modality / "assays" / "data")
    for root in roots:
        if not root.is_dir():
            continue
        for sub in root.iterdir():
            if not sub.is_dir():
                continue
            ptr = sub / "tenx_pointer.json"
            local = sub / f"{sub.name}.h5"
            try:
                if ptr.is_file() and resolve_tenx_source(ptr).resolve() == src_r:
                    return sub.name
                if local.is_file() and local.resolve() == src_r:
                    return sub.name
            except (OSError, FileNotFoundError):
                continue
    return Path(src).stem


def assay_h5_paths(obj: SodaObject, modality: str = "rna", assay_name: str | None = None) -> list[Path]:
    from .io_h5 import resolve_tenx_source
    from .lazy_norm import assay_is_lazy_norm, lazy_source_assay

    modality = modality.lower()
    mod = obj.modalities.get(modality) or {}
    if assay_name is None:
        assay_name = mod.get("active_assay") or "counts"
    # lazy_norm: resolve to source assay HDF5 (usually counts)
    if assay_name and assay_is_lazy_norm(obj, modality, assay_name):
        return assay_h5_paths(obj, modality, lazy_source_assay(obj, modality, assay_name))

    assays = mod.get("assays") or {}
    info = assays.get(assay_name) if assay_name else None
    paths: list[Path] = []
    if info:
        if info.get("paths"):
            paths = [Path(p) for p in info["paths"] if p]
        elif info.get("path"):
            paths = [Path(info["path"])]
    if not paths:
        root = obj.root / "modalities" / modality / "assays" / (assay_name or "counts")
        if root.is_dir():
            # Prefer R-compatible assay_source.h5; else unique *.h5 (avoid double-loading aliases)
            src = root / "assay_source.h5"
            if src.is_file():
                paths = [src]
            else:
                paths = sorted(root.rglob("*.h5")) + sorted(root.rglob("*.hdf5"))
                # Pointer-only samples (no local H5)
                for ptr in sorted(root.rglob("tenx_pointer.json")):
                    try:
                        paths.append(resolve_tenx_source(ptr))
                    except FileNotFoundError:
                        pass
                # de-dupe by resolved path
                seen = set()
                uniq = []
                for p in paths:
                    try:
                        rp = p.resolve()
                    except OSError:
                        continue
                    if rp in seen:
                        continue
                    seen.add(rp)
                    uniq.append(p)
                paths = uniq
    # Resolve pointers / missing local copies to external tenx sources
    resolved: list[Path] = []
    seen_r: set = set()
    for p in paths:
        try:
            if p.is_file():
                rp = p.resolve()
            else:
                # sample dir or missing local h5 beside a pointer
                cand = p if p.is_dir() else p.parent
                rp = resolve_tenx_source(cand if (cand / "tenx_pointer.json").is_file() else p)
                rp = rp.resolve()
        except (OSError, FileNotFoundError):
            continue
        if rp in seen_r:
            continue
        seen_r.add(rp)
        resolved.append(rp)
    paths = resolved
    # also try data
    if not paths and assay_name != "data":
        return assay_h5_paths(obj, modality, "data") if (obj.root / "modalities" / modality / "assays" / "data").exists() else []
    return [p for p in paths if p.is_file()]


def load_assay_matrix(
    obj: SodaObject,
    modality: str = "rna",
    assay_name: str | None = None,
    use_cell_data: bool = True,
    *,
    apply_lazy_norm: bool = True,
) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    """Load and column-bind assay H5 files; optionally subset to cell_data ids.

    For ``lazy_norm`` assays, loads the source counts and applies size factors
    when ``apply_lazy_norm`` is True (iCellR2 parity).
    """
    from .lazy_norm import assay_is_lazy_norm, assay_size_factors, lazy_source_assay, scale_cols_by_sf

    modality = modality.lower()
    mod = obj.modalities.get(modality) or {}
    if assay_name is None:
        assay_name = mod.get("active_assay") or "counts"

    requested = assay_name
    lazy = bool(requested and assay_is_lazy_norm(obj, modality, requested))
    src_assay = lazy_source_assay(obj, modality, requested) if lazy else (requested or "counts")

    paths = assay_h5_paths(obj, modality, assay_name)
    if not paths:
        for name in ("data", "counts"):
            paths = assay_h5_paths(obj, modality, name)
            if paths:
                assay_name = name
                break
    if not paths:
        raise FileNotFoundError(f"No assay HDF5 for modality={modality} assay={assay_name}")

    keep = None
    if use_cell_data and not obj.cell_data.empty:
        if "cell_id" in obj.cell_data.columns:
            keep = set(obj.cell_data["cell_id"].astype(str))
        else:
            keep = set(obj.cell_data.index.astype(str))

    mats = []
    feats0 = None
    cells_all: list[str] = []
    for p in paths:
        mat, feats, cells = read_csc_hdf5(p)
        sid = resolve_assay_sample_id(obj, modality, p, src_assay)
        # clean_name barcodes so 10x "-1" matches cell_data / size_factors ".1"
        pref = assay_cell_ids(sid, cells)
        raw_clean = [c.rsplit("_", 1)[-1] for c in pref]
        raw = [str(c) for c in cells]
        if keep is not None:
            # Prefer prefixed ids when they match; else barcodes already stored
            # as full cell_ids (materialized single-file ``data`` / iba_ccca).
            candidates = (pref, list(raw_clean), raw)
            ids = max(candidates, key=lambda xs: sum(1 for c in xs if c in keep))
            idx = [i for i, c in enumerate(ids) if c in keep]
            if not idx:
                # Do not silently keep every barcode when cell_data matched none
                # (wrong sample prefix used to load all 1.3M cells + break SFs).
                continue
            mat = mat[:, idx]
            ids = [ids[i] for i in idx]
        else:
            ids = pref

        if feats0 is None:
            feats0 = list(feats)
        elif list(feats) != feats0:
            # align to feats0
            fmap = {f: i for i, f in enumerate(feats)}
            rows = [fmap[f] for f in feats0 if f in fmap]
            if len(rows) == len(feats0):
                mat = mat[rows, :]
            else:
                raise ValueError("Feature mismatch across assay files; re-run make_obj/norm_data.")
        mats.append(mat.tocsc())
        cells_all.extend(ids)

    if not mats:
        raise ValueError(
            "No assay columns matched cell_data. Check sample_id prefixes vs size factors."
        )

    merged = sparse.hstack(mats, format="csc") if len(mats) > 1 else mats[0]
    # float64: float32 densify/SF scale overflows at atlas scale (~1M cells)
    merged = merged.tocsc().astype(np.float64, copy=False)

    if lazy and apply_lazy_norm and requested:
        sf = assay_size_factors(obj, modality, requested)
        if sf:
            merged = scale_cols_by_sf(merged, cells_all, sf)

    return merged, list(feats0 or []), cells_all


def write_dense_h5(mat: np.ndarray, path: Path, row_ids: list[str], col_ids: list[str]) -> None:
    """Write dense matrix under ``/data`` (shared with iCellR2).

    Logical layout: ``mat[i, j]`` ↔ ``row_ids[i]``, ``col_ids[j]``
    (embeddings: cells × dims). On disk we store the **transpose** so the
    file matches hdf5r's historical layout (dims × cells as seen by h5py),
    which R already reads/writes.
    """
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("write_dense_h5 expects a 2-D matrix")
    if mat.shape != (len(row_ids), len(col_ids)):
        raise ValueError(
            f"mat shape {mat.shape} != (len(row_ids)={len(row_ids)}, "
            f"len(col_ids)={len(col_ids)})"
        )
    dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as h5:
        g = h5.create_group("data")
        # Match R/hdf5r on-disk orientation: (n_cols, n_rows) = dims × cells
        g.create_dataset("matrix", data=np.ascontiguousarray(mat.T))
        g.create_dataset("row_ids", data=np.asarray(row_ids, dtype=object), dtype=dt)
        g.create_dataset("col_ids", data=np.asarray(col_ids, dtype=object), dtype=dt)
        g.attrs["layout"] = "icellr2_dense_v1"
        g.attrs["logical"] = "rows=row_ids, cols=col_ids"


def read_dense_h5(path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Read dense ``/data`` matrix; always return ``(n_rows, n_cols)`` = cells × dims."""
    import h5py

    with h5py.File(path, "r") as h5:
        g = h5["data"] if "data" in h5 else h5
        mat = np.asarray(g["matrix"][:], dtype=np.float64)
        rows = [x.decode() if isinstance(x, bytes) else str(x) for x in g["row_ids"][:]]
        cols = [x.decode() if isinstance(x, bytes) else str(x) for x in g["col_ids"][:]]

    # Orient so mat.shape == (len(rows), len(cols))
    if mat.shape == (len(rows), len(cols)):
        pass
    elif mat.shape == (len(cols), len(rows)):
        mat = mat.T
    elif mat.shape[0] == len(rows) and mat.shape[1] != len(cols):
        pass  # best effort
    elif mat.shape[1] == len(rows):
        mat = mat.T
    return mat, rows, cols


def update_manifest_reduction(obj: SodaObject, modality: str, name: str, emb_path: Path, meta_path: Path) -> None:
    man_path = obj.root / "soda.json"
    man = {}
    if man_path.is_file():
        man = json.loads(man_path.read_text())
    mods = man.setdefault("modalities", {})
    m = mods.setdefault(modality, {})
    reds = m.setdefault("reductions", {})
    reds[name] = {"embeddings": str(emb_path), "meta": str(meta_path)}
    m["active_reduction"] = name
    write_json(man, man_path)
    obj.modalities.setdefault(modality, {}).setdefault("reductions", {})[name] = {
        "embeddings": str(emb_path),
        "meta": str(meta_path),
    }


def reload(obj: SodaObject) -> SodaObject:
    return open_soda(obj.root)
