"""Create a SODA archive (schema 1.0.0, shared with iCellR2)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .aggregation import data_aggregation
from .io_h5 import write_tenx_hdf5
from .soda import open_soda
from .soda_layout import ensure_soda_layout
from .types import Aggregation, AssayHandle, Sample, as_csc_float32, clean_name

# Keep in sync with pyproject.toml / icellpy.__version__ (avoid circular import via __init__).
_PACKAGE_VERSION = "0.2.1"

# Shared with iCellR2 make.obj — bump only when on-disk layout contracts change.
SODA_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0.0"
OBJECT_VERSION = "0.2.0"


def _write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str)


def _write_tenx_meta(dest_h5: Path, feature_ids: list[str], cell_ids: list[str]) -> None:
    """Write portable tenx_meta.json beside a 10x H5 (SODA forbids .rds)."""
    meta = {
        "type": "iCellR2_tenx_h5_meta",
        "source": str(dest_h5.resolve()),
        "layout": "matrix",
        "group": "matrix",
        "feature.field": "name",
        "feature_ids": list(feature_ids),
        "cell_ids": list(cell_ids),
        "n_features": len(feature_ids),
        "n_cells": len(cell_ids),
    }
    _write_json(meta, dest_h5.parent / "tenx_meta.json")


def _write_kv_tsv(mapping: dict[str, Any], path: Path) -> None:
    rows = [{"key": k, "value": "" if v is None else v} for k, v in mapping.items()]
    _write_tsv(pd.DataFrame(rows), path)


def make_obj(
    x: Any,
    *,
    out_dir: str | Path,
    project_name: str = "project",
    modality: str = "rna",
    assay_name: str = "counts",
    overwrite: bool = False,
    copy_raw: bool = True,
) -> "SodaObject":
    """Create ``<out_dir>.soda`` and return an opened :class:`SodaObject`."""
    from .soda import SodaObject  # local for typing

    out_dir = Path(out_dir)
    # allow user to pass stem or .soda
    soda_root = out_dir if str(out_dir).endswith(".soda") else Path(str(out_dir) + ".soda")
    if soda_root.exists():
        if not overwrite:
            raise FileExistsError(f"SODA exists: {soda_root}. Use overwrite=True.")
        shutil.rmtree(soda_root)

    # Normalize input to Aggregation / single assay
    if isinstance(x, Aggregation):
        agg = x
    elif isinstance(x, Sample):
        return _make_obj_single(
            x,
            soda_root=soda_root,
            project_name=project_name,
            modality=x.modality or modality,
            assay_name=assay_name,
            sample_id=x.sample_id,
            copy_raw=copy_raw,
        )
    elif isinstance(x, (list, dict)):
        if isinstance(x, list) and len(x) == 1:
            return _make_obj_single(
                x[0],
                soda_root=soda_root,
                project_name=project_name,
                modality=modality,
                assay_name=assay_name,
                sample_id=getattr(x[0], "sample_id", None) or "sample1",
                copy_raw=copy_raw,
            )
        agg = data_aggregation(samples=x, modality=modality)
    elif isinstance(x, AssayHandle) or hasattr(x, "shape"):
        return _make_obj_single(
            x,
            soda_root=soda_root,
            project_name=project_name,
            modality=modality,
            assay_name=assay_name,
            sample_id=getattr(x, "sample_id", None) or "sample1",
            copy_raw=copy_raw,
        )
    else:
        raise TypeError(f"Unsupported make_obj input: {type(x)}")

    return _make_obj_from_agg(
        agg,
        soda_root=soda_root,
        project_name=project_name,
        assay_name=assay_name,
        copy_raw=copy_raw,
    )


def _make_obj_single(
    x: Any,
    *,
    soda_root: Path,
    project_name: str,
    modality: str,
    assay_name: str,
    sample_id: str,
    copy_raw: bool,
) -> Any:
    sample_id = clean_name(sample_id)
    ensure_soda_layout(soda_root, modality)
    if isinstance(x, Sample):
        if x.handle is not None:
            mat = None
            handle = x.handle
            feats = handle.feature_ids
            cells = handle.cell_ids
            from .io_h5 import read_csc_hdf5

            if not feats or not cells:
                mat, feats, cells = read_csc_hdf5(handle.path, group=handle.group)
            else:
                mat, _, _ = read_csc_hdf5(handle.path, group=handle.group)
        else:
            mat = as_csc_float32(x.matrix)
            feats = x.feature_ids
            cells = x.cell_ids
    elif isinstance(x, AssayHandle):
        from .io_h5 import read_csc_hdf5

        mat, feats, cells = read_csc_hdf5(x.path, group=x.group)
    else:
        from scipy import sparse

        if isinstance(x, pd.DataFrame):
            mat = as_csc_float32(x)
            feats = [clean_name(i) for i in x.index.astype(str)]
            cells = [clean_name(c) for c in x.columns.astype(str)]
        elif sparse.issparse(x):
            mat = as_csc_float32(x)
            feats = list(getattr(x, "feature_ids", [f"f{i}" for i in range(mat.shape[0])]))
            cells = list(getattr(x, "cell_ids", [f"c{i}" for i in range(mat.shape[1])]))
        else:
            raise TypeError(type(x))

    # exist_ok: ensure_soda_layout may have already created the root (R: showWarnings=FALSE)
    soda_root.mkdir(parents=True, exist_ok=True)
    ensure_soda_layout(soda_root, modality)
    meta = soda_root / "metadata"
    assay_dir = soda_root / "modalities" / modality / "assays" / assay_name / sample_id
    for d in (meta, assay_dir, soda_root / "reductions", soda_root / "cache"):
        d.mkdir(parents=True, exist_ok=True)

    dest = assay_dir / f"{sample_id}.h5"
    handle = write_tenx_hdf5(mat, dest, feature_ids=feats, cell_ids=cells, overwrite=True)
    handle.sample_id = sample_id
    _write_tenx_meta(dest, list(feats), list(cells))

    cell_ids = [f"{sample_id}_{c}" for c in cells]
    cell_data = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "barcode": cells,
            "sample_id": sample_id,
            "condition_id": sample_id,
            "entity_type": "cell",
        }
    )
    sample_data = pd.DataFrame(
        {
            "sample_id": [sample_id],
            "condition_id": [sample_id],
            "modality": [modality],
            "assay_path": [handle.path],
        }
    )
    feature_data = pd.DataFrame(
        {"feature_id": feats, "feature_name": feats, "feature_type": modality}
    )
    _write_tsv(cell_data, meta / "cell_data.tsv")
    _write_tsv(sample_data, meta / "sample_data.tsv")
    _write_tsv(feature_data, meta / f"{modality}_feature_data.tsv")

    now = datetime.now(timezone.utc).isoformat()
    project_info = {
        "project_id": clean_name(project_name),
        "project_name": project_name,
        "date_created": now,
        "package_version": _PACKAGE_VERSION,
    }
    version = {
        "object_version": OBJECT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "soda_version": SODA_VERSION,
        "package_version": _PACKAGE_VERSION,
    }
    _write_json(project_info, meta / "project_info.json")
    _write_json(version, meta / "version.json")
    _write_json({"command_log": {"make_obj": {"timestamp": now}}}, meta / "commands.json")
    _write_json({"import": {"modality": modality, "assay": assay_name}}, meta / "params.json")

    man = {
        "format": "SODA",
        "format_name": "Single Omics Data Archive",
        "soda_version": SODA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "package_version": _PACKAGE_VERSION,
        "root_dir": str(soda_root),
        "project_name": project_name,
        "modalities": {
            modality: {
                "active_assay": assay_name,
                "assays": {assay_name: {"active": True, "aggregation": "single", "path": handle.path}},
                "reductions": {},
            }
        },
        "created": now,
    }
    _write_json(man, soda_root / "soda.json")
    _write_kv_tsv(
        {
            "format": "SODA",
            "soda_version": SODA_VERSION,
            "schema_version": SCHEMA_VERSION,
            "project_name": project_name,
            "root_dir": str(soda_root),
        },
        soda_root / "soda.info",
    )
    from .benchmark import record_tool
    from .soda import open_soda as _open

    obj = _open(soda_root)
    record_tool(
        obj,
        "make_obj",
        wall=0.0,
        cpu=0.0,
        n_cells=len(cell_ids),
        arguments={"project_name": project_name, "modality": modality, "assay_name": assay_name},
        outputs={"SODA": str(soda_root.resolve())},
        banner=[
            f"Project: {project_name}  ·  modality: {modality}  ·  assay: {assay_name}",
            f"Cells: {len(cell_ids):,}",
        ],
        msg=f"cells={len(cell_ids)}",
    )
    return obj


def _make_obj_from_agg(
    agg: Aggregation,
    *,
    soda_root: Path,
    project_name: str,
    assay_name: str,
    copy_raw: bool,
) -> Any:
    modality = agg.modality
    # exist_ok matches R make.obj dir.create(..., showWarnings = FALSE) after overwrite unlink
    soda_root.mkdir(parents=True, exist_ok=True)
    ensure_soda_layout(soda_root, modality)
    meta = soda_root / "metadata"
    assay_root = soda_root / "modalities" / modality / "assays" / assay_name
    for d in (meta, assay_root, soda_root / "reductions", soda_root / "cache"):
        d.mkdir(parents=True, exist_ok=True)

    # cell_data from maps
    parts = []
    for cm in agg.cell_maps:
        parts.append(
            pd.DataFrame(
                {
                    "cell_id": cm["global_cell"],
                    "barcode": cm["local_cell"],
                    "sample_id": cm["sample_id"],
                    "condition_id": cm["condition_id"],
                    "entity_type": "cell",
                }
            )
        )
    cell_data = pd.concat(parts, ignore_index=True)
    sample_data = agg.sample_data.copy()
    feature_data = pd.DataFrame(
        {
            "feature_id": agg.feature_universe,
            "feature_name": agg.feature_universe,
            "feature_type": modality,
        }
    )

    # copy/link each sample h5 into SODA
    assay_paths = []
    for h, sid in zip(agg.handles, agg.sample_ids):
        dest_dir = assay_root / sid
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{sid}.h5"
        src = Path(h.path)
        if src.exists() and getattr(h, "backend", "") == "tenx_h5":
            shutil.copy2(src, dest)
            feats = list(h.feature_ids or [])
            cells = list(h.cell_ids or [])
            if not feats or not cells:
                from .io_h5 import read_csc_hdf5

                _, feats, cells = read_csc_hdf5(dest, group="matrix")
            _write_tenx_meta(dest, feats, cells)
        elif copy_raw or not src.exists():
            from .io_h5 import read_csc_hdf5

            mat, feats, cells = read_csc_hdf5(h.path, group=h.group)
            write_tenx_hdf5(mat, dest, feature_ids=feats, cell_ids=cells, overwrite=True)
            _write_tenx_meta(dest, feats, cells)
        else:
            # Unknown/legacy handle — read and rewrite as 10x H5
            from .io_h5 import read_csc_hdf5

            mat, feats, cells = read_csc_hdf5(h.path, group=h.group)
            write_tenx_hdf5(mat, dest, feature_ids=feats, cell_ids=cells, overwrite=True)
            _write_tenx_meta(dest, feats, cells)
        assay_paths.append(str(dest.resolve()))

    sample_data = sample_data.copy()
    sample_data["assay_path"] = assay_paths

    _write_tsv(cell_data, meta / "cell_data.tsv")
    _write_tsv(sample_data, meta / "sample_data.tsv")
    _write_tsv(feature_data, meta / f"{modality}_feature_data.tsv")
    if agg.feature_maps:
        _write_tsv(pd.concat(agg.feature_maps, ignore_index=True), meta / "feature_maps.tsv")
    if agg.cell_maps:
        _write_tsv(pd.concat(agg.cell_maps, ignore_index=True), meta / "cell_maps.tsv")

    now = datetime.now(timezone.utc).isoformat()
    project_info = {
        "project_id": clean_name(project_name),
        "project_name": project_name,
        "date_created": now,
        "package_version": _PACKAGE_VERSION,
    }
    version = {
        "object_version": OBJECT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "soda_version": SODA_VERSION,
        "package_version": _PACKAGE_VERSION,
    }
    _write_json(project_info, meta / "project_info.json")
    _write_json(version, meta / "version.json")
    _write_json(
        {"command_log": {"make_obj": {"timestamp": now, "n_samples": len(agg.sample_ids)}}},
        meta / "commands.json",
    )
    _write_json(
        {"import": {"modality": modality, "assay": assay_name, "aggregation": "virtual"}},
        meta / "params.json",
    )
    man = {
        "format": "SODA",
        "soda_version": SODA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "package_version": _PACKAGE_VERSION,
        "root_dir": str(soda_root),
        "project_name": project_name,
        "modalities": {
            modality: {
                "active_assay": assay_name,
                "assays": {
                    assay_name: {
                        "active": True,
                        "aggregation": "virtual",
                        "paths": assay_paths,
                    }
                },
                "reductions": {},
            }
        },
        "created": now,
    }
    _write_json(man, soda_root / "soda.json")
    _write_kv_tsv(
        {
            "format": "SODA",
            "soda_version": SODA_VERSION,
            "schema_version": SCHEMA_VERSION,
            "project_name": project_name,
            "root_dir": str(soda_root),
        },
        soda_root / "soda.info",
    )
    from .benchmark import record_tool

    obj = open_soda(soda_root)
    record_tool(
        obj,
        "make_obj",
        wall=0.0,
        cpu=0.0,
        n_cells=len(cell_data),
        arguments={
            "project_name": project_name,
            "modality": modality,
            "assay_name": assay_name,
            "n_samples": len(agg.sample_ids),
        },
        outputs={"SODA": str(soda_root.resolve())},
        banner=[
            f"Project: {project_name}  ·  modality: {modality}  ·  assay: {assay_name}",
            f"Input: virtual aggregation  ·  SODA: {soda_root.name}",
            f"Features / cells from aggregation  ·  Samples: {len(agg.sample_ids)}",
        ],
        msg=f"samples={len(agg.sample_ids)} cells={len(cell_data)}",
    )
    return obj
