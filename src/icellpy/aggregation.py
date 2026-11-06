"""Aggregate multiple samples into a virtual project descriptor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from scipy import sparse

from .io_h5 import read_csc_hdf5, write_tenx_hdf5
from .types import Aggregation, AssayHandle, Sample, as_csc_float32, clean_name


def _matrix_dimnames(obj: Any) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    if isinstance(obj, Sample):
        if obj.matrix is not None:
            mat = as_csc_float32(obj.matrix)
            feats = obj.feature_ids or list(getattr(mat, "feature_ids", []))
            cells = obj.cell_ids or list(getattr(mat, "cell_ids", []))
            if not feats:
                feats = [f"f{i}" for i in range(mat.shape[0])]
            if not cells:
                cells = [f"c{i}" for i in range(mat.shape[1])]
            return mat, feats, cells
        if obj.handle is not None:
            mat, feats, cells = read_csc_hdf5(obj.handle.path, group=obj.handle.group)
            return mat, list(feats), list(cells)
        raise ValueError(f"Sample {obj.sample_id!r} has no matrix/handle")

    if isinstance(obj, AssayHandle):
        return read_csc_hdf5(obj.path, group=obj.group)

    if isinstance(obj, pd.DataFrame):
        mat = as_csc_float32(obj)
        return (
            mat,
            [clean_name(x) for x in obj.index.astype(str)],
            [clean_name(x) for x in obj.columns.astype(str)],
        )

    if sparse.issparse(obj):
        mat = as_csc_float32(obj)
        feats = list(getattr(obj, "feature_ids", None) or [f"f{i}" for i in range(mat.shape[0])])
        cells = list(getattr(obj, "cell_ids", None) or [f"c{i}" for i in range(mat.shape[1])])
        return mat, [clean_name(x) for x in feats], [clean_name(x) for x in cells]

    raise TypeError(f"Unsupported sample type: {type(obj)}")


def data_aggregation(
    samples: list[Any] | dict[str, Any],
    *,
    sample_ids: list[str] | None = None,
    condition_names: list[str] | None = None,
    modality: str = "rna",
    output: str = "virtual",
    out_dir: str | Path = "iCellPy_agg_tmp",
    overwrite: bool = True,
) -> Aggregation:
    """Aggregate samples. Default ``output='virtual'`` (no mega-matrix)."""
    if isinstance(samples, dict):
        if sample_ids is None:
            sample_ids = [clean_name(k) for k in samples.keys()]
        samples = list(samples.values())

    if samples is None or len(samples) < 2:
        raise ValueError("'samples' must be a list with at least two elements.")
    if output != "virtual":
        raise NotImplementedError("Only output='virtual' is supported so far.")

    if sample_ids is None:
        sample_ids = []
        for i, s in enumerate(samples):
            sid = None
            if isinstance(s, Sample):
                sid = s.sample_id
            elif isinstance(s, AssayHandle):
                sid = s.sample_id
            if not sid:
                raise ValueError(
                    f"Sample {i} has no sample_id. "
                    "Pass sample_ids= or use Sample objects from load10x()."
                )
            sample_ids.append(clean_name(sid))
    else:
        sample_ids = [clean_name(x) for x in sample_ids]

    if len(sample_ids) != len(samples):
        raise ValueError("sample_ids length must match samples.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"Duplicate sample_ids: {sample_ids}")

    if condition_names is None:
        condition_names = list(sample_ids)
    else:
        condition_names = [clean_name(x) for x in condition_names]
    if len(condition_names) != len(samples):
        raise ValueError("condition_names length must match samples.")

    out_dir = Path(out_dir)
    handles: list[AssayHandle] = []
    feature_maps = []
    cell_maps = []
    all_features: list[str] = []

    for i, s in enumerate(samples):
        if isinstance(s, Sample) and s.handle is not None and s.matrix is None:
            h = s.handle
            h.sample_id = sample_ids[i]
            feats = list(h.feature_ids or [])
            cells = list(h.cell_ids or [])
            if not feats or not cells:
                _, feats, cells = read_csc_hdf5(h.path, group=h.group)
                h.feature_ids = feats
                h.cell_ids = cells
            h.n_features = len(feats)
            h.n_cells = len(cells)
            handles.append(h)
        else:
            mat, feats, cells = _matrix_dimnames(s)
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / f"{sample_ids[i]}_tenx.h5"
            h = write_tenx_hdf5(
                mat, dest, feature_ids=feats, cell_ids=cells, overwrite=overwrite
            )
            h.sample_id = sample_ids[i]
            handles.append(h)

        prefixed = [f"{sample_ids[i]}_{c}" for c in cells]
        feature_maps.append(
            pd.DataFrame(
                {
                    "sample_id": sample_ids[i],
                    "condition_id": condition_names[i],
                    "local_feature": feats,
                    "global_feature": feats,
                }
            )
        )
        cell_maps.append(
            pd.DataFrame(
                {
                    "sample_id": sample_ids[i],
                    "condition_id": condition_names[i],
                    "local_cell": cells,
                    "global_cell": prefixed,
                }
            )
        )
        for f in feats:
            if f not in all_features:
                all_features.append(f)

    sample_data = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "condition_id": condition_names,
            "modality": modality,
            "assay_path": [h.path for h in handles],
            "assay_backend": [h.backend for h in handles],
        }
    )

    return Aggregation(
        modality=modality,
        samples=list(samples),
        sample_ids=sample_ids,
        condition_names=condition_names,
        handles=handles,
        feature_universe=all_features,
        cell_maps=cell_maps,
        feature_maps=feature_maps,
        sample_data=sample_data,
    )
