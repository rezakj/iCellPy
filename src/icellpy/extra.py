"""Extra / stubbed APIs matching iCellR2 names (ADT, sketch, impute, …)."""

from __future__ import annotations

from pathlib import Path

from .object_utils import as_obj, log_cmd, reload
from .soda import SodaObject


def run_sketch(x, **kwargs) -> SodaObject:
    obj = as_obj(x)
    log_cmd(obj, "run_sketch", "noop-placeholder")
    return reload(obj)


def run_impute(x, **kwargs) -> SodaObject:
    raise NotImplementedError(
        "run_impute is not implemented in iCellPy yet; "
        "use iCellR2::run.impute() or `iCellR2 run.impute` (streamed SODA assay)."
    )


def add_adt(
    x,
    adt_data: str | Path | None = None,
    *,
    assay_name: str = "counts",
    overwrite: bool = True,
    **kwargs,
) -> SodaObject:
    """Write antibody counts to modalities/adt. RNA is unchanged."""
    import numpy as np
    import pandas as pd
    from scipy import sparse

    from .io_h5 import write_csc_hdf5
    from .object_utils import write_json, write_tsv

    obj = as_obj(x)
    src = adt_data or kwargs.get("adt.data") or kwargs.get("input")
    if src is None:
        raise ValueError("Provide adt_data (TSV path or DataFrame).")
    if isinstance(src, (str, Path)):
        df = pd.read_csv(src, sep="\t", index_col=0)
    else:
        df = pd.DataFrame(src)
    cells = _adt_cell_ids(obj)
    if df.index.astype(str).isin(cells).mean() > df.columns.astype(str).isin(cells).mean():
        df = df.T
    df.index = _adt_feature_ids(df.index.astype(str))
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    col_key = {c: c for c in df.columns.astype(str)}
    dot_key = {c.replace("-", "."): c for c in df.columns.astype(str)}
    ordered = []
    for cid in cells:
        if cid in col_key:
            ordered.append(df[cid].to_numpy(dtype=np.float64))
        elif cid.replace("-", ".") in dot_key:
            ordered.append(df[dot_key[cid.replace("-", ".")]].to_numpy(dtype=np.float64))
        else:
            ordered.append(np.zeros(df.shape[0], dtype=np.float64))
    if not any(np.any(col) for col in ordered):
        raise ValueError("No ADT columns matched cell_data cell ids.")
    mat = sparse.csc_matrix(np.column_stack(ordered))
    dest = obj.root / "modalities" / "adt" / "assays" / assay_name / "assay_source.h5"
    write_csc_hdf5(
        mat, dest, feature_ids=list(df.index), cell_ids=cells, overwrite=overwrite
    )
    fd = pd.DataFrame(
        {
            "feature_id": list(df.index),
            "feature_name": list(df.index),
            "feature_type": "Antibody Capture",
        }
    )
    fd_path = obj.root / "metadata" / "adt_feature_data.tsv"
    write_tsv(fd, fd_path)
    _adt_register_assay(obj, assay_name, dest, active=True)
    log_cmd(obj, "add_adt", f"features={mat.shape[0]} cells={mat.shape[1]}")
    return reload(obj)


def norm_adt(
    x,
    *,
    assay_name: str = "counts",
    new_assay_name: str = "data",
    chunk_cells: int = 20000,
    overwrite: bool = True,
    **kwargs,
) -> SodaObject:
    """Per-cell CLR of the ADT counts assay. Streams columns. RNA is unchanged."""
    from .io_h5 import read_csc_hdf5, write_csc_hdf5
    from .object_utils import assay_h5_paths

    obj = as_obj(x)
    paths = assay_h5_paths(obj, "adt", assay_name)
    if not paths:
        raise ValueError(f"No ADT assay {assay_name!r}. Run add_adt first.")
    pieces = []
    features = None
    cells: list[str] = []
    for path in paths:
        mat, feats, barcodes = read_csc_hdf5(path)
        features = feats
        step = max(int(chunk_cells), 1)
        for start in range(0, mat.shape[1], step):
            block = mat[:, start : start + step]
            pieces.append(_adt_clr(block))
            cells.extend(barcodes[start : start + step])
    out = pieces[0] if len(pieces) == 1 else sparse_hstack(pieces)
    want = _adt_cell_ids(obj)
    if cells != want:
        idx = {c: i for i, c in enumerate(cells)}
        if any(c not in idx for c in want):
            raise ValueError("Normalized ADT columns do not cover cell_data.")
        out = out[:, [idx[c] for c in want]]
        cells = want
    dest = obj.root / "modalities" / "adt" / "assays" / new_assay_name / "assay_source.h5"
    write_csc_hdf5(
        out, dest, feature_ids=list(features or []), cell_ids=cells, overwrite=overwrite
    )
    _adt_register_assay(obj, new_assay_name, dest, active=True, method="clr")
    log_cmd(obj, "norm_adt", f"method=clr assay={new_assay_name}")
    return reload(obj)


def adt_rna_merge(
    x,
    *,
    rna_dims: int = 30,
    adt_dims: int = 10,
    adt_assay: str = "data",
    chunk_cells: int = 20000,
    **kwargs,
) -> SodaObject:
    """Scaled concat of RNA PCs and ADT PCs at multimodal/rna_adt. RNA PCA stays."""
    import json

    import numpy as np

    from .io_h5 import read_csc_hdf5
    from .object_utils import assay_h5_paths, read_dense_h5, write_dense_h5, write_json

    obj = as_obj(x)
    rna_emb = obj.root / "reductions" / "pca" / "cell_embeddings.h5"
    reds = (obj.modalities.get("rna") or {}).get("reductions") or {}
    pca = reds.get("pca") or {}
    if pca.get("embeddings"):
        rna_emb = Path(pca["embeddings"])
    if not rna_emb.is_file():
        raise ValueError("RNA PCA is missing. Run run_pca before adt_rna_merge.")
    rna, rna_cells, rna_cols = read_dense_h5(rna_emb)
    cells = _adt_cell_ids(obj)
    row_index = {c: i for i, c in enumerate(rna_cells)}
    if any(c not in row_index for c in cells):
        raise ValueError("RNA PCA embeddings are not aligned to cell_data.")
    k_rna = min(int(rna_dims), rna.shape[1])
    rna = rna[[row_index[c] for c in cells], :k_rna]

    paths = assay_h5_paths(obj, "adt", adt_assay)
    if not paths:
        raise ValueError(f"No ADT assay {adt_assay!r}. Run norm_adt first.")
    mat, features, barcodes = read_csc_hdf5(paths[0])
    step = max(int(chunk_cells), 1)
    sums = np.zeros(mat.shape[0], dtype=np.float64)
    seen = 0
    for start in range(0, mat.shape[1], step):
        block = mat[:, start : start + step].toarray()
        sums += block.sum(axis=1)
        seen += block.shape[1]
    if seen < 2:
        raise ValueError("ADT assay has fewer than 2 cells.")
    means = sums / seen
    cov = np.zeros((mat.shape[0], mat.shape[0]), dtype=np.float64)
    for start in range(0, mat.shape[1], step):
        block = mat[:, start : start + step].toarray() - means[:, None]
        cov += block @ block.T
    cov /= seen - 1
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    k_adt = max(1, min(int(adt_dims), mat.shape[0], seen - 1))
    loadings = evecs[:, order[:k_adt]]
    id_index = {c: i for i, c in enumerate(barcodes)}
    if any(c not in id_index for c in cells):
        raise ValueError("ADT PCA could not be aligned to every cell_data id.")
    pos = {c: i for i, c in enumerate(cells)}
    scores = np.zeros((len(cells), k_adt), dtype=np.float64)
    for start in range(0, mat.shape[1], step):
        ids = barcodes[start : start + step]
        block = mat[:, start : start + step].toarray() - means[:, None]
        sc = (loadings.T @ block).T
        for j, cid in enumerate(ids):
            hit = pos.get(cid)
            if hit is not None:
                scores[hit] = sc[j]
    joint = np.hstack([_block_scale(rna), _block_scale(scores)])
    red_dir = obj.root / "multimodal" / "rna_adt" / "joint_pca"
    emb_path = red_dir / "cell_embeddings.h5"
    col_ids = [f"RNA_{i+1}" for i in range(k_rna)] + [f"ADT_{i+1}" for i in range(k_adt)]
    write_dense_h5(joint, emb_path, cells, col_ids)
    info = {
        "name": "rna_adt",
        "method": "scaled_pca_concat",
        "rna_dims": k_rna,
        "adt_assay": adt_assay,
        "adt_dims": k_adt,
        "embeddings": str(emb_path),
    }
    meta = obj.root / "multimodal" / "rna_adt" / "multimodal.json"
    write_json(info, meta)
    man_path = obj.root / "soda.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    man.setdefault("multimodal", {})["rna_adt"] = info
    write_json(man, man_path)
    log_cmd(obj, "adt_rna_merge", f"rna_dims={k_rna} adt_dims={k_adt}")
    return reload(obj)


def _adt_cell_ids(obj: SodaObject) -> list[str]:
    cd = obj.cell_data
    if "cell_id" in cd.columns:
        return [str(c) for c in cd["cell_id"].tolist()]
    return [str(c) for c in cd.index.tolist()]


def _adt_feature_ids(ids) -> list[str]:
    out = []
    seen: dict[str, int] = {}
    for raw in ids:
        name = str(raw).replace("/", "_or_").replace(" ", "_")
        if not name.startswith("ADT_"):
            name = "ADT_" + name
        n = seen.get(name, 0)
        seen[name] = n + 1
        out.append(name if n == 0 else f"{name}_{n}")
    return out


def _adt_clr(mat):
    import numpy as np
    from scipy import sparse

    csc = mat.tocsc(copy=True)
    n_feat = csc.shape[0]
    data = np.array(csc.data, dtype=np.float64, copy=True)
    indptr = csc.indptr
    for col in range(csc.shape[1]):
        a, b = int(indptr[col]), int(indptr[col + 1])
        if a >= b:
            continue
        vals = data[a:b]
        pos = vals > 0
        if not np.any(pos):
            continue
        geo = np.exp(np.sum(np.log1p(vals[pos])) / n_feat)
        data[a:b] = np.log1p(vals / geo)
    csc.data = data
    return csc


def _block_scale(mat):
    import numpy as np

    m = np.asarray(mat, dtype=np.float64)
    sd = m.std(axis=0)
    sd[sd == 0] = 1.0
    m = (m - m.mean(axis=0)) / sd
    return m / np.sqrt(m.shape[1])


def _adt_register_assay(obj: SodaObject, assay_name: str, dest: Path, active: bool, method: str | None = None) -> None:
    import json

    from .object_utils import write_json

    man_path = obj.root / "soda.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    mods = man.setdefault("modalities", {})
    m = mods.setdefault("adt", {})
    assays = m.setdefault("assays", {})
    entry = {"active": active, "aggregation": "single", "path": str(dest.resolve())}
    if method:
        entry["method"] = method
    assays[assay_name] = entry
    if active:
        m["active_assay"] = assay_name
    write_json(man, man_path)


def sparse_hstack(pieces):
    from scipy import sparse

    return sparse.hstack(pieces, format="csc")


def cell_cycle(x, **kwargs) -> SodaObject:
    from .cycle import cell_cycle as _cell_cycle

    return _cell_cycle(x, **kwargs)


def hto_anno(x, **kwargs) -> SodaObject:
    raise NotImplementedError(
        "hto_anno is not implemented in iCellPy yet; "
        "use iCellR2::hto.anno() or `iCellR2 hto.anno` (streamed SODA HTO demux)."
    )


def Rphenograph(x, **kwargs):
    from .cluster import run_clustering

    return run_clustering(x, method="louvain", **kwargs)
