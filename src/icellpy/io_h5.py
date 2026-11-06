"""Sparse HDF5 I/O — shared SODA contract with iCellR2.

Normalized / CSC assays use group ``counts`` in **iCellR2_csc_v1** layout
(``i``, ``p``, ``x``, ``rownames``, ``colnames``, ``dims``).

Raw counts use Cell Ranger–style ``/matrix`` (both languages).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from .types import AssayHandle


def _decode_str_array(arr, n: int, prefix: str) -> list[str]:
    if arr is None:
        return [f"{prefix}{i}" for i in range(n)]
    out = []
    for x in arr:
        if isinstance(x, bytes):
            out.append(x.decode("utf-8", errors="replace"))
        else:
            out.append(str(x))
    return out


def write_csc_hdf5(
    mat: sparse.spmatrix,
    path: str | Path,
    *,
    group: str = "counts",
    feature_ids: list[str] | None = None,
    cell_ids: list[str] | None = None,
    overwrite: bool = True,
) -> AssayHandle:
    """Write CSC assay in **iCellR2_csc_v1** (R-compatible ``i``/``p``/``x``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not overwrite:
            raise FileExistsError(path)
        path.unlink()

    csc = mat.tocsc().astype(np.float64, copy=False)
    nr, nc = csc.shape
    if feature_ids is None:
        feature_ids = [f"f{i}" for i in range(nr)]
    if cell_ids is None:
        cell_ids = [f"c{i}" for i in range(nc)]
    if len(feature_ids) != nr or len(cell_ids) != nc:
        raise ValueError("feature_ids / cell_ids length must match matrix shape")

    # SciPy CSC: indices = row (0-based), indptr = column pointers
    i = np.asarray(csc.indices, dtype=np.int32)
    p = np.asarray(csc.indptr, dtype=np.float64)  # R stores p as double
    x = np.asarray(csc.data, dtype=np.float64)
    dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as h5:
        g = h5.create_group(group)
        g.create_dataset("format", data=np.asarray(["iCellR2_csc_v1"], dtype=object), dtype=dt)
        g.create_dataset("dims", data=np.asarray([nr, nc], dtype=np.int32))
        g.create_dataset("rownames", data=np.asarray(feature_ids, dtype=object), dtype=dt)
        g.create_dataset("colnames", data=np.asarray(cell_ids, dtype=object), dtype=dt)
        g.create_dataset("i", data=i)
        g.create_dataset("p", data=p)
        g.create_dataset("x", data=x)
        g.create_dataset("nnz", data=np.asarray([len(x)], dtype=np.float64))

    return AssayHandle(
        path=str(path.resolve()),
        backend="hdf5_sparse",
        group=group,
        n_features=nr,
        n_cells=nc,
        feature_ids=list(feature_ids),
        cell_ids=list(cell_ids),
    )


def write_tenx_hdf5(
    mat: sparse.spmatrix,
    path: str | Path,
    *,
    feature_ids: list[str] | None = None,
    feature_names: list[str] | None = None,
    cell_ids: list[str] | None = None,
    feature_types: str | list[str] = "Gene Expression",
    genome: str | list[str] = "unknown",
    overwrite: bool = True,
) -> AssayHandle:
    """Write a Cell Ranger–style 10x HDF5 file (``/matrix`` group)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not overwrite:
            raise FileExistsError(path)
        path.unlink()

    csc = mat.tocsc()
    data = np.asarray(csc.data, dtype=np.float64)
    indices = np.asarray(csc.indices, dtype=np.int32)
    indptr = np.asarray(csc.indptr, dtype=np.int64)
    nr, nc = csc.shape
    if feature_ids is None:
        feature_ids = [f"f{i}" for i in range(nr)]
    if feature_names is None:
        feature_names = list(feature_ids)
    if cell_ids is None:
        cell_ids = [f"c{i}" for i in range(nc)]
    if len(feature_ids) != nr or len(feature_names) != nr or len(cell_ids) != nc:
        raise ValueError("feature_ids / feature_names / cell_ids length must match matrix shape")

    if isinstance(feature_types, str):
        feature_types = [feature_types] * nr
    if isinstance(genome, str):
        genome = [genome] * nr

    dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as h5:
        g = h5.create_group("matrix")
        fg = g.create_group("features")
        g.create_dataset("data", data=data)
        g.create_dataset("indices", data=indices)
        g.create_dataset("indptr", data=indptr)
        g.create_dataset("shape", data=np.asarray([nr, nc], dtype=np.int32))
        g.create_dataset("barcodes", data=np.asarray(cell_ids, dtype=object), dtype=dt)
        fg.create_dataset("id", data=np.asarray(feature_ids, dtype=object), dtype=dt)
        fg.create_dataset("name", data=np.asarray(feature_names, dtype=object), dtype=dt)
        fg.create_dataset("feature_type", data=np.asarray(feature_types, dtype=object), dtype=dt)
        fg.create_dataset("genome", data=np.asarray(genome, dtype=object), dtype=dt)

    return AssayHandle(
        path=str(path.resolve()),
        backend="tenx_h5",
        group="matrix",
        n_features=nr,
        n_cells=nc,
        feature_ids=list(feature_ids),
        cell_ids=list(cell_ids),
    )


def read_csc_hdf5(
    path: str | Path,
    group: str | None = None,
) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    """Read CSC / 10x assay. Accepts iCellR2_csc_v1 and SciPy-style layouts."""
    path = Path(path)
    with h5py.File(path, "r") as h5:
        if group is None:
            if "counts" in h5:
                group = "counts"
            elif "matrix" in h5:
                group = "matrix"
            else:
                raise KeyError(f"No counts/matrix group in {path}")
        g = h5[group]

        # --- iCellR2_csc_v1 (R): i, p, x, rownames, colnames, dims ---
        if "i" in g and "p" in g and "x" in g:
            i = np.asarray(g["i"][:], dtype=np.int32)
            p = np.asarray(g["p"][:], dtype=np.int64)
            x = np.asarray(g["x"][:], dtype=np.float64)
            if "dims" in g:
                shape = tuple(int(v) for v in g["dims"][:])
            else:
                shape = (int(i.max()) + 1 if len(i) else 0, int(len(p) - 1))
            features = (
                _decode_str_array(g["rownames"][:], shape[0], "f")
                if "rownames" in g
                else [f"f{j}" for j in range(shape[0])]
            )
            barcodes = (
                _decode_str_array(g["colnames"][:], shape[1], "c")
                if "colnames" in g
                else [f"c{j}" for j in range(shape[1])]
            )
            mat = sparse.csc_matrix((x, i, p), shape=shape)
            return mat, features, barcodes

        # --- SciPy-style / legacy Python: data, indices, indptr, shape ---
        if "data" in g and "indices" in g and "indptr" in g:
            data = g["data"][:]
            indices = g["indices"][:]
            indptr = g["indptr"][:]
            if "shape" in g:
                shape = tuple(int(v) for v in g["shape"][:])
            else:
                shape = (int(indices.max()) + 1 if len(indices) else 0, int(len(indptr) - 1))
            if "features" in g and isinstance(g["features"], h5py.Group):
                key = "name" if "name" in g["features"] else "id"
                features = _decode_str_array(g["features"][key][:], shape[0], "f")
            elif "features" in g:
                features = _decode_str_array(g["features"][:], shape[0], "f")
            elif "rownames" in g:
                features = _decode_str_array(g["rownames"][:], shape[0], "f")
            else:
                features = [f"f{j}" for j in range(shape[0])]
            if "barcodes" in g:
                barcodes = _decode_str_array(g["barcodes"][:], shape[1], "c")
            elif "colnames" in g:
                barcodes = _decode_str_array(g["colnames"][:], shape[1], "c")
            else:
                barcodes = [f"c{j}" for j in range(shape[1])]
            mat = sparse.csc_matrix((data, indices, indptr), shape=shape)
            return mat, features, barcodes

        raise KeyError(
            f"Unrecognized sparse layout in {path}[{group}] "
            "(need i/p/x or data/indices/indptr)"
        )
