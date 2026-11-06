"""Load 10x Genomics counts (directory MTX or HDF5)."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Literal, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from .io_h5 import read_csc_hdf5, write_tenx_hdf5
from .types import Sample, as_csc_float32, clean_name

Output = Literal["virtual", "sparse", "matrix", "dataframe"]
LoadResult = Union[Sample, sparse.spmatrix, pd.DataFrame, np.ndarray]


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return path.open()


def _find10x_file(directory: Path, stems: list[str]) -> Path:
    for stem in stems:
        for name in (stem, stem + ".gz"):
            p = directory / name
            if p.is_file():
                return p
    raise FileNotFoundError(f"Missing 10x file among {stems} in {directory}")


def _read_10x_dir(
    path: Path, feature_column: int = 2
) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    mtx = _find10x_file(path, ["matrix.mtx"])
    bc = _find10x_file(path, ["barcodes.tsv"])
    try:
        feat = _find10x_file(path, ["features.tsv", "genes.tsv"])
    except FileNotFoundError:
        feat = _find10x_file(path, ["genes.tsv"])

    mat = mmread(str(mtx))
    mat = mat.tocsc() if sparse.issparse(mat) else sparse.csc_matrix(mat)

    with _open_text(bc) as f:
        barcodes = [ln.strip().split("\t")[0] for ln in f if ln.strip()]
    with _open_text(feat) as f:
        features = []
        for ln in f:
            if not ln.strip():
                continue
            parts = ln.rstrip("\n").split("\t")
            col = min(max(feature_column, 1), len(parts)) - 1
            features.append(parts[col])

    features = [clean_name(x) for x in features]
    barcodes = [clean_name(x) for x in barcodes]
    if mat.shape[0] != len(features) or mat.shape[1] != len(barcodes):
        if mat.shape[0] == len(barcodes) and mat.shape[1] == len(features):
            mat = mat.T.tocsc()
        else:
            raise ValueError(
                f"Shape {mat.shape} != features({len(features)}) × barcodes({len(barcodes)})"
            )
    return as_csc_float32(mat), features, barcodes


def _read_10x_h5(
    path: Path, feature_field: str = "name"
) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    import h5py

    with h5py.File(path, "r") as h5:
        if "matrix" in h5:
            g = h5["matrix"]
            data = g["data"][:]
            indices = g["indices"][:]
            indptr = g["indptr"][:]
            shape = tuple(int(x) for x in g["shape"][:])
            barcodes = [
                x.decode() if isinstance(x, bytes) else str(x) for x in g["barcodes"][:]
            ]
            fg = g["features"]
            key = feature_field if feature_field in fg else ("name" if "name" in fg else "id")
            features = [
                x.decode() if isinstance(x, bytes) else str(x) for x in fg[key][:]
            ]
            mat = sparse.csc_matrix((data, indices, indptr), shape=shape)
            return (
                as_csc_float32(mat),
                [clean_name(x) for x in features],
                [clean_name(x) for x in barcodes],
            )
    return read_csc_hdf5(path)


def _hd_matrix(path: Path, bin_size: int) -> Path:
    """Visium HD outs -> filtered h5 for square_{bin}um. Other folders stay put."""
    name = path.name
    if name.startswith("square_") and name.endswith("um"):
        base = path
    else:
        binned = path / "binned_outputs"
        if not binned.is_dir():
            return path
        if int(bin_size) not in (2, 8, 16):
            raise ValueError("bin_size must be 2, 8, or 16")
        base = binned / f"square_{int(bin_size):03d}um"
        if not base.is_dir():
            raise FileNotFoundError(base)
    h5 = base / "filtered_feature_bc_matrix.h5"
    return h5 if h5.is_file() else base


def load10x(
    input: str | Path,
    *,
    bin_size: int = 8,
    input_format: Literal["auto", "10x_dir", "10x_h5"] = "auto",
    sample_id: str,
    modality: str = "rna",
    feature_column: int = 2,
    feature_field: str = "name",
    output: Output = "virtual",
    h5_file: str | Path | None = None,
    overwrite: bool = False,
) -> LoadResult:
    """Load a 10x directory or HDF5 file.

    ``sample_id`` is required. Default ``output='virtual'`` writes a CSC
    ``.h5`` under ``iCellPy_import/`` and returns a :class:`Sample`.
    """
    path = Path(input).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        path = _hd_matrix(path, bin_size)

    fmt = input_format
    if fmt == "auto":
        if path.is_dir():
            fmt = "10x_dir"
        elif path.suffix.lower() in {".h5", ".hdf5"}:
            fmt = "10x_h5"
        else:
            raise ValueError(f"Cannot detect input format for {path}")

    if fmt == "10x_dir":
        mat, features, barcodes = _read_10x_dir(path, feature_column=feature_column)
    elif fmt == "10x_h5":
        mat, features, barcodes = _read_10x_h5(path, feature_field=feature_field)
    else:
        raise ValueError(fmt)

    sample_id = clean_name(sample_id)
    features = list(features)
    barcodes = list(barcodes)
    mat = as_csc_float32(mat)

    if output == "sparse":
        setattr(mat, "feature_ids", features)
        setattr(mat, "cell_ids", barcodes)
        return mat
    if output == "matrix":
        return np.asarray(mat.todense())
    if output == "dataframe":
        return pd.DataFrame(mat.toarray(), index=features, columns=barcodes)

    if h5_file is None:
        out_dir = Path("iCellPy_import")
        out_dir.mkdir(parents=True, exist_ok=True)
        h5_file = out_dir / f"{sample_id}.h5"
    h5_path = Path(h5_file)
    handle = write_tenx_hdf5(
        mat,
        h5_path,
        feature_ids=features,
        cell_ids=barcodes,
        overwrite=overwrite or not h5_path.exists(),
    )
    handle.sample_id = sample_id
    return Sample(
        sample_id=sample_id,
        modality=modality,
        handle=handle,
        feature_ids=features,
        cell_ids=barcodes,
    )
