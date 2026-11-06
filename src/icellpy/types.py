"""Shared sample / aggregation handle types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class AssayHandle:
    """On-disk sparse assay pointer."""

    path: str
    backend: str = "hdf5_sparse"  # hdf5_sparse | tenx_h5
    group: str = "counts"
    sample_id: str | None = None
    n_features: int | None = None
    n_cells: int | None = None
    feature_ids: list[str] | None = None
    cell_ids: list[str] | None = None

    def __repr__(self) -> str:
        return (
            f"AssayHandle(sample_id={self.sample_id!r}, "
            f"backend={self.backend!r}, "
            f"{self.n_features}×{self.n_cells}, path={self.path!r})"
        )


@dataclass
class Sample:
    """Virtual sample from load10x / matrix slice."""

    sample_id: str
    modality: str = "rna"
    handle: AssayHandle | None = None
    matrix: sparse.spmatrix | None = None
    feature_ids: list[str] | None = None
    cell_ids: list[str] | None = None

    def __repr__(self) -> str:
        nf = self.n_features
        nc = self.n_cells
        return f"Sample(sample_id={self.sample_id!r}, {nf}×{nc}, modality={self.modality!r})"

    @property
    def n_features(self) -> int | None:
        if self.matrix is not None:
            return int(self.matrix.shape[0])
        if self.handle is not None:
            return self.handle.n_features
        if self.feature_ids is not None:
            return len(self.feature_ids)
        return None

    @property
    def n_cells(self) -> int | None:
        if self.matrix is not None:
            return int(self.matrix.shape[1])
        if self.handle is not None:
            return self.handle.n_cells
        if self.cell_ids is not None:
            return len(self.cell_ids)
        return None


@dataclass
class Aggregation:
    """Virtual multi-sample aggregation (no merged matrix in RAM)."""

    modality: str
    samples: list[Any]
    sample_ids: list[str]
    condition_names: list[str]
    handles: list[AssayHandle] = field(default_factory=list)
    matrices: list[sparse.spmatrix] = field(default_factory=list)
    feature_universe: list[str] = field(default_factory=list)
    cell_maps: list[pd.DataFrame] = field(default_factory=list)
    feature_maps: list[pd.DataFrame] = field(default_factory=list)
    sample_data: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __repr__(self) -> str:
        return (
            f"Aggregation(modality={self.modality!r}, "
            f"samples={len(self.sample_ids)}, "
            f"features={len(self.feature_universe)})"
        )


def as_csc_float32(mat: sparse.spmatrix | pd.DataFrame | np.ndarray) -> sparse.csc_matrix:
    if isinstance(mat, pd.DataFrame):
        mat = sparse.csc_matrix(mat.to_numpy(dtype=np.float32))
        return mat
    if isinstance(mat, np.ndarray):
        return sparse.csc_matrix(mat.astype(np.float32, copy=False))
    if not sparse.issparse(mat):
        raise TypeError(f"Unsupported matrix type: {type(mat)}")
    return mat.tocsc().astype(np.float32, copy=False)


def clean_name(x: str) -> str:
    x = str(x).replace("_", ".").replace("-", ".").replace("/", ".or.").replace(" ", ".")
    return x
