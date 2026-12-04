"""PCA / UMAP / CG-map style reductions (SODA: embeddings.h5 + reduction.json)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse as sp

from .features import load_gene_model
from .benchmark import ToolClock
from .lazy_norm import (
    resolve_transform,
    transform_sparse,
)
from .object_utils import (
    as_obj,
    load_assay_matrix,
    read_dense_h5,
    reload,
    update_manifest_reduction,
    write_dense_h5,
    write_json,
    write_tsv,
)
from .soda import SodaObject

Transform = Literal["auto", "none", "log2p1", "log1p"]


def _iter_hvg_chunks(
    obj: SodaObject,
    modality: str,
    assay_name: str,
    genes: list[str],
    *,
    chunk_size: int = 200_000,
):
    """Yield ``(features×cells CSC, cell_ids, feats)`` HVG chunks from disk."""
    from .io_h5 import iter_tenx_col_chunks, peek_tenx_h5, resolve_tenx_source
    from .lazy_norm import assay_is_lazy_norm, assay_size_factors, scale_cols_by_sf
    from .object_utils import assay_cell_ids, assay_h5_paths, resolve_assay_sample_id
    from .types import clean_name

    requested = assay_name
    src_assay = assay_name
    apply_lazy = assay_is_lazy_norm(obj, modality, assay_name)
    if apply_lazy:
        from .lazy_norm import lazy_source_assay

        src_assay = lazy_source_assay(obj, modality, assay_name)
    paths = assay_h5_paths(obj, modality, src_assay)
    if not paths:
        raise FileNotFoundError(f"No assay HDF5 for {modality}/{src_assay}")

    keep = None
    if not obj.cell_data.empty and "cell_id" in obj.cell_data.columns:
        keep = set(obj.cell_data["cell_id"].astype(str))
    sf = assay_size_factors(obj, modality, requested) if apply_lazy else None

    feats_out: list[str] | None = None

    from .io_h5 import read_csc_hdf5

    for p in paths:
        src = resolve_tenx_source(p)
        tenx = True
        try:
            feats, barcodes, _ = peek_tenx_h5(src)
        except Exception:
            # Materialized CSC assay_source.h5 (not 10x layout)
            tenx = False
            mat_full, feats, barcodes = read_csc_hdf5(src)
        feats = [clean_name(f) for f in feats]
        barcodes = [str(c) for c in barcodes]
        fmap = {f: i for i, f in enumerate(feats)}
        row_idx = [fmap[g] for g in genes if g in fmap]
        if not row_idx:
            continue
        feat_use = [feats[i] for i in row_idx]
        if feats_out is None:
            feats_out = feat_use
        elif feat_use != feats_out:
            remap = {f: i for i, f in enumerate(feat_use)}
            order = [remap[f] for f in feats_out if f in remap]
            row_idx = [row_idx[i] for i in order]
            feat_use = feats_out

        sample_id = resolve_assay_sample_id(obj, modality, src, src_assay)
        # Match make_obj / qc: clean 10x "-1" → ".1" so ids hit cell_data / SF
        pref = assay_cell_ids(sample_id, barcodes)
        if keep is not None:
            n_pref = sum(1 for c in pref if c in keep)
            n_raw = sum(1 for c in barcodes if c in keep)
            ids = pref if n_pref >= n_raw else list(barcodes)
            keep_idx = [i for i, c in enumerate(ids) if c in keep]
        else:
            ids = pref
            keep_idx = list(range(len(ids)))
        keep_set = set(keep_idx)

        if not tenx:
            # Materialized CSC often stores global cell_ids already (S1_c0).
            if keep is not None:
                n_raw = sum(1 for c in barcodes if c in keep)
                n_pref = sum(1 for c in pref if c in keep)
                ids = list(barcodes) if n_raw >= n_pref else pref
                keep_idx = [i for i, c in enumerate(ids) if c in keep]
                keep_set = set(keep_idx)
            else:
                ids = list(barcodes)
                keep_set = set(range(len(ids)))
            n_cells = mat_full.shape[1]
            for start in range(0, n_cells, chunk_size):
                end = min(start + chunk_size, n_cells)
                local = [i for i in range(start, end) if i in keep_set]
                if not local:
                    continue
                sub = mat_full[row_idx, :][:, local].tocsc()
                part_cells = [ids[i] for i in local]
                if sf:
                    sub = scale_cols_by_sf(sub, part_cells, sf)
                yield sub.tocsc(), part_cells, list(feats_out)
            continue

        for start, end, block in iter_tenx_col_chunks(src, chunk_size=chunk_size):
            local = [i for i in range(start, end) if i in keep_set]
            if not local:
                continue
            cols = [i - start for i in local]
            sub = block[row_idx, :][:, cols].tocsc()
            part_cells = [ids[i] for i in local]
            if sf:
                sub = scale_cols_by_sf(sub, part_cells, sf)
            yield sub.tocsc(), part_cells, list(feats_out)


def _variable_matrix_stream(
    obj: SodaObject,
    modality: str,
    assay_name: str,
    genes: list[str],
    *,
    chunk_size: int = 200_000,
):
    """Stream HVG rows from on-disk assays (keeps full counts out of RAM)."""
    from scipy import sparse

    blocks: list = []
    cells_all: list[str] = []
    feats_out: list[str] | None = None
    for mat, part_cells, feats in _iter_hvg_chunks(
        obj, modality, assay_name, genes, chunk_size=chunk_size
    ):
        blocks.append(mat)
        cells_all.extend(part_cells)
        feats_out = feats
    if not blocks or feats_out is None:
        raise RuntimeError("No HVG matrix accumulated for PCA")
    merged = sparse.hstack(blocks, format="csc") if len(blocks) > 1 else blocks[0]
    return merged.tocsc(), feats_out, cells_all


def _pca_cov_from_blocks(
    blocks,
    *,
    npcs: int,
    center: bool,
    scale: bool,
    tf: str,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Covariance PCA from an iterator of ``(feat×cell CSC, cell_ids, feats)``."""
    feats: list[str] | None = None
    cells_all: list[str] = []
    sum_g: np.ndarray | None = None
    sumsq_g: np.ndarray | None = None
    n_cells = 0
    cached: list[tuple] = []

    for block, part_cells, feat_use in blocks:
        cached.append((block, part_cells, feat_use))
        if feats is None:
            feats = list(feat_use)
            p0 = len(feats)
            sum_g = np.zeros(p0, dtype=np.float64)
            sumsq_g = np.zeros(p0, dtype=np.float64)
        elif list(feat_use) != feats:
            raise ValueError("HVG feature order changed between PCA chunks.")
        x = transform_sparse(block, tf)  # type: ignore[arg-type]
        dens = np.asarray(x.toarray(), dtype=np.float64)
        dens = np.nan_to_num(dens, nan=0.0, posinf=0.0, neginf=0.0)
        assert sum_g is not None and sumsq_g is not None
        sum_g += dens.sum(axis=1)
        sumsq_g += np.square(dens, dtype=np.float64).sum(axis=1)
        cells_all.extend(part_cells)
        n_cells += dens.shape[1]

    if feats is None or sum_g is None or sumsq_g is None or n_cells < 2:
        raise RuntimeError("Covariance PCA: no cells streamed.")

    p = len(feats)
    n = float(n_cells)
    cm = (sum_g / n) if center else np.zeros(p, dtype=np.float64)
    if scale:
        sds = np.sqrt(np.maximum(0.0, (sumsq_g - n * cm * cm) / max(n - 1.0, 1.0)))
    else:
        sds = np.ones(p, dtype=np.float64)
    sds[~np.isfinite(sds) | (sds < 1e-8)] = 1.0

    var0 = (sumsq_g - n * (sum_g / n) * (sum_g / n)) / max(n - 1.0, 1.0)
    keep = np.where(np.isfinite(var0) & (var0 > 1e-8))[0]
    if keep.size < 2:
        raise RuntimeError(
            f"Fewer than 2 variable features for covariance PCA (n_features={p})."
        )
    if keep.size < p:
        feats = [feats[i] for i in keep]
        cm = cm[keep]
        sds = sds[keep]
        p = len(feats)
        remapped = []
        for block, part_cells, feat_use in cached:
            fmap = {f: i for i, f in enumerate(feat_use)}
            rows = [fmap[f] for f in feats if f in fmap]
            remapped.append((block[rows, :], part_cells, feats))
        cached = remapped

    npcs = int(min(npcs, max(1, p - 1), max(1, n_cells - 1)))
    S = np.zeros((p, p), dtype=np.float64)
    for block, _part_cells, feat_use in cached:
        if list(feat_use) != feats:
            fmap = {f: i for i, f in enumerate(feat_use)}
            rows = [fmap[f] for f in feats]
            block = block[rows, :]
        x = transform_sparse(block, tf)  # type: ignore[arg-type]
        dens = np.asarray(x.toarray(), dtype=np.float64)
        dens = np.nan_to_num(dens, nan=0.0, posinf=0.0, neginf=0.0)
        if center:
            dens = dens - cm[:, None]
        if scale:
            dens = dens / sds[:, None]
        dens = np.nan_to_num(dens, nan=0.0, posinf=0.0, neginf=0.0)
        dens = np.clip(dens, -1.0e6, 1.0e6)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            S += dens @ dens.T
        S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)

    C = S / max(n - 1.0, 1.0)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    k = int(min(npcs, int(np.sum(evals > 1e-12)), p))
    if k < 1:
        raise RuntimeError("Covariance PCA produced no positive eigenvalues.")
    loadings = np.asarray(evecs[:, :k], dtype=np.float64)
    stdev = np.sqrt(np.maximum(evals[:k], 0.0))
    if not np.isfinite(loadings).all() or not np.isfinite(stdev).all():
        raise RuntimeError("Covariance PCA produced non-finite loadings/stdev.")

    R2 = loadings / sds[:, None]
    R2 = np.nan_to_num(R2, nan=0.0, posinf=0.0, neginf=0.0)
    offset = (cm / sds) @ loadings
    offset = np.nan_to_num(offset, nan=0.0, posinf=0.0, neginf=0.0)
    emb = np.empty((n_cells, k), dtype=np.float64)
    pos = 0
    for block, _part_cells, feat_use in cached:
        if list(feat_use) != feats:
            fmap = {f: i for i, f in enumerate(feat_use)}
            rows = [fmap[f] for f in feats]
            block = block[rows, :]
        x = transform_sparse(block, tf)  # type: ignore[arg-type]
        dens = np.asarray(x.toarray(), dtype=np.float64)
        dens = np.nan_to_num(dens, nan=0.0, posinf=0.0, neginf=0.0)
        dens = np.clip(dens, -1.0e6, 1.0e6)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            emb_block = dens.T @ R2 - offset
        emb_block = np.nan_to_num(emb_block, nan=0.0, posinf=0.0, neginf=0.0)
        n_b = emb_block.shape[0]
        emb[pos : pos + n_b, :] = emb_block
        pos += n_b
    if pos != n_cells:
        raise RuntimeError(f"PCA project wrote {pos} rows but expected {n_cells}.")
    return emb, loadings, stdev, cells_all, feats


def _iter_sparse_col_chunks(mat, cells: list[str], feats: list[str], chunk_size: int):
    """Yield column chunks from an in-memory features×cells matrix."""
    n = mat.shape[1]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        yield mat[:, start:end].tocsc(), cells[start:end], feats


def _pca_cov_stream(
    obj: SodaObject,
    modality: str,
    assay_name: str,
    genes: list[str],
    *,
    npcs: int,
    center: bool,
    scale: bool,
    transform: Transform,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], str]:
    """Exact out-of-core PCA via streamed p×p covariance (iCellR2 ``pca.method=cov``).

    Avoids densifying cells×genes and sklearn SVD overflow on ~1M+ cells.
    Returns ``(embeddings, loadings, stdev, cells, features, transform)``.
    """
    tf = resolve_transform(transform, assay_name)
    try:
        blocks = list(
            _iter_hvg_chunks(
                obj, modality, assay_name, genes, chunk_size=chunk_size
            )
        )
    except Exception:
        blocks = []

    if not blocks:
        # Materialized / non-tenx assays: load HVG sparse then chunk in RAM
        mat, feats, cells, tf = _variable_matrix(
            obj, modality, assay_name, transform=transform
        )
        if genes:
            fmap = {f: i for i, f in enumerate(feats)}
            rows = [fmap[g] for g in genes if g in fmap]
            if rows:
                mat = mat[rows, :]
                feats = [feats[i] for i in rows]
        blocks = list(_iter_sparse_col_chunks(mat, cells, feats, chunk_size))

    emb, loadings, stdev, cells_all, feats = _pca_cov_from_blocks(
        blocks,
        npcs=npcs,
        center=center,
        scale=scale,
        tf=tf,
        chunk_size=chunk_size,
    )
    return emb, loadings, stdev, cells_all, feats, tf


def _variable_matrix(
    obj: SodaObject,
    modality: str,
    assay_name: str | None,
    *,
    transform: Transform = "auto",
):
    """Load assay, subset to gene model, return features×cells sparse + ids."""
    requested = assay_name or "data"
    genes = load_gene_model(obj, modality)
    # Prefer streaming HVG extraction for large on-disk assays
    if genes:
        try:
            mat, feats, cells = _variable_matrix_stream(
                obj, modality, requested, genes
            )
            return mat.tocsc(), feats, cells, resolve_transform(transform, requested)
        except Exception:
            pass
    mat, feats, cells = load_assay_matrix(
        obj,
        modality,
        requested,
        use_cell_data=True,
        apply_lazy_norm=True,
    )
    if genes:
        fmap = {f: i for i, f in enumerate(feats)}
        rows = [fmap[g] for g in genes if g in fmap]
        if rows:
            mat = mat[rows, :]
            feats = [feats[i] for i in rows]
    return mat.tocsc(), feats, cells, resolve_transform(transform, requested)


def run_pca(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str | None = "data",
    npcs: int = 50,
    seed: int = 1,
    transform: Transform = "auto",
    center: bool = True,
    scale: bool = True,
    pca_method: str = "auto",
    max_features_cov: int = 5000,
    max_cells_direct: int = 100_000,
    chunk_size: int = 50_000,
) -> SodaObject:
    """PCA on gene-model features (iCellR2-compatible transform).

    Parameters
    ----------
    transform
        ``auto`` → ``log2p1`` on ``data``, ``none`` on ``scale.data``.
    pca_method
        ``auto`` (default): streamed p×p covariance when gene-model size is
        ``<= max_features_cov`` (same as iCellR2), else dense sklearn.
        ``cov``: always stream covariance. ``direct``: densify + sklearn.
    """
    obj = as_obj(x)
    clock = ToolClock.start(obj, "run_pca")
    modality = modality.lower()
    assay_name = assay_name or "data"
    if assay_name == "tfidf":
        if transform == "auto":
            transform = "none"
        scale = False

    genes = load_gene_model(obj, modality)
    method = (pca_method or "auto").lower()
    n_genes = len(genes) if genes else 0
    # Match iCellR2: gene-model-sized feature sets use streamed p×p covariance
    # (avoids densify + sklearn overflow/divide-by-zero on ~1M+ cells).
    use_cov = method == "cov" or (
        method == "auto" and n_genes >= 2 and n_genes <= int(max_features_cov)
    )
    if method == "direct":
        use_cov = False

    pca_backend = "cov"
    if use_cov and genes:
        try:
            emb, loadings, stdev, cells, feats, tf = _pca_cov_stream(
                obj,
                modality,
                assay_name,
                genes,
                npcs=npcs,
                center=center,
                scale=scale,
                transform=transform,
                chunk_size=int(chunk_size),
            )
            npcs = int(emb.shape[1])
        except Exception:
            if method == "cov":
                raise
            use_cov = False

    if not use_cov:
        from sklearn.decomposition import PCA

        pca_backend = "direct"
        mat, feats, cells, tf = _variable_matrix(
            obj,
            modality,
            assay_name,
            transform=transform,
        )
        x_sparse = transform_sparse(mat, tf)  # type: ignore[arg-type]
        # Chunked center/scale + truncated SVD without a full cells×genes float
        # when possible; fall back to float64 dense for small matrices only.
        n_cells, n_feat = x_sparse.shape[1], x_sparse.shape[0]
        npcs = int(min(npcs, max(1, n_cells - 1), n_feat))
        if n_cells * n_feat > 50_000_000:
            # Still too large for dense sklearn — force cov path failure message
            raise RuntimeError(
                f"PCA direct densify would allocate ~{n_cells}×{n_feat}; "
                "use pca_method='cov' or a smaller gene model."
            )
        X = np.asarray(x_sparse.T.toarray(), dtype=np.float64)
        X[~np.isfinite(X)] = 0.0
        if scale:
            mu = X.mean(axis=0)
            sd = X.std(axis=0, ddof=1)
            sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
            X = (X - mu) / sd
        elif center:
            X = X - X.mean(axis=0)
        pca = PCA(n_components=npcs, random_state=seed, svd_solver="randomized")
        emb = pca.fit_transform(X)
        loadings = pca.components_.T  # genes × pcs
        stdev = np.sqrt(np.maximum(pca.explained_variance_, 0.0))

    clock.n_cells = len(cells)
    # knee opt.pcs: min second difference of explained variance (proxy)
    if len(stdev) >= 3:
        evr = np.square(stdev)
        evr = evr / max(float(evr.sum()), 1e-15)
        d2 = np.diff(evr, n=2)
        opt = int(np.argmin(d2) + 2)
        opt = max(2, min(opt, npcs))
    else:
        opt = min(10, npcs)

    if modality == "rna":
        red_dir = obj.root / "reductions" / "pca"
    else:
        red_dir = obj.root / "modalities" / modality / "reductions" / "pca"
    red_dir.mkdir(parents=True, exist_ok=True)
    emb_path = red_dir / "cell_embeddings.h5"
    load_path = red_dir / "feature_loadings.h5"
    stdev_path = red_dir / "stdev.tsv"
    meta_path = red_dir / "reduction.json"
    pc_names = [f"PC{i}" for i in range(1, npcs + 1)]
    write_dense_h5(emb, emb_path, row_ids=cells, col_ids=pc_names)
    write_dense_h5(loadings, load_path, row_ids=feats, col_ids=pc_names)
    write_tsv(pd.DataFrame({"pc": pc_names, "stdev": stdev}), stdev_path)
    write_json(
        {
            "name": "pca",
            "npcs": npcs,
            "opt.pcs": opt,
            "assay": assay_name,
            "transform": tf,
            "center": center,
            "scale": scale,
            "pca.method": pca_backend,
            "n_cells": len(cells),
            "n_features": len(feats),
            "paths": {
                "embeddings": str(emb_path),
                "loadings": str(load_path),
                "stdev": str(stdev_path),
            },
        },
        meta_path,
    )
    update_manifest_reduction(obj, modality, "pca", emb_path, meta_path)
    clock.finish(
        f"npcs={npcs} opt.pcs={opt} transform={tf}",
        arguments={
            "npcs": npcs,
            "opt.pcs": opt,
            "assay": assay_name,
            "transform": tf,
            "pca.method": pca_backend,
        },
        outputs={
            "Embeddings": str(emb_path.resolve()),
            "Loadings": str(load_path.resolve()),
        },
        banner=[
            f"PCA npcs={npcs}  ·  opt.pcs={opt}  ·  cells={len(cells):,}  ·  "
            f"features={len(feats):,}  ·  transform={tf}  ·  method={pca_backend}"
        ],
    )
    return reload(obj)


def run_umap(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    dims: list[int] | None = None,
    n_neighbors: int = 15,
    n_components: int = 2,
    min_dist: float = 0.01,
    spread: float = 1.0,
    metric: str = "euclidean",
    seed: int = 1,
    use: str = "auto",
    use_sketch: bool = False,
    max_cells_direct: int = 5_000_000,
    n_threads: int = 4,
) -> SodaObject:
    """UMAP on PCA dims. Uses aligned_pca when that reduction exists.

    ``use_sketch`` matches iCellR2: when True and ``n_cells`` exceeds
    ``max_cells_direct``, fit on a random subset then (currently) still
    embed all cells via a fresh transform on the fit. Below the threshold,
    sketch is ignored and every cell is fit directly (same as R).

    ``n_threads`` maps to umap-learn ``n_jobs`` (default 4; matches iCellR2).
    """
    obj = as_obj(x)
    clock = ToolClock.start(obj, "run_umap")
    src_name, aligned = resolve_use(obj, "pca", use)
    out_name = "aligned_umap" if aligned else "umap"
    pca_path = obj.root / "reductions" / src_name / "cell_embeddings.h5"
    emb, cells, pc_names = read_dense_h5(pca_path)
    clock.n_cells = len(cells)
    meta = obj.root / "reductions" / src_name / "reduction.json"
    opt = 10
    if meta.is_file():
        import json

        opt = int(json.loads(meta.read_text()).get("opt.pcs") or 10)
    if dims is None:
        dims = list(range(1, min(opt, emb.shape[1]) + 1))
    cols = [d - 1 for d in dims if 1 <= d <= emb.shape[1]]
    X = emb[:, cols]
    n = X.shape[0]
    sketch_mode = bool(use_sketch) and n > int(max_cells_direct)
    fit_idx = None
    if sketch_mode:
        rng = np.random.default_rng(seed)
        fit_idx = np.sort(rng.choice(n, size=int(max_cells_direct), replace=False))

    try:
        import umap

        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=min_dist,
            spread=spread,
            metric=metric,
            # spectral hangs on some umap-learn builds; random is fast/stable
            init="random",
            random_state=seed,
            n_jobs=int(n_threads),
        )
        if fit_idx is not None:
            reducer.fit(X[fit_idx])
            um = reducer.transform(X)
        else:
            um = reducer.fit_transform(X)
    except Exception:
        from sklearn.manifold import TSNE

        um = TSNE(
            n_components=n_components,
            random_state=seed,
            perplexity=min(30, max(5, len(cells) // 4)),
        ).fit_transform(X)
        sketch_mode = False

    red_dir = obj.root / "reductions" / out_name
    red_dir.mkdir(parents=True, exist_ok=True)
    emb_path = red_dir / "cell_embeddings.h5"
    meta_path = red_dir / "reduction.json"
    colnames = [f"V{i}" for i in range(1, n_components + 1)]
    write_dense_h5(np.asarray(um, dtype=float), emb_path, row_ids=cells, col_ids=colnames)
    write_json(
        {
            "name": out_name,
            "source": src_name,
            "aligned": aligned,
            "mark": "Aligned" if aligned else None,
            "dims": dims,
            "n_components": n_components,
            "n_neighbors": n_neighbors,
            "metric": metric,
            "min_dist": min_dist,
            "spread": spread,
            "seed": seed,
            "sketch_mode": sketch_mode,
            "n_fit_cells": int(len(fit_idx) if fit_idx is not None else n),
            "n_cells": int(n),
            "paths": {"embeddings": str(emb_path), "model": None},
        },
        meta_path,
    )
    update_manifest_reduction(obj, modality, out_name, emb_path, meta_path)
    clock.finish(
        f"dims={dims}",
        arguments={"dims": dims, "n_neighbors": n_neighbors, "min_dist": min_dist},
        outputs={"Embeddings": str(emb_path.resolve())},
        banner=[f"UMAP dims={dims}  ·  n_neighbors={n_neighbors}  ·  min_dist={min_dist}"],
    )
    return reload(obj)


def _run_cgmap(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    input: str = "pca",
    dims: list[int] | None = None,
    method: str = "pca",
    npcs: int = 3,
    scale: bool = True,
    cluster_weight: float = 1.0,
    cluster_col: str = "cluster_id",
    n_neighbors: int = 15,
    n_components: int = 2,
    min_dist: float = 0.01,
    metric: str = "euclidean",
    seed: int = 1,
    reduction_name: str | None = None,
) -> SodaObject:
    """Internal cluster-guided map. Prefer :func:`run_cgpca` / :func:`run_cgumap`."""
    obj = as_obj(x)
    if reduction_name is None:
        reduction_name = "cgpca" if method.lower() == "pca" else "cgumap"
    clock = ToolClock.start(obj, f"run_{reduction_name}")
    input = input.lower()
    method = method.lower()
    if input not in {"pca", "umap"}:
        raise ValueError("input must be 'pca' or 'umap'")
    if method not in {"pca", "umap"}:
        raise ValueError("method must be 'pca' or 'umap'")

    src = obj.root / "reductions" / input / "cell_embeddings.h5"
    if not src.is_file():
        raise FileNotFoundError(f"No {input} embeddings. Run run_pca/run_umap first.")
    emb, cells, _ = read_dense_h5(src)
    clock.n_cells = len(cells)
    if dims is None:
        dims = [1, 2, 3] if input == "pca" else [1, 2]
    cols = [d - 1 for d in dims if 1 <= d <= emb.shape[1]]
    X = emb[:, cols].astype(float)

    cd = obj.cell_data.set_index("cell_id", drop=False)
    if cluster_col not in cd.columns:
        raise ValueError(f"No '{cluster_col}' in cell_data. Run iclust()/run_clustering() first.")
    cl = cd.reindex(cells)[cluster_col].to_numpy(dtype=float)
    cl = np.nan_to_num(cl, nan=0.0).reshape(-1, 1)

    if scale:
        def _z(a: np.ndarray) -> np.ndarray:
            mu = a.mean(axis=0)
            sd = a.std(axis=0)
            sd[sd == 0] = 1.0
            return (a - mu) / sd

        X = _z(X)
        cl = _z(cl)
    X = np.hstack([X, cl * float(cluster_weight)])

    if method == "pca":
        from sklearn.decomposition import PCA

        npcs = int(min(max(2, npcs), X.shape[1], X.shape[0] - 1))
        pca = PCA(n_components=npcs, random_state=seed)
        out = pca.fit_transform(X)
        colnames = [f"V{i}" for i in range(1, npcs + 1)]
        out2 = out[:, :2]
        colnames2 = colnames[:2]
        stdev = np.sqrt(pca.explained_variance_)
        loadings = pca.components_.T
    else:
        try:
            import umap

            reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                n_components=n_components,
                min_dist=min_dist,
                metric=metric,
                init="random",
                random_state=seed,
            )
            out2 = reducer.fit_transform(X)
        except Exception:
            from sklearn.manifold import TSNE

            out2 = TSNE(
                n_components=n_components,
                random_state=seed,
                perplexity=min(30, max(5, len(cells) // 4)),
            ).fit_transform(X)
        colnames2 = [f"V{i}" for i in range(1, n_components + 1)]
        stdev = None
        loadings = None

    red_name = str(reduction_name)
    red_dir = obj.root / "reductions" / red_name
    red_dir.mkdir(parents=True, exist_ok=True)
    emb_path = red_dir / "cell_embeddings.h5"
    meta_path = red_dir / "reduction.json"
    write_dense_h5(np.asarray(out2, dtype=float), emb_path, row_ids=cells, col_ids=colnames2)
    if loadings is not None:
        write_dense_h5(
            np.asarray(loadings, dtype=float),
            red_dir / "feature_loadings.h5",
            row_ids=[f"g{i}" for i in range(loadings.shape[0])],
            col_ids=[f"V{i}" for i in range(1, loadings.shape[1] + 1)],
        )
    if stdev is not None:
        write_tsv(
            pd.DataFrame({"pc": [f"V{i}" for i in range(1, len(stdev) + 1)], "stdev": stdev}),
            red_dir / "stdev.tsv",
        )
    write_json(
        {
            "name": red_name,
            "input": input,
            "method": method,
            "dims": dims,
            "scale": scale,
            "cluster_weight": cluster_weight,
            "paths": {"embeddings": str(emb_path)},
        },
        meta_path,
    )
    update_manifest_reduction(obj, modality, red_name, emb_path, meta_path)
    clock.finish(f"input={input} method={method} dims={dims}")
    return reload(obj)


def run_cgpca(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    dims: list[int] | None = None,
    npcs: int = 3,
    scale: bool = True,
    cluster_weight: float = 1.0,
    cluster_col: str = "cluster_id",
    seed: int = 1,
) -> SodaObject:
    """Cluster-guided PCA: PCA dims + cluster_id → PCA (``cgpca`` reduction)."""
    return _run_cgmap(
        x,
        modality=modality,
        input="pca",
        dims=dims if dims is not None else [1, 2, 3],
        method="pca",
        npcs=npcs,
        scale=scale,
        cluster_weight=cluster_weight,
        cluster_col=cluster_col,
        seed=seed,
        reduction_name="cgpca",
    )


def run_cgumap(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    dims: list[int] | None = None,
    scale: bool = True,
    cluster_weight: float = 1.0,
    cluster_col: str = "cluster_id",
    n_neighbors: int = 15,
    n_components: int = 2,
    min_dist: float = 0.01,
    metric: str = "euclidean",
    seed: int = 1,
) -> SodaObject:
    """Cluster-guided UMAP: PCA dims + cluster_id → UMAP (``cgumap`` reduction)."""
    return _run_cgmap(
        x,
        modality=modality,
        input="pca",
        dims=dims if dims is not None else [1, 2, 3],
        method="umap",
        scale=scale,
        cluster_weight=cluster_weight,
        cluster_col=cluster_col,
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=min_dist,
        metric=metric,
        seed=seed,
        reduction_name="cgumap",
    )


def run_pseudotime(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    reduction: Literal["pca", "umap"] = "pca",
    dims: list[int] | None = None,
    root_cells: list[str] | None = None,
    root_cluster: int | str | list[int | str] | None = None,
    tip_cells: list[str] | None = None,
    tip_clusters: list[int | str] | None = None,
    n_neighbors: int = 30,
    n_dcs: int = 10,
    soft_branches: bool = True,
    n_tips: int = 2,
    max_cells_direct: int = 100_000,
    assign_k: int = 15,
    seed: int = 1,
) -> SodaObject:
    """Graph-DPT pseudotime with optional soft branch absorption probs.

    Writes ``Pseudotime`` / ``branch_id`` / ``branch_prob_*`` to cell_data and
    ``reductions/pseudotime/`` (embeddings.h5 + reduction.json).
    """
    from scipy import sparse
    from sklearn.neighbors import NearestNeighbors

    obj = as_obj(x)
    clock = ToolClock.start(obj, "run_pseudotime")
    modality = modality.lower()
    reduction = reduction.lower()  # type: ignore[assignment]
    if root_cells is None and root_cluster is None:
        raise ValueError("Provide root_cells or root_cluster.")
    if root_cells is not None and root_cluster is not None:
        raise ValueError("Provide only one of root_cells or root_cluster.")

    red_path = obj.root / "reductions" / reduction / "cell_embeddings.h5"
    if not red_path.is_file():
        raise FileNotFoundError(f"No {reduction} embeddings. Run run_pca/run_umap first.")
    emb, cells, _ = read_dense_h5(red_path)
    cells = [str(c) for c in cells]
    clock.n_cells = len(cells)
    if dims is None:
        if reduction == "pca":
            meta = obj.root / "reductions" / "pca" / "reduction.json"
            opt = 10
            if meta.is_file():
                import json

                opt = int(json.loads(meta.read_text()).get("opt.pcs") or 10)
            dims = list(range(1, min(opt, emb.shape[1]) + 1))
        else:
            dims = list(range(1, emb.shape[1] + 1))
    cols = [d - 1 for d in dims if 1 <= d <= emb.shape[1]]
    if len(cols) < 2:
        raise ValueError("Need at least 2 embedding dims.")
    X = np.asarray(emb[:, cols], dtype=float)

    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        raise ValueError("cell_data missing cell_id")
    cd = cd.set_index("cell_id", drop=False)
    cd.index = cd.index.astype(str)
    common = [c for c in cells if c in cd.index]
    if len(common) < 10:
        raise ValueError("Fewer than 10 shared cell ids between embedding and cell_data.")
    idx_map = {c: i for i, c in enumerate(cells)}
    keep = [idx_map[c] for c in common]
    X = X[keep]
    cells = common
    n = len(cells)

    def _resolve(ids=None, clusters=None, label="root"):
        if ids is not None:
            hit = [str(i) for i in ids if str(i) in set(cells)]
            if not hit:
                raise ValueError(f"No {label}_cells found in embedding.")
            return list(dict.fromkeys(hit))
        if "cluster_id" not in cd.columns:
            raise ValueError(f"{label}_cluster requires cluster_id. Run clustering first.")
        want = {str(c) for c in (clusters if isinstance(clusters, (list, tuple)) else [clusters])}
        hit = [c for c in cells if str(cd.loc[c, "cluster_id"]) in want]
        if not hit:
            raise ValueError(f"No cells for {label}_cluster={want}")
        return list(dict.fromkeys(hit))

    root_ids = _resolve(ids=root_cells, clusters=root_cluster, label="root")
    tip_ids: list[str] = []
    if soft_branches and (tip_cells is not None or tip_clusters is not None):
        tip_ids = _resolve(ids=tip_cells, clusters=tip_clusters, label="tip")

    rng = np.random.default_rng(seed)
    must = list(dict.fromkeys(root_ids + tip_ids))
    if n <= max_cells_direct:
        fit_ids = cells[:]
    else:
        rest = [c for c in cells if c not in set(must)]
        take = max(0, max_cells_direct - len(must))
        pick = list(rng.choice(rest, size=min(take, len(rest)), replace=False)) if take else []
        fit_ids = must + pick
    fit_set = set(fit_ids)
    fit_idx = [cells.index(c) for c in fit_ids]
    Xf = X[fit_idx]
    nf = len(fit_ids)
    sketch_mode = nf < n

    k = min(int(n_neighbors), nf - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(Xf)
    dist, ind = nn.kneighbors(Xf)
    dist, ind = dist[:, 1:], ind[:, 1:]
    sigma = np.median(dist, axis=1)
    sigma[~np.isfinite(sigma) | (sigma <= 0)] = 1e-6
    rows = np.repeat(np.arange(nf), k)
    cols_i = ind.ravel()
    d = dist.ravel()
    w = np.exp(-(d * d) / (sigma[rows] ** 2))
    A = sparse.coo_matrix((w, (rows, cols_i)), shape=(nf, nf)).tocsr()
    A = (A + A.T) * 0.5
    A.setdiag(0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[~np.isfinite(deg) | (deg <= 0)] = 1.0
    T = sparse.diags(1.0 / deg) @ A

    root_i = fit_ids.index(root_ids[0]) if root_ids[0] in fit_set else 0
    for r in root_ids:
        if r in fit_set:
            root_i = fit_ids.index(r)
            break

    # diffusion distance via truncated SVD of normalized affinity
    pt = None
    try:
        from scipy.sparse.linalg import svds

        dinv_sqrt = 1.0 / np.sqrt(deg)
        S = sparse.diags(dinv_sqrt) @ A @ sparse.diags(dinv_sqrt)
        n_comp = min(int(n_dcs) + 1, nf - 2, 50)
        if n_comp >= 2:
            u, s, _ = svds(S.astype(float), k=n_comp)
            order = np.argsort(s)[::-1]
            u, s = u[:, order], s[order]
            vecs = u[:, 1:] * s[1:]
            diff = vecs - vecs[root_i]
            pt = np.sqrt(np.sum(diff * diff, axis=1))
    except Exception:
        pt = None
    if pt is None or not np.all(np.isfinite(pt)):
        # geodesic fallback on affinity graph
        try:
            import networkx as nx

            G = nx.from_scipy_sparse_array(A)
            # edge weight = 1/affinity
            for u, v, data in G.edges(data=True):
                data["weight"] = 1.0 / max(float(data.get("weight", 1.0)), 1e-12)
            lengths = nx.single_source_dijkstra_path_length(G, root_i, weight="weight")
            pt = np.array([lengths.get(i, np.inf) for i in range(nf)], dtype=float)
        except Exception:
            # last resort: euclidean to root in embedding
            pt = np.linalg.norm(Xf - Xf[root_i], axis=1)
    finite = np.isfinite(pt)
    if finite.any():
        pt[~finite] = float(np.max(pt[finite]))
    pt_fit = {fit_ids[i]: float(pt[i]) for i in range(nf)}

    # auto tips: farthest clusters (or cells) from root by mean PT
    if soft_branches and not tip_ids:
        if "cluster_id" in cd.columns:
            root_cl = set(cd.loc[root_ids, "cluster_id"].astype(str))
            cl_arr = np.asarray(cd.loc[fit_ids, "cluster_id"].astype(str))
            means = {
                c: float(np.mean(pt[cl_arr == c]))
                for c in np.unique(cl_arr)
                if c not in root_cl
            }
            pick = sorted(means, key=means.get, reverse=True)[: max(1, int(n_tips))]
            tip_ids = []
            for pc in pick:
                mask = np.where(cl_arr == pc)[0]
                tip_ids.append(fit_ids[int(mask[np.argmax(pt[mask])])])
        else:
            order = np.argsort(pt)[::-1]
            tip_ids = [fit_ids[int(i)] for i in order[: max(1, int(n_tips))]]

    branch = None
    if soft_branches and tip_ids:
        tip_i = [fit_ids.index(t) for t in tip_ids if t in fit_set]
        if tip_i:
            Tm = T.tolil(copy=True)
            for t in tip_i:
                Tm[t, :] = 0.0
                Tm[t, t] = 1.0
            Tm = Tm.tocsr()
            n_tips_u = len(tip_i)
            B = np.zeros((nf, n_tips_u))
            for j, t in enumerate(tip_i):
                B[t, j] = 1.0
            for _ in range(400):
                B_new = Tm @ B
                B_new[tip_i, :] = 0.0
                for j, t in enumerate(tip_i):
                    B_new[t, j] = 1.0
                if np.max(np.abs(B_new - B)) < 1e-7:
                    B = B_new
                    break
                B = B_new
            rs = B.sum(axis=1, keepdims=True)
            rs[rs <= 1e-12] = 1.0
            B = B / rs
            branch = B
            tip_ids = [fit_ids[t] for t in tip_i]

    # project
    pt_all = np.full(n, np.nan)
    for i, c in enumerate(fit_ids):
        pt_all[cells.index(c)] = pt_fit[c]
    branch_all = None
    if branch is not None:
        branch_all = np.full((n, branch.shape[1]), np.nan)
        for j in range(branch.shape[1]):
            for ii, c in enumerate(fit_ids):
                branch_all[cells.index(c), j] = branch[ii, j]
    if sketch_mode:
        query = [i for i, c in enumerate(cells) if c not in fit_set]
        if query:
            kn = min(int(assign_k), nf)
            nn2 = NearestNeighbors(n_neighbors=kn).fit(Xf)
            d2, i2 = nn2.kneighbors(X[query])
            d2 = np.maximum(d2, 1e-9)
            w2 = 1.0 / d2
            w2 = w2 / w2.sum(axis=1, keepdims=True)
            pt_q = np.sum(w2 * pt[i2], axis=1)
            for qi, pi in zip(query, pt_q):
                pt_all[qi] = pi
            if branch is not None:
                for j in range(branch.shape[1]):
                    bq = np.sum(w2 * branch[i2, j], axis=1)
                    for qi, bv in zip(query, bq):
                        branch_all[qi, j] = bv
                rs = branch_all.sum(axis=1, keepdims=True)
                rs[rs <= 0] = 1
                branch_all = branch_all / rs

    ok = np.isfinite(pt_all)
    if ok.any():
        lo, hi = float(np.min(pt_all[ok])), float(np.max(pt_all[ok]))
        if hi > lo:
            pt_all[ok] = (pt_all[ok] - lo) / (hi - lo)
        else:
            pt_all[ok] = 0.0

    # write cell_data
    obj.cell_data = obj.cell_data.copy()
    if "cell_id" not in obj.cell_data.columns:
        raise ValueError("cell_data missing cell_id")
    id_to_pt = dict(zip(cells, pt_all))
    obj.cell_data["Pseudotime"] = obj.cell_data["cell_id"].astype(str).map(id_to_pt)
    if branch_all is not None:
        for col in list(obj.cell_data.columns):
            if str(col).startswith("branch_prob_"):
                obj.cell_data.drop(columns=[col], inplace=True)
        bid = np.argmax(branch_all, axis=1) + 1
        id_to_bid = dict(zip(cells, bid.astype(int)))
        obj.cell_data["branch_id"] = obj.cell_data["cell_id"].astype(str).map(id_to_bid)
        for j in range(branch_all.shape[1]):
            cn = f"branch_prob_{j + 1}"
            id_to_b = dict(zip(cells, branch_all[:, j]))
            obj.cell_data[cn] = obj.cell_data["cell_id"].astype(str).map(id_to_b)
    from .object_utils import persist_cell_data

    persist_cell_data(obj)

    red_dir = obj.root / "reductions" / "pseudotime"
    red_dir.mkdir(parents=True, exist_ok=True)
    emb_path = red_dir / "cell_embeddings.h5"
    meta_path = red_dir / "reduction.json"
    cols_out = ["Pseudotime"]
    mat = pt_all.reshape(-1, 1)
    if branch_all is not None:
        for j in range(branch_all.shape[1]):
            cols_out.append(f"branch_prob_{j + 1}")
        mat = np.column_stack([pt_all, branch_all])
    write_dense_h5(np.asarray(mat, dtype=float), emb_path, row_ids=cells, col_ids=cols_out)
    write_json(
        {
            "name": "pseudotime",
            "modality": modality,
            "reduction": reduction,
            "dims": dims,
            "n_neighbors": n_neighbors,
            "n_dcs": n_dcs,
            "soft_branches": bool(soft_branches and branch_all is not None),
            "n_tips": len(tip_ids),
            "root_cells": root_ids,
            "tip_cells": tip_ids,
            "sketch_mode": sketch_mode,
            "n_fit": nf,
            "n_cells": n,
            "method": "graph_dpt",
            "paths": {"embeddings": str(emb_path)},
        },
        meta_path,
    )
    if tip_ids:
        write_tsv(
            pd.DataFrame({"tip_index": list(range(1, len(tip_ids) + 1)), "tip_cell": tip_ids}),
            red_dir / "tips.tsv",
        )
    update_manifest_reduction(obj, modality, "pseudotime", emb_path, meta_path)
    clock.finish(
        f"n={n} tips={len(tip_ids)}",
        arguments={"reduction": reduction, "n_neighbors": n_neighbors, "soft_branches": soft_branches},
        outputs={"Embeddings": str(emb_path.resolve())},
        banner=[f"Pseudotime cells={n}  ·  tips={len(tip_ids)}  ·  soft_branches={branch_all is not None}"],
    )
    return reload(obj)


def _iba_knn_by_condition(emb: np.ndarray, cond: np.ndarray, k: int) -> np.ndarray:
    """Per-condition kNN (shape n_cells × k*n_conditions), matching R tip."""
    from sklearn.neighbors import NearestNeighbors

    levels = list(dict.fromkeys(cond.tolist()))
    k = int(k)
    blocks = []
    for lev in levels:
        sel = np.flatnonzero(cond == lev)
        kk = min(k, int(sel.size))
        if kk < 1:
            raise ValueError(f"Condition {lev!r} has no cells for iba knn.")
        if kk == 1:
            idx = np.full((emb.shape[0], 1), sel[0], dtype=np.int64)
        else:
            nn = NearestNeighbors(n_neighbors=kk, algorithm="auto")
            nn.fit(emb[sel])
            idx = sel[nn.kneighbors(emb, return_distance=False)]
        if kk < k:
            pad = np.repeat(idx[:, [kk - 1]], k - kk, axis=1)
            idx = np.concatenate([idx, pad], axis=1)
        blocks.append(idx)
    return np.concatenate(blocks, axis=1)


def _iba_store_aligned(
    obj: SodaObject,
    *,
    modality: str,
    emb: np.ndarray,
    cells: list[str],
    ba_method: str,
    k: int,
    dims: list[int],
    n_cond: int,
    condition_by: str,
) -> SodaObject:
    name = "aligned_pca"
    red = obj.root / "reductions" / name
    red.mkdir(parents=True, exist_ok=True)
    ep = red / "cell_embeddings.h5"
    mp = red / "reduction.json"
    col_ids = [f"PC{i + 1}" for i in range(emb.shape[1])]
    meta = {
        "name": name,
        "mark": "Aligned",
        "aligned": True,
        "ba.method": ba_method,
        "k": int(k),
        "dims": list(dims),
        "n_conditions": int(n_cond),
        "condition.by": condition_by,
        "n_cells": len(cells),
        "npcs": int(emb.shape[1]),
        "paths": {"embeddings": str(ep)},
    }
    write_dense_h5(emb, ep, row_ids=list(cells), col_ids=col_ids)
    write_json(meta, mp)
    update_manifest_reduction(obj, modality, name, ep, mp)
    return obj


def iba(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    k: int = 10,
    dims: int | list[int] = 30,
    ba_method: str = "CPCA",
    condition_by: str = "condition_id",
    refit: bool = False,
    method: str = "gene.model",
    top_rank: int = 500,
    features: list[str] | None = None,
    scale_data: bool = True,
    assay_name: str | None = None,
    chunk_cells: int = 30000,
) -> SodaObject:
    """Batch alignment (CPCA or CCCA). Same neighbor rule as iCellR2 ``iba``.

    CPCA averages neighbor PCs then PCA again. CCCA averages neighbor
    expression (equal-weight), writes assay ``iba_ccca``, runs PCA into
    ``aligned_pca``, and restores the original ``pca``.
    """
    from sklearn.decomposition import PCA

    from .io_h5 import write_csc_hdf5

    ba = ba_method.upper()
    if ba not in {"CPCA", "CCCA"}:
        raise ValueError("ba_method must be CPCA or CCCA")

    obj = as_obj(x)
    modality = modality.lower()
    if isinstance(dims, int):
        dim_list = list(range(1, int(dims) + 1))
        npcs = int(dims)
    else:
        dim_list = [int(d) for d in dims]
        npcs = max(dim_list) if dim_list else 30

    emb_path = obj.root / "reductions" / "pca" / "cell_embeddings.h5"
    if refit or not emb_path.is_file():
        obj = run_pca(
            obj,
            modality=modality,
            assay_name=assay_name or "data",
            npcs=npcs,
            center=bool(scale_data),
            scale=bool(scale_data),
        )
        emb_path = obj.root / "reductions" / "pca" / "cell_embeddings.h5"
    if not emb_path.is_file():
        raise FileNotFoundError("No PCA embeddings. Run run_pca() or iba(..., refit=True).")

    emb, cells, _cols = read_dense_h5(emb_path)
    use_dims = [d - 1 for d in dim_list if 1 <= d <= emb.shape[1]]
    if not use_dims:
        raise ValueError(f"No valid dims (PCA has {emb.shape[1]} columns).")
    emb = np.asarray(emb[:, use_dims], dtype=np.float64)
    dims_used = [d + 1 for d in use_dims]

    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        raise ValueError("cell_data needs a cell_id column")
    cd["cell_id"] = cd["cell_id"].astype(str)
    col = condition_by if condition_by in cd.columns else "sample_id"
    if col not in cd.columns:
        raise ValueError(f"cell_data has no {condition_by}")
    cmap = dict(zip(cd["cell_id"], cd[col].astype(str)))
    missing = [c for c in cells if c not in cmap]
    if missing:
        raise KeyError(f"{len(missing)} PCA cells missing from cell_data (e.g. {missing[0]})")
    cond = np.array([cmap[c] for c in cells], dtype=object)
    levels = list(dict.fromkeys(cond.tolist()))
    knn = _iba_knn_by_condition(emb, cond, int(k))

    if ba == "CPCA":
        acc = emb[knn].mean(axis=1)
        pca = PCA(n_components=min(acc.shape[1], max(1, acc.shape[0] - 1)), random_state=1)
        # R: prcomp(acc, center=TRUE, scale.=FALSE)
        aligned = pca.fit_transform(acc)
        obj = _iba_store_aligned(
            obj,
            modality=modality,
            emb=aligned,
            cells=list(cells),
            ba_method="CPCA",
            k=int(k),
            dims=dims_used,
            n_cond=len(levels),
            condition_by=col,
        )
        return reload(obj)

    # ---- CCCA ----
    mat, feats, assay_cells = load_assay_matrix(
        obj,
        modality,
        assay_name or "data",
        use_cell_data=True,
        apply_lazy_norm=True,
    )
    idx_map = {c: i for i, c in enumerate(assay_cells)}
    order = [idx_map.get(c) for c in cells]
    if any(i is None for i in order):
        miss = [c for c, i in zip(cells, order) if i is None]
        raise KeyError(f"{len(miss)} embedding cells missing from assay (e.g. {miss[0]})")
    mat = mat[:, order].tocsc()

    n_cells = len(cells)
    nn = knn.shape[1]
    rows = knn.ravel()
    cols_w = np.repeat(np.arange(n_cells), nn)
    data_w = np.full(rows.shape[0], 1.0 / float(nn), dtype=np.float64)
    W = sp.csc_matrix((data_w, (rows, cols_w)), shape=(n_cells, n_cells))
    smoothed = (mat @ W).tocsc()
    smoothed.data = np.round(smoothed.data, 3)
    keep = np.asarray(smoothed.sum(axis=1)).ravel() != 0
    if not np.any(keep):
        raise ValueError("CCCA smoothed assay has no nonzero genes.")
    if not np.all(keep):
        smoothed = smoothed[keep, :]
        feats = [f for f, krow in zip(feats, keep) if krow]

    dest_dir = obj.root / "modalities" / modality / "assays" / "iba_ccca"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "assay_source.h5"
    write_csc_hdf5(
        smoothed,
        dest,
        feature_ids=list(feats),
        cell_ids=list(cells),
        overwrite=True,
    )
    man_path = obj.root / "soda.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    mods = man.setdefault("modalities", {})
    m = mods.setdefault(modality, {})
    assays = m.setdefault("assays", {})
    assays["iba_ccca"] = {
        "active": False,
        "aggregation": "single",
        "path": str(dest.resolve()),
        "method": "iba_ccca",
        "k": int(k),
        "ba.method": "CCCA",
    }
    write_json(man, man_path)
    obj = reload(obj)

    # Snapshot pca → pca_pre_ccca
    pca_dir = obj.root / "reductions" / "pca"
    pca_bak = obj.root / "reductions" / "pca_pre_ccca"
    if pca_dir.is_dir():
        if pca_bak.exists():
            shutil.rmtree(pca_bak)
        shutil.copytree(pca_dir, pca_bak)

    # PCA on smoothed assay (center+scale per scale_data)
    obj = run_pca(
        obj,
        modality=modality,
        assay_name="iba_ccca",
        npcs=npcs,
        center=bool(scale_data),
        scale=bool(scale_data),
    )
    new_emb_path = obj.root / "reductions" / "pca" / "cell_embeddings.h5"
    new_emb, new_cells, _ = read_dense_h5(new_emb_path)
    obj = _iba_store_aligned(
        obj,
        modality=modality,
        emb=np.asarray(new_emb, dtype=np.float64),
        cells=list(new_cells),
        ba_method="CCCA",
        k=int(k),
        dims=dims_used,
        n_cond=len(levels),
        condition_by=col,
    )

    # Restore original pca
    if pca_bak.is_dir():
        if pca_dir.exists():
            shutil.rmtree(pca_dir)
        shutil.copytree(pca_bak, pca_dir)

    return reload(obj)


def resolve_use(obj: SodaObject, family: str = "pca", use: str = "auto") -> tuple[str, bool]:
    """Prefer ``aligned_<family>`` when it exists. ``use`` forces one side.

    ``use`` accepts ``auto``, ``pca``, ``aligned_pca``, ``umap``, ``aligned_umap``,
    or the same names prefixed with ``reductions/``.
    """
    fam = "umap" if family == "umap" else "pca"
    aligned_name = f"aligned_{fam}"
    u = (use or "auto").lower().removeprefix("reductions/")
    reds = obj.root / "reductions"

    def has(name: str) -> bool:
        return (reds / name / "cell_embeddings.h5").is_file()

    if u in ("auto", ""):
        name = aligned_name if has(aligned_name) else fam
    elif u in (fam, aligned_name):
        name = u
    else:
        raise ValueError(f"use must be auto, {fam}, or {aligned_name}. Got {use!r}.")
    if not has(name):
        raise FileNotFoundError(f"No {name} embeddings under {reds}.")
    return name, name.startswith("aligned_")


def _knetl_neighbors_full(
    X: np.ndarray,
    zoom: int,
    *,
    joint: bool = False,
    conditions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classic full Euclidean dist → ``order(...)[2:zoom]``, weights ``D[MyOrd]`` quirk."""
    from scipy.spatial.distance import cdist

    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    D = cdist(X, X, metric="euclidean")
    D_flat = D.ravel(order="F")  # R matrix linear indexing is column-major

    if not joint:
        n_edges = n * (zoom - 1)
        frm = np.empty(n_edges, dtype=np.int64)
        to = np.empty(n_edges, dtype=np.int64)
        weight = np.empty(n_edges, dtype=np.float64)
        pos = 0
        for i in range(n):
            my_ord = np.argsort(D[:, i], kind="mergesort")[1:zoom]
            idx = slice(pos, pos + zoom - 1)
            frm[idx] = i
            to[idx] = my_ord
            weight[idx] = D_flat[my_ord]
            pos += zoom - 1
        return frm, to, weight

    if conditions is None or len(conditions) != n:
        raise ValueError("'joint=True' requires a condition label per cell.")
    conditions = np.asarray(conditions, dtype=object)
    levels = list(dict.fromkeys(conditions.tolist()))
    frm_l: list[int] = []
    to_l: list[int] = []
    w_l: list[float] = []
    ids = np.arange(n)
    for i in range(n):
        cell_ord = ids[np.argsort(D[:, i], kind="mergesort")]
        for lev in levels:
            hit = cell_ord[conditions[cell_ord] == lev]
            if hit.size < 1:
                continue
            take = hit[: min(zoom, hit.size)]
            frm_l.extend([i] * int(take.size))
            to_l.extend(take.tolist())
            w_l.extend(D_flat[take].tolist())
    return (
        np.asarray(frm_l, dtype=np.int64),
        np.asarray(to_l, dtype=np.int64),
        np.asarray(w_l, dtype=np.float64),
    )


def _knetl_drop_self(
    idxs: np.ndarray, dists: np.ndarray, k_edge: int
) -> tuple[np.ndarray, np.ndarray]:
    """Drop self-neighbor column (vectorized when rank-0 is self)."""
    n, kk = idxs.shape
    k_edge = int(k_edge)
    if kk >= k_edge + 1:
        self_first = int(np.sum(idxs[:, 0] == np.arange(n)))
        if self_first >= max(1, int(0.9 * n)):
            return idxs[:, 1 : k_edge + 1].astype(np.int64), dists[:, 1 : k_edge + 1]
    out_i = np.empty((n, k_edge), dtype=np.int64)
    out_d = np.empty((n, k_edge), dtype=np.float64)
    for r in range(n):
        hit = idxs[r]
        dhit = dists[r]
        self = np.where((hit == r) | (dhit <= 0))[0]
        if self.size:
            keep = [j for j in range(hit.size) if j != int(self[0])][:k_edge]
        else:
            keep = list(range(k_edge))
        out_i[r] = hit[keep]
        out_d[r] = dhit[keep]
    return out_i, out_d


def _knetl_neighbors_fnn(
    X: np.ndarray,
    zoom: int,
    *,
    joint: bool = False,
    conditions: np.ndarray | None = None,
    chunk_size: int = 25_000,
    n_threads: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chunked exact kNN via sklearn (no n×n distance matrix; iCellR2 FNN parity).

    Neighbor indices match classic Euclidean ``order`` (ties aside). Edge
    weights are true distances (not the classic linear-index quirk).
    ``n_threads`` maps to sklearn ``NearestNeighbors(n_jobs=...)`` — same
    exact algorithm, parallel query workers only.
    Returns ``(from, to, weight, idx, dist)``.
    """
    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    zoom = int(zoom)
    chunk_size = max(1, int(chunk_size))
    k_edge = int(zoom) - 1
    n_jobs = max(1, int(n_threads))

    if not joint:
        nn = NearestNeighbors(
            n_neighbors=int(zoom),
            metric="euclidean",
            algorithm="auto",
            n_jobs=n_jobs,
        )
        nn.fit(X)
        idx_raw = np.empty((n, int(zoom)), dtype=np.int64)
        dist_raw = np.empty((n, int(zoom)), dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            dists, idxs = nn.kneighbors(X[start:end], return_distance=True)
            idx_raw[start:end] = idxs
            dist_raw[start:end] = dists
        idx, distm = _knetl_drop_self(idx_raw, dist_raw, k_edge)
        frm = np.repeat(np.arange(n, dtype=np.int64), k_edge)
        to = idx.reshape(-1)
        weight = distm.reshape(-1)
        return frm, to, weight, idx, distm

    if conditions is None or len(conditions) != n:
        raise ValueError("'joint=True' requires a condition label per cell.")
    conditions = np.asarray(conditions, dtype=object)
    levels = list(dict.fromkeys(conditions.tolist()))
    frm_parts: list[np.ndarray] = []
    to_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    # One FNN fit per condition; query all cells in chunks (R get.knnx parity)
    for lev in levels:
        loc = np.flatnonzero(conditions == lev)
        if loc.size < 1:
            continue
        k_lev = int(min(zoom, loc.size))
        nn = NearestNeighbors(
            n_neighbors=k_lev,
            metric="euclidean",
            algorithm="auto",
            n_jobs=n_jobs,
        )
        nn.fit(X[loc])
        take_all = np.empty((n, k_lev), dtype=np.int64)
        dist_all = np.empty((n, k_lev), dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            d, ix = nn.kneighbors(X[start:end], return_distance=True)
            take_all[start:end] = loc[ix]
            dist_all[start:end] = d
        frm_parts.append(np.repeat(np.arange(n, dtype=np.int64), k_lev))
        to_parts.append(take_all.reshape(-1))
        w_parts.append(dist_all.reshape(-1))
    empty_i = np.zeros((0, 0), dtype=np.int64)
    empty_d = np.zeros((0, 0), dtype=np.float64)
    return (
        np.concatenate(frm_parts) if frm_parts else np.zeros(0, dtype=np.int64),
        np.concatenate(to_parts) if to_parts else np.zeros(0, dtype=np.int64),
        np.concatenate(w_parts) if w_parts else np.zeros(0, dtype=np.float64),
        empty_i,
        empty_d,
    )


def _knetl_neighbors(
    X: np.ndarray,
    zoom: int,
    *,
    joint: bool = False,
    conditions: np.ndarray | None = None,
    neighbor_method: str = "auto",
    max_cells_full_dist: int = 5000,
    n_threads: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, np.ndarray | None, np.ndarray | None]:
    """KNetL neighbor edges: classic full dist or chunked exact FNN (no ANN).

    ``neighbor_method``: ``auto`` | ``full`` | ``fnn``.
    Returns ``(from, to, weight, method_used, idx_or_None, dist_or_None)``.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    zoom = int(zoom)
    if zoom < 3:
        raise ValueError("'zoom' must be >= 3 (classic neighbors are 2:zoom).")
    if zoom >= n:
        raise ValueError(f"'zoom' ({zoom}) must be < number of cells ({n}).")

    method = (neighbor_method or "auto").lower()
    if method == "auto":
        method = "full_dist" if n <= int(max_cells_full_dist) else "fnn_chunked"
    elif method == "full":
        method = "full_dist"
    elif method == "fnn":
        method = "fnn_chunked"
    elif method in ("ann", "hnsw", "pynndescent"):
        raise ValueError(
            "ANN/HNSW neighbor backends were removed; classic KNetL uses exact "
            "kNN only (neighbor_method='auto'|'full'|'fnn')."
        )
    else:
        raise ValueError("neighbor_method must be auto, full, or fnn.")

    if method == "full_dist":
        frm, to, weight = _knetl_neighbors_full(
            X, zoom, joint=joint, conditions=conditions
        )
        return frm, to, weight, method, None, None
    frm, to, weight, idx, distm = _knetl_neighbors_fnn(
        X,
        zoom,
        joint=joint,
        conditions=conditions,
        n_threads=int(n_threads),
    )
    return frm, to, weight, method, idx if idx.size else None, distm if distm.size else None


def _knetl_igraph_layout(frm, to, weight, cell_ids, *, dim: int = 2, seed: int = 1):
    """Build undirected igraph and lay out (``layout_auto`` ≈ R ``layout_nicely``)."""
    try:
        import igraph as ig
    except ImportError as e:
        raise ImportError(
            "python-igraph is required for run_knetl classic layout. "
            "Install with: pip install igraph"
        ) from e

    n = len(cell_ids)
    ok = (
        (frm >= 0)
        & (frm < n)
        & (to >= 0)
        & (to < n)
        & np.isfinite(weight)
    )
    # Integer edge list (no Python zip of 10^8 tuples when possible).
    edges = np.column_stack((frm[ok], to[ok])).tolist()
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weight[ok].tolist()
    g.vs["name"] = list(cell_ids)
    rng_seed = int(seed)
    try:
        ig.set_random_number_generator(np.random.default_rng(rng_seed))
    except Exception:
        np.random.seed(rng_seed)
    if int(dim) >= 3:
        lay = g.layout_fruchterman_reingold_3d()
    else:
        lay = g.layout_auto()
    return np.asarray(lay.coords, dtype=np.float64), g


def _knetl_unpack_umap(
    lay2: np.ndarray,
    *,
    n_components: int = 2,
    min_dist: float = 0.01,
    spread: float = 1.0,
    n_threads: int = 4,
) -> np.ndarray:
    """UMAP on scaled 2D layout with classic run.umap defaults (n_neighbors=15, seed 0)."""
    try:
        import umap
    except ImportError as e:
        raise ImportError("umap-learn is required for KNetL UMAP unpack.") from e
    n_neighbors = min(15, lay2.shape[0] - 1)
    if n_neighbors < 2:
        raise ValueError("Need at least 3 cells for UMAP unpack.")
    return umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=int(n_components),
        min_dist=float(min_dist),
        spread=float(spread),
        metric="euclidean",
        init="random",
        random_state=0,
        n_jobs=int(n_threads),
    ).fit_transform(lay2)


def run_knetl(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    zoom: int = 300,
    dims: int | list[int] = 20,
    use: str = "auto",
    data_type: str = "pca",
    joint: bool = False,
    condition_by: str = "condition_id",
    do_redux: bool = True,
    dim_redux: str = "umap",
    min_dist: float = 0.01,
    spread: float = 1.0,
    n_components: int = 2,
    n_threads: int = 4,
    seed: int = 1,
    max_graph_edges: float | int | None = None,
    neighbor_method: str = "auto",
    max_cells_full_dist: int = 5000,
) -> SodaObject:
    """KNetL map matching classic iCellR / iCellR2: exact kNN → igraph layout → unpack.

    Always uses classic math: exact neighbors (full dist or chunked FNN),
    ``layout_auto`` (≈ ``layout_nicely``), then optional UMAP/PCA unpack of the
    scaled layout. ``zoom`` is honored as-is (``zoom=400`` → k≈399). There is
    no auto-cap and no HNSW/ANN substitute.

    At atlas scale (~1e6 cells, zoom=400) ``layout_auto`` on ~n·(zoom−1) edges
    remains day-scale — inherent to classic math.

    ``n_threads``: exact FNN ``n_jobs`` + umap-learn unpack ``n_jobs`` (default 4).
    ``max_graph_edges``: default unlimited (``None``); classic has no refuse.
    Writes ``reductions/knetl`` or ``reductions/aligned_knetl`` when source is aligned.
    """
    import warnings

    obj = as_obj(x)
    clock = ToolClock.start(obj, "run_knetl")
    family = "umap" if str(data_type).lower() == "umap" else "pca"
    src_name, aligned = resolve_use(obj, family, use)
    emb, cells, _cols = read_dense_h5(obj.root / "reductions" / src_name / "cell_embeddings.h5")
    if isinstance(dims, int):
        dim_list = list(range(1, int(dims) + 1))
    else:
        dim_list = [int(d) for d in dims]
    cols = [d - 1 for d in dim_list if 1 <= d <= emb.shape[1]]
    if len(cols) < 2:
        raise ValueError("Need at least 2 source dimensions.")
    X = np.asarray(emb[:, cols], dtype=np.float64)
    n_cells = X.shape[0]
    clock.n_cells = n_cells
    zoom_requested = int(zoom)
    zoom = zoom_requested
    if zoom >= n_cells:
        raise ValueError(f"'zoom' ({zoom}) must be < number of cells ({n_cells}).")

    pipeline = "classic_layout_then_redux"
    est_edges = float(n_cells) * float(zoom - 1)
    if est_edges > 2e6:
        warnings.warn(
            f"classic KNetL will build ~{est_edges:.3g} edges "
            f"(n={n_cells}, zoom={zoom}); exact kNN + layout_auto is typically "
            "multi-hour to day-scale at atlas size. ANN/HNSW is not used.",
            RuntimeWarning,
            stacklevel=2,
        )

    conditions = None
    if joint:
        cd = obj.cell_data.copy()
        if "cell_id" not in cd.columns:
            raise ValueError("cell_data needs cell_id for joint KNetL.")
        cd["cell_id"] = cd["cell_id"].astype(str)
        col = condition_by if condition_by in cd.columns else "sample_id"
        if col not in cd.columns:
            raise ValueError(f"cell_data has no {condition_by}")
        cmap = dict(zip(cd["cell_id"], cd[col].astype(str)))
        conditions = np.array([cmap[c] for c in cells], dtype=object)

    frm, to, weight, nn_used, idx, distm = _knetl_neighbors(
        X,
        zoom,
        joint=bool(joint),
        conditions=conditions,
        neighbor_method=neighbor_method,
        max_cells_full_dist=int(max_cells_full_dist),
        n_threads=int(n_threads),
    )

    if nn_used == "fnn_chunked" and idx is not None and distm is not None:
        try:
            gdir = obj.root / "graphs" / "knetl"
            gdir.mkdir(parents=True, exist_ok=True)
            k = int(zoom) - 1
            write_dense_h5(
                idx.astype(np.float64),
                gdir / "knn_index.h5",
                row_ids=list(cells),
                col_ids=[f"nn{i}" for i in range(1, k + 1)],
            )
            write_dense_h5(
                distm,
                gdir / "knn_dist.h5",
                row_ids=list(cells),
                col_ids=[f"nn{i}" for i in range(1, k + 1)],
            )
            write_json(
                {
                    "method": nn_used,
                    "zoom": int(zoom),
                    "k": k,
                    "n_cells": n_cells,
                    "joint": bool(joint),
                },
                gdir / "knetl.json",
            )
        except Exception:
            pass

    if max_graph_edges is not None and np.isfinite(float(max_graph_edges)):
        if frm.size > int(max_graph_edges):
            raise ValueError(
                f"KNetL graph has {frm.size} edges (cap {max_graph_edges}). "
                "Lower zoom or raise max_graph_edges (default unlimited)."
            )
    if frm.size > 2_000_000:
        warnings.warn(
            f"KNetL graph has {frm.size} edges; classic layout_auto at this "
            "size is typically day-scale.",
            RuntimeWarning,
            stacklevel=2,
        )

    lay2, _g = _knetl_igraph_layout(frm, to, weight, cells, dim=2, seed=seed)
    # Classic scales the igraph layout before optional UMAP/PCA unpack.
    mu = lay2.mean(axis=0)
    sd = lay2.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    lay2 = (lay2 - mu) / sd

    if do_redux:
        if str(dim_redux).lower() == "pca":
            from sklearn.decomposition import PCA

            ncomp = min(int(n_components), lay2.shape[1])
            lay = PCA(n_components=ncomp, random_state=0).fit_transform(lay2)
        else:
            lay = _knetl_unpack_umap(
                lay2,
                n_components=int(n_components),
                min_dist=min_dist,
                spread=spread,
                n_threads=int(n_threads),
            )
    else:
        lay = lay2

    out_name = "aligned_knetl" if aligned else "knetl"
    red = obj.root / "reductions" / out_name
    red.mkdir(parents=True, exist_ok=True)
    ep = red / "cell_embeddings.h5"
    mp = red / "reduction.json"
    colnames = [f"V{i}" for i in range(1, lay.shape[1] + 1)]
    write_dense_h5(np.asarray(lay, dtype=float), ep, row_ids=list(cells), col_ids=colnames)
    write_json(
        {
            "name": out_name,
            "mark": "Aligned" if aligned else None,
            "aligned": aligned,
            "source": src_name,
            "based_on": src_name,
            "zoom": int(zoom),
            "zoom_requested": int(zoom_requested),
            "k": int(zoom) - 1,
            "dims": [c + 1 for c in cols],
            "joint": bool(joint),
            "n_cells": len(cells),
            "n_components": int(lay.shape[1]),
            "pipeline": pipeline,
            "neighbor_method": nn_used,
            "do_redux": bool(do_redux),
            "dim_redux": str(dim_redux),
            "paths": {"embeddings": str(ep)},
        },
        mp,
    )
    update_manifest_reduction(obj, modality, out_name, ep, mp)
    clock.finish(
        msg=f"{out_name} zoom={zoom} nn={nn_used} pipeline={pipeline}",
        arguments={
            "zoom": zoom,
            "zoom_requested": zoom_requested,
            "source": src_name,
            "dims": [c + 1 for c in cols],
            "joint": bool(joint),
            "do_redux": bool(do_redux),
            "neighbor_method": nn_used,
            "pipeline": pipeline,
            "n_threads": int(n_threads),
        },
        outputs={"reduction": str(red)},
    )
    return reload(obj)


def run_tsne(
    x,
    *,
    use: str = "auto",
    dims: int = 30,
    perplexity: float = 30,
    theta: float = 0.5,
    max_iter: int = 750,
    modality: str = "rna",
) -> SodaObject:
    """Barnes-Hut tSNE on the stored PCA. Does not read the gene matrix."""
    from sklearn.manifold import TSNE

    obj = as_obj(x)
    src_name, aligned = resolve_use(obj, "pca", use)
    reds = (obj.modalities.get(modality) or {}).get("reductions") or {}
    emb_path = (reds.get(src_name) or {}).get("embeddings")
    if not emb_path:
        emb_path = obj.root / "reductions" / src_name / "cell_embeddings.h5"
    emb, cells, _cols = read_dense_h5(Path(emb_path))
    emb = np.asarray(emb[:, : min(dims, emb.shape[1])], dtype=np.float64)
    n = emb.shape[0]
    if theta <= 0 and n > 20000:
        raise ValueError("theta=0 is exact tSNE. Use 0.5 above 20,000 cells.")
    perp = min(float(perplexity), max(5.0, (n - 1) / 3))
    tsne_kwargs = dict(
        n_components=2,
        perplexity=perp,
        early_exaggeration=12,
        learning_rate=200,
        method="barnes_hut" if theta > 0 else "exact",
        angle=float(theta) if theta > 0 else 0.5,
        init="pca",
        random_state=1,
    )
    try:
        lay = TSNE(max_iter=int(max_iter), **tsne_kwargs).fit_transform(emb)
    except TypeError:
        lay = TSNE(n_iter=int(max_iter), **tsne_kwargs).fit_transform(emb)
    out_name = "aligned_tsne" if aligned else "tsne"
    red = obj.root / "reductions" / out_name
    red.mkdir(parents=True, exist_ok=True)
    ep = red / "cell_embeddings.h5"
    mp = red / "reduction.json"
    write_dense_h5(lay, ep, row_ids=list(cells), col_ids=["tSNE_1", "tSNE_2"])
    write_json(
        {"name": out_name, "source": src_name, "aligned": aligned, "perplexity": perp, "theta": theta},
        mp,
    )
    update_manifest_reduction(obj, modality, out_name, ep, mp)
    return reload(obj)
