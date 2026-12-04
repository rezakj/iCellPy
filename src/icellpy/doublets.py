"""Doublet detection (run_doublets) — math parity with iCellR2 tip 2.0.33."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from .benchmark import ToolClock
from .object_utils import as_obj, load_assay_matrix, log_cmd, persist_cell_data, reload, write_tsv
from .soda import SodaObject


def doublets_tsv_path(obj: SodaObject) -> Path | None:
    p = obj.root / "metadata" / "qc" / "doublets.tsv"
    return p if p.is_file() else None


def ensure_doublet_cols(
    obj: SodaObject,
    *,
    persist: bool = True,
) -> tuple[SodaObject, bool, Path | None]:
    """Merge ``doublet.score`` / ``doublet`` from sidecar TSV when missing."""
    cd = obj.cell_data
    if cd is None or cd.empty:
        return obj, False, None
    has_score = "doublet.score" in cd.columns
    has_call = "doublet" in cd.columns
    if has_score and has_call:
        return obj, False, None

    path = doublets_tsv_path(obj)
    if path is None:
        return obj, False, None

    tab = pd.read_csv(path, sep="\t")
    if "cell_id" not in tab.columns:
        raise ValueError(f"doublets.tsv is missing a 'cell_id' column: {path}")
    ids = tab["cell_id"].astype(str).tolist()
    id_to_i = {c: i for i, c in enumerate(ids)}

    cd = cd.copy()
    if "cell_id" in cd.columns:
        rn = cd["cell_id"].astype(str).tolist()
    else:
        rn = cd.index.astype(str).tolist()
        cd["cell_id"] = rn

    idx = [id_to_i.get(c) for c in rn]
    n_hit = sum(i is not None for i in idx)
    if n_hit < 1:
        raise ValueError(f"No cell_id overlap between cell_data and doublets.tsv ({path}).")

    if not has_score:
        if "doublet.score" not in tab.columns:
            raise ValueError(f"doublets.tsv is missing 'doublet.score': {path}")
        scores = np.full(len(rn), np.nan, dtype=float)
        for i, j in enumerate(idx):
            if j is not None:
                scores[i] = float(tab["doublet.score"].iloc[j])
        cd["doublet.score"] = scores

    if not has_call:
        if "doublet" not in tab.columns:
            raise ValueError(f"doublets.tsv is missing 'doublet': {path}")
        calls = np.array([None] * len(rn), dtype=object)
        for i, j in enumerate(idx):
            if j is not None:
                calls[i] = str(tab["doublet"].iloc[j])
        cd["doublet"] = calls

    obj.cell_data = cd
    if persist:
        persist_cell_data(obj)
        obj = reload(obj)
    return obj, True, path


def _resolve_sketch_cells(sketch: bool, sketch_cells: Any) -> float:
    if not sketch:
        return float("inf")
    if sketch_cells is None:
        return float("inf")
    if isinstance(sketch_cells, bool):
        return float("inf") if not sketch_cells else 50000.0
    if isinstance(sketch_cells, str) and sketch_cells.strip().lower() in {
        "null",
        "none",
        "inf",
        "all",
    }:
        return float("inf")
    try:
        sc = float(sketch_cells)
    except (TypeError, ValueError):
        return float("inf")
    if not np.isfinite(sc) or sc <= 0:
        return float("inf")
    return sc


def _library_sizes(obj: SodaObject, cell_ids: list[str]) -> np.ndarray:
    cd = obj.cell_data
    if "UMIs" not in cd.columns:
        raise ValueError("Missing/non-positive UMIs. Run qc_stats() before run_doublets().")
    if "cell_id" in cd.columns:
        umap = dict(zip(cd["cell_id"].astype(str), pd.to_numeric(cd["UMIs"], errors="coerce")))
    else:
        umap = dict(zip(cd.index.astype(str), pd.to_numeric(cd["UMIs"], errors="coerce")))
    umis = np.array([umap.get(c, np.nan) for c in cell_ids], dtype=float)
    bad = ~np.isfinite(umis) | (umis <= 0)
    if bad.any():
        raise ValueError(
            f"Missing/non-positive UMIs for {int(bad.sum())} cells. "
            "Run qc_stats() before run_doublets()."
        )
    return umis


def _load_gene_model_list(obj: SodaObject, modality: str) -> list[str]:
    from .features import load_gene_model

    return load_gene_model(obj, modality)


def _resolve_features(
    obj: SodaObject,
    *,
    modality: str,
    mat: sparse.spmatrix,
    feats: list[str],
    cell_ids: list[str],
    method: str,
    features: Sequence[str] | None,
    n_features: int,
    sketch_cells: float,
    seed: int,
) -> list[str]:
    gene_model = _load_gene_model_list(obj, modality)
    method = str(method).lower()
    if method == "auto":
        method = "gene.model" if len(gene_model) >= 10 else "base.mean.rank"

    if method in ("features", "feature"):
        out = list(dict.fromkeys(str(f) for f in (features or []) if str(f)))
        if len(out) < 10:
            raise ValueError("method='features' needs at least 10 feature ids.")
        return out

    if method in ("gene.model", "gene_model"):
        out = list(dict.fromkeys(str(f) for f in gene_model if str(f)))
        if len(out) < 10:
            raise ValueError(
                "No gene.model found. Run make_gene_model() or use method='base.mean.rank'."
            )
        if len(out) > n_features:
            out = out[:n_features]
        return out

    # base.mean.rank — prefer gene_stats table
    gs_path = obj.root / "metadata" / f"{modality}_gene_stats.tsv"
    if gs_path.is_file():
        gd = pd.read_csv(gs_path, sep="\t")
        if "condition" in gd.columns:
            sub = gd[gd["condition"].astype(str) == "all"]
            if len(sub):
                gd = sub
        id_col = next(
            (c for c in ("feature_id", "genes", "gene") if c in gd.columns),
            gd.columns[0],
        )
        mean_col = next(
            (c for c in ("mean", "avg", "baseMean", "meanExp") if c in gd.columns),
            None,
        )
        if mean_col is not None:
            means = pd.to_numeric(gd[mean_col], errors="coerce")
            ord_idx = np.argsort(-means.to_numpy(dtype=float), kind="mergesort")
            feats_ord = gd[id_col].astype(str).to_numpy()[ord_idx]
            means_ord = means.to_numpy(dtype=float)[ord_idx]
            keep = np.isfinite(means_ord)
            out = list(dict.fromkeys(feats_ord[keep].tolist()))
            out = out[: min(n_features, len(out))]
            if len(out) >= 10:
                return out

    # mean-rank HVG from counts (sketch or all cells)
    n_cells = len(cell_ids)
    rng = np.random.default_rng(int(seed))
    if not np.isfinite(sketch_cells) or sketch_cells >= n_cells:
        sk_idx = np.arange(n_cells)
    else:
        n_sk = max(1, int(sketch_cells))
        sk_idx = rng.choice(n_cells, size=n_sk, replace=False)

    # mat is features × cells (csc)
    sub = mat[:, sk_idx]
    sums = np.asarray(sub.sum(axis=1)).ravel()
    means = sums / float(sk_idx.size)
    ord_idx = np.argsort(-means, kind="mergesort")
    feats_arr = np.asarray(feats, dtype=object)
    means_ord = means[ord_idx]
    feats_ord = feats_arr[ord_idx]
    keep = np.isfinite(means_ord) & (means_ord > 0)
    out = feats_ord[keep].tolist()
    out = out[: min(int(n_features), len(out))]
    if len(out) < 10:
        raise ValueError("Sketch mean-rank produced fewer than 10 features.")
    return [str(f) for f in out]


def _sample_pairs(
    n_cells: int,
    n_sim: int,
    umis: np.ndarray,
    pairing: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    pairing = str(pairing).lower()
    if pairing == "abundance":
        w = np.asarray(umis, dtype=float).copy()
        w[~np.isfinite(w) | (w < 0)] = 0.0
        if w.sum() <= 0:
            w = np.ones(n_cells, dtype=float)
        w = w / w.sum()
        i1 = rng.choice(n_cells, size=n_sim, replace=True, p=w)
        i2 = rng.choice(n_cells, size=n_sim, replace=True, p=w)
    else:
        i1 = rng.integers(0, n_cells, size=n_sim)
        i2 = rng.integers(0, n_cells, size=n_sim)
    same = i1 == i2
    if same.any() and n_cells > 1:
        # R: i2 = (i1 %% n_cells) + 1  (1-based) → 0-based: (i1 + 1) % n
        i2 = i2.copy()
        i2[same] = (i1[same] + 1) % n_cells
    return i1.astype(np.int64), i2.astype(np.int64)


def _log2p1_cpm(mat: sparse.spmatrix | np.ndarray, sf: np.ndarray) -> np.ndarray:
    """features × cells → dense log2(counts/sf + 1)."""
    if sparse.issparse(mat):
        # densify HVG subset (typical: 2000 × n)
        x = mat.toarray().astype(np.float64, copy=False)
    else:
        x = np.asarray(mat, dtype=np.float64)
    sf = np.asarray(sf, dtype=np.float64)
    sf = np.where(np.isfinite(sf) & (sf > 0), sf, 1.0)
    x = x / sf[np.newaxis, :]
    return np.log2(x + 1.0)


def _pca_fit_project(
    mat_hvg: sparse.spmatrix,
    sf: np.ndarray,
    npcs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """PCA on real cells only (feature covariance, sample sd n-1).

    Returns emb_real (cells × k), rotation (features × k), center, scale, kept feature row indices.
    """
    x = _log2p1_cpm(mat_hvg, sf)  # features × cells
    n = x.shape[1]
    if n < 3:
        raise ValueError("Need at least 3 cells for doublet PCA.")
    mean = x.mean(axis=1)
    # sample variance with n-1
    var = np.sum((x - mean[:, None]) ** 2, axis=1) / max(n - 1, 1)
    sd = np.sqrt(np.maximum(var, 0.0))
    keep = var > 1e-8
    if int(keep.sum()) < 10:
        raise ValueError("Fewer than 10 features with variance after transform.")
    rows = np.flatnonzero(keep)
    x = x[rows]
    mean = mean[rows]
    sd = sd[rows]
    sd = np.where(sd < 1e-8, 1.0, sd)
    x_cs = (x - mean[:, None]) / sd[:, None]
    # C = X X^T / (n-1)
    gram = (x_cs @ x_cs.T) / max(n - 1, 1)
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    pos = evals > 0
    evecs = evecs[:, pos]
    k = min(int(npcs), evecs.shape[1], max(1, n - 1))
    rotation = evecs[:, :k]  # features × k
    # project: emb = X^T (R/s) - (μ/s)·R   with X already log2p1; here use x_cs @ rotation
    emb = (x_cs.T @ rotation).astype(np.float64, copy=False)
    return emb, rotation, mean, sd, rows.tolist()


def _project_artificial(
    mat_hvg: sparse.spmatrix,
    umis: np.ndarray,
    i1: np.ndarray,
    i2: np.ndarray,
    rotation: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    scale_factor: float,
    chunk_size: int = 20000,
) -> np.ndarray:
    """Project artificial doublets into real PCA space."""
    n_sim = len(i1)
    k = rotation.shape[1]
    out = np.zeros((n_sim, k), dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64).copy()
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    r2 = rotation / scale[:, None]
    offset = (center / scale) @ rotation  # length k

    # densify once for HVG subset (features × cells)
    dens = mat_hvg.toarray().astype(np.float64, copy=False) if sparse.issparse(mat_hvg) else np.asarray(
        mat_hvg, dtype=np.float64
    )

    chunk_size = max(1, int(chunk_size))
    for s in range(0, n_sim, chunk_size):
        e = min(s + chunk_size, n_sim)
        p1 = i1[s:e]
        p2 = i2[s:e]
        art = dens[:, p1] + dens[:, p2]  # features × chunk
        sf = (umis[p1] + umis[p2]) / float(scale_factor)
        sf = np.where(np.isfinite(sf) & (sf > 0), sf, 1.0)
        art = art / sf[np.newaxis, :]
        art = np.log2(art + 1.0)
        emb = art.T @ r2 - offset
        out[s:e] = emb
    out[~np.isfinite(out)] = 0.0
    return out


def _knn_scores(
    emb_real: np.ndarray,
    emb_art: np.ndarray,
    k: int,
    knn_chunk: int = 50000,
) -> np.ndarray:
    n_real = emb_real.shape[0]
    joint = np.vstack([emb_real, emb_art])
    kk = min(int(k) + 1, joint.shape[0] - 1)
    if kk < 2:
        raise ValueError("Joint embedding too small for kNN.")
    scores = np.zeros(n_real, dtype=float)
    knn_chunk = max(1, int(knn_chunk))
    # sklearn returns self as neighbour 0 when query is in data
    nn = NearestNeighbors(n_neighbors=kk, algorithm="auto", metric="euclidean")
    nn.fit(joint)
    for s in range(0, n_real, knn_chunk):
        e = min(s + knn_chunk, n_real)
        idx = nn.kneighbors(emb_real[s:e], return_distance=False)
        own = np.arange(s, e)
        if idx.shape[1] > 1:
            first_self = idx[:, 0] == own
            nbr = idx[:, 1:]
            # R 1-based: nbr > n_real. 0-based joint: real [0,n_real), art >= n_real
            frac = (nbr >= n_real).mean(axis=1)
            if not bool(np.all(first_self)):
                bad = np.flatnonzero(~first_self)
                for r in bad:
                    hit = idx[r]
                    hit = hit[hit != own[r]]
                    if len(hit) > k:
                        hit = hit[:k]
                    frac[r] = float(np.mean(hit >= n_real)) if len(hit) else 0.0
            scores[s:e] = frac
        else:
            scores[s:e] = (idx[:, 0] >= n_real).astype(float)
    return scores


def run_doublets(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    assay_name: str = "counts",
    expected_doublet_rate: float = 0.05,
    sim_doublet_ratio: float = 1.0,
    n_neighbors: int = 30,
    npcs: int = 30,
    n_features: int = 2000,
    method: str = "auto",
    features: Sequence[str] | None = None,
    pairing: str = "random",
    scale_factor: float = 1e4,
    sketch: bool = False,
    sketch_cells: Any = 50000,
    chunk_size: int = 200000,
    knn_chunk: int = 50000,
    seed: int = 1,
    update_object: bool = True,
    verbose: bool = True,
) -> SodaObject | pd.DataFrame:
    """Detect doublets via artificial-pair kNN scoring (iCellR2 ``run.doublets``)."""
    obj = as_obj(x)
    modality = modality.lower()
    pairing = str(pairing).lower()
    method = str(method).lower()
    sketch = bool(sketch)
    sketch_n = _resolve_sketch_cells(sketch, sketch_cells)

    if not (0 < float(expected_doublet_rate) < 1):
        raise ValueError("'expected_doublet_rate' must be in (0, 1).")
    if float(sim_doublet_ratio) <= 0:
        raise ValueError("'sim_doublet_ratio' must be > 0.")
    if int(n_neighbors) < 2:
        raise ValueError("'n_neighbors' must be >= 2.")
    if int(npcs) < 2:
        raise ValueError("'npcs' must be >= 2.")
    if float(scale_factor) <= 0:
        raise ValueError("'scale_factor' must be > 0.")

    clock = ToolClock.start(obj, "run_doublets")

    # Load raw counts (no lazy SF apply) for doublet construction
    mat, feats, cells = load_assay_matrix(
        obj,
        modality,
        assay_name or "counts",
        use_cell_data=True,
        apply_lazy_norm=False,
    )
    # Prefer counts if requested assay missing / was remapped
    cell_ids = [str(c) for c in cells]
    n_cells = len(cell_ids)
    if n_cells < 50:
        raise ValueError("Need at least 50 cells in cell_data intersecting the assay.")

    umis = _library_sizes(obj, cell_ids)
    size_factors = umis / float(scale_factor)
    size_factors = np.where(np.isfinite(size_factors) & (size_factors > 0), size_factors, 1.0)

    feat_ids = _resolve_features(
        obj,
        modality=modality,
        mat=mat,
        feats=feats,
        cell_ids=cell_ids,
        method=method,
        features=features,
        n_features=int(n_features),
        sketch_cells=sketch_n,
        seed=int(seed),
    )
    fmap = {f: i for i, f in enumerate(feats)}
    rows = [fmap[f] for f in feat_ids if f in fmap]
    if len(rows) < 10:
        raise ValueError("Fewer than 10 features available for doublet PCA.")
    mat_hvg = mat[rows, :].tocsc()
    feat_ids = [feats[i] for i in rows]

    n_sim = max(10, int(round(n_cells * float(sim_doublet_ratio))))
    kk = int(min(int(n_neighbors), n_cells + n_sim - 2))
    if kk < 2:
        raise ValueError("Not enough cells/artificials for kNN scoring.")

    rng = np.random.default_rng(int(seed))
    i1, i2 = _sample_pairs(n_cells, n_sim, umis, pairing, rng)

    emb_real, rotation, center, scale, kept_rows = _pca_fit_project(
        mat_hvg, size_factors, int(npcs)
    )
    # Drop low-variance features so artificial projection matches the PCA fit
    if kept_rows != list(range(mat_hvg.shape[0])):
        mat_hvg = mat_hvg[kept_rows, :].tocsc()

    emb_art = _project_artificial(
        mat_hvg,
        umis,
        i1,
        i2,
        rotation,
        center,
        scale,
        float(scale_factor),
        chunk_size=min(int(chunk_size), 20000),
    )
    scores = _knn_scores(emb_real, emb_art, k=kk, knn_chunk=int(knn_chunk))

    n_call = max(1, int(round(n_cells * float(expected_doublet_rate))))
    ord_idx = np.argsort(-scores, kind="mergesort")
    thr = float(scores[ord_idx[n_call - 1]])
    if not np.isfinite(thr):
        thr = float(np.nanmax(scores))
    is_doublet = scores >= thr
    if int(is_doublet.sum()) > n_call * 2:
        is_doublet = np.zeros(n_cells, dtype=bool)
        is_doublet[ord_idx[:n_call]] = True
        thr = float(scores[ord_idx[n_call - 1]])
    calls = np.where(is_doublet, "doublet", "singlet")

    stats_df = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "doublet.score": scores.astype(float),
            "doublet": calls.astype(str),
        }
    )

    if not update_object:
        clock.finish(f"n_doublets={int(is_doublet.sum())} (no update)")
        return stats_df

    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    cd["cell_id"] = cd["cell_id"].astype(str)
    cd["doublet.score"] = np.nan
    cd["doublet"] = pd.Series([pd.NA] * len(cd), dtype=object)
    smap = stats_df.set_index("cell_id")
    hit = cd["cell_id"].isin(smap.index)
    cd.loc[hit, "doublet.score"] = cd.loc[hit, "cell_id"].map(smap["doublet.score"])
    cd.loc[hit, "doublet"] = cd.loc[hit, "cell_id"].map(smap["doublet"])
    obj.cell_data = cd
    persist_cell_data(obj)

    qc_dir = obj.root / "metadata" / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    out_tsv = qc_dir / "doublets.tsv"
    write_tsv(stats_df, out_tsv)

    params = {
        "modality": modality,
        "assay.name": assay_name,
        "expected.doublet.rate": float(expected_doublet_rate),
        "sim.doublet.ratio": float(sim_doublet_ratio),
        "n.neighbors": kk,
        "npcs": int(rotation.shape[1]),
        "n.features": int(mat_hvg.shape[0]),
        "method": method,
        "pairing": pairing,
        "scale.factor": float(scale_factor),
        "sketch": sketch,
        "sketch.cells": float(sketch_n) if np.isfinite(sketch_n) else None,
        "sketch_scope": "hvg_mean_rank_only",
        "seed": int(seed),
        "threshold": float(thr),
        "n_doublets": int(is_doublet.sum()),
        "n_cells": n_cells,
        "n_artificial": n_sim,
    }
    params_path = obj.root / "metadata" / "qc" / "doublets_params.json"
    params_path.write_text(json.dumps({"qc": {"doublets": params}}, indent=2))
    # also stash under project params if present
    try:
        pinfo = obj.root / "metadata" / "params.json"
        blob: dict[str, Any] = {}
        if pinfo.is_file():
            blob = json.loads(pinfo.read_text())
        blob.setdefault("qc", {})["doublets"] = params
        pinfo.write_text(json.dumps(blob, indent=2))
    except Exception:
        pass

    clock.n_cells = n_cells
    clock.finish(
        f"called={int(is_doublet.sum())}/{n_cells} thr={thr:.4g}",
        arguments={
            "expected_doublet_rate": float(expected_doublet_rate),
            "sim_doublet_ratio": float(sim_doublet_ratio),
            "n_neighbors": kk,
            "npcs": int(rotation.shape[1]),
            "pairing": pairing,
            "sketch": sketch,
            "seed": int(seed),
        },
        outputs={
            "doublet.score": "cell_data$doublet.score",
            "doublet": "cell_data$doublet",
            "table": str(out_tsv.resolve()),
        },
        banner=[
            f"Modality: {modality} | Assay: {assay_name}",
            f"Cells: {n_cells:,} | Features: {mat_hvg.shape[0]:,} | Artificial: {n_sim:,}",
            f"Called: {int(is_doublet.sum()):,} / {n_cells:,} (rate={expected_doublet_rate}, thr={thr:.4g})",
        ],
    )
    log_cmd(obj, "run_doublets", f"n_doublets={int(is_doublet.sum())} thr={thr:.4g}")
    return reload(obj)


def i_doublets(*args, **kwargs):
    """Alias for :func:`run_doublets` (iCellR2 ``i.doublets``)."""
    return run_doublets(*args, **kwargs)


def load_doublets_threshold(obj: SodaObject) -> float | None:
    for path in (
        obj.root / "metadata" / "params.json",
        obj.root / "metadata" / "qc" / "doublets_params.json",
    ):
        if not path.is_file():
            continue
        try:
            blob = json.loads(path.read_text())
            thr = blob.get("qc", {}).get("doublets", {}).get("threshold")
            if thr is not None and np.isfinite(float(thr)):
                return float(thr)
        except Exception:
            continue
    return None
