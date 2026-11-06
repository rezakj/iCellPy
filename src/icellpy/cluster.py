"""Clustering and cluster metadata helpers.

``iclust`` and ``run_clustering`` are the same function (classic iCellR name
vs explicit name). Prefer either; aliases ``sensitivity``/``data_type`` map
to ``k``/``reduction``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import ToolClock
from .object_utils import (
    as_obj,
    log_cmd,
    persist_cell_data,
    read_dense_h5,
    reload,
    write_json,
    write_tsv,
)
from .soda import SodaObject


def run_clustering(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    reduction: str = "pca",
    use: str = "auto",
    data_type: str | None = None,
    dims: list[int] | None = None,
    k: int = 30,
    sensitivity: int | None = None,
    method: str = "louvain",
    seed: int = 1,
    use_sketch: bool = False,
    max_cells_direct: int = 5_000_000,
    return_graph: bool = False,
    dist_method: str = "euclidean",
    verbose: bool = True,
    **kwargs,
) -> SodaObject | object:
    """Cluster cells on a SODA embedding (Louvain by default).

    ``iclust`` is an alias of this function. Classic names
    ``sensitivity`` → ``k`` and ``data_type`` → ``reduction`` are accepted.
    """
    # Absorb legacy kwargs without erroring
    if "data.type" in kwargs:
        data_type = kwargs.pop("data.type")
    if kwargs:
        # ignore unknown legacy keys quietly after known pops
        kwargs.clear()

    if data_type is not None:
        reduction = str(data_type)
    if sensitivity is not None:
        k = int(sensitivity)

    obj = as_obj(x)
    clock = ToolClock.start(obj, "run_clustering")
    from .dimred import resolve_use

    fam = "umap" if "umap" in str(reduction) else "pca"
    if str(reduction).startswith("aligned_"):
        use = str(reduction)
    src_name, aligned = resolve_use(obj, fam, use)
    reduction = src_name
    emb_path = obj.root / "reductions" / reduction / "cell_embeddings.h5"
    if not emb_path.is_file():
        raise FileNotFoundError(f"No {reduction} embeddings. Run run_pca/run_umap first.")
    emb, cells, _ = read_dense_h5(emb_path)
    n_cells = len(cells)
    clock.n_cells = n_cells
    if n_cells > int(max_cells_direct) and not use_sketch:
        raise ValueError(
            f"n_cells ({n_cells}) > max_cells_direct ({max_cells_direct}). "
            "Set use_sketch=True or raise max_cells_direct."
        )
    if dims is None:
        dims = list(range(1, min(10, emb.shape[1]) + 1))
    cols = [d - 1 for d in dims if 1 <= d <= emb.shape[1]]
    X = emb[:, cols]
    if verbose:
        print(
            f"run_clustering: {reduction} dims={dims} k={k} method={method} "
            f"n_cells={n_cells} use_sketch={use_sketch}",
            flush=True,
        )

    def _weighted_knn_edges(X: np.ndarray, k: int):
        """Match iCellR2 ``.ic2_louvain_knn``: k neighbors (no self), weight = 1/(d+1e-6)."""
        from sklearn.neighbors import NearestNeighbors

        n = X.shape[0]
        kk = int(min(max(2, k), n - 1))
        metric = "euclidean" if dist_method in (None, "euclidean") else dist_method
        nn = NearestNeighbors(n_neighbors=kk + 1, metric=metric)
        nn.fit(X)
        dists, idx = nn.kneighbors(X, return_distance=True)
        sources: list[int] = []
        targets: list[int] = []
        weights: list[float] = []
        for i in range(n):
            for d, j in zip(dists[i], idx[i]):
                j = int(j)
                if j == i:
                    continue
                sources.append(i)
                targets.append(j)
                weights.append(1.0 / (float(d) + 1e-6))
        return sources, targets, weights, kk

    if return_graph:
        import igraph as ig  # type: ignore

        sources, targets, weights, kk = _weighted_knn_edges(X, int(k))
        g = ig.Graph(
            n=len(cells),
            edges=list(zip(sources, targets)),
            directed=False,
        )
        g.es["weight"] = weights
        return g

    labels = None
    err = None

    try:
        import igraph as ig  # type: ignore

        sources, targets, weights, kk = _weighted_knn_edges(X, int(k))
        g = ig.Graph(
            n=len(cells),
            edges=list(zip(sources, targets)),
            directed=False,
        )
        g.es["weight"] = weights
        # Match iCellR2 ``graph_from_data_frame``: keep reciprocal kNN as
        # multi-edges. Collapsing with max merges rare islands (~12 DCs);
        # leaving multis (or summing) preserves them for Louvain.
        if verbose:
            print(
                f"run_clustering: weighted kNN Louvain (k={kk}, weight=1/(d+ε), multi-edge, iCellR2 parity)",
                flush=True,
            )
        if method == "leiden":
            try:
                import leidenalg  # type: ignore

                part = leidenalg.find_partition(
                    g,
                    leidenalg.RBConfigurationVertexPartition,
                    weights="weight",
                    seed=seed,
                )
                labels = np.array(part.membership)
            except Exception:
                try:
                    labels = np.array(g.community_multilevel(weights="weight", seed=seed).membership)
                except TypeError:
                    labels = np.array(g.community_multilevel(weights="weight").membership)
        else:
            try:
                labels = np.array(g.community_multilevel(weights="weight", seed=seed).membership)
            except TypeError:
                labels = np.array(g.community_multilevel(weights="weight").membership)
    except Exception as e:
        err = e
        labels = None

    if labels is None:
        # networkx + python-louvain fallback (weighted graph; no igraph required)
        try:
            import networkx as nx

            try:
                import community.community_louvain as community_louvain  # type: ignore
            except Exception:
                import community as community_louvain  # type: ignore

            sources, targets, weights, kk = _weighted_knn_edges(X, int(k))
            g = nx.Graph()
            g.add_nodes_from(range(len(cells)))
            for s, t, w in zip(sources, targets, weights):
                if g.has_edge(s, t):
                    g[s][t]["weight"] = g[s][t].get("weight", 0.0) + w
                else:
                    g.add_edge(s, t, weight=w)
            part = community_louvain.best_partition(g, weight="weight", random_state=seed)
            labels = np.array([part[i] for i in range(len(cells))], dtype=int)
            if verbose:
                print(
                    f"run_clustering: weighted Louvain via networkx/python-louvain (k={kk})",
                    flush=True,
                )
        except Exception as e2:
            err = err or e2
            from sklearn.cluster import AgglomerativeClustering

            # Prefer fewer, biologically-ish clusters (not fixed KMeans=30)
            n_clust = max(2, min(20, int(np.sqrt(len(cells) / 50))))
            if verbose:
                print(
                    f"run_clustering: Louvain unavailable ({err}); "
                    f"AgglomerativeClustering n={n_clust}",
                    flush=True,
                )
            labels = AgglomerativeClustering(n_clusters=n_clust).fit_predict(X)

    labels = np.asarray(labels, dtype=int)
    # Match R: relabel to contiguous 1..N by descending frequency (not 0-based)
    uniq, counts = np.unique(labels, return_counts=True)
    order = uniq[np.argsort(-counts)]
    remap = {int(old): i + 1 for i, old in enumerate(order)}
    labels = np.array([remap[int(l)] for l in labels], dtype=int)

    # map to cell_data
    lab_map = {c: int(l) for c, l in zip(cells, labels)}
    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    cd["cluster_space"] = "Aligned" if aligned else "PCA"
    cd["cluster_id"] = cd["cell_id"].astype(str).map(lab_map)
    cd["cluster_id"] = cd["cluster_id"].fillna(-1).astype(int)
    if "cluster_id_original" not in cd.columns:
        cd["cluster_id_original"] = cd["cluster_id"]
    obj.cell_data = cd
    persist_cell_data(obj)

    cl_dir = obj.root / "metadata" / "clustering"
    cl_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(
        pd.DataFrame({"cell_id": cd["cell_id"].astype(str), "clusters": cd["cluster_id"].astype(int)}),
        cl_dir / f"{modality}_cluster_id.tsv",
    )
    write_json(
        {
            "modality": modality,
            "reduction": reduction,
            "dims": dims,
            "method": method,
            "k": k,
            "n_clusters": int(pd.Series(labels).nunique()),
            "seed": seed,
        },
        cl_dir / "clustering.json",
    )
    clock.finish(f"k={k} n_clusters={pd.Series(labels).nunique()}")
    return reload(obj)


# Classic iCellR name — same function
iclust = run_clustering


def change_clust(
    x: SodaObject | str | Path,
    *,
    change_from: list[int] | int,
    change_to: int,
    clust_reset: bool = False,
) -> SodaObject:
    obj = as_obj(x)
    cd = obj.cell_data.copy()
    if clust_reset and "cluster_id_original" in (obj.manifest.get("misc") or {}):
        pass
    if "cluster_id" not in cd.columns:
        raise ValueError("No cluster_id; run iclust()/run_clustering() first.")
    if "cluster_id_original" not in cd.columns:
        cd["cluster_id_original"] = cd["cluster_id"]
    if clust_reset:
        cd["cluster_id"] = cd["cluster_id_original"]
    else:
        fr = change_from if isinstance(change_from, (list, tuple, set)) else [change_from]
        cd.loc[cd["cluster_id"].isin(fr), "cluster_id"] = int(change_to)
    obj.cell_data = cd
    persist_cell_data(obj)
    log_cmd(obj, "change_clust")
    return reload(obj)


def clust_rm(x: SodaObject | str | Path, *, clust: list[int] | int) -> SodaObject:
    obj = as_obj(x)
    cd = obj.cell_data.copy()
    drop = clust if isinstance(clust, (list, tuple, set)) else [clust]
    obj.cell_data = cd[~cd["cluster_id"].isin(drop)].copy()
    persist_cell_data(obj)
    log_cmd(obj, "clust_rm", f"removed={drop}")
    return reload(obj)


def gate_to_clust(
    x: SodaObject | str | Path,
    *,
    cell_ids: list[str],
    cluster_id: int,
) -> SodaObject:
    obj = as_obj(x)
    cd = obj.cell_data.copy()
    if "cluster_id" not in cd.columns:
        cd["cluster_id"] = 0
    keep = set(map(str, cell_ids))
    cd.loc[cd["cell_id"].astype(str).isin(keep), "cluster_id"] = int(cluster_id)
    obj.cell_data = cd
    persist_cell_data(obj)
    log_cmd(obj, "gate_to_clust", f"n={len(keep)} -> {cluster_id}")
    return reload(obj)


def clust_ord(x: SodaObject | str | Path, *, new_order: list[int]) -> SodaObject:
    obj = as_obj(x)
    cd = obj.cell_data.copy()
    mapping = {old: i for i, old in enumerate(new_order)}
    cd["cluster_id"] = cd["cluster_id"].map(lambda v: mapping.get(int(v), int(v)))
    obj.cell_data = cd
    persist_cell_data(obj)
    return reload(obj)
