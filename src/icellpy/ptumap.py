"""ptumap: UMAP dims + Pseudotime → second UMAP (cgumap-style)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import ToolClock
from .object_utils import (
    as_obj,
    read_dense_h5,
    reload,
    update_manifest_reduction,
    write_dense_h5,
    write_json,
    write_tsv,
)
from .soda import SodaObject


def run_ptumap(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    umap_dims: list[int] | None = None,
    scale: bool = True,
    pt_weight: float = 1.0,
    n_neighbors: int = 15,
    n_components: int = 2,
    min_dist: float = 0.01,
    seed: int = 1,
) -> SodaObject:
    """Pseudotime-guided UMAP (like cgumap, but Pseudotime instead of cluster).

    Builds ``[UMAP1, UMAP2, Pseudotime]`` (optionally z-scored), writes
    ``reductions/ptumap/guided_input.tsv``, then runs UMAP on that matrix.
    """
    obj = as_obj(x)
    clock = ToolClock.start(obj, "run_ptumap")
    if umap_dims is None:
        umap_dims = [1, 2]
    umap_path = obj.root / "reductions" / "umap" / "cell_embeddings.h5"
    if not umap_path.is_file():
        raise FileNotFoundError("UMAP embeddings not found. Run run_umap() first.")
    if "Pseudotime" not in obj.cell_data.columns:
        raise ValueError("No Pseudotime in cell_data. Run run_pseudotime() first.")

    um, cells, _ = read_dense_h5(umap_path)
    cells = [str(c) for c in cells]
    cd = obj.cell_data.set_index("cell_id", drop=False)
    cd.index = cd.index.astype(str)
    common = [c for c in cells if c in cd.index]
    if len(common) < 10:
        raise ValueError("Fewer than 10 shared cell ids")
    idx = [cells.index(c) for c in common]
    cols = [d - 1 for d in umap_dims if 1 <= d <= um.shape[1]]
    X = um[idx][:, cols].astype(float)
    pt = cd.loc[common, "Pseudotime"].to_numpy(dtype=float)
    if scale:
        def _z(a: np.ndarray) -> np.ndarray:
            mu = a.mean(axis=0)
            sd = a.std(axis=0)
            sd = np.where(sd == 0, 1.0, sd)
            return (a - mu) / sd

        X = _z(X)
        pt = _z(pt.reshape(-1, 1)).ravel()
    X_all = np.column_stack([X, pt * float(pt_weight)])

    red_dir = obj.root / "reductions" / "ptumap"
    red_dir.mkdir(parents=True, exist_ok=True)
    guided = pd.DataFrame(X_all, index=common)
    guided.insert(0, "cell_id", common)
    guided_path = red_dir / "guided_input.tsv"
    write_tsv(guided, guided_path)

    try:
        import umap

        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=min_dist,
            init="random",
            random_state=seed,
        )
        emb = reducer.fit_transform(X_all)
    except Exception:
        from sklearn.manifold import TSNE

        emb = TSNE(
            n_components=n_components,
            random_state=seed,
            perplexity=min(30, max(5, len(common) // 4)),
        ).fit_transform(X_all)

    emb_path = red_dir / "cell_embeddings.h5"
    meta_path = red_dir / "reduction.json"
    colnames = [f"V{i}" for i in range(1, n_components + 1)]
    write_dense_h5(np.asarray(emb, dtype=float), emb_path, row_ids=common, col_ids=colnames)
    write_json(
        {
            "name": "ptumap",
            "method": "umap",
            "input": "umap+pseudotime",
            "umap_dims": umap_dims,
            "scale": scale,
            "pt_weight": pt_weight,
            "n_components": n_components,
            "n_neighbors": n_neighbors,
            "paths": {"embeddings": str(emb_path), "guided_input": str(guided_path)},
        },
        meta_path,
    )
    update_manifest_reduction(obj, modality, "ptumap", emb_path, meta_path)
    clock.finish(
        f"n={len(common)}",
        outputs={"Embeddings": str(emb_path.resolve()), "Guided input": str(guided_path)},
    )
    return reload(obj)
