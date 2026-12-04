"""Tip parity: doublets + cell.filter gates + gene.plot meta: + clust.ord gene.model."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import icellpy as ic


def _tiny_soda(tmp_path: Path, *, n_genes: int = 80, n_cells: int = 120, n_clust: int = 4):
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(n_genes)]
    cells = [f"c{i}" for i in range(n_cells)]
    # Two depth classes so abundance pairing / scores have signal
    base = sparse.random(n_genes, n_cells, density=0.25, random_state=0, format="csc")
    base.data = np.abs(base.data) * 5
    mat = base.tocsc().astype(np.float64)
    # Inject a few higher-depth "doublet-like" cells
    hi = rng.choice(n_cells, size=max(6, n_cells // 20), replace=False)
    mat = mat.tolil()
    for j in hi:
        mat[:, j] = mat[:, j].todense() * 3 + rng.integers(0, 3, size=n_genes)[:, None]
    mat = mat.tocsc()
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, : n_cells // 2], df.iloc[:, n_cells // 2 :]
    agg = ic.data_aggregation(
        samples=[a, b], sample_ids=["WT", "KO"], out_dir=tmp_path / "agg"
    )
    obj = ic.make_obj(agg, out_dir=tmp_path / "demo", project_name="demo", overwrite=True)
    obj = ic.qc_stats(obj)
    obj = ic.norm_data(obj, materialize=True, overwrite=True)
    obj = ic.gene_stats(obj)
    obj = ic.make_gene_model(
        obj, dispersion_limit=0.5, base_mean_rank=20, gene_num_max=40
    )
    obj = ic.run_pca(obj, npcs=10)
    obj = ic.run_umap(obj, n_neighbors=8)
    # Assign fake clusters for clust.ord / gene.plot violin paths
    cd = obj.cell_data.copy()
    cd["cluster_id"] = (np.arange(len(cd)) % n_clust) + 1
    obj.cell_data = cd
    from icellpy.object_utils import persist_cell_data

    persist_cell_data(obj)
    return ic.open_soda(obj.root)


def test_run_doublets_writes_tsv_and_calls(tmp_path: Path):
    obj = _tiny_soda(tmp_path)
    n0 = obj.n_cells
    rate = 0.1
    obj2 = ic.run_doublets(
        obj,
        expected_doublet_rate=rate,
        sim_doublet_ratio=1.0,
        n_neighbors=10,
        npcs=8,
        n_features=40,
        method="base.mean.rank",
        seed=1,
        sketch=False,
    )
    assert "doublet.score" in obj2.cell_data.columns
    assert "doublet" in obj2.cell_data.columns
    tsv = obj2.root / "metadata" / "qc" / "doublets.tsv"
    assert tsv.is_file()
    tab = pd.read_csv(tsv, sep="\t")
    assert set(tab.columns) >= {"cell_id", "doublet.score", "doublet"}
    n_call = int((obj2.cell_data["doublet"].astype(str) == "doublet").sum())
    expect = max(1, int(round(n0 * rate)))
    # ties may include a few extra, but not > 2x unless collapsed
    assert 1 <= n_call <= max(expect * 2, expect + 5)
    # alias
    df = ic.i_doublets(obj2, update_object=False, expected_doublet_rate=rate, seed=1, npcs=8, n_features=40)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == n0


def test_doublets_plot_and_tsv_merge(tmp_path: Path):
    obj = _tiny_soda(tmp_path)
    obj = ic.run_doublets(obj, expected_doublet_rate=0.1, npcs=8, n_features=40, seed=2)
    # Strip columns but keep TSV — ensure merge on open / plot
    cd = obj.cell_data.drop(columns=["doublet.score", "doublet"])
    obj.cell_data = cd
    from icellpy.object_utils import persist_cell_data

    persist_cell_data(obj)
    obj2 = ic.open_soda(obj.root)
    # open_soda merges without persist; columns should appear
    assert "doublet.score" in obj2.cell_data.columns
    assert "doublet" in obj2.cell_data.columns
    out = ic.doublets_plot(
        obj2,
        out_name=tmp_path / "dbl",
        format="png",
        max_cells=500,
    )
    assert "png" in out
    assert out["png"].is_file()


def test_cell_filter_doublet_gates(tmp_path: Path):
    obj = _tiny_soda(tmp_path)
    obj = ic.run_doublets(obj, expected_doublet_rate=0.15, npcs=8, n_features=40, seed=3)
    n0 = obj.n_cells
    n_dbl = int((obj.cell_data["doublet"].astype(str) == "doublet").sum())
    assert n_dbl >= 1
    obj_f = ic.cell_filter(obj, remove_called_doublets=True)
    assert obj_f.n_cells == n0 - n_dbl
    # score gate
    obj2 = ic.open_soda(obj.root)
    scores = pd.to_numeric(obj2.cell_data["doublet.score"], errors="coerce")
    thr = float(scores.quantile(0.5))
    obj_s = ic.cell_filter(obj2, max_doublet_score=thr)
    assert obj_s.n_cells <= n0
    assert (pd.to_numeric(obj_s.cell_data["doublet.score"], errors="coerce") <= thr + 1e-12).all()


def test_gene_plot_meta(tmp_path: Path):
    obj = _tiny_soda(tmp_path)
    obj = ic.run_doublets(obj, expected_doublet_rate=0.1, npcs=8, n_features=40, seed=4)
    p = ic.gene_plot(
        obj,
        genes=["meta:doublet.score", "meta:nGenes"],
        plot_type="umap",
        out_file=tmp_path / "meta_plot.png",
    )
    assert Path(p).is_file()
    # plain column name also works
    p2 = ic.gene_plot(
        obj,
        gene="mito.percent",
        reduction="umap",
        out_file=tmp_path / "mito_plot.png",
    )
    assert Path(p2).is_file()


def test_clust_ord_gene_model(tmp_path: Path):
    obj = _tiny_soda(tmp_path, n_clust=4)
    before = sorted(obj.cell_data["cluster_id"].astype(int).unique().tolist())
    assert before == [1, 2, 3, 4]
    obj2 = ic.clust_ord(obj, gene_model=True, how_to_order="distance")
    after = sorted(obj2.cell_data["cluster_id"].astype(int).unique().tolist())
    assert after == [1, 2, 3, 4]
    # remapped labels should be 1..K
    assert set(obj2.cell_data["cluster_id"].astype(int)) == {1, 2, 3, 4}
    # random path
    obj3 = ic.clust_ord(obj2, how_to_order="random")
    assert set(obj3.cell_data["cluster_id"].astype(int)) == {1, 2, 3, 4}
    with pytest.raises(ValueError):
        ic.clust_ord(obj3, gene_model=False)


def test_cli_handlers_registered():
    from icellpy.cli import _HANDLERS

    for name in (
        "run.doublets",
        "i.doublets",
        "doublets.plot",
        "cell.filter",
        "gene.plot",
    ):
        assert name in _HANDLERS
    assert ic.__version__ == "0.3.0"
