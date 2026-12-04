"""Tip parity: hto.anno / hto.demux / iba CCCA."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import icellpy as ic
from icellpy.hto import hto_anno_core


def test_hto_anno_core_math():
    # HTOs × cells
    mat = pd.DataFrame(
        {
            "c1": [90, 5, 5],
            "c2": [10, 10, 10],
            "c3": [0, 0, 0],
            "c4": [40, 40, 20],
        },
        index=["HTO_A", "HTO_B", "HTO_C"],
    )
    anno = hto_anno_core(mat, cov_thr=10, assignment_thr=80)
    assert anno.loc["c1", "assignment.annotation"] == "HTO_A"
    assert anno.loc["c1", "percent.match"] == 90.0
    assert anno.loc["c1", "assignment.threshold"] == "good.assignment"
    # zero coverage → first HTO, percent 0
    assert anno.loc["c3", "assignment.annotation"] == "HTO_A"
    assert anno.loc["c3", "percent.match"] == 0.0
    # tie 40/40 → first column wins
    assert anno.loc["c4", "assignment.annotation"] == "HTO_A"


def test_hto_anno_demux_soda(tmp_path: Path):
    rng = np.random.default_rng(0)
    n_genes, n_cells = 40, 80
    genes = [f"g{i}" for i in range(n_genes)] + ["HTO_A", "HTO_B"]
    cells = [f"c{i}" for i in range(n_cells)]
    mat = sparse.random(n_genes, n_cells, density=0.2, random_state=0, format="csc")
    mat.data = np.abs(mat.data) * 4
    # Append HTO rows: half A-dominant, half B-dominant
    hto = np.zeros((2, n_cells), dtype=float)
    hto[0, :40] = 100
    hto[1, :40] = 5
    hto[0, 40:] = 5
    hto[1, 40:] = 100
    full = sparse.vstack([mat, sparse.csc_matrix(hto)]).tocsc()
    df = pd.DataFrame(full.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, :40], df.iloc[:, 40:]
    agg = ic.data_aggregation(samples=[a, b], sample_ids=["WT", "KO"], out_dir=tmp_path / "agg")
    obj = ic.make_obj(agg, out_dir=tmp_path / "hto", project_name="hto", overwrite=True)
    obj = ic.qc_stats(obj)
    obj = ic.hto_anno(
        obj,
        hto_features=["HTO_A", "HTO_B"],
        feature_type=None,
        assignment_thr=80,
        plot=False,
    )
    assert "hto_assignment" in obj.cell_data.columns
    assert (obj.root / "metadata" / "hto" / "hto_anno.tsv").is_file()
    n_good = int((obj.cell_data["assignment.threshold"] == "good.assignment").sum())
    assert n_good >= 60

    obj2 = ic.hto_demux(
        obj,
        min_percent=70,
        write=True,
        out_format="10x_dir",
        subset_cells=False,
    )
    assert "hto_pass" in obj2.cell_data.columns
    splits = list((obj2.root / "hto_split").glob("RNAs_*"))
    assert len(splits) >= 2
    # strict > filter: percent.match == 70 would drop; our cells are ~95%
    assert int(obj2.cell_data["hto_pass"].sum()) >= 60


def test_iba_ccca(tmp_path: Path):
    rng = np.random.default_rng(1)
    n_genes, n_cells = 50, 100
    genes = [f"g{i}" for i in range(n_genes)]
    cells = [f"c{i}" for i in range(n_cells)]
    mat = sparse.random(n_genes, n_cells, density=0.25, random_state=1, format="csc")
    mat.data = np.abs(mat.data) * 5
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, :50], df.iloc[:, 50:]
    agg = ic.data_aggregation(samples=[a, b], sample_ids=["WT", "KO"], out_dir=tmp_path / "agg")
    obj = ic.make_obj(agg, out_dir=tmp_path / "iba", project_name="iba", overwrite=True)
    obj = ic.qc_stats(obj)
    obj = ic.norm_data(obj, materialize=True, overwrite=True)
    obj = ic.gene_stats(obj)
    obj = ic.make_gene_model(obj, dispersion_limit=0.5, base_mean_rank=15, gene_num_max=25)
    obj = ic.run_pca(obj, npcs=8)
    pca_before = (obj.root / "reductions" / "pca" / "cell_embeddings.h5").read_bytes()

    obj2 = ic.iba(obj, ba_method="CCCA", k=5, dims=8)
    assert (obj2.root / "reductions" / "aligned_pca" / "cell_embeddings.h5").is_file()
    assert (obj2.root / "modalities" / "rna" / "assays" / "iba_ccca" / "assay_source.h5").is_file()
    # original pca restored
    pca_after = (obj2.root / "reductions" / "pca" / "cell_embeddings.h5").read_bytes()
    assert pca_before == pca_after
    # CPCA still works
    obj3 = ic.iba(obj2, ba_method="CPCA", k=5, dims=8)
    assert (obj3.root / "reductions" / "aligned_pca" / "reduction.json").is_file()


def test_version_and_cli():
    from icellpy.cli import _HANDLERS

    assert ic.__version__ == "0.3.2"
    for name in ("hto.anno", "hto.demux", "iba"):
        assert name in _HANDLERS
