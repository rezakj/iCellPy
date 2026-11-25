"""End-to-end: dataframe split → aggregate → make_obj → norm_data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import icellpy as ic


def test_pipeline_dataframe_split(tmp_path: Path):
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(50)]
    cells = [f"c{i}" for i in range(200)]
    mat = sparse.random(50, 200, density=0.1, random_state=0, format="csc")
    mat.data = np.abs(mat.data) * 10
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)

    wt = df.iloc[:, :50]
    ko = df.iloc[:, 50:100]
    ctrl = df.iloc[:, 100:150]
    kd = df.iloc[:, 150:200]

    agg = ic.data_aggregation(
        samples=[wt, ko, ctrl, kd],
        sample_ids=["WT", "KO", "Ctrl", "KD"],
        out_dir=tmp_path / "agg",
    )
    assert len(agg.sample_ids) == 4
    assert len(agg.feature_universe) == 50

    obj = ic.make_obj(
        agg,
        out_dir=tmp_path / "demo",
        project_name="demo",
        overwrite=True,
    )
    assert obj.n_cells == 200
    assert (obj.root / "soda.json").is_file()
    assert (obj.root / "metadata" / "cell_data.tsv").is_file()

    obj2 = ic.norm_data(obj, norm_method="global.glsf", overwrite=True)
    data_h5 = obj2.root / "modalities" / "rna" / "assays" / "data" / "assay_source.h5"
    assert data_h5.is_file()
    assert (obj2.root / "modalities" / "rna" / "assays" / "data" / "size_factors.tsv").is_file()
    assert (obj2.root / "architecture.txt").is_file()

    obj3 = ic.open_soda(obj2.root)
    assert obj3.n_cells == 200


def test_lazy_norm_pca(tmp_path: Path):
    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(40)]
    cells = [f"c{i}" for i in range(100)]
    mat = sparse.random(40, 100, density=0.2, random_state=1, format="csc")
    mat.data = np.abs(mat.data) * 5
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, :50], df.iloc[:, 50:]
    agg = ic.data_aggregation(samples=[a, b], sample_ids=["WT", "KO"], out_dir=tmp_path / "agg")
    obj = ic.make_obj(agg, out_dir=tmp_path / "lazy", overwrite=True)
    obj = ic.norm_data(obj, materialize=False, overwrite=True)
    data_dir = obj.root / "modalities" / "rna" / "assays" / "data"
    assert (data_dir / "size_factors.tsv").is_file()
    assert not (data_dir / "assay_source.h5").is_file()
    man = (obj.root / "soda.json").read_text()
    assert "lazy_norm" in man
    obj = ic.gene_stats(obj)
    obj = ic.make_gene_model(obj, dispersion_limit=1.5, base_mean_rank=100, gene_num_max=15)
    obj = ic.run_pca(obj, npcs=8)
    assert not (obj.root / "cache" / "rna" / "pca_hvg_sparse.h5").is_file()
    assert (obj.root / "reductions" / "pca" / "cell_embeddings.h5").is_file()
    # reopen preserves lazy assay
    obj2 = ic.open_soda(obj.root)
    info = (obj2.modalities.get("rna") or {}).get("assays", {}).get("data") or {}
    assert info.get("aggregation") == "lazy_norm" or info.get("aggregation_type") == "lazy_norm"


def test_make_obj_overwrite_sample(tmp_path: Path):
    """overwrite=True must replace an existing .soda (Sample path / tutorial re-run)."""
    import pytest
    from icellpy.types import Sample

    mat = sparse.csc_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 0, 5]], dtype=np.float32))
    sample = Sample(
        matrix=mat,
        feature_ids=["g1", "g2", "g3"],
        cell_ids=["c1", "c2", "c3"],
        sample_id="e18_20k",
        modality="rna",
    )
    out = tmp_path / "e18_20k"
    obj1 = ic.make_obj(sample, out_dir=out, project_name="e18_20k", overwrite=False)
    assert (tmp_path / "e18_20k.soda").is_dir()
    assert obj1.n_cells == 3
    with pytest.raises(FileExistsError):
        ic.make_obj(sample, out_dir=out, project_name="e18_20k", overwrite=False)
    obj2 = ic.make_obj(sample, out_dir=out, project_name="e18_20k", overwrite=True)
    assert obj2.n_cells == 3
    obj3 = ic.make_obj(sample, out_dir=out, project_name="e18_20k", overwrite=True)
    assert obj3.n_cells == 3
    assert (tmp_path / "e18_20k.soda" / "soda.json").is_file()


def test_tenx_pointer_copy_raw_false(tmp_path: Path, monkeypatch):
    """load10x virtual + make_obj(copy_raw=False) must not copy the H5."""
    from icellpy.io_h5 import write_tenx_hdf5

    monkeypatch.chdir(tmp_path)
    mat = sparse.csc_matrix(
        np.array([[1, 0, 2, 0], [0, 3, 0, 1], [4, 0, 5, 2]], dtype=np.float32)
    )
    src = tmp_path / "raw_tenx.h5"
    write_tenx_hdf5(
        mat,
        src,
        feature_ids=["g1", "g2", "g3"],
        cell_ids=["c1", "c2", "c3", "c4"],
        overwrite=True,
    )
    sample = ic.load10x(src, sample_id="brain", output="virtual", overwrite=True)
    assert sample.handle is not None
    assert sample.handle.backend == "tenx_h5"
    assert Path(sample.handle.path).resolve() == src.resolve()
    assert sample.n_cells == 4

    obj = ic.make_obj(
        sample,
        out_dir=tmp_path / "brain",
        project_name="brain",
        copy_raw=False,
        overwrite=True,
    )
    soda = tmp_path / "brain.soda"
    ptr = soda / "modalities" / "rna" / "assays" / "counts" / "brain" / "tenx_pointer.json"
    local_h5 = soda / "modalities" / "rna" / "assays" / "counts" / "brain" / "brain.h5"
    assert ptr.is_file()
    assert not local_h5.exists()
    assert obj.n_cells == 4

    obj = ic.qc_stats(obj, chunk_size=2)
    assert "UMIs" in obj.cell_data.columns
    assert obj.cell_data["UMIs"].notna().all()
    obj = ic.cell_filter(obj, min_genes=1, min_umis=1)
    obj = ic.norm_data(obj, materialize=False, overwrite=True)
    assert (soda / "modalities" / "rna" / "assays" / "data" / "size_factors.tsv").is_file()
    assert not (soda / "modalities" / "rna" / "assays" / "data" / "assay_source.h5").is_file()
