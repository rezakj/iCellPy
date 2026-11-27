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

    # Lazy SF must align to SODA sample prefix (not external H5 stem)
    from icellpy.object_utils import load_assay_matrix, resolve_assay_sample_id

    assert resolve_assay_sample_id(obj, "rna", src, "counts") == "brain"
    mat, feats, cells = load_assay_matrix(obj, "rna", "data", use_cell_data=True)
    assert mat.shape[1] == obj.n_cells
    assert all(c.startswith("brain_") for c in cells)
    assert set(cells) <= set(obj.cell_data["cell_id"].astype(str))


def test_lazy_sf_aligns_tenx_dash_barcodes(tmp_path: Path, monkeypatch):
    """10x H5 keeps ``-1`` barcodes; cell_data/SF use ``.1`` — load + clust_avg must align."""
    from icellpy.io_h5 import write_tenx_hdf5
    from icellpy.object_utils import load_assay_matrix
    from icellpy.types import clean_name

    monkeypatch.chdir(tmp_path)
    mat = sparse.csc_matrix(
        np.array(
            [[5, 0, 2, 1, 0], [0, 4, 0, 3, 2], [6, 1, 5, 0, 4]],
            dtype=np.float32,
        )
    )
    # Raw 10x-style barcodes (dash gem suffix) left as-is on disk
    raw_bcs = [
        "AAACCTGAGATAGGAG-1",
        "AAACCTGAGCGGCTTC-1",
        "AAACCTGAGGAATCGC-1",
        "AAACCTGAGGACACCA-1",
        "AAACCTGAGGCCCGTT-1",
    ]
    src = tmp_path / "filtered_feature_bc_matrix.h5"
    write_tenx_hdf5(
        mat,
        src,
        feature_ids=["g1", "g2", "g3"],
        cell_ids=raw_bcs,
        overwrite=True,
    )
    sample = ic.load10x(src, sample_id="e18_brain", output="virtual", overwrite=True)
    obj = ic.make_obj(
        sample,
        out_dir=tmp_path / "e18_brain",
        project_name="e18",
        copy_raw=False,
        overwrite=True,
    )
    # Drop one cell so SF/cell_data are a strict subset of the H5 (atlas filter case)
    drop = f"{clean_name('e18_brain')}_{clean_name(raw_bcs[-1])}"
    keep_ids = [c for c in obj.cell_data["cell_id"].astype(str) if c != drop]
    obj.cell_data = obj.cell_data.loc[obj.cell_data["cell_id"].astype(str).isin(keep_ids)].copy()
    from icellpy.object_utils import persist_cell_data

    persist_cell_data(obj)
    obj = ic.norm_data(obj, materialize=False, overwrite=True)
    from icellpy.lazy_norm import subset_size_factors_to_cells

    subset_size_factors_to_cells(obj, "rna", keep_ids)

    mat2, _feats, cells = load_assay_matrix(obj, "rna", "data", use_cell_data=True)
    assert mat2.shape[1] == len(keep_ids)
    assert set(cells) == set(keep_ids)
    assert all(".1" in c or c.endswith(".1") or "-" not in c.rsplit("_", 1)[-1] for c in cells)

    obj.cell_data["cluster_id"] = ["0", "1", "0", "1"]
    persist_cell_data(obj)
    obj = ic.clust_avg_exp(obj, conds_to_avg=None)
    avg = obj.root / "metadata" / "rna_clust_avg_exp.tsv"
    assert avg.is_file()
    tab = pd.read_csv(avg, sep="\t")
    assert "0" in tab.columns and "1" in tab.columns


def test_knetl_fnn_skips_full_dist(tmp_path: Path):
    """Large-n KNetL must use FNN (no n×n cdist)."""
    import json

    from icellpy.dimred import _knetl_neighbors
    from scipy.spatial.distance import cdist as real_cdist

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5))
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("full cdist must not run for neighbor_method=fnn")

    import icellpy.dimred as dimred

    dimred.cdist = boom  # type: ignore[attr-defined]
    try:
        # Patch where full path imports cdist
        import scipy.spatial.distance as ssd

        orig = ssd.cdist
        ssd.cdist = boom  # type: ignore[assignment]
        try:
            frm, to, w, method, _idx, _dist = _knetl_neighbors(
                X, zoom=8, neighbor_method="fnn"
            )
        finally:
            ssd.cdist = orig  # type: ignore[assignment]
    finally:
        if hasattr(dimred, "cdist"):
            delattr(dimred, "cdist")

    assert method == "fnn_chunked"
    assert frm.size == 80 * 7
    assert to.size == frm.size
    assert np.isfinite(w).all()

    # Small-n auto still uses full dist (classic quirk path)
    frm2, to2, w2, method2, _i2, _d2 = _knetl_neighbors(
        X[:30], zoom=5, neighbor_method="full"
    )
    D = real_cdist(X[:30], X[:30])
    assert method2 == "full_dist"
    assert frm2.size == 30 * 4
    assert D.shape == (30, 30)

    # End-to-end write with FNN
    genes = [f"g{i}" for i in range(20)]
    cells = [f"c{i}" for i in range(40)]
    mat = sparse.random(20, 40, density=0.3, random_state=0, format="csc")
    mat.data = np.abs(mat.data) * 4
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, :20], df.iloc[:, 20:]
    agg = ic.data_aggregation(
        samples=[a, b], sample_ids=["S1", "S2"], out_dir=tmp_path / "agg"
    )
    obj = ic.make_obj(agg, out_dir=tmp_path / "knetl", overwrite=True)
    obj = ic.norm_data(obj, overwrite=True)
    obj = ic.gene_stats(obj)
    obj = ic.make_gene_model(obj, gene_num_max=12, dispersion_limit=2.0, base_mean_rank=50)
    obj = ic.run_pca(obj, npcs=6, pca_method="cov")
    obj = ic.run_knetl(
        obj,
        zoom=8,
        dims=list(range(1, 5)),
        do_redux=False,
        neighbor_method="fnn",
    )
    meta = json.loads(
        (obj.root / "reductions" / "knetl" / "reduction.json").read_text()
    )
    assert meta.get("neighbor_method") == "fnn_chunked"
    assert (obj.root / "reductions" / "knetl" / "cell_embeddings.h5").is_file()


def test_pca_cov_backend(tmp_path: Path):
    """Gene-model PCA should record pca.method=cov (streamed covariance)."""
    import json

    genes = [f"g{i}" for i in range(30)]
    cells = [f"c{i}" for i in range(60)]
    mat = sparse.random(30, 60, density=0.25, random_state=2, format="csc")
    mat.data = np.abs(mat.data) * 5
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, :30], df.iloc[:, 30:]
    agg = ic.data_aggregation(samples=[a, b], sample_ids=["A", "B"], out_dir=tmp_path / "agg")
    obj = ic.make_obj(agg, out_dir=tmp_path / "pca", overwrite=True)
    obj = ic.norm_data(obj, materialize=False, overwrite=True)
    obj = ic.gene_stats(obj)
    obj = ic.make_gene_model(obj, gene_num_max=10, dispersion_limit=2.0, base_mean_rank=40)
    obj = ic.run_pca(obj, npcs=5)
    meta = json.loads((obj.root / "reductions" / "pca" / "reduction.json").read_text())
    assert meta.get("pca.method") == "cov"
    assert meta.get("n_cells") == 60
    from icellpy.object_utils import read_dense_h5

    emb, cells_out, _ = read_dense_h5(
        obj.root / "reductions" / "pca" / "cell_embeddings.h5"
    )
    assert emb.shape == (60, 5)
    assert np.isfinite(emb).all()
