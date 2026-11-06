"""Import surface smoke test."""

import icellpy as ic


def test_public_api_imports():
    for name in ic.__all__:
        assert hasattr(ic, name), name


def test_pipeline_short(tmp_path):
    import numpy as np
    import pandas as pd
    from scipy import sparse

    genes = [f"g{i}" for i in range(40)]
    cells = [f"c{i}" for i in range(80)]
    mat = sparse.random(40, 80, density=0.15, random_state=0, format="csc")
    mat.data = np.abs(mat.data) * 8
    df = pd.DataFrame(mat.toarray(), index=genes, columns=cells)
    a, b = df.iloc[:, :40], df.iloc[:, 40:]
    agg = ic.data_aggregation(samples=[a, b], sample_ids=["WT", "KO"], out_dir=tmp_path / "agg")
    obj = ic.make_obj(agg, out_dir=tmp_path / "demo", overwrite=True)
    obj = ic.qc_stats(obj)
    obj = ic.cell_filter(obj, min_genes=1)
    obj = ic.norm_data(obj, materialize=False)
    obj = ic.gene_stats(obj)
    obj = ic.make_gene_model(obj, dispersion_limit=1.5, base_mean_rank=500, gene_num_max=20)
    obj = ic.run_pca(obj, npcs=10)
    assert not (obj.root / "cache" / "rna" / "pca_hvg_sparse.h5").is_file()
    assert (obj.root / "reductions" / "pca" / "cell_embeddings.h5").is_file()
    obj = ic.run_umap(obj, min_dist=0.01)
    obj = ic.run_clustering(obj, k=10)
    obj = ic.find_markers(obj)
    assert obj.n_cells > 0
    assert (obj.root / "reductions" / "umap" / "cell_embeddings.h5").is_file()
    assert (obj.root / "reductions" / "umap" / "reduction.json").is_file()
    assert (obj.root / "metadata" / "markers" / "rna_markers.tsv").is_file()
