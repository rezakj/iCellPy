# iCellPy

Python companion to **iCellR2**. Same **SODA** layout (HDF5 assays/embeddings, TSV tables, JSON meta). Part of a pipeline can run in R and part in Python on one archive.

```bash
cd /Users/khodaa01/Downloads/Git/iCellR2/iCellPy
python3 -m pip install -e ".[umap]" --user
```

```python
import icellpy as ic
obj = ic.open_soda("project.soda")
obj = ic.qc_stats(obj)
obj = ic.cell_filter(obj, max_mito=0.1, min_genes=200)
obj = ic.norm_data(obj, materialize=False)  # size factors only; or True for full data.h5
obj = ic.gene_stats(obj)
obj = ic.make_gene_model(obj)
obj = ic.run_pca(obj)  # caches HVG sparse under cache/<modality>/
obj = ic.run_umap(obj)
obj = ic.iclust(obj)  # same as run_clustering(...)
obj = ic.find_markers(obj)
ic.cluster_plot(obj)
```

SODA allows `.json` / `.h5` / `.parquet` / `.tsv` / `.txt` / `.log` / `.info` (no `.rds`).

Demo: `python3 ../icellpy_demo/test.py`
