# iCellPy

Python companion to **iCellR** 2.0.33. Same **SODA** layout (HDF5 assays/embeddings, TSV tables, JSON meta). Part of a pipeline can run in R and part in Python on one archive.

## Links

- PyPI: https://pypi.org/project/icellpy/
- Docs / dashboard: https://rezakj.github.io/iCellR2/
- Source: https://github.com/rezakj/iCellPy

## Install

```bash
pip install icellpy
# or from GitHub tip:
pip install git+https://github.com/rezakj/iCellPy.git
```

## Quick start

```python
import icellpy as ic
obj = ic.open_soda("project.soda")
obj = ic.qc_stats(obj)
obj = ic.run_doublets(obj)          # artificial-pair doublet scores
obj = ic.doublets_plot(obj, format="png")
obj = ic.cell_filter(obj, max_mito=0.1, min_genes=200, remove_called_doublets=True)
obj = ic.norm_data(obj, materialize=False)  # size factors only; or True for full data.h5
obj = ic.gene_stats(obj)
obj = ic.make_gene_model(obj)
obj = ic.run_pca(obj)
obj = ic.run_umap(obj)
obj = ic.iclust(obj)  # same as run_clustering(...)
obj = ic.clust_ord(obj)  # order clusters on gene.model HVGs
obj = ic.find_markers(obj)
ic.gene_plot(obj, genes=["meta:doublet.score"], plot_type="umap")
ic.cluster_plot(obj)
```

SODA allows `.json` / `.h5` / `.parquet` / `.tsv` / `.txt` / `.log` / `.info` (no `.rds`).

CLI mirrors iCellR dotted command names (`icellpy run.doublets -soda PATH`, `icellpy gene.plot -gene meta:nGenes`, …).
