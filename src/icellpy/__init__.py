"""iCellPy — single-cell analysis with SODA archives (iCellR2 companion)."""

from .aggregation import data_aggregation
from .cluster import (
    change_clust,
    clust_ord,
    clust_rm,
    gate_to_clust,
    iclust,
    run_clustering,
)
from .cycle import cc
from .dimred import iba, run_cgpca, run_cgumap, run_knetl, run_pca, run_pseudotime, run_tsne, run_umap
from .spatial import (
    add_10x_image,
    add_visium,
    add_xenium,
    capture_image_10x,
    spatial_genes,
    spatial_graph,
    spatial_plot,
    spatial_transcripts,
)
from .doublets import i_doublets, run_doublets
from .extra import (
    Rphenograph,
    add_adt,
    adt_rna_merge,
    cell_cycle,
    hto_anno,
    hto_demux,
    norm_adt,
    run_impute,
    run_sketch,
)
from .atac import add_atac, add_multiome, atac_rna_merge, gene_activity, norm_atac
from .peaks import merge_peaks
from .vdj import add_vdj, clono_plot, prep_vdj, vdj_stats
from .features import data_scale, gene_stats, make_gene_model
from .load10x import load10x
from .make_obj import make_obj
from .markers import clust_avg_exp, find_markers, i_score, run_diff_exp, top_markers
from .norm_data import norm_data
from .plots import (
    arrange_cluster_plots,
    benchmark_plot,
    bubble_gg_plot,
    cluster_plot,
    clust_cond_info,
    clust_stats_plot,
    doublets_plot,
    gene_plot,
    gg_cor,
    heatmap_gg_plot,
    opt_pcs_plot,
    pseudotime_arrows,
    stats_plot,
    qc_dashboard,
    volcano_ma_plot,
)
from .qc import cell_filter, down_sample, qc_stats
from .soda import SodaObject, open_soda
from .soda_utils import install_cli, refresh_soda, validate_soda

__version__ = "0.3.0"

__all__ = [
    # core
    "open_soda",
    "validate_soda",
    "refresh_soda",
    "install_cli",
    "SodaObject",
    "load10x",
    "data_aggregation",
    "make_obj",
    "norm_data",
    # qc / filter
    "qc_stats",
    "cell_filter",
    "down_sample",
    "run_doublets",
    "i_doublets",
    "doublets_plot",
    # features
    "gene_stats",
    "make_gene_model",
    "data_scale",
    # dimred
    "run_pca",
    "iba",
    "run_umap",
    "run_tsne",
    "cc",
    "capture_image_10x",
    "add_10x_image",
    "add_visium",
    "add_xenium",
    "spatial_plot",
    "spatial_graph",
    "spatial_genes",
    "spatial_transcripts",
    "run_knetl",
    "run_pseudotime",
    "run_cgpca",
    "run_cgumap",
    # cluster
    "run_clustering",
    "change_clust",
    "clust_rm",
    "gate_to_clust",
    "clust_ord",
    "iclust",
    "Rphenograph",
    # markers / DE
    "find_markers",
    "i_score",
    "top_markers",
    "run_diff_exp",
    "clust_avg_exp",
    # plots
    "cluster_plot",
    "arrange_cluster_plots",
    "gene_plot",
    "stats_plot",
    "qc_dashboard",
    "opt_pcs_plot",
    "volcano_ma_plot",
    "heatmap_gg_plot",
    "bubble_gg_plot",
    "gg_cor",
    "clust_cond_info",
    "clust_stats_plot",
    "pseudotime_arrows",
    "benchmark_plot",
    # extras
    "run_sketch",
    "run_impute",
    "add_adt",
    "norm_adt",
    "adt_rna_merge",
    "prep_vdj",
    "add_vdj",
    "vdj_stats",
    "clono_plot",
    "merge_peaks",
    "add_atac",
    "norm_atac",
    "gene_activity",
    "add_multiome",
    "atac_rna_merge",
    "cell_cycle",
    "hto_anno",
    "hto_demux",
    "__version__",
]
