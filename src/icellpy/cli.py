"""iCellPy command-line interface (samtools / iCellR2 style).

Usage::

    icellpy <command> [options]
    python -m icellpy <command> [options]

Examples::

    icellpy version
    icellpy open -soda PBMC.soda
    icellpy qc.stats -soda PBMC.soda
    icellpy run.umap -soda PBMC.soda -dims 1:10
    icellpy cluster.plot -soda PBMC.soda -plot.type umap -out umap.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from . import __version__


# ---------------------------------------------------------------------------
# Flag parsing (match iCellR2: -soda PATH, -h, --key=val)
# ---------------------------------------------------------------------------

def _parse(args: list[str], defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = dict(defaults or {})
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-h", "--help", "help"):
            out["__help__"] = True
            i += 1
            continue
        if a.startswith("--") and "=" in a:
            key, val = a[2:].split("=", 1)
            out[key] = val
            i += 1
            continue
        if a.startswith("-") and len(a) > 1:
            key = a.lstrip("-")
            if i + 1 >= len(args) or str(args[i + 1]).startswith("-"):
                out[key] = True
                i += 1
            else:
                out[key] = args[i + 1]
                i += 2
            continue
        raise SystemExit(f"Unexpected argument: {a}")
    return out


def _flag(opts: dict[str, Any], name: str, default: Any = None) -> Any:
    return opts[name] if name in opts and opts[name] is not None else default


def _flag1(opts: dict[str, Any], name: str, default: Any = None) -> Any:
    v = _flag(opts, name, default)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        return v[0]
    return v


def _as_bool(x: Any, default: bool = False) -> bool:
    if x is None:
        return default
    if isinstance(x, bool):
        return x
    s = str(x).lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    return default


def _as_int(x: Any, default: int | None = None) -> int | None:
    if x is None:
        return default
    return int(x)


def _as_float(x: Any, default: float | None = None) -> float | None:
    if x is None:
        return default
    return float(x)


def _parse_dims(x: Any, default: Any = None) -> Any:
    if x is None:
        return default
    s = str(x)
    if ":" in s:
        a, b = s.split(":", 1)
        return list(range(int(a), int(b) + 1))
    if "," in s:
        return [int(p) for p in s.split(",") if p.strip()]
    return int(s)


def _require_soda(opts: dict[str, Any]) -> str:
    soda = _flag1(opts, "soda", _flag1(opts, "path", None))
    if not soda:
        raise SystemExit("missing required -soda PATH")
    return str(soda)


def _want_help(opts: dict[str, Any]) -> bool:
    return bool(opts.get("__help__"))


# ---------------------------------------------------------------------------
# Top-level help (samtools / iCellR2 look)
# ---------------------------------------------------------------------------

def _top_help() -> None:
    # Layout mirrors iCellR2's samtools-style top help as closely as possible.
    print(
        f"""
Program: icellpy (large-scale single-cell analysis  |  SODA archive)
Version: {__version__}

Usage:   icellpy <command> [options]

Command:
  Import / project
         load10x           load 10x Genomics counts (dir or .h5)
         data.aggregation  combine samples into a virtual aggregation
         make.obj          create handle-only project + SODA folder

  QC / normalize / features
         qc.stats          QC metrics into SODA cell metadata
         run.doublets      artificial-pair doublet scores (i.doublets alias)
         doublets.plot     2x2 doublet diagnostics
         stats.plot        QC stats plots (png/html)
         cell.filter       filter cells by mito / genes / UMIs / doublets
         down.sample       downsample cells by group
         hto.anno          annotate hashtag oligos (HTO)
         hto.demux         filter + split HTO singlets
         norm.data         normalize assay
         gene.stats        gene-level stats
         make.gene.model   feature / HVG model (+ optional plot)

  Reduce / cluster / trajectory
         run.pca           PCA
         run.umap          UMAP
         run.knetl         KNetL map (kNN graph)
         run.cgumap        cluster-guided UMAP
         iclust            graph clustering
         run.impute        kNN smooth impute (streamed)
         iba               batch alignment CPCA / CCCA
         run.pseudotime    graph-DPT + soft branches

  Markers / plots
         findMarkers       marker genes (writes TSV)
         i.score           gene-set scores (streamed)
         add.adt           CITE-seq ADT counts (own modality)
         norm.adt          per-cell CLR of ADT counts
         adt.rna.merge     joint RNA+ADT PCA (multimodal/rna_adt)
         add.vdj           V(D)J contigs onto the RNA object
         vdj.stats         clonotype expansion (TCR and BCR)
         clono.plot        highlight a clonotype on the UMAP
         cc                cell cycle S / G2M / Phase (streamed)
         run.tsne          tSNE on existing PCA
         add.visium        Visium / Visium HD positions onto the RNA object
         add.xenium        Xenium centroids (microns); transcripts stay on disk
         spatial.plot      points, or a raster for Visium HD
         spatial.graph     hex, square, kNN, or micron radius
         spatial.genes     Moran's I on the spatial graph
         spatial.transcripts  one Xenium gene, streamed
         merge.peaks       one peak set shared by all samples
         add.atac          ATAC peaks, with or without RNA
         norm.atac         TF-IDF of the peak assay
         gene.activity     sum peaks into genes
         add.multiome      RNA + ATAC (rna.input and atac.input)
         atac.rna.merge    joint RNA+ATAC PCs (multimodal/rna_atac)
         top.markers       top DE genes from a markers table
         run.diff.exp      two-group differential expression
         volcano.ma.plot   volcano / MA from a DE table
         clust.avg.exp     cluster mean expression
         clust.stats.plot  mito / gene / UMI box or violin by cluster
         clust.cond.info   condition composition (pie / bar / table)
         cluster.plot      PCA / UMAP / cgUMAP / KNetL / tSNE plots
         pseudotime.arrows stream / arrow overlays
         heatmap.gg.plot   gene heatmap
         bubble.gg.plot    gene bubble plot
         gene.plot         feature scatter / violin / box / bar

  SODA utilities
         open              open a SODA folder (summary)
         validate          validate a SODA folder
         refresh           rebuild inventory / index.html / manifest
         install-cli       symlink launcher onto PATH (~/bin)
         version           print version
         help              this message

Note: The project is a SODA folder on disk, not a language-private object.
      Typical start:
        icellpy make.obj -input raw/PBMC -sample.id pbmc -out.dir PBMC
        icellpy qc.stats -soda PBMC.soda
        icellpy stats.plot -soda PBMC.soda -out plot1_QC.png

      Run `icellpy <command> -h` for command-specific options.
"""
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _cmd_version(_args: list[str]) -> int:
    print(f"icellpy {__version__}")
    return 0


def _cmd_open(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print(
            "Usage:   icellpy open -soda PATH\n\n"
            "Summarize a SODA archive (modalities, assays, reductions).\n"
        )
        return 0
    from .soda import open_soda

    obj = open_soda(_require_soda(opts))
    print(obj)
    print(f"root: {obj.root}")
    for mod, info in obj.modalities.items():
        assays = ",".join(info.get("assays", {})) or "-"
        reds = ",".join(info.get("reductions", {})) or "-"
        print(f"  [{mod}] assays={assays}  reductions={reds}")
    return 0


def _cmd_load10x(args: list[str]) -> int:
    opts = _parse(args, {"input.format": "auto", "output": "virtual", "modality": "rna"})
    if _want_help(opts):
        print(
            "Usage:   icellpy load10x -input PATH -sample.id ID [options]\n\n"
            "Options:\n"
            "  -input PATH         10x directory or .h5\n"
            "  -sample.id ID       sample / condition id\n"
            "  -input.format STR   auto|10x_h5|10x_mtx  (default auto)\n"
            "  -output STR         virtual|dataframe     (default virtual)\n"
            "  -modality STR       default rna\n"
        )
        return 0
    from .load10x import load10x

    inp = _flag1(opts, "input")
    sid = _flag1(opts, "sample.id", _flag1(opts, "sample_id"))
    if not inp or not sid:
        raise SystemExit("need -input and -sample.id")
    obj = load10x(
        inp,
        input_format=_flag1(opts, "input.format", "auto"),
        sample_id=sid,
        output=_flag1(opts, "output", "virtual"),
        modality=_flag1(opts, "modality", "rna"),
        overwrite=_as_bool(_flag(opts, "overwrite"), True),
    )
    print(obj)
    return 0


def _cmd_data_aggregation(args: list[str]) -> int:
    opts = _parse(args, {"output": "virtual", "modality": "rna"})
    if _want_help(opts):
        print(
            "Usage:   icellpy data.aggregation -samples PATH [options]\n\n"
            "Options:\n"
            "  -samples PATH       TSV with columns sample_id, path  (or comma of soda/virtual dirs)\n"
            "  -output STR         virtual (default)\n"
            "  -out.dir PATH       optional write location\n"
            "  -modality STR       default rna\n"
        )
        return 0
    from .aggregation import data_aggregation
    from .load10x import load10x

    samples_arg = _flag1(opts, "samples")
    if not samples_arg:
        raise SystemExit("need -samples TSV (sample_id\\tpath) or comma-separated 10x paths with -sample.ids")
    samples: dict[str, Any] = {}
    p = Path(str(samples_arg))
    if p.is_file() and p.suffix.lower() in (".tsv", ".txt", ".csv"):
        import pandas as pd

        sep = "\t" if p.suffix.lower() != ".csv" else ","
        tab = pd.read_csv(p, sep=sep)
        cols = {c.lower(): c for c in tab.columns}
        sid_col = cols.get("sample_id") or cols.get("sample.id") or list(tab.columns)[0]
        path_col = cols.get("path") or cols.get("input") or list(tab.columns)[1]
        for _, row in tab.iterrows():
            sid = str(row[sid_col])
            samples[sid] = load10x(
                row[path_col],
                sample_id=sid,
                output="virtual",
                overwrite=True,
                modality=_flag1(opts, "modality", "rna"),
            )
    else:
        ids = str(_flag1(opts, "sample.ids", _flag1(opts, "sample_ids", ""))).split(",")
        paths = str(samples_arg).split(",")
        if len(ids) != len(paths) or not ids[0]:
            raise SystemExit("for comma paths, also pass -sample.ids id1,id2,...")
        for sid, path in zip(ids, paths):
            samples[sid.strip()] = load10x(
                path.strip(),
                sample_id=sid.strip(),
                output="virtual",
                overwrite=True,
                modality=_flag1(opts, "modality", "rna"),
            )
    agg = data_aggregation(
        samples,
        output=_flag1(opts, "output", "virtual"),
        out_dir=_flag1(opts, "out.dir", _flag1(opts, "out_dir")),
        overwrite=_as_bool(_flag(opts, "overwrite"), True),
        modality=_flag1(opts, "modality", "rna"),
    )
    print(agg)
    return 0


def _cmd_make_obj(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "modality": "rna",
            "assay.name": "counts",
            "project_name": "iCellPy_project",
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy make.obj -input PATH -out.dir NAME [options]\n\n"
            "Options:\n"
            "  -input PATH         load10x virtual handle, matrix, or 10x path\n"
            "  -out.dir NAME       project stem (writes NAME.soda)\n"
            "  -sample.id ID       used when -input is raw 10x\n"
            "  -project_name STR   default iCellPy_project\n"
            "  -modality STR       default rna\n"
            "  -assay.name STR     default counts\n"
        )
        return 0
    from .load10x import load10x
    from .make_obj import make_obj

    out_dir = _flag1(opts, "out.dir", _flag1(opts, "out_dir"))
    if not out_dir:
        raise SystemExit("need -out.dir")
    inp = _flag1(opts, "input", _flag1(opts, "x"))
    if inp is None:
        raise SystemExit("need -input")
    # raw path → load10x first
    p = Path(str(inp))
    if p.exists() and (p.is_dir() or p.suffix.lower() in (".h5", ".hdf5")):
        sid = _flag1(opts, "sample.id", _flag1(opts, "sample_id", p.stem))
        inp = load10x(
            p,
            sample_id=sid,
            input_format=_flag1(opts, "input.format", "auto"),
            output="virtual",
            overwrite=True,
        )
    obj = make_obj(
        inp,
        out_dir=out_dir,
        project_name=_flag1(opts, "project_name", "iCellPy_project"),
        modality=_flag1(opts, "modality", "rna"),
        assay_name=_flag1(opts, "assay.name", _flag1(opts, "assay_name", "counts")),
        overwrite=_as_bool(_flag(opts, "overwrite"), True),
    )
    print(obj)
    return 0


def _cmd_qc_stats(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy qc.stats -soda PATH\n")
        return 0
    from .qc import qc_stats

    print(qc_stats(_require_soda(opts)))
    return 0


def _cmd_stats_plot(args: list[str]) -> int:
    opts = _parse(args, {"format": "html", "out.name": "plot_QC"})
    if _want_help(opts):
        print(
            "Usage:   icellpy stats.plot -soda PATH [options]\n\n"
            "Options:\n"
            "  -out.name STEM      output prefix (default plot_QC)\n"
            "  -format STR         html|png|pdf|svg or comma list\n"
        )
        return 0
    from .plots import stats_plot

    fmt = _flag1(opts, "format", "html")
    formats = [x.strip() for x in str(fmt).split(",") if x.strip()]
    out = stats_plot(
        _require_soda(opts),
        out_name=_flag1(opts, "out.name", _flag1(opts, "out_name", "plot_QC")),
        format=formats if len(formats) > 1 else formats[0],
    )
    print(out)
    return 0


def _cmd_run_doublets(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "modality": "rna",
            "assay.name": "counts",
            "expected.doublet.rate": 0.05,
            "sim.doublet.ratio": 1,
            "n.neighbors": 30,
            "npcs": 30,
            "n.features": 2000,
            "method": "auto",
            "pairing": "random",
            "scale.factor": 10000,
            "sketch": False,
            "sketch.cells": 50000,
            "seed": 1,
            "chunk.size": 200000,
            "knn.chunk": 50000,
            "update.object": True,
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy run.doublets -soda PATH [options]\n\n"
            "Options:\n"
            "  -expected.doublet.rate F  default 0.05\n"
            "  -sim.doublet.ratio F      default 1\n"
            "  -n.neighbors INT          default 30\n"
            "  -npcs INT                 default 30\n"
            "  -n.features INT           default 2000\n"
            "  -method STR               auto|gene.model|base.mean.rank|features\n"
            "  -pairing STR              random|abundance\n"
            "  -scale.factor F           default 10000\n"
            "  -sketch BOOL              default FALSE (HVG ranking only)\n"
            "  -sketch.cells INT         default 50000\n"
            "  -seed INT                 default 1\n"
            "Alias: i.doublets\n"
        )
        return 0
    from .doublets import run_doublets

    sketch_cells = _flag1(opts, "sketch.cells", 50000)
    if str(sketch_cells).strip().lower() in {"null", "none", "inf", "all"}:
        sketch_cells = None
    else:
        sketch_cells = _as_int(sketch_cells, 50000)
    print(
        run_doublets(
            _require_soda(opts),
            modality=_flag1(opts, "modality", "rna"),
            assay_name=_flag1(opts, "assay.name", "counts"),
            expected_doublet_rate=_as_float(_flag1(opts, "expected.doublet.rate", 0.05), 0.05),
            sim_doublet_ratio=_as_float(_flag1(opts, "sim.doublet.ratio", 1), 1.0),
            n_neighbors=_as_int(_flag1(opts, "n.neighbors", 30), 30),
            npcs=_as_int(_flag1(opts, "npcs", 30), 30),
            n_features=_as_int(_flag1(opts, "n.features", 2000), 2000),
            method=_flag1(opts, "method", "auto"),
            pairing=_flag1(opts, "pairing", "random"),
            scale_factor=_as_float(_flag1(opts, "scale.factor", 10000), 1e4),
            sketch=_as_bool(_flag(opts, "sketch"), False),
            sketch_cells=sketch_cells,
            chunk_size=_as_int(_flag1(opts, "chunk.size", 200000), 200000),
            knn_chunk=_as_int(_flag1(opts, "knn.chunk", 50000), 50000),
            seed=_as_int(_flag1(opts, "seed", 1), 1),
            update_object=_as_bool(_flag(opts, "update.object"), True),
        )
    )
    return 0


def _cmd_doublets_plot(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "out.name": "doublets_plot",
            "format": "png",
            "group.by": "condition_id",
            "width": 12,
            "height": 10,
            "dpi": 300,
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy doublets.plot -soda PATH [options]\n\n"
            "Options:\n"
            "  -out.name STEM      default doublets_plot\n"
            "  -format STR         png|pdf|svg|html (default png)\n"
            "  -group.by STR       default condition_id\n"
        )
        return 0
    from .plots import doublets_plot

    fmt = _flag1(opts, "format", "png")
    formats = [x.strip() for x in str(fmt).split(",") if x.strip()]
    out = doublets_plot(
        _require_soda(opts),
        out_name=_flag1(opts, "out.name", "doublets_plot"),
        format=formats if len(formats) > 1 else formats[0],
        group_by=_flag1(opts, "group.by", "condition_id"),
        width=_as_float(_flag1(opts, "width", 12), 12.0),
        height=_as_float(_flag1(opts, "height", 10), 10.0),
        dpi=_as_int(_flag1(opts, "dpi", 300), 300),
    )
    print(out)
    return 0


def _cmd_cell_filter(args: list[str]) -> int:
    opts = _parse(args, {"max.mito": 0.1, "min.genes": 200, "min.umis": 500})
    if _want_help(opts):
        print(
            "Usage:   icellpy cell.filter -soda PATH [options]\n\n"
            "Options:\n"
            "  -max.mito FLOAT     default 0.1\n"
            "  -min.genes INT      default 200\n"
            "  -min.umis INT       default 500\n"
            "  -max.doublet.score N   optional upper bound on doublet.score\n"
            "  -remove.called.doublets BOOL  drop called doublets (default FALSE)\n"
        )
        return 0
    from .qc import cell_filter

    max_dbl = _flag1(opts, "max.doublet.score", None)
    if max_dbl is not None and str(max_dbl).strip().lower() in {"null", "none", ""}:
        max_dbl = None
    elif max_dbl is not None:
        max_dbl = _as_float(max_dbl, None)
    print(
        cell_filter(
            _require_soda(opts),
            max_mito=_as_float(_flag1(opts, "max.mito", 0.1), 0.1),
            min_genes=_as_int(_flag1(opts, "min.genes", 200), 200),
            min_umis=_as_int(_flag1(opts, "min.umis", 500), 500),
            max_doublet_score=max_dbl,
            remove_called_doublets=_as_bool(_flag(opts, "remove.called.doublets"), False),
        )
    )
    return 0


def _cmd_norm_data(args: list[str]) -> int:
    opts = _parse(args, {"method": "global.glsf", "top.rank": 500})
    if _want_help(opts):
        print(
            "Usage:   icellpy norm.data -soda PATH [options]\n\n"
            "Options:\n"
            "  -method STR         default global.glsf\n"
            "  -top.rank INT       default 500\n"
        )
        return 0
    from .norm_data import norm_data

    print(
        norm_data(
            _require_soda(opts),
            norm_method=_flag1(opts, "method", "global.glsf"),
            top_rank=_as_int(_flag1(opts, "top.rank", 500), 500),
        )
    )
    return 0


def _cmd_gene_stats(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy gene.stats -soda PATH\n")
        return 0
    from .features import gene_stats

    print(gene_stats(_require_soda(opts)))
    return 0


def _cmd_make_gene_model(args: list[str]) -> int:
    opts = _parse(
        args,
        {"dispersion.limit": 1.5, "base.mean.rank": 1000, "gene.num.max": 2000},
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy make.gene.model -soda PATH [options]\n\n"
            "Options:\n"
            "  -dispersion.limit FLOAT   default 1.5\n"
            "  -base.mean.rank INT       default 1000\n"
            "  -gene.num.max INT         default 2000\n"
        )
        return 0
    from .features import make_gene_model

    print(
        make_gene_model(
            _require_soda(opts),
            dispersion_limit=_as_float(_flag1(opts, "dispersion.limit", 1.5), 1.5),
            base_mean_rank=_as_int(_flag1(opts, "base.mean.rank", 1000), 1000),
            gene_num_max=_as_int(_flag1(opts, "gene.num.max", 2000), 2000),
        )
    )
    return 0


def _cmd_run_pca(args: list[str]) -> int:
    opts = _parse(args, {"npcs": 50, "method": "gene.model"})
    if _want_help(opts):
        print(
            "Usage:   icellpy run.pca -soda PATH [options]\n\n"
            "Options:\n"
            "  -npcs INT           default 50\n"
            "  -method STR         default gene.model\n"
        )
        return 0
    from .dimred import run_pca

    print(
        run_pca(
            _require_soda(opts),
            npcs=_as_int(_flag1(opts, "npcs", 50), 50),
            method=_flag1(opts, "method", "gene.model"),
        )
    )
    return 0


def _cmd_run_umap(args: list[str]) -> int:
    opts = _parse(args, {"dims": "1:10", "use": "auto"})
    if _want_help(opts):
        print(
            "Usage:   icellpy run.umap -soda PATH [options]\n\n"
            "Options:\n"
            "  -dims STR           1:10 or 1,2,3 (default 1:10)\n"
            "  -use STR            auto|pca|aligned_pca\n"
        )
        return 0
    from .dimred import run_umap

    dims = _parse_dims(_flag1(opts, "dims", "1:10"), list(range(1, 11)))
    print(run_umap(_require_soda(opts), dims=dims, use=_flag1(opts, "use", "auto")))
    return 0


def _cmd_run_tsne(args: list[str]) -> int:
    opts = _parse(args, {"dims": 30, "perplexity": 30, "use": "auto"})
    if _want_help(opts):
        print("Usage:   icellpy run.tsne -soda PATH [-dims INT] [-perplexity FLOAT] [-use STR]\n")
        return 0
    from .dimred import run_tsne

    print(
        run_tsne(
            _require_soda(opts),
            dims=_as_int(_flag1(opts, "dims", 30), 30),
            perplexity=_as_float(_flag1(opts, "perplexity", 30), 30),
            use=_flag1(opts, "use", "auto"),
        )
    )
    return 0


def _cmd_run_knetl(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "zoom": 300,
            "dims": 20,
            "use": "auto",
            "data.type": "pca",
            "do.redux": True,
            "dim.redux": "umap",
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy run.knetl -soda PATH [options]\n\n"
            "Options:\n"
            "  -zoom INT           neighborhood size (default 300)\n"
            "  -dims SPEC          default 20 (=1:20) or 1:N\n"
            "  -use STR            auto|pca|aligned_pca\n"
            "  -data.type STR      pca|umap (default pca)\n"
            "  -joint              per-condition neighbors (incl. self)\n"
            "  -do.redux BOOL      UMAP/PCA unpack of igraph layout (default TRUE)\n"
            "  -dim.redux STR      umap|pca (default umap)\n"
            "Notes:   Classic exact kNN → layout_auto → UMAP unpack\n"
            "         (matches iCellR2 classic; zoom=400 → k≈399).\n"
            "         No HNSW/ANN substitute. Atlas-scale may be day-scale.\n"
            "         use=auto prefers aligned_pca. Writes reductions/knetl\n"
            "         or reductions/aligned_knetl.\n"
        )
        return 0
    from .dimred import run_knetl

    dims_raw = _flag1(opts, "dims", 20)
    if isinstance(dims_raw, str) and ":" in dims_raw:
        dims_arg: Any = _parse_dims(dims_raw, list(range(1, 21)))
    else:
        dims_arg = _as_int(dims_raw, 20)
    print(
        run_knetl(
            _require_soda(opts),
            zoom=_as_int(_flag1(opts, "zoom", 300), 300),
            dims=dims_arg,
            use=_flag1(opts, "use", "auto"),
            data_type=_flag1(opts, "data.type", "pca"),
            joint=_as_bool(_flag(opts, "joint"), False),
            do_redux=_as_bool(_flag1(opts, "do.redux", True), True),
            dim_redux=_flag1(opts, "dim.redux", "umap"),
        )
    )
    return 0


def _cmd_iclust(args: list[str]) -> int:
    opts = _parse(
        args, {"dims": "1:10", "sensitivity": 30, "data.type": "pca", "use": "auto"}
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy iclust -soda PATH [options]\n\n"
            "Options:\n"
            "  -dims STR           default 1:10\n"
            "  -sensitivity INT    Louvain k (default 30)\n"
            "  -data.type STR      pca|umap (default pca)\n"
            "  -use STR            auto|pca|aligned_pca\n"
            "Notes:   use=auto prefers aligned_pca / aligned_umap when present.\n"
        )
        return 0
    from .cluster import iclust

    dims = _parse_dims(_flag1(opts, "dims", "1:10"), list(range(1, 11)))
    print(
        iclust(
            _require_soda(opts),
            dims=dims,
            sensitivity=_as_int(_flag1(opts, "sensitivity", 30), 30),
            data_type=_flag1(opts, "data.type", "pca"),
            use=_flag1(opts, "use", "auto"),
        )
    )
    return 0


def _cmd_iba(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "k": 10,
            "dims": "1:30",
            "ba.method": "CPCA",
            "condition.by": "condition_id",
            "chunk.cells": 30000,
            "method": "gene.model",
            "top.rank": 500,
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy iba -soda PATH [options]\n\n"
            "Options:\n"
            "  -k INT              default 10\n"
            "  -dims SPEC          default 1:30 (or INT = 1:N)\n"
            "  -ba.method STR      CPCA|CCCA (default CPCA)\n"
            "  -condition.by STR   default condition_id\n"
            "  -refit              recompute PCA first\n"
            "  -chunk.cells INT    CCCA gather size (default 30000)\n"
            "Notes:   CPCA averages neighbor PCs. CCCA averages neighbor\n"
            "         expression → assay iba_ccca → aligned_pca.\n"
        )
        return 0
    from .dimred import iba

    dims_raw = _flag1(opts, "dims", "1:30")
    if isinstance(dims_raw, str) and ":" in dims_raw:
        dims_arg: int | list[int] = _parse_dims(dims_raw, list(range(1, 31)))
    else:
        dims_arg = _as_int(dims_raw, 30)
    print(
        iba(
            _require_soda(opts),
            k=_as_int(_flag1(opts, "k", 10), 10),
            dims=dims_arg,
            ba_method=_flag1(opts, "ba.method", _flag1(opts, "ba_method", "CPCA")),
            condition_by=_flag1(opts, "condition.by", "condition_id"),
            refit=_as_bool(_flag(opts, "refit"), False),
            method=_flag1(opts, "method", "gene.model"),
            top_rank=_as_int(_flag1(opts, "top.rank", 500), 500),
            chunk_cells=_as_int(_flag1(opts, "chunk.cells", 30000), 30000),
        )
    )
    return 0


def _cmd_run_pseudotime(args: list[str]) -> int:
    opts = _parse(args, {"n.tips": 2})
    if _want_help(opts):
        print(
            "Usage:   icellpy run.pseudotime -soda PATH [options]\n\n"
            "Options:\n"
            "  -root.cluster ID    root cluster\n"
            "  -n.tips INT         default 2\n"
            "  -soft.branches      flag\n"
        )
        return 0
    from .dimred import run_pseudotime

    root = _flag1(opts, "root.cluster", _flag1(opts, "root_cluster"))
    print(
        run_pseudotime(
            _require_soda(opts),
            root_cluster=root,
            soft_branches=_as_bool(_flag(opts, "soft.branches"), True),
            n_tips=_as_int(_flag1(opts, "n.tips", 2), 2),
        )
    )
    return 0


def _cmd_find_markers(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy findMarkers -soda PATH\n")
        return 0
    from .markers import find_markers

    print(find_markers(_require_soda(opts)))
    return 0


def _cmd_run_diff_exp(args: list[str]) -> int:
    opts = _parse(args, {"compare": "cluster_id"})
    if _want_help(opts):
        print(
            "Usage:   icellpy run.diff.exp -soda PATH -group.1 A -group.2 B [options]\n\n"
            "Options:\n"
            "  -compare STR        cluster_id|condition_id\n"
            "  -group.1 / -group.2 group ids\n"
        )
        return 0
    from .markers import run_diff_exp

    g1 = _flag1(opts, "group.1", _flag1(opts, "group_1"))
    g2 = _flag1(opts, "group.2", _flag1(opts, "group_2"))
    if g1 is None or g2 is None:
        raise SystemExit("need -group.1 and -group.2")
    print(
        run_diff_exp(
            _require_soda(opts),
            compare=_flag1(opts, "compare", "cluster_id"),
            group_1=g1,
            group_2=g2,
        )
    )
    return 0


def _cmd_top_markers(args: list[str]) -> int:
    opts = _parse(args, {"n": 5})
    if _want_help(opts):
        print(
            "Usage:   icellpy top.markers -soda PATH [options]\n\n"
            "Options:\n"
            "  -n INT              top genes per cluster (default 5)\n"
            "  -out PATH           optional TSV / gene list\n"
        )
        return 0
    from .markers import top_markers

    top = top_markers(_require_soda(opts), n=_as_int(_flag1(opts, "n", 5), 5))
    out = _flag1(opts, "out")
    if out:
        if isinstance(top, (list, tuple)):
            Path(out).write_text("\n".join(map(str, top)) + "\n")
        else:
            try:
                top.to_csv(out, sep="\t", index=False)
            except Exception:
                Path(out).write_text(str(top))
        print(f"wrote {out}")
    else:
        print(top)
    return 0


def _cmd_volcano(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print(
            "Usage:   icellpy volcano.ma.plot -soda PATH [options]\n\n"
            "Options:\n"
            "  -de PATH            optional DE TSV\n"
            "  -out PATH           output png\n"
        )
        return 0
    from .plots import volcano_ma_plot

    volcano_ma_plot(
        _require_soda(opts),
        de_file=_flag1(opts, "de"),
        out_file=_flag1(opts, "out", "volcano.png"),
    )
    print("volcano.ma.plot OK")
    return 0


def _cmd_clust_avg(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy clust.avg.exp -soda PATH [-conds.to.avg ID]\n")
        return 0
    from . import clust_avg_exp

    conds = _flag1(opts, "conds.to.avg", _flag1(opts, "conds_to_avg"))
    if conds is not None and str(conds).upper() == "NULL":
        conds = None
    elif conds is not None:
        conds = [c.strip() for c in str(conds).split(",") if c.strip()]
    print(clust_avg_exp(_require_soda(opts), conds_to_avg=conds))
    return 0


def _cmd_clust_stats_plot(args: list[str]) -> int:
    opts = _parse(args, {"plot.type": "box.mito"})
    if _want_help(opts):
        print(
            "Usage:   icellpy clust.stats.plot -soda PATH [options]\n\n"
            "Options:\n"
            "  -plot.type STR      box.mito|box.gene|box.umi\n"
            "  -out PATH\n"
        )
        return 0
    from .plots import clust_stats_plot

    clust_stats_plot(
        _require_soda(opts),
        plot_type=_flag1(opts, "plot.type", "box.mito"),
        out_file=_flag1(opts, "out"),
    )
    print("clust.stats.plot OK")
    return 0


def _cmd_clust_cond_info(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "plot.type": "pie",
            "output": "plot",
            "normalize.by": "percentage",
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy clust.cond.info -soda PATH [options]\n\n"
            "Options:\n"
            "  -plot.type pie|bar\n"
            "  -output plot|data\n"
            "  -out PATH\n"
        )
        return 0
    from .plots import clust_cond_info

    print(
        clust_cond_info(
            _require_soda(opts),
            plot_type=_flag1(opts, "plot.type", "pie"),
            output=_flag1(opts, "output", "plot"),
            normalize_ncell=_as_bool(_flag(opts, "normalize.ncell"), True),
            normalize_by=_flag1(opts, "normalize.by", "percentage"),
            out_file=_flag1(opts, "out"),
        )
    )
    return 0


def _cmd_cluster_plot(args: list[str]) -> int:
    opts = _parse(args, {"plot.type": "umap", "col.by": "cluster_id", "out": "cluster_plot.png"})
    if _want_help(opts):
        print(
            "Usage:   icellpy cluster.plot -soda PATH [options]\n\n"
            "Options:\n"
            "  -plot.type STR      umap|pca|tsne|knetl|cgumap|cgpca|\n"
            "                      aligned_umap|aligned_tsne|aligned_knetl|...\n"
            "  -col.by STR         cluster_id|condition_id|Pseudotime|branch_id|...\n"
            "  -cond.facet         flag\n"
            "  -cell.size FLOAT    default 0.3\n"
            "  -out PATH           output png\n"
        )
        return 0
    from .plots import cluster_plot

    print(
        cluster_plot(
            _require_soda(opts),
            reduction=_flag1(opts, "plot.type", _flag1(opts, "reduction", "umap")),
            col_by=_flag1(opts, "col.by", "cluster_id"),
            cond_facet=_as_bool(_flag(opts, "cond.facet"), False),
            cell_size=_as_float(_flag1(opts, "cell.size", 0.3), 0.3),
            out_file=_flag1(opts, "out", "cluster_plot.png"),
        )
    )
    return 0


def _cmd_down_sample(args: list[str]) -> int:
    opts = _parse(args, {"n": 1000})
    if _want_help(opts):
        print(
            "Usage:   icellpy down.sample -soda PATH [options]\n\n"
            "Options:\n"
            "  -n INT              cells to keep (default 1000)\n"
            "  -by STR             optional group column\n"
            "  -seed INT\n"
        )
        return 0
    from . import down_sample

    print(
        down_sample(
            _require_soda(opts),
            n=_as_int(_flag1(opts, "n", 1000), 1000),
            by=_flag1(opts, "by"),
            seed=_as_int(_flag1(opts, "seed"), None),
        )
    )
    return 0


def _cmd_hto_anno(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "modality": "rna",
            "hto.pattern": "^CMO|CMO|TotalSeq|Hashtag|hashtag|HTO",
            "feature.type": "Antibody Capture,Multiplexing Capture",
            "cov.thr": 10,
            "assignment.thr": 80,
            "out.name": "hto_anno",
            "plot": False,
            "plot.format": "png",
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy hto.anno -soda PATH [options]\n\n"
            "Options:\n"
            "  -hto.pattern STR        default CMO|TotalSeq|Hashtag|HTO\n"
            "  -feature.type STR       comma list or NULL/none (pattern only)\n"
            "  -cov.thr F              default 10\n"
            "  -assignment.thr F       default 80 (>= → good.assignment)\n"
            "  -out.name STEM          default hto_anno\n"
            "  -plot BOOL              default FALSE\n"
        )
        return 0
    from .hto import hto_anno

    ft_raw = _flag1(opts, "feature.type", "Antibody Capture,Multiplexing Capture")
    if str(ft_raw).strip().lower() in {"null", "none", ""}:
        feature_type = None
    else:
        feature_type = [x.strip() for x in str(ft_raw).split(",") if x.strip()]
    feats_raw = _flag1(opts, "hto.features", None)
    hto_features = (
        [x.strip() for x in str(feats_raw).split(",") if x.strip()] if feats_raw else None
    )
    print(
        hto_anno(
            _require_soda(opts),
            modality=_flag1(opts, "modality", "rna"),
            assay_name=_flag1(opts, "assay.name", None),
            hto_features=hto_features,
            hto_pattern=_flag1(opts, "hto.pattern", "^CMO|CMO|TotalSeq|Hashtag|hashtag|HTO"),
            feature_type=feature_type,
            cov_thr=_as_float(_flag1(opts, "cov.thr", 10), 10.0),
            assignment_thr=_as_float(_flag1(opts, "assignment.thr", 80), 80.0),
            out_name=_flag1(opts, "out.name", "hto_anno"),
            plot=_as_bool(_flag(opts, "plot"), False),
            plot_format=_flag1(opts, "plot.format", "png"),
        )
    )
    return 0


def _cmd_hto_demux(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "min.percent": 70,
            "out.format": "10x_dir",
            "prefix": "RNAs",
            "subset.cells": False,
            "write": True,
            "out.name": "hto_demux",
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy hto.demux -soda PATH [options]\n\n"
            "Options:\n"
            "  -min.percent F          keep percent.match > F (default 70)\n"
            "  -min.coverage F         optional coverage > F\n"
            "  -keep.good.only BOOL    default FALSE\n"
            "  -drop.low.cov BOOL      default FALSE\n"
            "  -subset.cells BOOL      default FALSE\n"
            "  -out.format STR         10x_dir|tenx_h5 (default 10x_dir)\n"
            "  -out.dir PATH           default <soda>/hto_split\n"
            "  -prefix STR             default RNAs\n"
        )
        return 0
    from .hto import hto_demux

    min_cov = _flag1(opts, "min.coverage", None)
    if min_cov is not None and str(min_cov).strip().lower() in {"null", "none", ""}:
        min_cov = None
    elif min_cov is not None:
        min_cov = _as_float(min_cov, None)
    assigns = _flag1(opts, "assignments", None)
    assignments = (
        [x.strip() for x in str(assigns).split(",") if x.strip()] if assigns else None
    )
    print(
        hto_demux(
            _require_soda(opts),
            min_percent=_as_float(_flag1(opts, "min.percent", 70), 70.0),
            min_coverage=min_cov,
            keep_good_only=_as_bool(_flag(opts, "keep.good.only"), False),
            drop_low_cov=_as_bool(_flag(opts, "drop.low.cov"), False),
            assignments=assignments,
            subset_cells=_as_bool(_flag(opts, "subset.cells"), False),
            write=_as_bool(_flag(opts, "write"), True),
            out_dir=_flag1(opts, "out.dir", None),
            out_format=_flag1(opts, "out.format", "10x_dir"),
            prefix=_flag1(opts, "prefix", "RNAs"),
            out_name=_flag1(opts, "out.name", "hto_demux"),
        )
    )
    return 0


def _cmd_run_cgumap(args: list[str]) -> int:
    opts = _parse(args, {"dims": "1:10"})
    if _want_help(opts):
        print(
            "Usage:   icellpy run.cgumap -soda PATH [options]\n\n"
            "Options:\n"
            "  -dims SPEC          default 1:10\n"
        )
        return 0
    from .dimred import run_cgumap

    dims = _parse_dims(_flag1(opts, "dims", "1:10"), list(range(1, 11)))
    print(run_cgumap(_require_soda(opts), dims=dims))
    return 0


def _cmd_run_impute(args: list[str]) -> int:
    opts = _parse(
        args,
        {
            "nn": 10,
            "dims": "1:10",
            "reduction": "pca",
            "use": "auto",
            "modality": "rna",
        },
    )
    if _want_help(opts):
        print(
            "Usage:   icellpy run.impute -soda PATH [options]\n\n"
            "Options:\n"
            "  -nn INT             neighbors incl. self (default 10)\n"
            "  -dims SPEC          default 1:10\n"
            "  -reduction STR      pca|umap (default pca)\n"
            "  -use STR            auto|pca|aligned_pca\n"
            "  -assay.name NAME    source assay (default data)\n"
            "  -new.assay.name NAME  default imputed / aligned.imputed\n"
            "  -modality NAME      default rna\n"
            "Notes:   iCellR.imp kNN mean → assay imputed (requires run.pca).\n"
            "         use=auto prefers aligned_pca when present.\n"
        )
        return 0
    from . import run_impute

    print(
        run_impute(
            _require_soda(opts),
            nn=_as_int(_flag1(opts, "nn", 10), 10),
            dims=_parse_dims(_flag1(opts, "dims", "1:10"), list(range(1, 11))),
            reduction=_flag1(opts, "reduction", "pca"),
            use=_flag1(opts, "use", "auto"),
            assay_name=_flag1(opts, "assay.name", None),
            new_assay_name=_flag1(opts, "new.assay.name", None),
            modality=_flag1(opts, "modality", "rna"),
            set_active=_as_bool(_flag(opts, "set.active"), False),
        )
    )
    return 0


def _cmd_gene_plot(args: list[str]) -> int:
    opts = _parse(args, {"plot.type": "scatter", "reduction": "umap", "out": "gene_plot.png"})
    if _want_help(opts):
        print(
            "Usage:   icellpy gene.plot -soda PATH -gene G1,G2 [options]\n\n"
            "Options:\n"
            "  -gene STR           genes and/or meta:COL (comma-separated)\n"
            "  -plot.type STR      scatter|violin|boxplot|barplot|umap|knetl|…\n"
            "  -reduction STR      umap|pca|knetl|aligned_umap|aligned_knetl|…\n"
            "                      (default umap; ignored if plot.type is an embedding)\n"
            "  -out PATH\n"
        )
        return 0
    from .plots import gene_plot

    genes = str(_flag1(opts, "gene", "")).split(",")
    genes = [g.strip() for g in genes if g.strip()]
    if not genes:
        raise SystemExit("need -gene")
    red = _flag1(opts, "reduction", None)
    print(
        gene_plot(
            _require_soda(opts),
            genes=genes,
            reduction=red,
            plot_type=_flag1(opts, "plot.type", "scatter"),
            out_file=_flag1(opts, "out", "gene_plot.png"),
        )
    )
    return 0


def _cmd_heatmap(args: list[str]) -> int:
    opts = _parse(args, {"group.by": "cells", "out": "heatmap.png"})
    if _want_help(opts):
        print(
            "Usage:   icellpy heatmap.gg.plot -soda PATH -gene G1,G2 [options]\n\n"
            "Options:\n"
            "  -gene STR           comma-separated genes\n"
            "  -group.by STR       cells|clusters\n"
            "  -out PATH\n"
        )
        return 0
    from .plots import heatmap_gg_plot

    genes = [g.strip() for g in str(_flag1(opts, "gene", "")).split(",") if g.strip()] or None
    print(
        heatmap_gg_plot(
            _require_soda(opts),
            genes=genes,
            group_by=_flag1(opts, "group.by", "cells"),
            out_file=_flag1(opts, "out", "heatmap.png"),
        )
    )
    return 0


def _cmd_bubble(args: list[str]) -> int:
    opts = _parse(args, {"out": "bubble.png"})
    if _want_help(opts):
        print("Usage:   icellpy bubble.gg.plot -soda PATH -gene G1,G2 [-out PATH]\n")
        return 0
    from .plots import bubble_gg_plot

    genes = [g.strip() for g in str(_flag1(opts, "gene", "")).split(",") if g.strip()] or None
    print(
        bubble_gg_plot(
            _require_soda(opts),
            genes=genes,
            out_file=_flag1(opts, "out", "bubble.png"),
        )
    )
    return 0


def _cmd_pseudotime_arrows(args: list[str]) -> int:
    opts = _parse(args, {"style": "both", "out": "pseudotime_arrows.png"})
    if _want_help(opts):
        print(
            "Usage:   icellpy pseudotime.arrows -soda PATH [options]\n\n"
            "Options:\n"
            "  -style STR          both|stream|arrows\n"
            "  -out PATH\n"
        )
        return 0
    from .plots import pseudotime_arrows

    print(
        pseudotime_arrows(
            _require_soda(opts),
            style=_flag1(opts, "style", "both"),
            out_file=_flag1(opts, "out", "pseudotime_arrows.png"),
        )
    )
    return 0


def _cmd_add_adt(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy add.adt -soda PATH -input adt.tsv\n")
        return 0
    from .extra import add_adt

    inp = _flag1(opts, "input")
    if not inp:
        raise SystemExit("need -input")
    print(add_adt(_require_soda(opts), inp))
    return 0


def _cmd_norm_adt(args: list[str]) -> int:
    opts = _parse(args, {"assay": "counts"})
    if _want_help(opts):
        print("Usage:   icellpy norm.adt -soda PATH [-assay counts]\n")
        return 0
    from .extra import norm_adt

    print(norm_adt(_require_soda(opts), assay_name=_flag1(opts, "assay", "counts")))
    return 0


def _cmd_adt_rna_merge(args: list[str]) -> int:
    opts = _parse(args, {"rna.dims": 30, "adt.dims": 10})
    if _want_help(opts):
        print("Usage:   icellpy adt.rna.merge -soda PATH [-rna.dims 30] [-adt.dims 10]\n")
        return 0
    from .extra import adt_rna_merge

    print(
        adt_rna_merge(
            _require_soda(opts),
            rna_dims=_as_int(_flag1(opts, "rna.dims", 30), 30),
            adt_dims=_as_int(_flag1(opts, "adt.dims", 10), 10),
        )
    )
    return 0


def _cmd_add_vdj(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy add.vdj -soda PATH -input contigs.csv [-cond.name ID]\n")
        return 0
    from .vdj import add_vdj

    inp = _flag1(opts, "input")
    if not inp:
        raise SystemExit("need -input")
    print(add_vdj(_require_soda(opts), input=inp, cond_name=_flag1(opts, "cond.name")))
    return 0


def _cmd_vdj_stats(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy vdj.stats -soda PATH\n")
        return 0
    from .vdj import vdj_stats

    print(vdj_stats(_require_soda(opts)))
    return 0


def _cmd_clono_plot(args: list[str]) -> int:
    opts = _parse(args, {"plot.type": "umap"})
    if _want_help(opts):
        print("Usage:   icellpy clono.plot -soda PATH [-clono ID] [-out PATH]\n")
        return 0
    from .vdj import clono_plot

    print(
        clono_plot(
            _require_soda(opts),
            clono=_flag1(opts, "clono"),
            plot_type=_flag1(opts, "plot.type", "umap"),
            out_name=_flag1(opts, "out"),
        )
    )
    return 0


def _cmd_cc(args: list[str]) -> int:
    opts = _parse(args, {"assay": "data"})
    if _want_help(opts):
        print("Usage:   icellpy cc -soda PATH [-assay data]\n")
        return 0
    from .cycle import cc

    print(cc(_require_soda(opts), assay_name=_flag1(opts, "assay", "data")))
    return 0


def _cmd_add_visium(args: list[str]) -> int:
    opts = _parse(args, {"bin.size": 8})
    if _want_help(opts):
        print("Usage:   icellpy add.visium -soda PATH -input DIR [-cond.name ID] [-bin.size 8]\n")
        return 0
    from .spatial import add_visium

    inp = _flag1(opts, "input")
    if not inp:
        raise SystemExit("need -input")
    print(
        add_visium(
            _require_soda(opts),
            input=inp,
            condition_names=_flag1(opts, "cond.name"),
            bin_size=_as_int(_flag1(opts, "bin.size", 8), 8),
        )
    )
    return 0


def _cmd_add_xenium(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy add.xenium -soda PATH -input DIR [-cond.name ID]\n")
        return 0
    from .spatial import add_xenium

    inp = _flag1(opts, "input")
    if not inp:
        raise SystemExit("need -input")
    print(add_xenium(_require_soda(opts), inp, condition_names=_flag1(opts, "cond.name")))
    return 0


def _cmd_spatial_graph(args: list[str]) -> int:
    opts = _parse(args, {"method": "auto", "k": 6, "radius.um": 30})
    if _want_help(opts):
        print("Usage:   icellpy spatial.graph -soda PATH [-method auto] [-k 6] [-radius.um 30]\n")
        return 0
    from .spatial import spatial_graph

    print(
        spatial_graph(
            _require_soda(opts),
            method=_flag1(opts, "method", "auto"),
            k=_as_int(_flag1(opts, "k", 6), 6),
            radius_um=_as_float(_flag1(opts, "radius.um", 30), 30),
        )
    )
    return 0


def _cmd_spatial_genes(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy spatial.genes -soda PATH -gene G1,G2\n")
        return 0
    from .spatial import spatial_genes

    raw = _flag1(opts, "gene", _flag1(opts, "genes"))
    if not raw:
        raise SystemExit("need -gene")
    p = Path(str(raw))
    if p.is_file():
        genes = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    else:
        genes = [g.strip() for g in str(raw).split(",") if g.strip()]
    print(spatial_genes(_require_soda(opts), genes))
    return 0


def _cmd_spatial_plot(args: list[str]) -> int:
    opts = _parse(args, {"col.by": "clusters", "mark": "auto"})
    if _want_help(opts):
        print("Usage:   icellpy spatial.plot -soda PATH [-col.by clusters] [-out PATH]\n")
        return 0
    from .spatial import spatial_plot

    print(
        spatial_plot(
            _require_soda(opts),
            col_by=_flag1(opts, "col.by", "clusters"),
            mark=_flag1(opts, "mark", "auto"),
            out_name=_flag1(opts, "out"),
        )
    )
    return 0


def _cmd_spatial_transcripts(args: list[str]) -> int:
    opts = _parse(args, {"max.points": 200000})
    if _want_help(opts):
        print("Usage:   icellpy spatial.transcripts -soda PATH -gene GENE [-out PATH]\n")
        return 0
    from .spatial import spatial_transcripts

    gene = _flag1(opts, "gene")
    if not gene:
        raise SystemExit("need -gene")
    print(
        spatial_transcripts(
            _require_soda(opts),
            gene,
            max_points=_as_int(_flag1(opts, "max.points", 200000), 200000),
            out_name=_flag1(opts, "out"),
        )
    )
    return 0


def _cmd_merge_peaks(args: list[str]) -> int:
    opts = _parse(args, {"gap": 0, "min.width": 1, "out": "consensus_peaks.tsv"})
    if _want_help(opts):
        print(
            "Usage:   icellpy merge.peaks -input a.bed -input b.bed [-out PATH]\n"
            "         (repeat -input for each peak file)\n"
        )
        return 0
    from .peaks import merge_peaks

    inputs = _flag(opts, "input", None)
    if inputs is None:
        raise SystemExit("need -input")
    if isinstance(inputs, str):
        inputs = [inputs]
    shared = merge_peaks(
        list(inputs),
        gap=_as_int(_flag1(opts, "gap", 0), 0),
        min_width=_as_int(_flag1(opts, "min.width", 1), 1),
    )
    out = Path(_flag1(opts, "out", "consensus_peaks.tsv"))
    shared.to_csv(out, sep="\t", index=False)
    map_out = out.with_name(out.stem + "_map" + out.suffix)
    shared.attrs["map"].to_csv(map_out, sep="\t", index=False)
    print(f"Wrote {len(shared)} consensus peaks to {out}")
    print(f"Wrote peak map to {map_out}")
    return 0


def _cmd_i_score(args: list[str]) -> int:
    opts = _parse(args, {"assay": "data"})
    if _want_help(opts):
        print("Usage:   icellpy i.score -soda PATH -genes sets.tsv [-assay data]\n")
        return 0
    import pandas as pd

    from .markers import i_score

    genes_path = _flag1(opts, "genes")
    if not genes_path:
        raise SystemExit("need -genes TSV with columns set, gene")
    tab = pd.read_csv(genes_path, sep="\t")
    genes = {s: g["gene"].astype(str).tolist() for s, g in tab.groupby("set")}
    print(i_score(_require_soda(opts), genes, assay_name=_flag1(opts, "assay", "data")))
    return 0


def _cmd_validate(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy validate -soda PATH [-verbose BOOL]\n")
        return 0
    from .soda_utils import validate_soda

    out = validate_soda(
        _require_soda(opts),
        verbose=_as_bool(_flag(opts, "verbose"), True),
        error=_as_bool(_flag(opts, "error"), False),
    )
    print("[icellpy] validate OK" if out.get("ok") else "[icellpy] validate FAIL")
    return 0 if out.get("ok") else 1


def _cmd_refresh(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print("Usage:   icellpy refresh -soda PATH\n")
        return 0
    from .soda_utils import refresh_soda

    path = _require_soda(opts)
    refresh_soda(path)
    root = Path(path)
    if not root.name.endswith(".soda") and (Path(str(path) + ".soda")).is_dir():
        root = Path(str(path) + ".soda")
    print(f"[icellpy] refresh OK\n  index: {root.resolve() / 'index.html'}")
    return 0


def _cmd_install_cli(args: list[str]) -> int:
    opts = _parse(args, {"dir": str(Path.home() / "bin")})
    if _want_help(opts):
        print(
            "Usage:   icellpy install-cli [-dir PATH]\n\n"
            "Symlinks exec/icellpy into ~/bin (add that dir to PATH).\n"
        )
        return 0
    from .soda_utils import install_cli

    install_cli(_flag1(opts, "dir", str(Path.home() / "bin")))
    return 0


def _cmd_add_atac(args: list[str]) -> int:
    opts = _parse(args, {"assay.name": "peaks"})
    if _want_help(opts):
        print(
            "Usage:   icellpy add.atac -soda PATH -input PATH [options]\n\n"
            "Options:\n"
            "  -input PATH         ATAC peaks / fragments input\n"
            "  -sample.ids STR     comma-separated ids\n"
            "  -assay.name STR     default peaks\n"
        )
        return 0
    from .atac import add_atac

    inp = _flag1(opts, "input")
    if not inp:
        raise SystemExit("need -input")
    sids = _flag1(opts, "sample.ids", _flag1(opts, "sample_ids"))
    sample_ids = [s.strip() for s in str(sids).split(",")] if sids else None
    print(
        add_atac(
            _require_soda(opts),
            input=inp,
            sample_ids=sample_ids,
            assay_name=_flag1(opts, "assay.name", "peaks"),
            overwrite=_as_bool(_flag(opts, "overwrite"), True),
        )
    )
    return 0


def _cmd_norm_atac(args: list[str]) -> int:
    opts = _parse(args, {"assay.name": "peaks", "new.assay.name": "tfidf"})
    if _want_help(opts):
        print(
            "Usage:   icellpy norm.atac -soda PATH [options]\n\n"
            "Options:\n"
            "  -assay.name STR       default peaks\n"
            "  -new.assay.name STR   default tfidf\n"
        )
        return 0
    from .atac import norm_atac

    print(
        norm_atac(
            _require_soda(opts),
            assay_name=_flag1(opts, "assay.name", "peaks"),
            new_assay_name=_flag1(opts, "new.assay.name", "tfidf"),
            overwrite=_as_bool(_flag(opts, "overwrite"), True),
        )
    )
    return 0


def _cmd_gene_activity(args: list[str]) -> int:
    opts = _parse(args, {"assay.name": "peaks", "new.assay.name": "gene_activity"})
    if _want_help(opts):
        print(
            "Usage:   icellpy gene.activity -soda PATH [options]\n\n"
            "Options:\n"
            "  -assay.name STR       default peaks\n"
            "  -new.assay.name STR   default gene_activity\n"
            "  -upstream INT -downstream INT\n"
        )
        return 0
    from .atac import gene_activity

    kwargs: dict[str, Any] = {
        "assay_name": _flag1(opts, "assay.name", "peaks"),
        "new_assay_name": _flag1(opts, "new.assay.name", "gene_activity"),
        "overwrite": _as_bool(_flag(opts, "overwrite"), True),
    }
    if "upstream" in opts:
        kwargs["upstream"] = _as_int(_flag1(opts, "upstream"), None)
    if "downstream" in opts:
        kwargs["downstream"] = _as_int(_flag1(opts, "downstream"), None)
    print(gene_activity(_require_soda(opts), **kwargs))
    return 0


def _cmd_add_multiome(args: list[str]) -> int:
    opts = _parse(args)
    if _want_help(opts):
        print(
            "Usage:   icellpy add.multiome -soda PATH -rna.input PATH -atac.input PATH [options]\n"
        )
        return 0
    from .atac import add_multiome

    rna = _flag1(opts, "rna.input", _flag1(opts, "rna_input"))
    atac = _flag1(opts, "atac.input", _flag1(opts, "atac_input"))
    if not rna or not atac:
        raise SystemExit("need -rna.input and -atac.input")
    print(
        add_multiome(
            _require_soda(opts),
            rna_input=rna,
            atac_input=atac,
            overwrite=_as_bool(_flag(opts, "overwrite"), True),
        )
    )
    return 0


def _cmd_atac_rna_merge(args: list[str]) -> int:
    opts = _parse(args, {"rna.dims": 30, "atac.dims": 30})
    if _want_help(opts):
        print(
            "Usage:   icellpy atac.rna.merge -soda PATH [-rna.dims N] [-atac.dims N]\n"
        )
        return 0
    from .atac import atac_rna_merge

    print(
        atac_rna_merge(
            _require_soda(opts),
            rna_dims=_as_int(_flag1(opts, "rna.dims", 30), 30),
            atac_dims=_as_int(_flag1(opts, "atac.dims", 30), 30),
        )
    )
    return 0


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

_HANDLERS: dict[str, Callable[[list[str]], int]] = {
    "help": lambda _a: (_top_help() or 0),
    "version": _cmd_version,
    "open": _cmd_open,
    "info": _cmd_open,
    "open-soda": _cmd_open,
    "validate": _cmd_validate,
    "refresh": _cmd_refresh,
    "install-cli": _cmd_install_cli,
    "install.cli": _cmd_install_cli,
    "install_cli": _cmd_install_cli,
    "load10x": _cmd_load10x,
    "data.aggregation": _cmd_data_aggregation,
    "data-aggregation": _cmd_data_aggregation,
    "make.obj": _cmd_make_obj,
    "make-obj": _cmd_make_obj,
    "qc.stats": _cmd_qc_stats,
    "qc-stats": _cmd_qc_stats,
    "run.doublets": _cmd_run_doublets,
    "run-doublets": _cmd_run_doublets,
    "i.doublets": _cmd_run_doublets,
    "i-doublets": _cmd_run_doublets,
    "doublets.plot": _cmd_doublets_plot,
    "doublets-plot": _cmd_doublets_plot,
    "stats.plot": _cmd_stats_plot,
    "stats-plot": _cmd_stats_plot,
    "cell.filter": _cmd_cell_filter,
    "cell-filter": _cmd_cell_filter,
    "down.sample": _cmd_down_sample,
    "down-sample": _cmd_down_sample,
    "hto.anno": _cmd_hto_anno,
    "hto-anno": _cmd_hto_anno,
    "hto.demux": _cmd_hto_demux,
    "hto-demux": _cmd_hto_demux,
    "norm.data": _cmd_norm_data,
    "norm-data": _cmd_norm_data,
    "gene.stats": _cmd_gene_stats,
    "gene-stats": _cmd_gene_stats,
    "make.gene.model": _cmd_make_gene_model,
    "make-gene-model": _cmd_make_gene_model,
    "run.pca": _cmd_run_pca,
    "run-pca": _cmd_run_pca,
    "run.umap": _cmd_run_umap,
    "run-umap": _cmd_run_umap,
    "run.tsne": _cmd_run_tsne,
    "run-tsne": _cmd_run_tsne,
    "run.knetl": _cmd_run_knetl,
    "run-knetl": _cmd_run_knetl,
    "run.cgumap": _cmd_run_cgumap,
    "run-cgumap": _cmd_run_cgumap,
    "iclust": _cmd_iclust,
    "run.impute": _cmd_run_impute,
    "run-impute": _cmd_run_impute,
    "iba": _cmd_iba,
    "run.pseudotime": _cmd_run_pseudotime,
    "run-pseudotime": _cmd_run_pseudotime,
    "findMarkers": _cmd_find_markers,
    "find.markers": _cmd_find_markers,
    "find-markers": _cmd_find_markers,
    "run.diff.exp": _cmd_run_diff_exp,
    "run-diff-exp": _cmd_run_diff_exp,
    "top.markers": _cmd_top_markers,
    "top-markers": _cmd_top_markers,
    "volcano.ma.plot": _cmd_volcano,
    "volcano-ma-plot": _cmd_volcano,
    "clust.avg.exp": _cmd_clust_avg,
    "clust-avg-exp": _cmd_clust_avg,
    "clust.stats.plot": _cmd_clust_stats_plot,
    "clust-stats-plot": _cmd_clust_stats_plot,
    "clust.cond.info": _cmd_clust_cond_info,
    "clust-cond-info": _cmd_clust_cond_info,
    "cluster.plot": _cmd_cluster_plot,
    "cluster-plot": _cmd_cluster_plot,
    "gene.plot": _cmd_gene_plot,
    "gene-plot": _cmd_gene_plot,
    "heatmap.gg.plot": _cmd_heatmap,
    "heatmap-gg-plot": _cmd_heatmap,
    "bubble.gg.plot": _cmd_bubble,
    "bubble-gg-plot": _cmd_bubble,
    "pseudotime.arrows": _cmd_pseudotime_arrows,
    "pseudotime-arrows": _cmd_pseudotime_arrows,
    "add.adt": _cmd_add_adt,
    "add-adt": _cmd_add_adt,
    "norm.adt": _cmd_norm_adt,
    "norm-adt": _cmd_norm_adt,
    "adt.rna.merge": _cmd_adt_rna_merge,
    "adt-rna-merge": _cmd_adt_rna_merge,
    "add.vdj": _cmd_add_vdj,
    "add-vdj": _cmd_add_vdj,
    "vdj.stats": _cmd_vdj_stats,
    "vdj-stats": _cmd_vdj_stats,
    "clono.plot": _cmd_clono_plot,
    "clono-plot": _cmd_clono_plot,
    "cc": _cmd_cc,
    "cell.cycle": _cmd_cc,
    "cell-cycle": _cmd_cc,
    "add.visium": _cmd_add_visium,
    "add-visium": _cmd_add_visium,
    "add.10x.image": _cmd_add_visium,
    "add-10x-image": _cmd_add_visium,
    "add.xenium": _cmd_add_xenium,
    "add-xenium": _cmd_add_xenium,
    "spatial.graph": _cmd_spatial_graph,
    "spatial-graph": _cmd_spatial_graph,
    "spatial.genes": _cmd_spatial_genes,
    "spatial-genes": _cmd_spatial_genes,
    "spatial.plot": _cmd_spatial_plot,
    "spatial-plot": _cmd_spatial_plot,
    "spatial.transcripts": _cmd_spatial_transcripts,
    "spatial-transcripts": _cmd_spatial_transcripts,
    "merge.peaks": _cmd_merge_peaks,
    "merge-peaks": _cmd_merge_peaks,
    "add.atac": _cmd_add_atac,
    "add-atac": _cmd_add_atac,
    "norm.atac": _cmd_norm_atac,
    "norm-atac": _cmd_norm_atac,
    "gene.activity": _cmd_gene_activity,
    "gene-activity": _cmd_gene_activity,
    "add.multiome": _cmd_add_multiome,
    "add-multiome": _cmd_add_multiome,
    "atac.rna.merge": _cmd_atac_rna_merge,
    "atac-rna-merge": _cmd_atac_rna_merge,
    "i.score": _cmd_i_score,
    "i-score": _cmd_i_score,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        _top_help()
        return 0
    if args[0] in ("-v", "--version", "version"):
        return _cmd_version([])

    cmd = args[0]
    rest = args[1:]
    handler = _HANDLERS.get(cmd)
    if handler is None:
        # accept iCellR2-style dots already; try hyphen↔dot
        alt = cmd.replace("_", ".")
        handler = _HANDLERS.get(alt)
    if handler is None:
        print(f"icellpy: unknown command '{cmd}'\n")
        _top_help()
        return 1
    try:
        return int(handler(rest))
    except SystemExit as e:
        code = e.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    except Exception as e:
        print(f"icellpy {cmd}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
