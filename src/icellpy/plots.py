"""Plotting helpers (matplotlib PNG). Same SODA paths for embeddings/metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .object_utils import as_obj, read_dense_h5
from .soda import SodaObject


def _out(obj: SodaObject, out_file: str | Path | None, default: str) -> Path:
    if out_file is None:
        d = obj.root / "plots"
        d.mkdir(parents=True, exist_ok=True)
        return d / default
    p = Path(out_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _log2p1(x) -> np.ndarray:
    """Match iCellR2 assay transform log2p1."""
    arr = np.asarray(x, dtype=float)
    return np.log2(arr + 1.0)


def _ggplot_hue(n: int) -> list[tuple[float, float, float]]:
    """Match ggplot2 ``scale_colour_discrete`` / ``scales::hue_pal`` (h=15→375)."""
    from colorsys import hls_to_rgb

    if n < 1:
        return []
    hues = np.linspace(15.0, 375.0, int(n), endpoint=False) % 360.0
    # l=0.55 keeps colours vivid enough that small UMAP dots stay readable
    return [hls_to_rgb(h / 360.0, 0.55, 1.0) for h in hues]


def _mpl_point_size(cell_size: float) -> float:
    """Map iCellR2/ggplot ``cell.size`` onto matplotlib scatter ``s`` (area).

    ggplot sizes are typically 0.1–3; matplotlib ``s`` is marker area in
    points^2. Values ``>= 5`` are treated as already-matplotlib areas.
    """
    cs = float(cell_size)
    if not np.isfinite(cs) or cs <= 0:
        return 6.0
    if cs < 5.0:
        # Match ggplot geom_point size on UMAP (~0.3 → s≈6, 1 → s≈18)
        return max(4.0, (cs * 4.25) ** 2)
    return cs


def _bwr_cmap():
    """Classic iCellR heatmap: blue → white → red."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "icell_bwr", ["#0000FF", "#FFFFFF", "#FF0000"]
    )


def _blue_red_cmap():
    """Classic iCellR bubble: blue → red (no white midpoint)."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("icell_br", ["#0000FF", "#FF0000"])


def _expr_cmap():
    """Classic iCellR gene.plot: grey → red."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "icell_expr", ["#BEBEBE", "#FF0000"]
    )


def _is_discrete_color(color: pd.Series, col_by: str) -> bool:
    """Cluster / condition IDs are discrete even when stored as integers."""
    if col_by in {"cluster_id", "condition_id", "sample_id", "Phase", "clusters"}:
        return True
    if pd.api.types.is_object_dtype(color) or isinstance(color.dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_numeric_dtype(color):
        nuniq = int(pd.Series(color).nunique(dropna=True))
        # continuous QC metrics stay continuous; small-cardinality ints → discrete
        return nuniq <= 200 and nuniq <= max(50, int(0.2 * max(len(color), 1)))
    return True


def _draw_cluster_ax(
    ax,
    emb: np.ndarray,
    color: pd.Series,
    *,
    title: str,
    xlab: str,
    ylab: str,
    col_by: str,
    point_size: float = 8,
    show_legend: bool = True,
    anno_clust: bool = True,
    categories: list[str] | None = None,
):
    """Draw one reduction panel (iCellR2-like open axes + large legend dots)."""
    from matplotlib.lines import Line2D

    ink, mute = "#2C2C2C", "#6B6B6B"
    ax.set_facecolor("white")

    if not _is_discrete_color(color, col_by):
        sc = ax.scatter(
            emb[:, 0],
            emb[:, 1],
            c=color,
            s=point_size,
            cmap="plasma",  # ggplot viridis_c option = "C"
            linewidths=0,
            alpha=1.0,
        )
        ax.set_xlabel(xlab, color=ink)
        ax.set_ylabel(ylab, color=ink)
        ax.set_title(title, loc="left", fontweight="bold", color=ink, fontsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(ink)
            ax.spines[side].set_linewidth(0.9)
        ax.tick_params(colors=mute, labelsize=8)
        ax.grid(False)
        return sc

    # Discrete: sort numeric-looking levels like R (.ic2_factor_sorted)
    labs = color.astype(str)
    if categories is not None:
        uniq = [str(u) for u in categories if str(u) != "nan"]
    else:
        uniq = [u for u in pd.unique(labs) if u != "nan"]
        try:
            uniq = sorted(uniq, key=lambda x: float(x))
        except Exception:
            uniq = sorted(uniq)
    cats = pd.Categorical(labs, categories=uniq)
    palette = _ggplot_hue(len(uniq))
    colors = np.zeros((len(cats), 3), dtype=float)
    for i, code in enumerate(cats.codes):
        colors[i] = palette[int(code)] if int(code) >= 0 else (0.55, 0.55, 0.55)
    ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=colors,
        s=float(point_size),
        linewidths=0,
        edgecolors="none",
        alpha=1.0,
        zorder=2,
        rasterized=True,
    )

    if anno_clust and len(cats.categories):
        for lab in cats.categories:
            mask = cats == lab
            if not np.any(mask):
                continue
            ax.text(
                float(np.mean(emb[mask, 0])),
                float(np.mean(emb[mask, 1])),
                str(lab),
                fontsize=9,
                fontweight="bold",
                color="black",
                ha="center",
                va="center",
                zorder=3,
            )

    if show_legend:
        handles = []
        for i, lab in enumerate(cats.categories):
            fc = palette[i]
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    color=fc,
                    markerfacecolor=fc,
                    markeredgecolor=fc,
                    markersize=9,
                    label=str(lab),
                )
            )
        leg = ax.legend(
            handles=handles,
            title=col_by.replace("_", " "),
            frameon=False,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=8,
            title_fontsize=9,
            handletextpad=0.35,
            borderaxespad=0.0,
            labelspacing=0.3,
        )
        if leg is not None and leg.get_title() is not None:
            leg.get_title().set_color(ink)

    ax.set_xlabel(xlab, color=ink)
    ax.set_ylabel(ylab, color=ink)
    ax.set_title(title, loc="left", fontweight="bold", color=ink, fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(ink)
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=mute, labelsize=8)
    ax.grid(False)
    return None


def cluster_plot(
    x: SodaObject | str | Path,
    *,
    modality: str = "rna",
    reduction: str = "umap",
    col_by: str = "cluster_id",
    out_file: str | Path | None = "cluster_plot.png",
    ax=None,
    show_legend: bool = True,
    anno_clust: bool = True,
    cond_facet: bool = False,
    cell_size: float = 0.3,
) -> Path | object:
    """Plot cells on a reduction. If ``ax`` is given, draw into it and return ``ax``.

    ``reduction`` is any SODA name under ``reductions/`` (same API as UMAP):
    ``umap``, ``pca``, ``knetl``, ``aligned_umap``, ``aligned_knetl``,
    ``cgumap``, ``cgpca``, …. Default ``umap``.

    ``cell_size`` matches iCellR2/ggplot sizes (default ``0.3``). Small values
    stay visible; values ``>= 5`` are treated as matplotlib scatter areas.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    point_size = _mpl_point_size(cell_size)
    # Match R cluster.plot col.by aliases
    alias = {
        "clusters": "cluster_id",
        "cluster": "cluster_id",
        "conditions": "condition_id",
        "condition": "condition_id",
        "cc": "Phase",
    }
    col_by = alias.get(str(col_by), str(col_by))
    emb_path = obj.root / "reductions" / reduction / "cell_embeddings.h5"
    if not emb_path.is_file():
        raise FileNotFoundError(f"No embeddings at {emb_path}")
    emb, cells, cols = read_dense_h5(emb_path)
    cd = obj.cell_data.set_index("cell_id", drop=False)
    idx = [i for i, c in enumerate(cells) if c in cd.index]
    emb = emb[idx, :]
    cells = [cells[i] for i in idx]
    if col_by in cd.columns:
        color = cd.loc[cells, col_by]
    elif "condition_id" in cd.columns:
        color = cd.loc[cells, "condition_id"]
        col_by = "condition_id"
    else:
        color = pd.Series(["na"] * len(cells))

    title_map = {
        "cgumap": "CGUMAP",
        "cgpca": "CGPCA",
        "cgmap": "CGMAP",
        "knetl": "KNetL",
        "aligned_knetl": "ALIGNED_KNETL",
    }
    title = title_map.get(str(reduction).lower(), str(reduction).upper())
    xlab = cols[0] if cols else f"{reduction}1"
    ylab = cols[1] if len(cols) > 1 else f"{reduction}2"
    if cond_facet and ax is None and "condition_id" in cd.columns:
        conds = list(dict.fromkeys(cd.loc[cells, "condition_id"].astype(str)))
        preferred = ["WT", "KO", "Ctrl", "KD"]
        conds = [c for c in preferred if c in conds] + [c for c in conds if c not in preferred]
        color_vals = color.astype(str).to_numpy() if hasattr(color, "astype") else np.asarray(color).astype(str)
        categories = None
        if _is_discrete_color(color, col_by):
            levels = [u for u in pd.unique(color_vals) if u != "nan"]
            try:
                categories = sorted(levels, key=lambda z: float(z))
            except Exception:
                categories = sorted(levels)
        cond_vals = cd.loc[cells, "condition_id"].astype(str).to_numpy()
        n = len(conds)
        ncols = 2 if n > 1 else 1
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.8 * nrows), squeeze=False)
        fig.patch.set_facecolor("white")
        for i, cond in enumerate(conds):
            panel = axes[i // ncols][i % ncols]
            mask = cond_vals == cond
            _draw_cluster_ax(
                panel,
                emb[mask],
                pd.Series(color_vals[mask]),
                title=cond,
                xlab=xlab,
                ylab=ylab,
                col_by=col_by,
                point_size=point_size,
                show_legend=(i == 0),
                anno_clust=anno_clust,
                categories=categories,
            )
        for j in range(n, nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)
        path = _out(obj, out_file, "cluster_plot.png")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return path

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        fig.patch.set_facecolor("white")
    else:
        fig = ax.figure

    sc = _draw_cluster_ax(
        ax,
        emb,
        color,
        title=title,
        xlab=xlab,
        ylab=ylab,
        col_by=col_by,
        point_size=point_size,
        show_legend=show_legend,
        anno_clust=anno_clust,
    )
    if sc is not None and own_fig:
        cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cb.outline.set_visible(False)

    if not own_fig:
        return ax

    path = _out(obj, out_file, "cluster_plot.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def arrange_cluster_plots(
    x: SodaObject | str | Path,
    *,
    reductions: list[str] | None = None,
    col_by: str = "cluster_id",
    out_file: str | Path | None = "AllClusts.png",
    figsize: tuple[float, float] = (14, 11),
) -> Path:
    """2×2 (or grid) cluster panels — Python analogue of R ``grid.arrange``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    if reductions is None:
        # Prefer distinct cgumap/cgpca when present (R captures both before overwrite)
        reductions = ["pca", "umap", "knetl", "cgumap", "cgpca"]
    # Deduce available reductions (keep request order; allow duplicates only if listed)
    reds = []
    for r in reductions:
        if (obj.root / "reductions" / r / "cell_embeddings.h5").is_file():
            reds.append(r)
    if not reds:
        # fallback: common layouts
        for r in ("pca", "umap", "knetl", "cgmap"):
            if (obj.root / "reductions" / r / "cell_embeddings.h5").is_file():
                reds.append(r)
    if not reds:
        raise FileNotFoundError("No reduction embeddings found for arrange_cluster_plots.")

    n = len(reds)
    nrows = 2 if n > 2 else 1
    ncols = 2 if n > 1 else 1
    if n == 3:
        nrows, ncols = 1, 3
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    fig.patch.set_facecolor("white")
    axes_flat = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes_flat):
        if i >= n:
            ax.set_visible(False)
            continue
        cluster_plot(
            obj,
            reduction=reds[i],
            col_by=col_by,
            ax=ax,
            show_legend=True,  # every panel — match R grid.arrange
            anno_clust=True,
        )
    path = _out(obj, out_file, "AllClusts.png")
    fig.tight_layout(w_pad=2.5, h_pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path

def _cluster_order(labels) -> list[str]:
    vals = [str(z) for z in labels]
    return sorted(set(vals), key=lambda z: (not str(z).lstrip("-").isdigit(), int(z) if str(z).lstrip("-").isdigit() else z))


def _r_zscore(vals: np.ndarray) -> np.ndarray:
    """Match R ``scale()`` (sample sd, ddof=1), clip to ±2.5."""
    vals = np.asarray(vals, dtype=float)
    if vals.size < 2:
        return np.zeros_like(vals)
    sd = float(np.std(vals, ddof=1))
    if sd < 1e-8:
        return np.zeros_like(vals)
    out = (vals - float(np.mean(vals))) / sd
    out[~np.isfinite(out)] = 0.0
    return np.clip(out, -2.5, 2.5)


def _positive_z_01(vals: np.ndarray) -> np.ndarray:
    """Match R gene.plot scatter: positive z remapped to [0, 1]."""
    v = np.maximum(np.asarray(vals, dtype=float), 0.0)
    pos = v[v > 0]
    hi = float(np.quantile(pos, 0.98)) if pos.size else 2.5
    hi = max(hi, 0.75)
    return np.clip(v / hi, 0.0, 1.0)


def _open_axes(ax, *, ink: str = "#2C2C2C", mute: str = "#6B6B6B") -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(ink)
        ax.spines[side].set_linewidth(0.45)
    ax.tick_params(colors=mute, labelsize=9)
    ax.grid(False)


def _pad_violin_ylim(ax, parts, groups: list[np.ndarray], floor: float | None = None) -> None:
    """Keep the whole violin inside the panel, with room above the tip."""
    ys = []
    for body in parts.get("bodies", []):
        ys.append(body.get_paths()[0].vertices[:, 1])
    if not ys:
        return
    lo = min(float(np.min(y)) for y in ys)
    hi = max(float(np.max(y)) for y in ys)
    if groups:
        lo = min(lo, min(float(np.min(g)) for g in groups if g.size))
        hi = max(hi, max(float(np.max(g)) for g in groups if g.size))
    span = hi - lo if hi > lo else 1.0
    lo_pad = 0.0 if floor == 0 else (lo - 0.04 * span)
    if floor is not None and floor != 0:
        lo_pad = max(float(floor), lo_pad)
    ax.set_ylim(lo_pad, hi + 0.16 * span)


def _draw_grouped(ax, groups: list[np.ndarray], labels: list[str], kind: str, title: str, ylab: str) -> None:
    """Match R gene.plot violin / boxplot / barplot (ggplot discrete fills)."""
    positions = np.arange(1, len(groups) + 1)
    palette = _ggplot_hue(len(groups))
    ink = "#2C2C2C"

    if kind == "barplot":
        means = [float(np.mean(g)) if g.size else 0.0 for g in groups]
        sds = [float(np.std(g, ddof=1)) if g.size > 1 else 0.0 for g in groups]
        ax.bar(
            positions,
            means,
            color=palette,
            edgecolor="black",
            linewidth=0.6,
            width=0.7,
            alpha=0.7,
        )
        # R: ymin = mean, ymax = mean + sd (one-sided whisker)
        ax.errorbar(
            positions,
            means,
            yerr=[np.zeros(len(means)), sds],
            fmt="none",
            ecolor="black",
            capsize=2,
            linewidth=0.8,
        )
        ax.set_ylim(bottom=0.0)
    else:
        drawn = [g for g in groups if g.size]
        parts = ax.violinplot(
            groups,
            positions=positions,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            widths=0.9,
        )
        for body, col in zip(parts.get("bodies", []), palette):
            if kind == "violin":
                body.set_facecolor(col)
                body.set_edgecolor("#666666")  # ggplot grey40
                body.set_linewidth(0.5)
                body.set_alpha(1.0)
            else:
                body.set_facecolor(col)
                body.set_edgecolor("none")
                body.set_linewidth(0)
                body.set_alpha(0.28)
        if kind == "boxplot":
            bp = ax.boxplot(
                groups,
                positions=positions,
                widths=0.16,
                showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": "white", "edgecolor": ink, "linewidth": 0.7},
                whiskerprops={"color": ink, "linewidth": 0.7},
                capprops={"color": ink, "linewidth": 0.7},
                medianprops={"color": ink, "linewidth": 0.9},
            )
            del bp
            means = [float(np.mean(g)) if g.size else np.nan for g in groups]
            ax.scatter(positions, means, s=12, color=ink, zorder=5, linewidths=0)
            ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.3)
            ax.set_axisbelow(True)
        _pad_violin_ylim(ax, parts, drawn, floor=0.0)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_xlabel("cluster", color=ink)
    ax.set_ylabel(ylab, color=ink)
    ax.set_title(title, fontweight="bold", color=ink, fontsize=11)
    _open_axes(ax, ink=ink)


def _gene_plot_resolve_ids(
    requested: list[str],
    *,
    meta_cols: set[str],
    assay_feats: set[str],
) -> list[dict]:
    """Resolve gene / ``meta:`` / plain cell_data column requests (R tip)."""
    out: list[dict] = []
    for raw in requested:
        g = str(raw).strip()
        if not g:
            continue
        forced = g.lower().startswith("meta:")
        if forced:
            col = g.split(":", 1)[1].strip()
            if col not in meta_cols:
                raise ValueError(f"meta:{col} not found in cell_data columns.")
            out.append({"label": g, "col": col, "source": "meta"})
            continue
        if g in meta_cols:
            # Plain name colliding with a gene prefers metadata (R tip)
            out.append({"label": g, "col": g, "source": "meta"})
            continue
        if g in assay_feats:
            out.append({"label": g, "col": g, "source": "assay"})
            continue
        out.append({"label": g, "col": g, "source": "missing"})
    return out


def gene_plot(
    x: SodaObject | str | Path,
    *,
    genes: list[str] | str | None = None,
    gene: list[str] | str | None = None,
    modality: str = "rna",
    assay_name: str = "data",
    reduction: str | None = None,
    scale_rows: bool = True,
    plot_type: str = "scatter",
    cell_size: float = 0.2,
    cell_transparency: float = 0.7,
    out_file: str | Path | None = "gene_plot.png",
) -> Path:
    """Feature plot aligned with iCellR2 ``gene.plot``.

    Supports ``meta:COL`` and plain ``cell_data`` column names (R 2.0.26).
    ``reduction`` is any SODA embedding folder. If ``plot_type`` is an
    embedding name (``umap``, ``knetl``, ``aligned_umap``, …) it is treated
    as the reduction (R tip ``plot.type``). Style kinds: ``scatter`` /
    ``violin`` / ``boxplot`` / ``barplot``.
    """
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .object_utils import load_assay_matrix

    obj = as_obj(x)
    raw = genes if genes is not None else gene
    if raw is None:
        raise ValueError("Pass genes= or gene= (ids and/or meta:COL).")
    if isinstance(raw, str):
        requested = [g.strip() for g in raw.split(",") if g.strip()]
    else:
        requested = [str(g).strip() for g in raw if str(g).strip()]

    cd0 = obj.cell_data
    meta_cols = set(map(str, cd0.columns)) if cd0 is not None and not cd0.empty else set()

    # Resolve plot_type vs reduction (R tip: plot.type can be embedding name)
    emb_names = {
        "umap", "pca", "tsne", "knetl", "cgumap", "cgpca", "ptumap",
        "aligned_umap", "aligned_pca", "aligned_tsne", "aligned_knetl", "aligned_cgumap",
    }
    pt = str(plot_type).lower()
    style_aliases = {"box": "boxplot", "bar": "barplot", "auto": "scatter", "scatter": "scatter"}
    if pt in emb_names:
        reduction = pt if reduction is None else reduction
        style = "scatter"
    else:
        style = style_aliases.get(pt, pt)
        if reduction is None:
            reduction = "umap"
    if style not in ("scatter", "violin", "boxplot", "barplot"):
        raise ValueError("plot_type must be scatter/violin/boxplot/barplot or an embedding name.")

    need_assay = True
    resolved_preview = _gene_plot_resolve_ids(
        requested, meta_cols=meta_cols, assay_feats=set()
    )
    if resolved_preview and all(r["source"] == "meta" for r in resolved_preview):
        need_assay = False
        mat, feats, acells = None, [], []
        if "cell_id" in cd0.columns:
            acells = cd0["cell_id"].astype(str).tolist()
        else:
            acells = cd0.index.astype(str).tolist()
    else:
        mat, feats, acells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)

    fmap = {f: i for i, f in enumerate(feats)}
    resolved = _gene_plot_resolve_ids(
        requested, meta_cols=meta_cols, assay_feats=set(fmap)
    )
    missing = [r["label"] for r in resolved if r["source"] == "missing"]
    resolved = [r for r in resolved if r["source"] != "missing"]
    if missing:
        print(f"gene_plot: not found (skipped): {', '.join(missing)}", flush=True)
    if not resolved:
        raise ValueError("None of the requested genes/meta columns were found.")

    has_meta = any(r["source"] == "meta" for r in resolved)
    has_assay = any(r["source"] == "assay" for r in resolved)
    if has_meta and has_assay:
        # Allow mix of continuous meta + genes; reject discrete meta with genes
        for r in resolved:
            if r["source"] != "meta":
                continue
            col = r["col"]
            series = cd0[col]
            if series.dtype == object or str(series.dtype).startswith("string"):
                # known continuous numeric-like colnames ok if convertible
                if col not in {
                    "nGenes", "UMIs", "mito.percent", "doublet.score",
                } and not pd.api.types.is_numeric_dtype(series):
                    raise ValueError(
                        "Cannot mix discrete meta columns with assay genes in one gene_plot call."
                    )

    do_scale = bool(scale_rows) and not has_meta  # R: no z-score for meta-only / meta plots

    def _values_for(r: dict, cell_order: list[str]) -> np.ndarray:
        if r["source"] == "meta":
            cd = cd0.set_index("cell_id", drop=False) if "cell_id" in cd0.columns else cd0
            vals = pd.to_numeric(cd.loc[cell_order, r["col"]], errors="coerce").to_numpy(dtype=float)
            return vals
        assert mat is not None
        cmap_local = {c: i for i, c in enumerate(acells)}
        idx = [cmap_local[c] for c in cell_order]
        return _log2p1(np.asarray(mat[fmap[r["col"]], idx].todense()).ravel())

    if style != "scatter":
        if has_meta:
            raise ValueError("Discrete/meta columns are only supported for embedding scatter.")
        if "cluster_id" not in obj.cell_data.columns:
            raise ValueError("violin, boxplot, and barplot need cluster_id. Run iclust() first.")
        cd = obj.cell_data.set_index("cell_id", drop=False)
        keep = [i for i, c in enumerate(acells) if c in cd.index]
        cell_order = [acells[i] for i in keep]
        cl = cd.loc[cell_order, "cluster_id"].astype(str).to_numpy()
        labels = _cluster_order(cl)
        n = len(resolved)
        ncols = min(3, n)
        nrows = int(math.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.8 * ncols, 3.6 * nrows), squeeze=False
        )
        fig.patch.set_facecolor("white")
        if n > 1:
            fig.suptitle("Gene expression", fontweight="bold", color="#2C2C2C", fontsize=13)
        for i, r in enumerate(resolved):
            vals = _values_for(r, cell_order)
            groups = [vals[cl == lab] for lab in labels]
            _draw_grouped(
                axes[i // ncols][i % ncols],
                groups,
                labels,
                style,
                r["label"],
                "log2 expression",
            )
        for j in range(n, nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)
        path = _out(obj, out_file, f"gene_{style}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return path

    emb_path = obj.root / "reductions" / str(reduction) / "cell_embeddings.h5"
    if not emb_path.is_file():
        raise FileNotFoundError(f"No embeddings at {emb_path}")
    emb, cells, _ = read_dense_h5(emb_path)
    amap = {c: i for i, c in enumerate(acells)}
    keep_cells = [i for i, c in enumerate(cells) if c in amap]
    if not keep_cells and has_meta and not need_assay:
        # meta-only: align embedding cells to cell_data
        cd = cd0.set_index("cell_id", drop=False) if "cell_id" in cd0.columns else cd0
        keep_cells = [i for i, c in enumerate(cells) if c in cd.index]
        cell_order = [cells[i] for i in keep_cells]
        emb = emb[keep_cells, :]
    else:
        cell_order = [acells[amap[cells[i]]] for i in keep_cells]
        # map embedding cells through assay cell ids
        cell_order = [cells[i] for i in keep_cells]
        emb = emb[keep_cells, :]

    n = len(resolved)
    cmap = _expr_cmap()
    ncols = min(3, n)
    nrows = int(math.ceil(n / ncols))
    pt_s = max(0.4, float(cell_size) * 8.0)
    ink, mute = "#2C2C2C", "#6B6B6B"
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.8 * ncols, 3.5 * nrows), squeeze=False
    )
    fig.patch.set_facecolor("white")
    if n > 1:
        fig.suptitle("Gene expression", fontweight="bold", color=ink, fontsize=13, y=0.995)
    last_sc = None
    cname = "expr"
    for i, r in enumerate(resolved):
        ax = axes[i // ncols][i % ncols]
        vals = _values_for(r, cell_order)
        use_z = do_scale and r["source"] == "assay" and vals.size > 1
        if use_z:
            vals_plot = _positive_z_01(_r_zscore(vals))
            sc = ax.scatter(
                emb[:, 0], emb[:, 1], c=vals_plot, s=pt_s, cmap=cmap,
                vmin=0.0, vmax=1.0, alpha=float(cell_transparency),
                linewidths=0, rasterized=True,
            )
            last_sc = sc
            cname = "z"
        else:
            finite = vals[np.isfinite(vals)]
            if finite.size:
                lo, hi = np.quantile(finite, [0.01, 0.99])
            else:
                lo, hi = 0.0, 1.0
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals) + 1e-8)
            sc = ax.scatter(
                emb[:, 0], emb[:, 1], c=vals, s=pt_s, cmap=cmap,
                vmin=lo, vmax=hi, alpha=float(cell_transparency),
                linewidths=0, rasterized=True,
            )
            last_sc = sc
            cname = r["col"] if r["source"] == "meta" else "expr"
        title = r["label"]
        if r["source"] == "meta" and not title.lower().startswith("meta:"):
            title = f"meta:{r['col']}"
        ax.set_title(title, fontsize=11, fontweight="bold", color=ink)
        ax.set_xlabel(f"{reduction}1", color=ink, fontsize=11)
        ax.set_ylabel(f"{reduction}2", color=ink, fontsize=11)
        _open_axes(ax, ink=ink, mute=mute)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    fig.tight_layout()
    if last_sc is not None:
        cbar = fig.colorbar(last_sc, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        cbar.set_label(cname, fontsize=10)
        cbar.outline.set_visible(False)
    path = _out(obj, out_file, "gene_plot.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _pt_vector_field(
    xy: np.ndarray,
    pt: np.ndarray,
    *,
    grid_n: int = 50,
    min_cells: int = 12,
    smooth: int = 1,
    field_smooth: int = 3,
):
    """Local-regression unit vector field of Pseudotime (iCellR2 parity)."""
    xr = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    yr = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    xspan = max(xr[1] - xr[0], 1e-8)
    yspan = max(yr[1] - yr[0], 1e-8)
    pad = 1e-8
    gx = np.clip(((xy[:, 0] - xr[0]) / (xspan + pad) * grid_n).astype(int), 0, grid_n - 1)
    gy = np.clip(((xy[:, 1] - yr[0]) / (yspan + pad) * grid_n).astype(int), 0, grid_n - 1)
    bins: dict[tuple[int, int], list[int]] = {}
    for i, (a, b) in enumerate(zip(gx, gy)):
        bins.setdefault((int(a), int(b)), []).append(i)

    vx = np.full((grid_n, grid_n), np.nan)
    vy = np.full((grid_n, grid_n), np.nan)
    dens = np.zeros((grid_n, grid_n), dtype=int)
    for ix in range(grid_n):
        for iy in range(grid_n):
            ids: list[int] = []
            for dx in range(-smooth, smooth + 1):
                for dy in range(-smooth, smooth + 1):
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < grid_n and 0 <= jy < grid_n:
                        ids.extend(bins.get((jx, jy), []))
            dens[ix, iy] = len(bins.get((ix, iy), []))
            if len(ids) < min_cells:
                continue
            X = np.column_stack([np.ones(len(ids)), xy[ids, 0], xy[ids, 1]])
            yv = pt[ids]
            try:
                coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
            except Exception:
                continue
            ax, ay = float(coef[1]), float(coef[2])
            nrm = np.hypot(ax, ay)
            if not np.isfinite(nrm) or nrm < 1e-12:
                continue
            vx[ix, iy] = ax / nrm
            vy[ix, iy] = ay / nrm

    for _ in range(max(0, int(field_smooth))):
        vx2 = vx.copy()
        vy2 = vy.copy()
        for ix in range(grid_n):
            for iy in range(grid_n):
                xs = slice(max(0, ix - 1), min(grid_n, ix + 2))
                ys = slice(max(0, iy - 1), min(grid_n, iy + 2))
                bx = vx[xs, ys]
                by = vy[xs, ys]
                ok = np.isfinite(bx) & np.isfinite(by)
                if not np.any(ok):
                    continue
                sx = float(np.mean(bx[ok]))
                sy = float(np.mean(by[ok]))
                nrm = np.hypot(sx, sy)
                if not np.isfinite(nrm) or nrm < 1e-12:
                    continue
                vx2[ix, iy] = sx / nrm
                vy2[ix, iy] = sy / nrm
        vx, vy = vx2, vy2

    pos = dens[dens > 0]
    dens_cut = max(1, int(np.quantile(pos, 0.15))) if pos.size else 1
    mask = (dens >= dens_cut) & np.isfinite(vx) & np.isfinite(vy)
    xc = xr[0] + (np.arange(grid_n) + 0.5) / grid_n * xspan
    yc = yr[0] + (np.arange(grid_n) + 0.5) / grid_n * yspan
    return {
        "vx": vx,
        "vy": vy,
        "mask": mask,
        "dens": dens,
        "xc": xc,
        "yc": yc,
        "xr": xr,
        "yr": yr,
        "xspan": xspan,
        "yspan": yspan,
        "grid_n": grid_n,
        "pad": pad,
    }


def _pt_interp_field(field: dict, px: float, py: float):
    xr, yr = field["xr"], field["yr"]
    xspan, yspan, pad = field["xspan"], field["yspan"], field["pad"]
    grid_n = field["grid_n"]
    vx, vy, mask = field["vx"], field["vy"], field["mask"]
    if px < xr[0] or px > xr[1] or py < yr[0] or py > yr[1]:
        return None
    fx = (px - xr[0]) / (xspan + pad) * grid_n
    fy = (py - yr[0]) / (yspan + pad) * grid_n
    i0 = int(np.clip(np.floor(fx), 0, grid_n - 2))
    j0 = int(np.clip(np.floor(fy), 0, grid_n - 2))
    i1, j1 = i0 + 1, j0 + 1
    if not (mask[i0, j0] or mask[i1, j0] or mask[i0, j1] or mask[i1, j1]):
        return None
    tx, ty = fx - i0, fy - j0

    def grab(i, j):
        if not mask[i, j]:
            return 0.0, 0.0, 0.0
        return float(vx[i, j]), float(vy[i, j]), 1.0

    a, b, c0, d = grab(i0, j0), grab(i1, j0), grab(i0, j1), grab(i1, j1)
    w00 = (1 - tx) * (1 - ty)
    w10 = tx * (1 - ty)
    w01 = (1 - tx) * ty
    w11 = tx * ty
    wx = w00 * a[0] + w10 * b[0] + w01 * c0[0] + w11 * d[0]
    wy = w00 * a[1] + w10 * b[1] + w01 * c0[1] + w11 * d[1]
    ww = w00 * a[2] + w10 * b[2] + w01 * c0[2] + w11 * d[2]
    if ww < 1e-6:
        return None
    nrm = np.hypot(wx, wy)
    if not np.isfinite(nrm) or nrm < 1e-12:
        return None
    return wx / nrm, wy / nrm


def _pt_integrate_streams(
    field: dict,
    *,
    n_streams: int = 220,
    stream_step: float = 0.006,
    stream_steps: int = 55,
    stream_backward: int = 20,
    arrow_every: int = 8,
    seed: int = 1,
):
    rng = np.random.default_rng(seed)
    mask = field["mask"]
    dens = field["dens"]
    xc, yc = field["xc"], field["yc"]
    xspan, yspan = field["xspan"], field["yspan"]
    grid_n = field["grid_n"]
    seed_ix = np.argwhere(mask)
    if seed_ix.shape[0] < 1:
        raise ValueError("No vector field — cannot draw streams.")
    seed_w = dens[seed_ix[:, 0], seed_ix[:, 1]].astype(float)
    seed_w = np.maximum(seed_w, 1.0)
    seed_w = seed_w / seed_w.sum()
    n_seed = max(1, min(int(n_streams), seed_ix.shape[0]))
    pick = rng.choice(seed_ix.shape[0], size=n_seed, replace=False, p=seed_w)
    step_len = stream_step * min(xspan, yspan)

    def trace(x0, y0, steps, sign):
        xs = [float(x0)]
        ys = [float(y0)]
        for _ in range(int(steps)):
            vv = _pt_interp_field(field, xs[-1], ys[-1])
            if vv is None:
                break
            mid = _pt_interp_field(
                field,
                xs[-1] + sign * 0.5 * step_len * vv[0],
                ys[-1] + sign * 0.5 * step_len * vv[1],
            )
            if mid is None:
                xs.append(xs[-1] + sign * step_len * vv[0])
                ys.append(ys[-1] + sign * step_len * vv[1])
                break
            xs.append(xs[-1] + sign * step_len * mid[0])
            ys.append(ys[-1] + sign * step_len * mid[1])
        return xs, ys

    paths = []
    tips = []
    for s, pi in enumerate(pick, start=1):
        ix, iy = int(seed_ix[pi, 0]), int(seed_ix[pi, 1])
        x0 = xc[ix] + rng.uniform(-0.4, 0.4) * (xspan / grid_n)
        y0 = yc[iy] + rng.uniform(-0.4, 0.4) * (yspan / grid_n)
        bx, by = trace(x0, y0, stream_backward, -1) if stream_backward > 0 else ([x0], [y0])
        fx, fy = trace(x0, y0, stream_steps, 1)
        bx, by = bx[::-1], by[::-1]
        if len(bx) > 1:
            bx, by = bx[:-1], by[:-1]
        else:
            bx, by = [], []
        xs = bx + fx
        ys = by + fy
        if len(xs) < 3:
            continue
        t01 = np.linspace(0.0, 1.0, len(xs))
        paths.append((s, xs, ys, t01))
        if arrow_every > 0 and len(xs) >= arrow_every + 2:
            for ii in range(arrow_every, len(xs) - 1, arrow_every):
                i0 = max(0, ii - 2)
                tips.append((xs[i0], ys[i0], xs[ii], ys[ii]))
    if not paths:
        raise ValueError("Failed to integrate streamlines.")
    return paths, tips


def pseudotime_arrows(
    x: SodaObject | str | Path,
    *,
    reduction: str = "umap",
    col_by: str = "cluster_id",
    pt_col: str = "Pseudotime",
    style: str = "both",
    grid_n: int | None = None,
    min_cells: int = 12,
    smooth: int = 1,
    field_smooth: int = 3,
    n_streams: int = 220,
    stream_step: float = 0.006,
    stream_steps: int = 55,
    stream_backward: int = 20,
    stream_width: float = 0.25,
    stream_taper: bool = True,
    arrow_scale: float = 1.0,
    arrow_color: str = "#1A1A1A",
    arrow_alpha: float = 0.85,
    arrow_size: float = 0.35,
    arrow_every: int = 8,
    cell_size: float = 0.3,
    cell_transparency: float = 0.45,
    anno_clust: bool = True,
    seed: int = 1,
    out_file: str | Path | None = "pseudotime_arrows.png",
) -> Path:
    """Pseudotime stream / grid arrows on a 2D embedding (iCellR2 parity).

    ``style`` is ``both`` (stream | arrows side by side), ``stream``, or
    ``arrows``. Vectors come from a local linear fit of Pseudotime on the
    embedding, not a raw grid gradient, so empty space stays empty.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb

    obj = as_obj(x)
    style = str(style).lower()
    if style not in ("both", "stream", "arrows"):
        raise ValueError("style must be both, stream, or arrows.")
    alias = {"clusters": "cluster_id", "cluster": "cluster_id", "conditions": "condition_id"}
    col_by = alias.get(str(col_by), str(col_by))
    if pt_col not in obj.cell_data.columns:
        raise ValueError(f"No '{pt_col}' in cell_data. Run run_pseudotime() first.")

    emb, cells, cols = read_dense_h5(obj.root / "reductions" / reduction / "cell_embeddings.h5")
    cd = obj.cell_data.set_index("cell_id", drop=False)
    keep = [i for i, c in enumerate(cells) if c in cd.index]
    emb = np.asarray(emb[keep, :2], dtype=float)
    cells = [cells[i] for i in keep]
    pt = cd.loc[cells, pt_col].to_numpy(dtype=float)
    ok = np.isfinite(pt) & np.isfinite(emb[:, 0]) & np.isfinite(emb[:, 1])
    emb, pt, cells = emb[ok], pt[ok], [c for c, k in zip(cells, ok) if k]
    if emb.shape[0] < 10:
        raise ValueError("Too few finite Pseudotime / embedding values.")

    color = cd.loc[cells, col_by] if col_by in cd.columns else pd.Series(["na"] * len(cells))
    styles = ("stream", "arrows") if style == "both" else (style,)
    n_panel = len(styles)
    fig, axes = plt.subplots(1, n_panel, figsize=(7 * n_panel, 6), squeeze=False)
    fig.patch.set_facecolor("white")
    axes = axes[0]
    ink, mute = "#2C2C2C", "#6B6B6B"
    xlab = cols[0] if cols else f"{reduction}1"
    ylab = cols[1] if len(cols) > 1 else f"{reduction}2"
    rgb = to_rgb(arrow_color)

    for ax, st in zip(axes, styles):
        gn = int(grid_n) if grid_n is not None else (50 if st == "stream" else 45)
        field = _pt_vector_field(
            emb,
            pt,
            grid_n=gn,
            min_cells=min_cells,
            smooth=smooth,
            field_smooth=field_smooth,
        )
        _draw_cluster_ax(
            ax,
            emb,
            color,
            title=f"{reduction.upper()} + {pt_col} {st}",
            xlab=xlab,
            ylab=ylab,
            col_by=col_by,
            point_size=_mpl_point_size(cell_size),
            show_legend=(st == styles[0]),
            anno_clust=anno_clust,
        )
        for coll in ax.collections:
            coll.set_alpha(cell_transparency)

        if st == "arrows":
            step = 0.55 * min(field["xspan"], field["yspan"]) / field["grid_n"] * arrow_scale
            xs, ys, us, vs = [], [], [], []
            for ix in range(field["grid_n"]):
                for iy in range(field["grid_n"]):
                    if not field["mask"][ix, iy]:
                        continue
                    xs.append(field["xc"][ix])
                    ys.append(field["yc"][iy])
                    us.append(float(field["vx"][ix, iy]) * step)
                    vs.append(float(field["vy"][ix, iy]) * step)
            if xs:
                ax.quiver(
                    xs,
                    ys,
                    us,
                    vs,
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    color=arrow_color,
                    alpha=arrow_alpha,
                    width=0.003 * arrow_size / 0.35,
                    headwidth=3.5,
                    headlength=4.0,
                    headaxislength=3.5,
                    minlength=0.0,
                    zorder=5,
                )
        else:
            paths, tips = _pt_integrate_streams(
                field,
                n_streams=n_streams,
                stream_step=stream_step,
                stream_steps=stream_steps,
                stream_backward=stream_backward,
                arrow_every=arrow_every,
                seed=seed,
            )
            segs = []
            widths = []
            alphas = []
            for _, xs, ys, t01 in paths:
                for i in range(len(xs) - 1):
                    segs.append([(xs[i], ys[i]), (xs[i + 1], ys[i + 1])])
                    t2 = float(t01[i + 1])
                    if stream_taper:
                        alphas.append(arrow_alpha * (0.25 + 0.75 * t2))
                        widths.append(stream_width * (0.35 + 0.65 * t2) * 2.5)
                    else:
                        alphas.append(arrow_alpha)
                        widths.append(stream_width * 2.5)
            if segs:
                lc = LineCollection(
                    segs,
                    colors=[(*rgb, a) for a in alphas],
                    linewidths=widths,
                    capstyle="round",
                    zorder=5,
                )
                ax.add_collection(lc)
            if tips:
                tx0, ty0, tx1, ty1 = zip(*tips)
                ax.quiver(
                    tx0,
                    ty0,
                    np.asarray(tx1) - np.asarray(tx0),
                    np.asarray(ty1) - np.asarray(ty0),
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    color=arrow_color,
                    alpha=arrow_alpha,
                    width=0.002,
                    headwidth=4.0,
                    headlength=5.0,
                    headaxislength=4.0,
                    minlength=0.0,
                    zorder=6,
                )
        ax.set_aspect("equal", adjustable="box")
        _open_axes(ax, ink=ink, mute=mute)

    path = _out(obj, out_file, "pseudotime_arrows.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def doublets_plot(
    x: SodaObject | str | Path,
    *,
    out_name: str | Path = "doublets_plot",
    format: str | list[str] = ("png", "html"),
    group_by: str = "condition_id",
    max_cells: int = 500000,
    bins: int = 60,
    width: float = 12,
    height: float = 10,
    dpi: int = 300,
    seed: int = 1,
    verbose: bool = True,
) -> dict[str, Path]:
    """2×2 doublet diagnostics (iCellR2 ``doublets.plot``).

    Panels: nGenes×log10(UMI) by score, score by group, nGenes×UMI by score,
    score histogram. Auto-merges ``metadata/qc/doublets.tsv`` when needed.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from .doublets import ensure_doublet_cols, load_doublets_threshold

    obj = as_obj(x)
    obj, _loaded, _path = ensure_doublet_cols(obj, persist=True)
    cd = obj.cell_data.copy()
    if cd.empty:
        raise ValueError("'cell_data' is empty.")
    need = ["doublet.score", "nGenes", "UMIs"]
    miss = [c for c in need if c not in cd.columns]
    if miss:
        raise ValueError(
            f"Missing columns in cell_data: {miss}. "
            "Run qc_stats() and run_doublets() (or keep metadata/qc/doublets.tsv)."
        )
    if "doublet" not in cd.columns:
        cd["doublet"] = pd.NA
    if group_by not in cd.columns:
        cd[group_by] = "all"
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)

    cond = cd[group_by].astype(str).to_numpy()
    cond = np.where((cond == "nan") | (cond == "") | (cond == "None"), "all", cond)
    scores = pd.to_numeric(cd["doublet.score"], errors="coerce").to_numpy(dtype=float)
    scores = np.clip(scores, 0.0, 1.0)
    umis = pd.to_numeric(cd["UMIs"], errors="coerce").to_numpy(dtype=float)
    ngenes = pd.to_numeric(cd["nGenes"], errors="coerce").to_numpy(dtype=float)
    dbl = cd["doublet"].astype(str).to_numpy()
    dbl = np.where(np.isin(dbl, ["singlet", "doublet"]), dbl, None)

    df = pd.DataFrame(
        {
            "cell_id": cd["cell_id"].astype(str).to_numpy(),
            "condition_id": cond,
            "nGenes": ngenes,
            "UMIs": umis,
            "doublet.score": scores,
            "doublet": dbl,
            "log10_UMI": np.log10(np.maximum(umis, 1.0)),
        }
    )
    df = df.dropna(subset=["nGenes", "UMIs", "doublet.score"])

    n_all = len(df)
    if n_all > int(max_cells):
        rng = np.random.default_rng(int(seed))
        keep = rng.choice(n_all, size=int(max_cells), replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)

    called = df["doublet"].astype(str).eq("doublet").to_numpy()
    n_call = int(called.sum())
    pct = 100.0 * n_call / max(len(df), 1)
    thr = load_doublets_threshold(obj)
    if thr is None and n_call > 0:
        thr = float(np.nanmin(df.loc[called, "doublet.score"]))

    stem = Path(out_name)
    if stem.suffix.lower() in {".html", ".pdf", ".png", ".svg"}:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(format, str):
        formats = [format.lower()]
    else:
        formats = [str(f).lower() for f in format]
    formats = list(dict.fromkeys(formats))
    ok = {"html", "pdf", "png", "svg"}
    bad = [f for f in formats if f not in ok]
    if bad:
        raise ValueError(f"Unknown format(s): {bad}. Use: {sorted(ok)}")
    if not formats:
        formats = ["png", "html"]

    score_cmap = LinearSegmentedColormap.from_list(
        "dbl_score", ["#E8E8E8", "#F4A582", "#B2182B"]
    )
    ink = "#1F1F1F"
    written: dict[str, Path] = {}

    def _static_figure():
        fig, axes = plt.subplots(2, 2, figsize=(width, height))
        ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        sc = ax_a.scatter(
            df["nGenes"], df["log10_UMI"], c=df["doublet.score"],
            s=4, cmap=score_cmap, vmin=0, vmax=1, linewidths=0, alpha=0.75,
        )
        if n_call:
            ax_a.scatter(
                df.loc[called, "nGenes"], df.loc[called, "log10_UMI"],
                s=12, facecolors="none", edgecolors="#1B1B1B", linewidths=0.6,
            )
        fig.colorbar(sc, ax=ax_a, fraction=0.046, pad=0.04).set_label("score", color=ink)
        thr_txt = f"thr={thr:.3g}" if thr is not None and np.isfinite(thr) else "thr=NA"
        ax_a.set_title(
            f"nGenes × log10(UMI)  ·  {n_call} called ({pct:.1f}%)  ·  {thr_txt}",
            loc="left", fontsize=9, fontweight="bold", color=ink,
        )
        ax_a.set_xlabel("nGenes")
        ax_a.set_ylabel("log10(UMI)")

        order = list(dict.fromkeys(df["condition_id"].astype(str)))
        data = [df.loc[df["condition_id"] == c, "doublet.score"].to_numpy() for c in order]
        ax_b.boxplot(data, showfliers=False)
        ax_b.set_xticks(range(1, len(order) + 1))
        ax_b.set_xticklabels(order, rotation=35, ha="right")
        if thr is not None and np.isfinite(thr):
            ax_b.axhline(thr, color="#B2182B", ls="--", lw=1)
        ax_b.set_ylim(0, 1)
        ax_b.set_title("Score by group", loc="left", fontsize=9, fontweight="bold", color=ink)

        sc2 = ax_c.scatter(
            df["nGenes"], df["UMIs"], c=df["doublet.score"],
            s=4, cmap=score_cmap, vmin=0, vmax=1, linewidths=0, alpha=0.75,
        )
        if n_call:
            ax_c.scatter(
                df.loc[called, "nGenes"], df.loc[called, "UMIs"],
                s=12, facecolors="none", edgecolors="#1B1B1B", linewidths=0.6,
            )
        fig.colorbar(sc2, ax=ax_c, fraction=0.046, pad=0.04).set_label("score", color=ink)
        ax_c.set_title("nGenes × UMIs", loc="left", fontsize=9, fontweight="bold", color=ink)
        ax_c.set_xlabel("nGenes")
        ax_c.set_ylabel("UMIs")

        ax_d.hist(
            [df.loc[~called, "doublet.score"], df.loc[called, "doublet.score"]],
            bins=int(bins), stacked=True, color=["#BDBDBD", "#1B1B1B"], label=["other", "called"],
        )
        if thr is not None and np.isfinite(thr):
            ax_d.axvline(thr, color="#B2182B", ls="--", lw=1)
        ax_d.set_xlim(0, 1)
        ax_d.set_title("Score histogram", loc="left", fontsize=9, fontweight="bold", color=ink)
        ax_d.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        return fig

    static = [f for f in formats if f in {"pdf", "png", "svg"}]
    if static:
        fig = _static_figure()
        for fmt in static:
            fpath = Path(str(stem) + f".{fmt}")
            if fmt == "png":
                fig.savefig(fpath, dpi=dpi, bbox_inches="tight")
            else:
                fig.savefig(fpath, bbox_inches="tight")
            written[fmt] = fpath
        plt.close(fig)

    if "html" in formats:
        # Lightweight HTML: embed PNG if written, else write a small plotly-free page
        fhtml = Path(str(stem) + ".html")
        png = written.get("png")
        if png is None:
            fig = _static_figure()
            png = Path(str(stem) + ".png")
            fig.savefig(png, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            written.setdefault("png", png)
        thr_txt = f"{thr:.4g}" if thr is not None and np.isfinite(thr) else "NA"
        fhtml.write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>doublets.plot</title></head><body>"
            f"<h2>Doublet diagnostics</h2>"
            f"<p>Called {n_call} / {len(df)} ({pct:.1f}%). Threshold={thr_txt}.</p>"
            f"<img src='{png.name}' style='max-width:100%;'/>"
            "</body></html>",
            encoding="utf-8",
        )
        written["html"] = fhtml

    if verbose:
        print(
            f"doublets_plot: called={n_call}/{len(df)} ({pct:.1f}%) "
            f"wrote={', '.join(p.name for p in written.values())}",
            flush=True,
        )
    return written


def stats_plot(
    x: SodaObject | str | Path,
    *,
    out_name: str | Path | None = None,
    out_file: str | Path | None = None,
    format: str | list[str] = "html",
    min_genes: float = 200,
    min_umis: float = 500,
    max_mito: float = 0.1,
    group_by: str = "condition_id",
    max_cells: int = 500000,
    width: float = 12,
    height: float = 9,
    dpi: int = 300,
    seed: int = 1,
) -> dict[str, Path]:
    """QC dashboard (HTML filter explorer + optional static PDF/PNG/SVG).

    Replaces the older 3-panel matplotlib QC plot. Default writes interactive
    HTML; set ``format`` to include ``pdf`` / ``png`` / ``svg`` for the
    publication-style multi-panel figure (same layout as iCellR2).

    Parameters
    ----------
    out_name, out_file
        Output path prefix (no extension). ``out_file`` is accepted as an alias
        of ``out_name`` for older call sites.
    format
        One or more of ``html``, ``pdf``, ``png``, ``svg``. Default ``html``.
    """
    obj = as_obj(x)
    cd = obj.cell_data
    need = ["nGenes", "UMIs", "mito.percent"]
    miss = [c for c in need if c not in cd.columns]
    if miss:
        raise ValueError(f"Missing QC columns in cell_data: {miss}. Run qc_stats().")

    if group_by in cd.columns:
        cond = cd[group_by].astype(str).to_numpy()
    else:
        cond = np.full(len(cd), "all", dtype=object)
    cond = np.where((cond == "nan") | (cond == "") | (cond == "None"), "all", cond)

    df = pd.DataFrame(
        {
            "cell_id": cd.index.astype(str).to_numpy(),
            "condition_id": cond,
            "nGenes": pd.to_numeric(cd["nGenes"], errors="coerce").to_numpy(),
            "UMIs": pd.to_numeric(cd["UMIs"], errors="coerce").to_numpy(),
            "mito.percent": pd.to_numeric(cd["mito.percent"], errors="coerce").to_numpy(),
        }
    )
    df = df.dropna(subset=["nGenes", "UMIs", "mito.percent"])

    n_all = len(df)
    if n_all > int(max_cells):
        rng = np.random.default_rng(int(seed))
        keep = rng.choice(n_all, size=int(max_cells), replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)

    stem = out_name if out_name is not None else out_file
    if stem is None:
        stem = obj.root / "plots" / "stats_plot"
    stem = Path(stem)
    # strip extension if user passed one
    if stem.suffix.lower() in {".html", ".pdf", ".png", ".svg"}:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(format, str):
        formats = [format.lower()]
    else:
        formats = [str(f).lower() for f in format]
    formats = list(dict.fromkeys(formats))
    ok = {"html", "pdf", "png", "svg"}
    bad = [f for f in formats if f not in ok]
    if bad:
        raise ValueError(f"Unknown format(s): {bad}. Use: {sorted(ok)}")
    if not formats:
        formats = ["html"]

    order = _qc_cond_levels(df["condition_id"].to_numpy())
    filters = {
        "min_genes": float(min_genes),
        "min_umis": float(min_umis),
        "max_mito": float(max_mito),
    }
    written: dict[str, Path] = {}

    if "html" in formats:
        fhtml = Path(str(stem) + ".html")
        _qc_write_html(df, order, filters, fhtml)
        written["html"] = fhtml

    static = [f for f in formats if f in {"pdf", "png", "svg"}]
    if static:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = _qc_static_figure(df, order, width=width, height=height)
        for fmt in static:
            fpath = Path(str(stem) + f".{fmt}")
            if fmt == "png":
                fig.savefig(fpath, dpi=dpi, bbox_inches="tight")
            else:
                fig.savefig(fpath, bbox_inches="tight")
            written[fmt] = fpath
        plt.close(fig)

    return written


def qc_dashboard(*args, **kwargs) -> dict[str, Path]:
    """Alias for :func:`stats_plot`."""
    return stats_plot(*args, **kwargs)


def _qc_cond_levels(x) -> list[str]:
    u = [str(v) for v in pd.unique(x) if str(v) not in {"nan", "", "None"}]
    if not u:
        return ["all"]
    if all(__import__("re").fullmatch(r"-?[0-9]+", v) for v in u):
        return [str(v) for v in sorted(int(v) for v in u)]
    return sorted(u)


def _qc_sample_cols(n: int) -> list[str]:
    base = [
        "#4C78A8", "#F58518", "#54A24B", "#E45756",
        "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
        "#BAB0AC", "#1F7A6C", "#6B5B95", "#D4A373",
    ]
    if n <= len(base):
        return base[:n]
    return [base[i % len(base)] for i in range(n)]


def _qc_write_html(df: pd.DataFrame, order: list[str], filters: dict, path: Path) -> None:
    import json
    from ._qc_dash_html import QC_DASH_HTML_TEMPLATE

    n_genes = df["nGenes"].to_numpy()
    umis = df["UMIs"].to_numpy()
    rows = [
        {
            "cell_id": str(r["cell_id"]),
            "condition_id": str(r["condition_id"]),
            "nGenes": float(r["nGenes"]),
            "UMIs": float(r["UMIs"]),
            "mito.percent": float(r["mito.percent"]),
        }
        for _, r in df.iterrows()
    ]
    payload = {
        "qc": rows,
        "condition_order": order,
        "qc_filters": {
            "defaults": {
                "min_genes": filters["min_genes"],
                "min_umis": filters["min_umis"],
                "max_mito": filters["max_mito"],
            },
            "ranges": {
                "min_genes": {
                    "min": 0,
                    "max": float(max(500, np.quantile(n_genes, 0.995))),
                    "step": 10,
                },
                "min_umis": {
                    "min": 0,
                    "max": float(max(1000, np.quantile(umis, 0.995))),
                    "step": 50,
                },
                "max_mito": {"min": 0, "max": 0.25, "step": 0.005},
            },
            "note": "Interactive QC filter explorer",
        },
    }
    js = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    path.write_text(QC_DASH_HTML_TEMPLATE.replace("__JSON__", js), encoding="utf-8")


def _qc_static_figure(df: pd.DataFrame, order: list[str], *, width: float, height: float):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, mute = "#1F1F1F", "#6E6E6E"
    cols = _qc_sample_cols(len(order))
    n_cond = max(1, len(order))
    box_w = max(0.18, min(0.42, 1.15 / n_cond))
    jit_w = max(0.03, min(0.14, 0.45 / n_cond))
    pt_size = 6 if n_cond <= 4 else (4 if n_cond <= 8 else 3)

    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    ax_sc, ax_g, ax_u, ax_m = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    cmap = LinearSegmentedColormap.from_list(
        "mito", ["#E8E8E8", "#F4A582", "#B2182B"]
    )
    sc = ax_sc.scatter(
        df["nGenes"], df["UMIs"], c=df["mito.percent"],
        s=4, cmap=cmap, linewidths=0, alpha=0.75,
    )
    cb = fig.colorbar(sc, ax=ax_sc, fraction=0.046, pad=0.04)
    cb.set_label("mito%", color=ink)
    ax_sc.set_title("UMI × genes", loc="left", fontweight="bold", color=ink)
    ax_sc.set_xlabel("nGenes", color=ink)
    ax_sc.set_ylabel("UMIs", color=ink)

    def _box(ax, yvar, title, ylab):
        data = [df.loc[df["condition_id"] == c, yvar].to_numpy() for c in order]
        pos = list(range(1, len(order) + 1))
        parts = ax.violinplot(data, positions=pos, showextrema=False, widths=0.9)
        for i, b in enumerate(parts["bodies"]):
            b.set_facecolor(cols[i % len(cols)])
            b.set_edgecolor(ink)
            b.set_alpha(0.35)
            b.set_linewidth(0.6)
        bp = ax.boxplot(
            data, positions=pos, widths=box_w, patch_artist=True, showfliers=False,
            medianprops=dict(color=ink, linewidth=1),
            whiskerprops=dict(color=ink, linewidth=0.8),
            capprops=dict(color=ink, linewidth=0.8),
            boxprops=dict(facecolor="white", edgecolor=ink, alpha=0.95, linewidth=0.8),
        )
        rng = np.random.default_rng(1)
        for i, (p, vals) in enumerate(zip(pos, data)):
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-jit_w, jit_w, size=len(vals))
            ax.scatter(
                np.full(len(vals), p) + jitter, vals,
                s=pt_size, c=cols[i % len(cols)], alpha=0.45, linewidths=0, zorder=3,
            )
            ax.scatter([p], [float(np.mean(vals))], marker="D", s=28, c=ink, zorder=4)
        ax.set_xticks(pos)
        angle = 60 if n_cond > 8 else (35 if n_cond > 5 else 0)
        ax.set_xticklabels(order, rotation=angle, ha="right" if angle else "center", fontsize=8, color=mute)
        ax.set_title(title, loc="left", fontweight="bold", color=ink)
        ax.set_ylabel(ylab, color=ink)
        sub = "Single sample" if n_cond == 1 else "By sample"
        ax.text(0.0, 1.02, sub, transform=ax.transAxes, fontsize=8, color=mute, va="bottom")

    _box(ax_g, "nGenes", "Genes / cell", "nGenes")
    _box(ax_u, "UMIs", "UMIs / cell", "UMIs")
    _box(ax_m, "mito.percent", "Mito % / cell", "mito.percent")

    for ax in (ax_sc, ax_g, ax_u, ax_m):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(ink)
            ax.spines[side].set_linewidth(0.9)
        ax.tick_params(colors=mute, labelsize=8)
        ax.grid(False)

    header = f"QC metrics   ·   {len(df):,} cells   ·   {n_cond} sample{'s' if n_cond != 1 else ''}"
    fig.suptitle(header, x=0.01, ha="left", fontsize=11, fontweight="bold", color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def opt_pcs_plot(
    x: SodaObject | str | Path,
    *,
    out_file: str | Path | None = "opt_pcs.png",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    stdev_path = obj.root / "reductions" / "pca" / "stdev.tsv"
    df = pd.read_csv(stdev_path, sep="\t")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(range(1, len(df) + 1), df["stdev"], marker="o", ms=3)
    ax.set_xlabel("PC")
    ax.set_ylabel("stdev")
    ax.set_title("PCA stdev")
    path = _out(obj, out_file, "opt_pcs.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def volcano_ma_plot(
    x: SodaObject | str | Path,
    *,
    de_file: str | Path | None = None,
    modality: str = "rna",
    out_file: str | Path | None = "volcano.png",
    sig_line: float = 0.1,
) -> Path:
    """Volcano plot matching iCellR2 ``volcano.ma.plot`` (direction colours)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    if de_file is None:
        d = obj.root / "metadata" / "diffexp"
        files = sorted(d.glob("*.tsv")) if d.is_dir() else []
        if not files:
            raise FileNotFoundError("No DE table; run run_diff_exp first.")
        de_file = files[-1]
    df = pd.read_csv(de_file, sep="\t")
    # Prefer padj when present (R default sig.value = "padj")
    pcol = "padj" if "padj" in df.columns else (
        "p_val_adj" if "p_val_adj" in df.columns else (
            "pval" if "pval" in df.columns else "p_val"
        )
    )
    lfc_col = "log2FoldChange" if "log2FoldChange" in df.columns else "avg_log2FC"
    lfc = df[lfc_col].to_numpy(dtype=float)
    p = df[pcol].to_numpy(dtype=float)
    p = np.where(np.isfinite(p) & (p > 0), p, np.nan)
    y = -np.log10(np.clip(p, 1e-300, None))
    thr = -np.log10(float(sig_line))
    # R defaults: Treated / Untreated / none
    color = np.full(len(df), "#636363", dtype=object)
    color[(lfc > 0) & (y > thr)] = "#E64B35"
    color[(lfc < 0) & (y > thr)] = "#3182bd"

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("white")
    ax.scatter(lfc, y, c=color, s=14, alpha=0.5, linewidths=0, rasterized=True)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.axhline(thr, color="black", linewidth=0.8)
    ax.set_xlabel("log2 (Fold Change)", fontsize=12)
    ylab = (
        "-log10 (adjusted p-value)"
        if pcol in ("padj", "p_val_adj")
        else "-log10 (p-value)"
    )
    ax.set_ylabel(ylab, fontsize=12)
    ax.set_title("Volcano Plot\nColored by directionality", loc="left", fontsize=14)
    _open_axes(ax)
    path = _out(obj, out_file, "volcano.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def heatmap_gg_plot(
    x: SodaObject | str | Path,
    *,
    genes: list[str] | None = None,
    modality: str = "rna",
    assay_name: str = "data",
    group_by: str = "cells",
    cluster_by: str = "clusters",
    cluster_col: str = "cluster_id",
    max_cells: int = 500000,
    cell_sort: bool = False,
    out_file: str | Path | None = "heatmap.png",
) -> Path:
    """Heatmap of genes (classic cells×genes, or cluster means).

    Default ``group_by="cells"`` matches classic iCellR (genes × cells,
    faceted / ordered by ``cluster_by``). Use ``group_by="clusters"`` for a
    compact mean summary.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    obj = as_obj(x)
    group_by = str(group_by).lower()
    cluster_by = str(cluster_by).lower()

    if group_by in ("clusters", "conditions", "means"):
        # Compact mean heatmap (legacy path)
        avg_path = obj.root / "metadata" / f"{modality}_clust_avg_exp.tsv"
        if not avg_path.is_file():
            from .markers import clust_avg_exp

            obj = clust_avg_exp(obj, modality=modality)
        df = pd.read_csv(avg_path, sep="\t")
        id_col = "feature_id" if "feature_id" in df.columns else (
            "cell_id" if "cell_id" in df.columns else df.columns[0]
        )
        df = df.set_index(id_col)
        for drop in ("cell_id", "feature_id"):
            if drop in df.columns:
                df = df.drop(columns=[drop])
        df = df.apply(pd.to_numeric, errors="coerce")
        if genes:
            genes = [g for g in genes if g in df.index]
            df = df.loc[genes]
        else:
            df = df.head(30)
        if df.shape[0] < 1 or df.shape[1] < 1:
            raise ValueError("No numeric cluster averages to plot.")
        mat = df.to_numpy(dtype=float)
        # TSV already holds cluster means; z-score without a second transform (R scale)
        mu = mat.mean(axis=1, keepdims=True)
        sd = mat.std(axis=1, keepdims=True, ddof=1)
        sd = np.where(sd < 1e-8, 1.0, sd)
        mat = np.clip((mat - mu) / sd, -2.5, 2.5)
        fig, ax = plt.subplots(figsize=(6, max(3, 0.2 * len(df))))
        im = ax.imshow(mat, aspect="auto", cmap=_bwr_cmap(), vmin=-2.5, vmax=2.5)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df.index.astype(str).tolist(), fontsize=6)
        ax.set_xticks(range(df.shape[1]))
        ax.set_xticklabels(df.columns.astype(str).tolist(), rotation=90, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
        path = _out(obj, out_file, "heatmap.png")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return path

    # Classic: genes × cells
    if cluster_col not in obj.cell_data.columns and cluster_by == "clusters":
        raise ValueError(f"No {cluster_col}; run clustering first.")
    from .object_utils import load_assay_matrix

    mat, feats, cells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    cd = obj.cell_data.set_index("cell_id", drop=False)
    idx = [i for i, c in enumerate(cells) if c in cd.index]
    mat = mat[:, idx]
    cells = [cells[i] for i in idx]
    if genes:
        genes = [g for g in genes if g in feats]
    else:
        genes = list(feats[:30])
    if not genes:
        raise ValueError("No genes to plot.")
    fmap = {f: i for i, f in enumerate(feats)}
    gi = [fmap[g] for g in genes]
    sub = mat[gi, :]  # genes × cells

    if cluster_by == "clusters":
        labs = cd.loc[cells, cluster_col].astype(str).to_numpy()
    elif cluster_by == "conditions" and "condition_id" in cd.columns:
        labs = cd.loc[cells, "condition_id"].astype(str).to_numpy()
    else:
        labs = np.array(["all"] * len(cells), dtype=object)

    # order by label
    order = np.argsort(labs, kind="mergesort")
    cells = [cells[i] for i in order]
    labs = labs[order]
    sub = sub[:, order]

    # downsample stratified
    if len(cells) > int(max_cells):
        rng = np.random.default_rng(1)
        keep = []
        for lab in sorted(set(labs.tolist()), key=lambda z: (not str(z).lstrip("-").isdigit(), int(z) if str(z).lstrip("-").isdigit() else z)):
            hit = np.where(labs == lab)[0]
            n_take = max(1, int(round(max_cells * len(hit) / len(cells))))
            if len(hit) > n_take:
                hit = rng.choice(hit, size=n_take, replace=False)
            keep.extend(hit.tolist())
        keep = sorted(keep)[: int(max_cells)]
        cells = [cells[i] for i in keep]
        labs = labs[keep]
        sub = sub[:, keep]

    dens = np.asarray(sub.todense() if hasattr(sub, "todense") else sub, dtype=float)
    dens = _log2p1(dens)
    # z-score genes across cells (same as R scale.rows / scale())
    mu = dens.mean(axis=1, keepdims=True)
    sd = dens.std(axis=1, keepdims=True, ddof=1)
    sd = np.where(sd < 1e-8, 1.0, sd)
    dens = np.clip((dens - mu) / sd, -2.5, 2.5)

    # Numeric-aware cluster / condition order (match R .ic2_factor_sorted)
    def _lab_key(z: str):
        s = str(z)
        return (not s.lstrip("-").isdigit(), int(s) if s.lstrip("-").isdigit() else s)

    uniq = sorted(set(labs.tolist()), key=_lab_key)

    if cell_sort and dens.shape[1] > 2 and dens.shape[0] > 1:
        new_ord = []
        for lab in uniq:
            hit = np.where(labs == lab)[0]
            block = dens[:, hit]
            if block.shape[1] < 3 or block.shape[0] < 2:
                new_ord.extend(hit.tolist())
                continue
            try:
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    X = np.nan_to_num(block.T, nan=0.0, posinf=0.0, neginf=0.0)
                    X = X - X.mean(axis=0, keepdims=True)
                    _, _, vt = np.linalg.svd(X, full_matrices=False)
                    pc1 = np.asarray(X @ vt[0], dtype=float)
                if not np.all(np.isfinite(pc1)):
                    new_ord.extend(hit.tolist())
                else:
                    new_ord.extend(hit[np.argsort(pc1)].tolist())
            except Exception:
                new_ord.extend(hit.tolist())
        dens = dens[:, new_ord]
        labs = labs[new_ord]

    n_panels = max(1, len(uniq))
    n_genes = len(genes)
    # Match R png(14×8) + ggplot facet_wrap: equal panel widths, free_x stretch,
    # gene labels on the right, colorbar further right. Never use sharey — it
    # silently drops right-side y tick labels in matplotlib.
    from matplotlib.gridspec import GridSpec

    # R demo: 14×8 in; scale height with gene count so names stay readable
    fig_w = 15.0
    fig_h = max(8.0, 0.22 * n_genes + 1.8)
    gene_fs = 10 if n_genes <= 40 else max(6, int(280 / max(n_genes, 1)))
    max_name = max((len(g) for g in genes), default=6)
    # inches reserved for gene names + colorbar (outside equal facets).
    # Colorbar column must fit the bar, tick labels, and "z" title.
    lab_in = max(1.15, 0.092 * max_name)
    cbar_in = 0.85
    heat_w = max(8.0, fig_w - lab_in - cbar_in - 0.6)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs = GridSpec(
        1,
        n_panels + 2,
        figure=fig,
        width_ratios=[heat_w / n_panels] * n_panels + [lab_in, cbar_in],
        wspace=0.05,
        left=0.03,
        right=0.94,
        top=0.90,
        bottom=0.08,
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(n_panels)]
    ax_lab = fig.add_subplot(gs[0, n_panels])
    cax = fig.add_subplot(gs[0, n_panels + 1])

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
    cmap = _bwr_cmap()
    im = None
    for ax, lab in zip(axes, uniq):
        hit = labs == lab
        block = dens[:, hit]
        im = ax.imshow(
            block,
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            origin="upper",
            extent=(0, 1, n_genes - 0.5, -0.5),
        )
        ax.set_title(str(lab), fontsize=12, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_xlim(0, 1)
        ax.set_ylim(n_genes - 0.5, -0.5)
        ax.set_facecolor("white")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#888888")
            ax.spines[side].set_linewidth(0.5)

    # ggplot scale_y_discrete(position = "right"): names live inside the
    # reserved label column (tick_right would draw past the axes and clip).
    ax_lab.set_xlim(0, 1)
    ax_lab.set_ylim(n_genes - 0.5, -0.5)
    ax_lab.set_xticks([])
    ax_lab.set_yticks([])
    for i, g in enumerate(genes):
        ax_lab.text(
            0.02,
            i,
            g,
            ha="left",
            va="center",
            fontsize=gene_fs,
            clip_on=False,
            color="#222222",
        )
    ax_lab.set_facecolor("white")
    for side in ax_lab.spines.values():
        side.set_visible(False)

    # Inset the colorbar within its grid cell so ticks/"z" stay inside the figure
    pos = cax.get_position()
    cax.set_position(
        [
            pos.x0 + pos.width * 0.15,
            pos.y0 + pos.height * 0.05,
            pos.width * 0.28,
            pos.height * 0.90,
        ]
    )
    cbar = fig.colorbar(im, cax=cax)
    # ggplot guide_colorbar(title.position = "left")
    cbar.ax.yaxis.set_label_position("left")
    cbar.set_label("z", rotation=0, labelpad=8, fontsize=11, va="center")
    cbar.ax.tick_params(labelsize=9, pad=2)
    cbar.set_ticks([-2, -1, 0, 1, 2])

    path = _out(obj, out_file, "heatmap.png")
    # pad_inches only applies with tight; gene labels are drawn inside ax_lab
    # so tight no longer collapses that column.
    fig.savefig(
        path,
        dpi=300,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(fig)
    return path


def bubble_gg_plot(
    x: SodaObject | str | Path,
    *,
    genes: list[str] | None = None,
    modality: str = "rna",
    assay_name: str = "data",
    cluster_col: str = "cluster_id",
    out_file: str | Path | None = "bubble.png",
) -> Path:
    """Dot / bubble plot: scaled mean expression (color) × % expressing (size)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    if cluster_col not in obj.cell_data.columns:
        raise ValueError(f"No {cluster_col}; run clustering first.")
    from .object_utils import load_assay_matrix

    mat, feats, cells = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    cd = obj.cell_data.set_index("cell_id", drop=False)
    idx = [i for i, c in enumerate(cells) if c in cd.index]
    mat = mat[:, idx]
    cells = [cells[i] for i in idx]
    cl = cd.loc[cells, cluster_col].astype(str).to_numpy()
    clusters = sorted(set(cl), key=lambda z: (not str(z).lstrip("-").isdigit(), int(z) if str(z).lstrip("-").isdigit() else z))
    if genes:
        genes = [g for g in genes if g in feats]
    else:
        genes = list(feats[:30])
    if not genes:
        raise ValueError("No genes to plot.")
    fmap = {f: i for i, f in enumerate(feats)}
    gi = [fmap[g] for g in genes]
    sub = mat[gi, :]

    mean = np.zeros((len(genes), len(clusters)))
    pct = np.zeros((len(genes), len(clusters)))
    for j, c in enumerate(clusters):
        m = cl == c
        if not m.any():
            continue
        block = sub[:, m]
        # densify once per cluster; match R log2p1 before mean / % > 0
        dens = np.asarray(block.todense() if hasattr(block, "todense") else block, dtype=float)
        dens = _log2p1(dens)
        mean[:, j] = dens.mean(axis=1)
        pct[:, j] = (dens > 0).mean(axis=1) * 100.0

    # z-score genes across clusters (R scale())
    row_mu = mean.mean(axis=1, keepdims=True)
    row_sd = mean.std(axis=1, keepdims=True, ddof=1)
    row_sd = np.where(row_sd < 1e-8, 1.0, row_sd)
    scaled = (mean - row_mu) / row_sd
    scaled = np.clip(scaled, -2.5, 2.5)

    # Match R bubble.gg.plot size range (~1.2–9 ggplot → area scale)
    def _bubble_s(pct_val: float) -> float:
        p = float(np.clip(pct_val, 0.0, 100.0))
        # linear map 0→1.2^2 … 100→9^2 in approximate point area
        r = 1.2 + (9.0 - 1.2) * (p / 100.0)
        return r * r * 3.5

    fig_w = max(5.5, 0.55 * len(clusters) + 3.2)
    fig_h = max(3.8, 0.32 * len(genes) + 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")
    xs, ys, ss, cs = [], [], [], []
    for i in range(len(genes)):
        for j in range(len(clusters)):
            xs.append(j)
            ys.append(i)
            ss.append(_bubble_s(pct[i, j]))
            cs.append(scaled[i, j])
    sc = ax.scatter(
        xs,
        ys,
        s=ss,
        c=cs,
        cmap=_blue_red_cmap(),
        vmin=-2.5,
        vmax=2.5,
        linewidths=0,
        edgecolors="none",
        zorder=3,
    )
    ax.set_xticks(range(len(clusters)))
    ax.set_xticklabels([str(c) for c in clusters], rotation=90, fontsize=10)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(list(genes), fontsize=10)
    # invert y so first gene is at top (match R bubble)
    ax.set_ylim(len(genes) - 0.5, -0.5)
    ax.set_xlim(-0.6, len(clusters) - 0.4)
    ax.set_xlabel("cluster", fontsize=12)
    ax.set_ylabel("gene", fontsize=12)
    ax.set_facecolor("white")
    ax.grid(False)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.6)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Expression (scaled)", fontsize=10)
    cbar.set_ticks([-2, -1, 0, 1, 2])
    # size legend proxy (same breaks as R)
    for p in (20, 50, 80):
        ax.scatter([], [], s=_bubble_s(p), c="#7F7F7F", label=f"{p}% expr")
    ax.legend(
        title="% expressed",
        loc="upper left",
        bbox_to_anchor=(1.22, 1.0),
        frameon=False,
        fontsize=8,
        title_fontsize=10,
        borderaxespad=0.0,
        labelspacing=0.8,
        handletextpad=0.6,
    )
    path = _out(obj, out_file, "bubble.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def gg_cor(
    x: SodaObject | str | Path,
    *,
    gene1: str,
    gene2: str,
    modality: str = "rna",
    assay_name: str = "data",
    out_file: str | Path | None = "gg_cor.png",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .object_utils import load_assay_matrix

    obj = as_obj(x)
    mat, feats, _ = load_assay_matrix(obj, modality, assay_name, use_cell_data=True)
    fmap = {f: i for i, f in enumerate(feats)}
    if gene1 not in fmap or gene2 not in fmap:
        raise KeyError("gene not found")
    a = np.asarray(mat[fmap[gene1], :].todense()).ravel()
    b = np.asarray(mat[fmap[gene2], :].todense()).ravel()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(a, b, s=4, alpha=0.5)
    r = np.corrcoef(a, b)[0, 1]
    ax.set_xlabel(gene1)
    ax.set_ylabel(gene2)
    ax.set_title(f"r={r:.3f}")
    path = _out(obj, out_file, "gg_cor.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def clust_cond_info(
    x: SodaObject | str | Path,
    *,
    plot_type: str = "pie",
    output: str = "data",
    normalize_ncell: bool = True,
    normalize_by: str = "percentage",
    out_file: str | Path | None = None,
):
    """Condition composition of clusters. Classic ``clust.cond.info``.

    ``output="data"`` stores the table on ``obj.my_freq`` and writes
    ``metadata/clustering/clust_cond_freq.tsv``. ``output="plot"`` writes a PNG.
    ``plot_type`` is ``pie``, ``bar``, ``pie.cond``, or ``bar.cond``.
    ``normalize_by`` is ``percentage`` or ``sf``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    cd = obj.cell_data
    if "cluster_id" not in cd.columns:
        raise ValueError("No cluster_id. Run iclust() first.")
    if "condition_id" not in cd.columns:
        raise ValueError("No condition_id. Aggregate samples before make_obj().")
    sub = cd.dropna(subset=["cluster_id", "condition_id"]).copy()
    sub["conditions"] = sub["condition_id"].astype(str)
    sub["clusters"] = sub["cluster_id"].astype(str)
    if sub["conditions"].nunique() < 2:
        raise ValueError("clust_cond_info needs at least two conditions.")

    counts = sub.groupby(["conditions", "clusters"], observed=True).size().rename("Freq").reset_index()
    totals = sub.groupby("conditions", observed=True).size().rename("TC")
    data = counts.merge(totals, on="conditions")
    min_n = float(data["TC"].min())
    data["SF"] = (data["TC"] / min_n).round(3)
    data["Norm.Freq"] = (data["Freq"] / data["SF"]).round(3)
    data["percentage"] = (data["Freq"] / data["TC"] * 100).round(2)
    y_col = "Freq"
    if normalize_ncell:
        y_col = "Norm.Freq" if normalize_by == "sf" else "percentage"
    data["y"] = data[y_col]
    dest = obj.root / "metadata" / "clustering" / "clust_cond_freq.tsv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    data.drop(columns=["y"]).to_csv(dest, sep="\t", index=False)
    obj.my_freq = data.drop(columns=["y"])

    if output == "data":
        return obj
    if output != "plot":
        raise ValueError("output must be data or plot.")
    if plot_type not in ("pie", "bar", "pie.cond", "bar.cond"):
        raise ValueError("plot_type must be pie, bar, pie.cond, or bar.cond.")

    if plot_type in ("pie", "bar"):
        panels = _cluster_order(data["clusters"])
        panel_col = "clusters"
        color_col = "conditions"
    else:
        panels = list(dict.fromkeys(data["conditions"].astype(str)))
        panel_col = "conditions"
        color_col = "clusters"
    colors = list(dict.fromkeys(data[color_col].astype(str)))
    cmap = plt.get_cmap("tab20")
    color_of = {name: cmap(i % 20) for i, name in enumerate(colors)}
    n = len(panels)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.2 * nrows), squeeze=False)
    for i, panel in enumerate(panels):
        ax = axes[i // ncols][i % ncols]
        part = data[data[panel_col].astype(str) == str(panel)]
        if plot_type == "bar":
            ax.bar(part["conditions"].astype(str), part["y"], color=[color_of[c] for c in part[color_col].astype(str)])
            ax.set_ylabel(y_col)
            ax.tick_params(axis="x", rotation=90)
        elif plot_type == "bar.cond":
            bottom = 0.0
            for _, row in part.iterrows():
                ax.bar(
                    [0],
                    [row["y"]],
                    bottom=bottom,
                    color=color_of[str(row["clusters"])],
                    label=str(row["clusters"]),
                )
                bottom += float(row["y"])
            ax.set_xticks([])
            ax.set_ylabel(y_col)
            ax.legend(fontsize=6, frameon=False)
        else:
            sizes = part["y"].to_numpy(dtype=float)
            sizes = np.clip(sizes, 0, None)
            if sizes.sum() <= 0:
                sizes = np.ones(len(sizes))
            ax.pie(sizes, labels=part[color_col].astype(str), colors=[color_of[c] for c in part[color_col].astype(str)])
        ax.set_title(str(panel))
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    fig.suptitle(plot_type)
    path = _out(obj, out_file, f"clust_cond_{plot_type}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def clust_stats_plot(
    x: SodaObject | str | Path,
    *,
    plot_type: str | None = None,
    out_file: str | Path | None = "clust_stats.png",
) -> Path:
    """Cluster QC from cell_data. ``plot_type`` is box.mito, box.gene, or box.umi.

    With ``plot_type=None`` the older two-panel summary (cell counts and nGenes) is written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    cd = obj.cell_data
    if "cluster_id" not in cd.columns:
        raise ValueError("No cluster_id")
    columns = {"box.mito": "mito.percent", "box.gene": "nGenes", "box.umi": "UMIs"}
    if plot_type is not None:
        if plot_type not in columns:
            raise ValueError("plot_type must be box.mito, box.gene, or box.umi.")
        column = columns[plot_type]
        if column not in cd.columns:
            raise ValueError(f"Missing {column}. Run qc_stats() first.")
        labels = _cluster_order(cd["cluster_id"])
        groups = [
            cd.loc[cd["cluster_id"].astype(str) == lab, column].to_numpy(dtype=float)
            for lab in labels
        ]
        fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(labels)), 4.5))
        _draw_grouped(ax, groups, labels, "boxplot", plot_type, column)
        path = _out(obj, out_file, f"clust_{plot_type}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return path

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    cd.groupby("cluster_id").size().plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title("cells / cluster")
    if "nGenes" in cd.columns:
        cd.boxplot(column="nGenes", by="cluster_id", ax=axes[1])
        axes[1].set_title("nGenes")
        plt.suptitle("")
    path = _out(obj, out_file, "clust_stats.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def benchmark_plot(
    x: SodaObject | str | Path,
    *,
    out_file: str | Path | None = "benchmark.png",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    log = obj.root / "iCellPy.log"
    lines = log.read_text().splitlines() if log.is_file() else []
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(range(len(lines)), [1] * len(lines))
    ax.set_yticks(range(len(lines)))
    ax.set_yticklabels(lines, fontsize=6)
    ax.set_title("iCellPy command log (presence)")
    path = _out(obj, out_file, "benchmark.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path

