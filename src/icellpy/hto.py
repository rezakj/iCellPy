"""HTO annotate / demux — math parity with iCellR2 tip ``hto.anno`` / ``hto.demux``."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from .benchmark import ToolClock
from .io_h5 import write_tenx_hdf5
from .object_utils import as_obj, load_assay_matrix, log_cmd, persist_cell_data, reload, write_tsv
from .soda import SodaObject


def _clean_name(x: str) -> str:
    """Match R ``.ic2_clean_names``: ``-`` → ``.`` then make.names-ish."""
    s = str(x).replace("-", ".")
    s = re.sub(r"[^A-Za-z0-9._]", ".", s)
    if re.match(r"^[0-9]", s):
        s = "X" + s
    return s


def _hto_out_format(fmt: str) -> str:
    f = str(fmt).lower().strip()
    if f in {"10x_dir", "mtx", "10x_mtx", "dir"}:
        return "10x_dir"
    if f in {"10x_hdf5", "tenx_h5", "h5", "hdf5", "10x_h5"}:
        return "10x_hdf5"
    raise ValueError(f"Unknown out_format={fmt!r}; use 10x_dir or 10x_hdf5.")


def hto_anno_core(
    hto_data: pd.DataFrame | np.ndarray | sparse.spmatrix,
    *,
    cov_thr: float = 10,
    assignment_thr: float = 80,
) -> pd.DataFrame:
    """Classic assignment on HTOs × cells (iCellR2 ``.ic2_hto_anno_core``)."""
    if sparse.issparse(hto_data):
        mat = hto_data.toarray()
        feat_ids = [f"HTO{i}" for i in range(mat.shape[0])]
        cell_ids = [f"c{i}" for i in range(mat.shape[1])]
    elif isinstance(hto_data, pd.DataFrame):
        mat = hto_data.to_numpy(dtype=float)
        feat_ids = [str(x) for x in hto_data.index]
        cell_ids = [str(x) for x in hto_data.columns]
    else:
        mat = np.asarray(hto_data, dtype=float)
        feat_ids = [f"HTO{i}" for i in range(mat.shape[0])]
        cell_ids = [f"c{i}" for i in range(mat.shape[1])]
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ValueError("'hto_data' must be a non-empty HTOs × cells matrix.")
    mat = np.nan_to_num(mat, nan=0.0)
    # cells × HTOs
    xt = mat.T
    coverage = xt.sum(axis=1)
    cutoff = float(np.mean(coverage)) / float(cov_thr)
    low_cov = coverage < cutoff
    # ties.method="first": argmax along columns (first max wins)
    which = np.argmax(xt, axis=1)
    my_max = xt[np.arange(xt.shape[0]), which]
    percent = np.zeros_like(coverage, dtype=float)
    ok = coverage > 0
    percent[ok] = (my_max[ok] / coverage[ok]) * 100.0
    thr = np.where(percent >= float(assignment_thr), "good.assignment", "unsure")
    assign = np.asarray(feat_ids, dtype=object)[which]
    out = pd.DataFrame(xt, index=cell_ids, columns=feat_ids)
    out["assignment.annotation"] = assign
    out["percent.match"] = percent
    out["coverage"] = coverage
    out["low.cov"] = low_cov
    out["assignment.threshold"] = thr
    return out


def _resolve_hto_features(
    feats: list[str],
    *,
    hto_features: Sequence[str] | None,
    hto_pattern: str,
    feature_type: Sequence[str] | None,
    feature_types_map: dict[str, str] | None = None,
) -> list[str]:
    from .types import clean_name

    # Assay features are cleaned at aggregation (``_`` → ``.``); map aliases.
    by_raw = {f: f for f in feats}
    by_clean = {clean_name(f): f for f in feats}
    by_hto = {_clean_name(f): f for f in feats}

    def _map_one(name: str) -> str | None:
        if name in by_raw:
            return by_raw[name]
        cn = clean_name(name)
        if cn in by_clean:
            return by_clean[cn]
        hn = _clean_name(name)
        if hn in by_hto:
            return by_hto[hn]
        if hn in by_clean:
            return by_clean[hn]
        return None

    if hto_features:
        mapped: list[str] = []
        for f in hto_features:
            s = str(f)
            if not s:
                continue
            hit = _map_one(s)
            mapped.append(hit if hit is not None else s)
        return list(dict.fromkeys(mapped))
    if feature_type and feature_types_map:
        wanted = {str(t).lower() for t in feature_type if str(t).strip()}
        typed = [f for f in feats if feature_types_map.get(f, "").lower() in wanted]
        if typed:
            return list(dict.fromkeys(typed))
    if not hto_pattern:
        raise ValueError(
            "Could not resolve HTO features. Pass hto_features=, or set hto_pattern=."
        )
    rx = re.compile(hto_pattern, flags=re.IGNORECASE)
    hit = [f for f in feats if rx.search(f)]
    if not hit:
        raise ValueError(
            f"No features matched hto_pattern={hto_pattern!r}. "
            'For CellPlex use hto_pattern="^CMO".'
        )
    return list(dict.fromkeys(hit))


def _write_anno_tsv(anno: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tab = anno.copy()
    tab.insert(0, "ID", tab.index.astype(str))
    write_tsv(tab, path)
    return path


def _write_10x_mtx_dir(mat: sparse.spmatrix, dir_path: Path, *, features: list[str], cells: list[str]) -> Path:
    dir_path = Path(dir_path)
    if dir_path.exists():
        import shutil

        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    csc = mat.tocsc().astype(np.float64, copy=False)
    # Matrix Market expects genes × cells; mmwrite writes as-is
    mmwrite(str(dir_path / "matrix.mtx"), csc)
    import gzip

    (dir_path / "barcodes.tsv").write_text("\n".join(cells) + ("\n" if cells else ""))
    genes = "\n".join(f"{g}\t{g}" for g in features) + ("\n" if features else "")
    (dir_path / "genes.tsv").write_text(genes)
    with gzip.open(dir_path / "barcodes.tsv.gz", "wt") as f:
        f.write("\n".join(cells) + ("\n" if cells else ""))
    with gzip.open(dir_path / "features.tsv.gz", "wt") as f:
        f.write(genes)
    return dir_path


def hto_anno(
    x: SodaObject | str | Path | None = None,
    hto_data: pd.DataFrame | np.ndarray | sparse.spmatrix | None = None,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    hto_features: Sequence[str] | None = None,
    hto_pattern: str = "^CMO|CMO|TotalSeq|Hashtag|hashtag|HTO",
    feature_type: Sequence[str] | None = ("Antibody Capture", "Multiplexing Capture"),
    cov_thr: float = 10,
    assignment_thr: float = 80,
    write_tsv: bool = True,
    out_name: str = "hto_anno",
    plot: bool = False,
    plot_format: str = "png",
    max_plot_points: int = 25000,
    verbose: bool = True,
) -> SodaObject | pd.DataFrame:
    """Annotate HTOs (iCellR2 ``hto.anno``). Classic matrix or SODA object."""
    if x is None:
        if hto_data is None:
            raise ValueError("Provide either an object 'x' or classic 'hto_data'.")
        if isinstance(hto_data, pd.DataFrame) and hto_features:
            keep = [f for f in hto_features if f in hto_data.index]
            hto_data = hto_data.loc[keep]
        elif isinstance(hto_data, pd.DataFrame) and hto_pattern and not hto_features:
            rx = re.compile(hto_pattern, flags=re.IGNORECASE)
            keep = [f for f in hto_data.index.astype(str) if rx.search(str(f))]
            if keep:
                hto_data = hto_data.loc[keep]
        anno = hto_anno_core(hto_data, cov_thr=cov_thr, assignment_thr=assignment_thr)
        if write_tsv:
            out = Path(out_name)
            if out.suffix.lower() != ".tsv":
                out = Path(str(out) + ".tsv")
            _write_anno_tsv(anno, out)
            if verbose:
                print(f"Wrote {out.resolve()}", flush=True)
        if plot:
            _hto_anno_plot(
                anno,
                Path(f"{Path(out_name).with_suffix('')}_stats.{plot_format}")
                if str(out_name) != "hto_anno"
                else Path(f"HTO_stats.{plot_format}"),
                max_points=max_plot_points,
            )
        return anno

    obj = as_obj(x)
    clock = ToolClock.start(obj, "hto_anno")
    modality = modality.lower()
    assay = assay_name or "counts"
    mat, feats, cells = load_assay_matrix(
        obj, modality, assay, use_cell_data=True, apply_lazy_norm=False
    )
    # Optional feature_type map from tenx meta if present
    ftype_map: dict[str, str] = {}
    meta_cand = list((obj.root / "modalities" / modality / "assays" / assay).rglob("tenx_meta.json"))
    for mp in meta_cand[:3]:
        try:
            blob = json.loads(mp.read_text())
            ids = blob.get("feature_ids") or blob.get("features") or []
            types = blob.get("feature_types") or []
            if len(ids) == len(types):
                ftype_map.update({str(a): str(b) for a, b in zip(ids, types)})
        except Exception:
            pass

    ft = feature_type
    if ft is not None and len(ft) == 0:
        ft = None
    hto_feats = _resolve_hto_features(
        feats,
        hto_features=hto_features,
        hto_pattern=hto_pattern,
        feature_type=ft,
        feature_types_map=ftype_map or None,
    )
    fmap = {f: i for i, f in enumerate(feats)}
    rows = [fmap[f] for f in hto_feats if f in fmap]
    if len(rows) < 1:
        raise ValueError("Resolved HTO features not present in the assay.")
    hto_mat = mat[rows, :]
    hto_ids = [feats[i] for i in rows]
    # HTOs × cells DataFrame
    dens = hto_mat.toarray() if sparse.issparse(hto_mat) else np.asarray(hto_mat)
    hto_df = pd.DataFrame(dens, index=hto_ids, columns=[str(c) for c in cells])
    anno = hto_anno_core(hto_df, cov_thr=cov_thr, assignment_thr=assignment_thr)

    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    cd["cell_id"] = cd["cell_id"].astype(str)
    amap = anno[["assignment.annotation", "percent.match", "coverage", "low.cov", "assignment.threshold"]]
    amap = amap.copy()
    amap.index = amap.index.astype(str)
    for col in amap.columns:
        cd[col] = cd["cell_id"].map(amap[col])
    cd["hto_assignment"] = cd["assignment.annotation"]
    cd["hto_percent_match"] = cd["percent.match"]
    cd["hto_coverage"] = cd["coverage"]
    cd["hto_low_cov"] = cd["low.cov"]
    cd["hto_threshold"] = cd["assignment.threshold"]
    obj.cell_data = cd
    persist_cell_data(obj)

    hto_dir = obj.root / "metadata" / "hto"
    hto_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = hto_dir / f"{out_name}.tsv"
    if write_tsv:
        _write_anno_tsv(anno, tsv_path)
    plot_path = None
    if plot:
        plot_path = hto_dir / f"{out_name}_stats.{plot_format}"
        _hto_anno_plot(anno, plot_path, max_points=max_plot_points)

    params = {
        "assay.name": assay,
        "hto.features": hto_ids,
        "cov.thr": float(cov_thr),
        "assignment.thr": float(assignment_thr),
        "n_good": int((anno["assignment.threshold"] == "good.assignment").sum()),
        "tsv": str(tsv_path) if write_tsv else None,
        "plot": str(plot_path) if plot_path else None,
    }
    pinfo = obj.root / "metadata" / "params.json"
    blob: dict[str, Any] = {}
    if pinfo.is_file():
        try:
            blob = json.loads(pinfo.read_text())
        except Exception:
            blob = {}
    blob.setdefault("hto", {})[modality] = params
    pinfo.write_text(json.dumps(blob, indent=2))

    clock.n_cells = len(anno)
    clock.finish(
        f"good={params['n_good']}/{len(anno)}",
        arguments={"cov_thr": cov_thr, "assignment_thr": assignment_thr},
        outputs={"tsv": str(tsv_path) if write_tsv else ""},
    )
    log_cmd(obj, "hto_anno", f"n_hto={len(hto_ids)} good={params['n_good']}")
    if verbose:
        print(f"hto_anno: {params['n_good']}/{len(anno)} good.assignment", flush=True)
    return reload(obj)


def _hto_anno_plot(anno: pd.DataFrame, path: Path, *, max_points: int = 25000) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = anno.reset_index(drop=True)
    if len(df) > max_points:
        rng = np.random.default_rng(1)
        df = df.iloc[rng.choice(len(df), size=max_points, replace=False)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(df["coverage"], df["percent.match"], s=4, alpha=0.5, linewidths=0)
    axes[0].set_xlabel("coverage")
    axes[0].set_ylabel("percent.match")
    axes[0].set_title("HTO assignment QC", loc="left", fontweight="bold")
    tags = df["assignment.annotation"].astype(str)
    order = list(dict.fromkeys(tags))
    data = [df.loc[tags == t, "percent.match"].to_numpy() for t in order]
    axes[1].boxplot(data, showfliers=False)
    axes[1].set_xticks(range(1, len(order) + 1))
    axes[1].set_xticklabels(order, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("percent.match")
    axes[1].set_title("By assignment", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _normalize_anno(anno: pd.DataFrame) -> pd.DataFrame:
    a = anno.copy()
    if "ID" in a.columns and (a.index.dtype == object or a.index.name == "ID"):
        pass
    if "assignment.annotation" not in a.columns and "hto_assignment" in a.columns:
        a["assignment.annotation"] = a["hto_assignment"]
    if "percent.match" not in a.columns and "hto_percent_match" in a.columns:
        a["percent.match"] = a["hto_percent_match"]
    if "coverage" not in a.columns and "hto_coverage" in a.columns:
        a["coverage"] = a["hto_coverage"]
    if "low.cov" not in a.columns and "hto_low_cov" in a.columns:
        a["low.cov"] = a["hto_low_cov"]
    if "assignment.threshold" not in a.columns and "hto_threshold" in a.columns:
        a["assignment.threshold"] = a["hto_threshold"]
    if "assignment.annotation" not in a.columns:
        raise ValueError("Annotation needs assignment.annotation (or hto_assignment).")
    if a.index.name is None and "ID" in a.columns:
        a = a.set_index("ID", drop=False)
    return a


def _filter_pass(
    anno: pd.DataFrame,
    *,
    min_percent: float | None,
    min_coverage: float | None,
    keep_good_only: bool,
    drop_low_cov: bool,
) -> np.ndarray:
    n = len(anno)
    mask = np.ones(n, dtype=bool)
    if min_percent is not None:
        pm = pd.to_numeric(anno["percent.match"], errors="coerce").to_numpy()
        mask &= np.isfinite(pm) & (pm > float(min_percent))  # strict >
    if min_coverage is not None:
        cov = pd.to_numeric(anno["coverage"], errors="coerce").to_numpy()
        mask &= np.isfinite(cov) & (cov > float(min_coverage))
    if keep_good_only:
        thr = anno["assignment.threshold"].astype(str).to_numpy()
        mask &= thr == "good.assignment"
    if drop_low_cov and "low.cov" in anno.columns:
        low = anno["low.cov"]
        if low.dtype == bool:
            mask &= ~low.to_numpy()
        else:
            mask &= ~low.astype(str).str.lower().isin(["true", "1", "t"])
    # NA → False already via finite checks
    return mask


def hto_demux(
    x: SodaObject | str | Path | None = None,
    anno: pd.DataFrame | None = None,
    rna_data: pd.DataFrame | sparse.spmatrix | None = None,
    *,
    modality: str = "rna",
    assay_name: str | None = None,
    min_percent: float | None = 70,
    min_coverage: float | None = None,
    keep_good_only: bool = False,
    drop_low_cov: bool = False,
    assignments: Sequence[str] | None = None,
    subset_cells: bool = False,
    write: bool = True,
    out_dir: str | Path | None = None,
    out_format: str = "10x_dir",
    feature_type: str = "Gene Expression",
    prefix: str = "RNAs",
    adt_pattern: str | None = "TotalFF|TotalSeq|adt_|ADT",
    hto_pattern: str | None = None,
    write_tsv: bool = True,
    out_name: str = "hto_demux",
    verbose: bool = True,
) -> SodaObject | pd.DataFrame:
    """Filter HTO assignments and export per-tag RNA (iCellR2 ``hto.demux``)."""
    fmt = _hto_out_format(out_format)

    if x is None:
        if anno is None:
            raise ValueError("Provide annotation via anno= or an object x=.")
        anno = _normalize_anno(anno)
        n0 = len(anno)
        pass_mask = _filter_pass(
            anno,
            min_percent=min_percent,
            min_coverage=min_coverage,
            keep_good_only=keep_good_only,
            drop_low_cov=drop_low_cov,
        )
        anno_f = anno.loc[pass_mask].copy()
        if assignments:
            keep_a = anno_f["assignment.annotation"].astype(str).isin([str(a) for a in assignments])
            anno_f = anno_f.loc[keep_a]
        if verbose:
            print(f"hto_demux: {n0} -> {len(anno_f)} cells after filters", flush=True)
        if len(anno_f) < 1:
            raise ValueError("No cells passed HTO demux filters.")
        od = Path(out_dir or ".")
        od.mkdir(parents=True, exist_ok=True)
        if write_tsv:
            tsv = od / (out_name if str(out_name).endswith(".tsv") else f"{out_name}.tsv")
            _write_anno_tsv(anno_f, tsv)
        split_paths: list[str] = []
        if write:
            if rna_data is None:
                raise ValueError("Classic hto_demux write=True needs rna_data.")
            split_paths = _split_rna_matrix(
                rna_data, anno_f, out_dir=od, format=fmt, prefix=prefix, verbose=verbose
            )
        anno_f.attrs["split_paths"] = split_paths
        return anno_f

    obj = as_obj(x)
    clock = ToolClock.start(obj, "hto_demux")
    modality = modality.lower()
    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    # Build anno from cell_data
    need = ["hto_assignment", "assignment.annotation"]
    if not any(c in cd.columns for c in need):
        raise ValueError("Run hto_anno() first (missing hto_assignment / assignment.annotation).")
    anno = _normalize_anno(cd.set_index("cell_id", drop=False))
    n0 = len(anno)
    pass_mask = _filter_pass(
        anno,
        min_percent=min_percent,
        min_coverage=min_coverage,
        keep_good_only=keep_good_only,
        drop_low_cov=drop_low_cov,
    )
    anno_f = anno.loc[pass_mask].copy()
    if assignments:
        keep_a = anno_f["assignment.annotation"].astype(str).isin([str(a) for a in assignments])
        anno_f = anno_f.loc[keep_a]
    if len(anno_f) < 1:
        raise ValueError("No cells passed HTO demux filters.")

    cd["hto_pass"] = cd["cell_id"].astype(str).isin(anno_f.index.astype(str))
    obj.cell_data = cd
    persist_cell_data(obj)

    hto_dir = obj.root / "metadata" / "hto"
    hto_dir.mkdir(parents=True, exist_ok=True)
    if write_tsv:
        _write_anno_tsv(anno_f, hto_dir / f"{out_name}.filtered.tsv")

    od = Path(out_dir) if out_dir else (obj.root / "hto_split")
    od.mkdir(parents=True, exist_ok=True)
    split_paths: list[str] = []
    if write:
        assay = assay_name or "counts"
        mat, feats, cells = load_assay_matrix(
            obj, modality, assay, use_cell_data=True, apply_lazy_norm=False
        )
        # Drop HTO / ADT features from RNA export
        drop = set()
        # features from prior anno params
        pinfo = obj.root / "metadata" / "params.json"
        if pinfo.is_file():
            try:
                blob = json.loads(pinfo.read_text())
                drop.update(blob.get("hto", {}).get(modality, {}).get("hto.features") or [])
            except Exception:
                pass
        if adt_pattern:
            rx = re.compile(adt_pattern, flags=re.IGNORECASE)
            drop.update(f for f in feats if rx.search(f))
        if hto_pattern:
            rx = re.compile(hto_pattern, flags=re.IGNORECASE)
            drop.update(f for f in feats if rx.search(f))
        # drop assignment tag names if they appear as features
        drop.update(anno_f["assignment.annotation"].astype(str).unique().tolist())
        keep_idx = [i for i, f in enumerate(feats) if f not in drop]
        if len(keep_idx) < 1:
            raise ValueError("Feature drop left zero RNA genes for demux export.")
        mat = mat[keep_idx, :]
        feats = [feats[i] for i in keep_idx]
        rna_df_like = mat  # features × cells sparse
        # Build a column-aligned frame via synthetic DataFrame index/columns
        split_paths = _split_rna_sparse(
            rna_df_like,
            feats,
            [str(c) for c in cells],
            anno_f,
            out_dir=od,
            format=fmt,
            prefix=prefix,
            verbose=verbose,
        )

    if subset_cells:
        keep_ids = set(anno_f.index.astype(str))
        obj.cell_data = obj.cell_data.loc[
            obj.cell_data["cell_id"].astype(str).isin(keep_ids)
        ].copy()
        persist_cell_data(obj)

    params = {
        "min.percent": min_percent,
        "min.coverage": min_coverage,
        "keep.good.only": keep_good_only,
        "drop.low.cov": drop_low_cov,
        "n_pass": int(len(anno_f)),
        "n_in": int(n0),
        "out.dir": str(od),
        "split_paths": split_paths,
    }
    pinfo = obj.root / "metadata" / "params.json"
    blob = {}
    if pinfo.is_file():
        try:
            blob = json.loads(pinfo.read_text())
        except Exception:
            blob = {}
    blob.setdefault("hto_demux", {})[modality] = params
    pinfo.write_text(json.dumps(blob, indent=2))

    clock.n_cells = len(anno_f)
    clock.finish(
        f"pass={len(anno_f)}/{n0}",
        arguments={"min_percent": min_percent, "subset_cells": subset_cells},
        outputs={"out_dir": str(od)},
    )
    log_cmd(obj, "hto_demux", f"pass={len(anno_f)}/{n0}")
    if verbose:
        print(f"hto_demux: {n0} -> {len(anno_f)} cells; wrote {len(split_paths)} splits", flush=True)
    return reload(obj)


def _split_rna_matrix(
    rna_data: pd.DataFrame | sparse.spmatrix,
    anno: pd.DataFrame,
    *,
    out_dir: Path,
    format: str,
    prefix: str,
    verbose: bool,
) -> list[str]:
    if isinstance(rna_data, pd.DataFrame):
        feats = [str(x) for x in rna_data.index]
        cells = [str(x) for x in rna_data.columns]
        mat = sparse.csc_matrix(rna_data.to_numpy(dtype=float))
    else:
        mat = rna_data.tocsc()
        feats = [f"g{i}" for i in range(mat.shape[0])]
        cells = [f"c{i}" for i in range(mat.shape[1])]
    return _split_rna_sparse(
        mat, feats, cells, anno, out_dir=out_dir, format=format, prefix=prefix, verbose=verbose
    )


def _split_rna_sparse(
    mat: sparse.spmatrix,
    feats: list[str],
    cells: list[str],
    anno: pd.DataFrame,
    *,
    out_dir: Path,
    format: str,
    prefix: str,
    verbose: bool,
) -> list[str]:
    cmap = {c: i for i, c in enumerate(cells)}
    tags = list(dict.fromkeys(anno["assignment.annotation"].astype(str).tolist()))
    tags = [t for t in tags if t and t != "nan"]
    paths: list[str] = []
    for tag in tags:
        sample_cells = [
            str(i)
            for i in anno.index[anno["assignment.annotation"].astype(str) == tag].astype(str)
        ]
        idx = [cmap[c] for c in sample_cells if c in cmap]
        if not idx:
            if verbose:
                print(f"  (no overlapping cells for {tag}; skip)", flush=True)
            continue
        sample = mat[:, idx].tocsc()
        tag_clean = _clean_name(tag)
        name = f"{prefix}_{tag_clean}_{sample.shape[1]}"
        dest = out_dir / name
        if format == "10x_dir":
            _write_10x_mtx_dir(sample, dest, features=feats, cells=[cells[i] for i in idx])
            paths.append(str(dest))
        else:
            dest_h5 = Path(str(dest) + ".h5")
            write_tenx_hdf5(
                sample,
                dest_h5,
                feature_ids=feats,
                cell_ids=[cells[i] for i in idx],
                feature_types="Gene Expression",
                overwrite=True,
            )
            paths.append(str(dest_h5))
        if verbose:
            print(f" wrote {name} ({sample.shape[1]} cells)", flush=True)
    return paths
