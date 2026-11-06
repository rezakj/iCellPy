"""Visium positions on disk, matched to RNA barcodes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .object_utils import as_obj, log_cmd, persist_cell_data, reload
from .soda import SodaObject
from .vdj import _cell_ids, _match


def capture_image_10x(dir_10x: str | Path, bin_size: int = 8) -> dict:
    root = hd_dir(Path(dir_10x), bin_size)
    if not root.is_dir():
        raise FileNotFoundError(root)
    pos = _find(root, ["tissue_positions.parquet", "tissue_positions.csv", "tissue_positions_list.csv"])
    if pos is None:
        raise FileNotFoundError(f"No tissue positions in {root}")
    scale = _find(root, ["scalefactors_json.json"])
    images = _find_all(root, ["tissue_lowres_image.png", "tissue_hires_image.png"])
    df = _read_positions(pos)
    factors = json.loads(scale.read_text()) if scale else None
    platform = "visium_hd" if "square_" in root.name and root.name.endswith("um") else "visium"
    return {
        "position": df,
        "scale": factors,
        "image_path": str(images[0]) if images else None,
        "image_paths": [str(p) for p in images],
        "positions_path": str(pos),
        "platform": platform,
        "bin_um": _bin_um(root, factors),
        "um_per_px": _um_per_px(factors, platform),
        "spatial_dir": str(root),
    }


def add_visium(x, input=None, condition_names=None, bin_size: int = 8, **kwargs) -> SodaObject:
    obj = as_obj(x)
    src = input if input is not None else kwargs.get("image.data.list")
    if src is None:
        raise ValueError("Provide input: a spatial directory or a list of them.")
    if isinstance(src, (str, Path)):
        src = [src]
    elif isinstance(src, dict) and "position" in src:
        src = [src]
    names = list(condition_names or [])
    if names and len(names) != len(src):
        raise ValueError("condition_names must match the number of spatial inputs.")
    cell_ids = _cell_ids(obj)
    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    cd["spatial_x"] = np.nan
    cd["spatial_y"] = np.nan
    cd["spatial_x_um"] = np.nan
    cd["spatial_y_um"] = np.nan
    cd["spatial_um_per_px"] = np.nan
    cd["array_row"] = pd.NA
    cd["array_col"] = pd.NA
    cd["in_tissue"] = pd.NA
    cd["spatial_sample"] = pd.NA
    cd["spatial_platform"] = pd.NA
    cd["spatial_bin_um"] = np.nan
    cd = cd.set_index(cd["cell_id"].astype(str), drop=False)
    for i, item in enumerate(src):
        cap = item if isinstance(item, dict) else capture_image_10x(item, bin_size=bin_size)
        sample = names[i] if names else Path(cap.get("positions_path") or f"sample{i}").parent.name
        dest = obj.root / "images" / sample
        dest.mkdir(parents=True, exist_ok=True)
        cap["position"].to_csv(dest / "tissue_positions.tsv", sep="\t", index=False)
        for pic in cap.get("image_paths") or ([cap["image_path"]] if cap.get("image_path") else []):
            if pic and Path(pic).is_file():
                shutil.copy2(pic, dest / Path(pic).name)
        if cap.get("scale") is not None:
            (dest / "scalefactors.json").write_text(json.dumps(cap["scale"]))
        pos = cap["position"]
        hit = _match(pos["barcode"].astype(str).tolist(), cell_ids, sample)
        ok = ~np.isnan(hit)
        if not ok.any():
            continue
        sub = pos.loc[ok].copy()
        sub["cell_id"] = [cell_ids[int(j)] for j in hit[ok]]
        sub = sub.drop_duplicates("cell_id").set_index("cell_id")
        cd.loc[sub.index, "spatial_x"] = sub["pxl_col_in_fullres"].to_numpy()
        cd.loc[sub.index, "spatial_y"] = sub["pxl_row_in_fullres"].to_numpy()
        if "array_row" in sub.columns:
            cd.loc[sub.index, "array_row"] = sub["array_row"].to_numpy()
        if "array_col" in sub.columns:
            cd.loc[sub.index, "array_col"] = sub["array_col"].to_numpy()
        if "in_tissue" in sub.columns:
            cd.loc[sub.index, "in_tissue"] = sub["in_tissue"].to_numpy()
        cd.loc[sub.index, "spatial_sample"] = sample
        cd.loc[sub.index, "spatial_platform"] = cap.get("platform") or "visium"
        if cap.get("bin_um") is not None:
            cd.loc[sub.index, "spatial_bin_um"] = cap["bin_um"]
        um = cap.get("um_per_px")
        if um is not None and np.isfinite(um):
            cd.loc[sub.index, "spatial_um_per_px"] = um
            cd.loc[sub.index, "spatial_x_um"] = cd.loc[sub.index, "spatial_x"].to_numpy() * um
            cd.loc[sub.index, "spatial_y_um"] = cd.loc[sub.index, "spatial_y"].to_numpy() * um
    obj.cell_data = cd.reset_index(drop=True)
    persist_cell_data(obj)
    log_cmd(obj, "add_visium", f"samples={len(src)}")
    return reload(obj)


add_10x_image = add_visium


def spatial_graph(x, method: str = "auto", k: int = 6, radius_um: float = 30) -> SodaObject:
    """Hex, square, kNN, or a micron radius. ``auto`` follows the platform."""
    obj = as_obj(x)
    cd = obj.cell_data
    if "spatial_x" not in cd.columns:
        raise ValueError("No spatial coordinates. Run add_10x_image or add_xenium first.")
    cd = cd[np.isfinite(cd["spatial_x"]) & np.isfinite(cd["spatial_y"])].copy()
    if "in_tissue" in cd.columns:
        tissue = pd.to_numeric(cd["in_tissue"], errors="coerce")
        cd = cd[tissue.isna() | (tissue == 1)]
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    frames = []
    used = []
    sample_col = "spatial_sample" if "spatial_sample" in cd.columns else None
    groups = cd.groupby(cd[sample_col].fillna("sample")) if sample_col else [("sample", cd)]
    for _name, sub in groups:
        if len(sub) < 2:
            continue
        how = _pick_method(method, sub)
        used.append(how)
        if how == "hex":
            frames.append(_hex_edges(sub))
        elif how == "square":
            frames.append(_square_edges(sub, k))
        elif how == "radius":
            frames.append(_radius_edges(sub, radius_um, k))
        else:
            frames.append(_knn_edges(sub, k))
    if not frames:
        raise ValueError("Spatial graph has no edges.")
    edges = pd.concat(frames, ignore_index=True).drop_duplicates()
    gdir = obj.root / "graphs" / "spatial_knn"
    gdir.mkdir(parents=True, exist_ok=True)
    edges.to_csv(gdir / "edges.tsv", sep="\t", index=False)
    (gdir / "graph.json").write_text(json.dumps({
        "name": "spatial_knn",
        "method": "+".join(sorted(set(used))),
        "k": int(k),
        "radius_um": float(radius_um),
        "n_edges": int(len(edges)),
    }))
    log_cmd(obj, "spatial_graph", f"edges={len(edges)}")
    return reload(obj)


def spatial_genes(x, genes: list[str], assay_name: str = "data") -> SodaObject:
    """Moran's I for each gene, using graphs/spatial_knn/edges.tsv."""
    obj = as_obj(x)
    epath = obj.root / "graphs" / "spatial_knn" / "edges.tsv"
    if not epath.is_file():
        raise ValueError("No spatial graph. Run spatial_graph first.")
    edges = pd.read_csv(epath, sep="\t")
    rows = []
    for gene in genes:
        vals = _one_gene(obj, gene, assay_name)
        rows.append(_moran(gene, vals, edges))
    tab = pd.DataFrame(rows).sort_values("moran_i", ascending=False)
    out = obj.root / "metadata" / "spatial"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "svg.tsv", sep="\t", index=False)
    log_cmd(obj, "spatial_genes", f"genes={len(tab)}")
    return reload(obj)


def hd_dir(path: Path, bin_size: int = 8) -> Path:
    path = Path(path)
    if path.name.startswith("square_") and path.name.endswith("um"):
        return path
    binned = path / "binned_outputs"
    if not binned.is_dir():
        return path
    if int(bin_size) not in (2, 8, 16):
        raise ValueError("bin_size must be 2, 8, or 16")
    dest = binned / f"square_{int(bin_size):03d}um"
    if not dest.is_dir():
        raise FileNotFoundError(dest)
    return dest


def _bin_um(path: Path, scale: dict | None) -> float | None:
    name = path.name
    if name.startswith("square_") and name.endswith("um"):
        return float(name.removeprefix("square_").removesuffix("um"))
    if scale and scale.get("bin_size_um"):
        return float(scale["bin_size_um"])
    return 55.0 if "square_" not in name else None


def _um_per_px(scale: dict | None, platform: str) -> float | None:
    if not scale:
        return None
    if scale.get("microns_per_pixel"):
        return float(scale["microns_per_pixel"])
    diam = scale.get("spot_diameter_fullres")
    if platform == "visium" and diam:
        return 55.0 / float(diam)
    return None


def _pick_method(method: str, sub: pd.DataFrame) -> str:
    if method != "auto":
        return method
    plat = set(sub["spatial_platform"].dropna().astype(str)) if "spatial_platform" in sub.columns else set()
    if "xenium" in plat:
        return "radius"
    if "visium_hd" in plat:
        return "square"
    if {"array_row", "array_col"} <= set(sub.columns) and sub["array_row"].notna().any():
        return "hex"
    return "knn"


def _square_edges(sub: pd.DataFrame, k: int) -> pd.DataFrame:
    r = sub["array_row"].to_numpy(dtype=int)
    c = sub["array_col"].to_numpy(dtype=int)
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if int(k) >= 8:
        offs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    nr = np.column_stack([r + dr for dr, _dc in offs])
    nc = np.column_stack([c + dc for _dr, dc in offs])
    return _lookup_edges(sub["cell_id"].astype(str).to_numpy(), r, c, nr, nc)


def _lookup_edges(ids: np.ndarray, r, c, nr, nc) -> pd.DataFrame:
    key = {f"{rr},{cc}": cid for rr, cc, cid in zip(r, c, ids)}
    flat_r = nr.ravel()
    flat_c = nc.ravel()
    self = np.repeat(ids, nr.shape[1])
    hit = [key.get(f"{rr},{cc}") for rr, cc in zip(flat_r, flat_c)]
    fr, to = [], []
    for a, b in zip(self, hit):
        if b is not None and a < b:
            fr.append(a)
            to.append(b)
    return pd.DataFrame({"from": fr, "to": to})


def _radius_edges(sub: pd.DataFrame, radius_um: float, k: int) -> pd.DataFrame:
    from sklearn.neighbors import NearestNeighbors

    if "spatial_x_um" not in sub.columns or not np.isfinite(sub["spatial_x_um"]).any():
        raise ValueError("radius graph needs spatial_x_um / spatial_y_um")
    xy = sub[["spatial_x_um", "spatial_y_um"]].to_numpy(dtype=float)
    kk = min(max(int(k), 15), len(sub) - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(xy)
    dist, idx = nn.kneighbors()
    dist, idx = dist[:, 1:], idx[:, 1:]
    ids = sub["cell_id"].astype(str).to_numpy()
    fr, to = [], []
    for i in range(len(ids)):
        for d, j in zip(dist[i], idx[i]):
            if d <= radius_um and ids[i] < ids[j]:
                fr.append(ids[i])
                to.append(ids[j])
    return pd.DataFrame({"from": fr, "to": to})


def _hex_edges(sub: pd.DataFrame) -> pd.DataFrame:
    r = sub["array_row"].to_numpy(dtype=int)
    c = sub["array_col"].to_numpy(dtype=int)
    ids = sub["cell_id"].astype(str).to_numpy()
    even = r % 2 == 0
    nr = np.column_stack([r, r, r - 1, r - 1, r + 1, r + 1])
    shift = np.where(even, -1, 1)
    nc = np.column_stack([c - 1, c + 1, c, c + shift, c, c + shift])
    return _lookup_edges(ids, r, c, nr, nc)


def _knn_edges(sub: pd.DataFrame, k: int) -> pd.DataFrame:
    from sklearn.neighbors import NearestNeighbors

    xy = sub[["spatial_x", "spatial_y"]].to_numpy(dtype=float)
    kk = min(int(k), len(sub) - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(xy)
    idx = nn.kneighbors(return_distance=False)[:, 1:]
    ids = sub["cell_id"].astype(str).to_numpy()
    fr, to = [], []
    for i in range(len(ids)):
        for j in idx[i]:
            if ids[i] < ids[j]:
                fr.append(ids[i])
                to.append(ids[j])
    return pd.DataFrame({"from": fr, "to": to}).drop_duplicates()


def _one_gene(obj: SodaObject, gene: str, assay_name: str) -> pd.Series:
    import h5py

    from .object_utils import assay_h5_paths

    paths = assay_h5_paths(obj, "rna", assay_name)
    if not paths:
        raise ValueError(f"No assay {assay_name}")
    vals = {}
    for path in paths:
        with h5py.File(path, "r") as h5:
            g = h5["counts"] if "counts" in h5 else h5[next(iter(h5.keys()))]
            feat = [z.decode() if isinstance(z, bytes) else str(z) for z in g["rownames"][:]]
            fmap = {n.lower(): i for i, n in enumerate(feat)}
            if gene.lower() not in fmap:
                continue
            row = fmap[gene.lower()]
            cells = [z.decode() if isinstance(z, bytes) else str(z) for z in g["colnames"][:]]
            indptr = np.asarray(g["p"][:], dtype=np.int64)
            ii = np.asarray(g["i"][:])
            xx = np.asarray(g["x"][:], dtype=np.float64)
            acc = np.zeros(len(cells), dtype=np.float64)
            want = ii == row
            if want.any():
                pos = np.flatnonzero(want)
                cell = np.searchsorted(indptr, pos, side="right") - 1
                np.add.at(acc, cell, xx[want])
            vals.update(dict(zip(cells, acc)))
    if not vals:
        raise ValueError(f"Gene not in assay: {gene}")
    return pd.Series(vals)


def _moran(gene: str, vals: pd.Series, edges: pd.DataFrame) -> dict:
    z = vals.to_numpy(dtype=float)
    z = np.nan_to_num(z - np.nanmean(z))
    den = float(np.dot(z, z))
    pos = {c: i for i, c in enumerate(vals.index.astype(str))}
    num = 0.0
    w = 0
    for a, b in zip(edges["from"].astype(str), edges["to"].astype(str)):
        i, j = pos.get(a), pos.get(b)
        if i is None or j is None:
            continue
        num += z[i] * z[j]
        w += 1
    moran = (len(z) / w) * num / den if den > 0 and w else float("nan")
    return {"gene": gene, "moran_i": moran, "n_edges": w}


def spatial_plot(
    x,
    col_by: str = "clusters",
    gene: str | None = None,
    max_spots: int = 200000,
    mark: str = "auto",
    out_name: str | None = None,
) -> str:
    import matplotlib.pyplot as plt

    obj = as_obj(x)
    cd = obj.cell_data
    if "spatial_x" not in cd.columns:
        raise ValueError("No spatial coordinates. Run add_10x_image first.")
    cd = cd[np.isfinite(cd["spatial_x"]) & np.isfinite(cd["spatial_y"])].copy()
    if "in_tissue" in cd.columns:
        tissue = pd.to_numeric(cd["in_tissue"], errors="coerce")
        cd = cd[tissue.isna() | (tissue == 1)]
    plat = set(cd["spatial_platform"].dropna().astype(str)) if "spatial_platform" in cd.columns else set()
    if mark == "auto":
        mark = "raster" if "visium_hd" in plat else "point"
    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_tissue(obj, cd, ax)
    if mark == "raster":
        _draw_raster(ax, cd, col_by)
    elif len(cd) > max_spots:
        cd = cd.sample(max_spots, random_state=1)
    if mark == "raster":
        ax.set_aspect("equal")
        ax.axis("off")
        dest = out_name or str(obj.root / "plots" / "spatial.png")
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=150)
        plt.close(fig)
        return dest
    if col_by == "gene":
        raise NotImplementedError("Gene colors on the spatial plot are in R spatial.plot().")
    if col_by == "cc" and "Phase" in cd.columns:
        color = cd["Phase"].astype(str)
        for name, sub in cd.groupby(color):
            ax.scatter(sub["spatial_x"], sub["spatial_y"], s=4, label=name, linewidths=0)
        ax.legend(frameon=False, markerscale=3)
    elif "cluster_id" in cd.columns:
        for name, sub in cd.groupby(cd["cluster_id"].astype(str)):
            ax.scatter(sub["spatial_x"], sub["spatial_y"], s=4, label=name, linewidths=0)
        ax.legend(frameon=False, markerscale=3, fontsize=7)
    else:
        ax.scatter(cd["spatial_x"], cd["spatial_y"], s=4, c="0.4", linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    dest = out_name or str(obj.root / "plots" / "spatial.png")
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def _draw_tissue(obj: SodaObject, cd: pd.DataFrame, ax) -> None:
    import matplotlib.pyplot as plt

    plat = set(cd["spatial_platform"].dropna().astype(str)) if "spatial_platform" in cd.columns else set()
    if "xenium" in plat or "spatial_sample" not in cd.columns:
        ax.invert_yaxis()
        return
    samples = [s for s in cd["spatial_sample"].dropna().unique()]
    if len(samples) != 1:
        return
    folder = obj.root / "images" / str(samples[0])
    js = folder / "scalefactors.json"
    sf = 1.0
    if js.is_file():
        sc = json.loads(js.read_text())
        sf = float(sc.get("tissue_lowres_scalef") or sc.get("tissue_hires_scalef") or 1)
    pics = list(folder.glob("tissue_lowres_image.png")) or list(folder.glob("tissue_*image.png"))
    if pics:
        img = plt.imread(pics[0])
        ax.imshow(img, origin="upper")
    else:
        ax.invert_yaxis()
    cd["spatial_x"] = cd["spatial_x"] * sf
    cd["spatial_y"] = cd["spatial_y"] * sf


def _draw_raster(ax, cd: pd.DataFrame, col_by: str) -> None:
    x = cd["spatial_x"].to_numpy(dtype=float)
    y = cd["spatial_y"].to_numpy(dtype=float)
    if col_by == "cc" and "Phase" in cd.columns:
        codes, _labels = pd.factorize(cd["Phase"].astype(str))
        values = codes.astype(float)
    elif "cluster_id" in cd.columns and col_by != "gene":
        codes, _labels = pd.factorize(cd["cluster_id"].astype(str))
        values = codes.astype(float)
    else:
        values = np.ones(len(cd))
    nx = 800
    hist, xe, ye = np.histogram2d(x, y, bins=nx, weights=values)
    cnt, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    mean = np.divide(hist, cnt, out=np.full_like(hist, np.nan), where=cnt > 0)
    ax.pcolormesh(xe, ye, mean.T, shading="flat", alpha=0.9)


def _find_all(root: Path, names: list[str]) -> list[Path]:
    found = []
    for nm in names:
        for base in (root, root / "spatial"):
            p = base / nm
            if p.is_file():
                found.append(p)
    return found


def _find(root: Path, names: list[str]) -> Path | None:
    for nm in names:
        for base in (root, root / "spatial"):
            p = base / nm
            if p.is_file():
                return p
    return None


def _read_positions(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        df.columns = [c.lower() for c in df.columns]
        if "pxl_col_in_fullres" not in df.columns and "pxl_col" in df.columns:
            df["pxl_col_in_fullres"] = df["pxl_col"]
        if "pxl_row_in_fullres" not in df.columns and "pxl_row" in df.columns:
            df["pxl_row_in_fullres"] = df["pxl_row"]
        return df
    line = path.open().readline()
    header = "barcode" in line.lower()
    if header:
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, header=None)
        cols = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
        df.columns = cols[: df.shape[1]]
    df.columns = [c.lower() for c in df.columns]
    if "pxl_col_in_fullres" not in df.columns and "pxl_col" in df.columns:
        df["pxl_col_in_fullres"] = df["pxl_col"]
    if "pxl_row_in_fullres" not in df.columns and "pxl_row" in df.columns:
        df["pxl_row_in_fullres"] = df["pxl_row"]
    return df


def add_xenium(x, input: str | Path, condition_names: str | None = None) -> SodaObject:
    """Match Xenium cell centroids. Transcripts and the OME-TIFF stay on disk."""
    obj = as_obj(x)
    root = Path(input)
    if not root.is_dir():
        raise FileNotFoundError(root)
    cells_path = _xenium_find(root, ["cells.parquet", "cells.csv.gz", "cells.csv"])
    if cells_path is None:
        raise FileNotFoundError(f"No cells.parquet in {root}")
    cells = pd.read_parquet(cells_path) if cells_path.suffix == ".parquet" else pd.read_csv(cells_path)
    cells.columns = [c.lower() for c in cells.columns]
    sample = condition_names or root.name
    um = _xenium_pixel(root)
    img = _xenium_find(root, ["morphology_mip.ome.tif", "morphology_focus.ome.tif", "morphology.ome.tif"])
    tx = _xenium_find(root, ["transcripts.parquet"])
    dest = obj.root / "images" / str(sample)
    dest.mkdir(parents=True, exist_ok=True)
    cells.to_csv(dest / "cells.tsv", sep="\t", index=False)
    (dest / "xenium.json").write_text(json.dumps({
        "platform": "xenium",
        "um_per_px": um,
        "image": str(img) if img else None,
        "transcripts": str(tx) if tx else None,
    }))
    cell_ids = _cell_ids(obj)
    cd = obj.cell_data.copy()
    if "cell_id" not in cd.columns:
        cd["cell_id"] = cd.index.astype(str)
    cd = cd.set_index(cd["cell_id"].astype(str), drop=False)
    hit = _match(cells["cell_id"].astype(str).tolist(), cell_ids, str(sample))
    ok = ~np.isnan(hit)
    if not ok.any():
        raise ValueError("add_xenium: no cell_id values matched the RNA barcodes.")
    sub = cells.loc[ok].copy()
    sub["cell_id"] = [cell_ids[int(j)] for j in hit[ok]]
    sub = sub.drop_duplicates("cell_id").set_index("cell_id")
    for col in ("spatial_x", "spatial_y", "spatial_x_um", "spatial_y_um", "spatial_um_per_px"):
        if col not in cd.columns:
            cd[col] = np.nan
    cd.loc[sub.index, "spatial_x"] = sub["x_centroid"].to_numpy()
    cd.loc[sub.index, "spatial_y"] = sub["y_centroid"].to_numpy()
    cd.loc[sub.index, "spatial_x_um"] = sub["x_centroid"].to_numpy()
    cd.loc[sub.index, "spatial_y_um"] = sub["y_centroid"].to_numpy()
    if um is not None:
        cd.loc[sub.index, "spatial_um_per_px"] = um
    cd.loc[sub.index, "spatial_sample"] = sample
    cd.loc[sub.index, "spatial_platform"] = "xenium"
    cd.loc[sub.index, "in_tissue"] = 1
    obj.cell_data = cd.reset_index(drop=True)
    persist_cell_data(obj)
    log_cmd(obj, "add_xenium", f"matched={int(ok.sum())}")
    return reload(obj)


def spatial_transcripts(
    x,
    gene: str,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    max_points: int = 200000,
    out_name: str | None = None,
) -> str:
    """One gene from transcripts.parquet, filtered by arrow, then down-sampled."""
    import matplotlib.pyplot as plt

    path = _transcript_path(x)
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise ImportError("pyarrow is required to stream transcripts.parquet") from exc
    dataset = ds.dataset(path)
    names = set(dataset.schema.names)
    gcol = "feature_name" if "feature_name" in names else "gene"
    xcol = "x_location" if "x_location" in names else "x"
    ycol = "y_location" if "y_location" in names else "y"
    expr = ds.field(gcol) == gene
    if xlim is not None:
        expr = expr & (ds.field(xcol) >= xlim[0]) & (ds.field(xcol) <= xlim[1])
    if ylim is not None:
        expr = expr & (ds.field(ycol) >= ylim[0]) & (ds.field(ycol) <= ylim[1])
    table = dataset.to_table(columns=[xcol, ycol], filter=expr)
    df = table.to_pandas()
    if df.empty:
        raise ValueError(f"No transcripts for gene: {gene}")
    if len(df) > max_points:
        df = df.sample(max_points, random_state=1)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(df[xcol], df[ycol], s=1, c="#c23b22", linewidths=0, alpha=0.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(gene)
    if isinstance(x, (str, Path)) and not Path(x).is_dir():
        dest = out_name or "spatial_transcripts.png"
    else:
        obj = as_obj(x)
        dest = out_name or str(obj.root / "plots" / "spatial_transcripts.png")
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def _xenium_find(root: Path, names: list[str]) -> Path | None:
    for p in root.rglob("*"):
        if p.name in names and p.is_file():
            return p
    return None


def _xenium_pixel(root: Path) -> float | None:
    path = _xenium_find(root, ["experiment.xenium"])
    if path is None:
        return None
    blob = json.loads(path.read_text())

    def walk(obj):
        if isinstance(obj, dict):
            for key in ("pixel_size", "microns_per_pixel"):
                if isinstance(obj.get(key), (int, float)):
                    return float(obj[key])
            if isinstance(obj.get("pixels_per_um"), (int, float)) and obj["pixels_per_um"]:
                return 1.0 / float(obj["pixels_per_um"])
            for val in obj.values():
                hit = walk(val)
                if hit is not None:
                    return hit
        elif isinstance(obj, list):
            for val in obj:
                hit = walk(val)
                if hit is not None:
                    return hit
        return None

    return walk(blob)


def _transcript_path(x) -> str:
    if isinstance(x, (str, Path)) and Path(x).is_file():
        return str(x)
    obj = as_obj(x)
    for js in (obj.root / "images").rglob("xenium.json"):
        meta = json.loads(js.read_text())
        tx = meta.get("transcripts")
        if tx and Path(tx).is_file():
            return tx
    raise FileNotFoundError("No transcripts.parquet. Run add_xenium first.")
