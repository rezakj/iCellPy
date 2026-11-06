"""scATAC and multiome helpers. Peak matrices stay off the RNA assay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .object_utils import as_obj, log_cmd, reload, write_json, write_tsv
from .peaks import merge_peaks, parse_peak_id
from .soda import SodaObject


def add_atac(
    x,
    input,
    sample_ids: list[str] | None = None,
    peaks=None,
    *,
    feature_type: str = "Peaks",
    assay_name: str = "counts",
    overwrite: bool = True,
) -> SodaObject:
    """Write modalities/atac/assays/counts. Several samples share one peak set."""
    from .io_h5 import write_csc_hdf5

    obj = as_obj(x)
    inputs = [input] if isinstance(input, (str, Path)) else list(input)
    if sample_ids is None:
        sample_ids = [_sample_id(p) for p in inputs]
    if len(sample_ids) != len(inputs):
        raise ValueError("sample_ids must have one id per input")
    mats = []
    frags = []
    for path, sid in zip(inputs, sample_ids):
        found = _find(path)
        mat, names, barcodes = _read_matrix(found["matrix"], feature_type)
        mats.append((sid, mat, names, barcodes))
        frags.append({"sample_id": sid, "fragments": found["fragments"]})
    consensus = _read_peaks_arg(peaks)
    if consensus is None:
        if len(mats) == 1:
            consensus = _peaks_from_names(mats[0][2])
        else:
            rows = []
            for sid, _mat, names, _bc in mats:
                for name in names:
                    hit = parse_peak_id(name)
                    if hit is None:
                        continue
                    rows.append({"sample": sid, "chromosome": hit[0], "start": hit[1], "end": hit[2]})
            consensus = merge_peaks(pd.DataFrame(rows))
    cells = _cell_ids(obj)
    cd = obj.cell_data
    peak_ids = list(consensus["peak_id"])
    acc_i: list[int] = []
    acc_j: list[int] = []
    acc_x: list[float] = []
    for sid, mat, names, barcodes in mats:
        mapped = _map_rows(names, consensus)
        cols = _match_cells(barcodes, cd, sid, cells)
        csc = mat.tocsc()
        for j in range(csc.shape[1]):
            if cols[j] is None:
                continue
            start, end = csc.indptr[j], csc.indptr[j + 1]
            for k in range(start, end):
                dest = mapped[csc.indices[k]]
                if dest is None:
                    continue
                acc_i.append(dest)
                acc_j.append(cols[j])
                acc_x.append(float(csc.data[k]))
    if not acc_x:
        raise ValueError("No ATAC counts overlapped the object cells and the peak set.")
    out = sparse.csc_matrix((acc_x, (acc_i, acc_j)), shape=(len(peak_ids), len(cells)))
    dest = obj.root / "modalities" / "atac" / "assays" / assay_name / "assay_source.h5"
    write_csc_hdf5(out, dest, feature_ids=peak_ids, cell_ids=cells, overwrite=overwrite)
    fd = pd.DataFrame(
        {
            "feature_id": peak_ids,
            "feature_name": peak_ids,
            "feature_type": "Peaks",
            "chromosome": list(consensus["chromosome"]),
            "start": list(consensus["start"]),
            "end": list(consensus["end"]),
        }
    )
    fd_path = obj.root / "metadata" / "atac_feature_data.tsv"
    write_tsv(fd, fd_path)
    frag_path = obj.root / "metadata" / "atac_fragments.json"
    write_json(frags, frag_path)
    _register(obj, assay_name, dest, active=True)
    log_cmd(obj, "add_atac", f"peaks={out.shape[0]} samples={','.join(sample_ids)}")
    return reload(obj)


def norm_atac(
    x,
    *,
    assay_name: str = "counts",
    new_assay_name: str = "tfidf",
    scale_factor: float = 1.0,
    overwrite: bool = True,
) -> SodaObject:
    """Signac TF-IDF method 1. Zeros stay implicit."""
    from .io_h5 import read_csc_hdf5, write_csc_hdf5
    from .object_utils import assay_h5_paths

    obj = as_obj(x)
    paths = assay_h5_paths(obj, "atac", assay_name)
    if not paths:
        raise ValueError(f"No ATAC assay {assay_name!r}. Run add_atac first.")
    mats = []
    features = None
    for path in paths:
        mat, feats, _cells = read_csc_hdf5(path)
        features = feats
        mats.append(mat.tocsc())
    mat = mats[0] if len(mats) == 1 else sparse.hstack(mats, format="csc")
    scored = _tfidf(mat, scale_factor)
    cells = _cell_ids(obj)
    dest = obj.root / "modalities" / "atac" / "assays" / new_assay_name / "assay_source.h5"
    write_csc_hdf5(
        scored, dest, feature_ids=list(features), cell_ids=cells, overwrite=overwrite
    )
    _register(obj, new_assay_name, dest, active=True, method="signac1")
    log_cmd(obj, "norm_atac", f"assay={new_assay_name}")
    return reload(obj)


def gene_activity(
    x,
    genes,
    *,
    upstream: int = 2000,
    downstream: int = 0,
    assay_name: str = "counts",
    new_assay_name: str = "gene.activity",
    overwrite: bool = True,
) -> SodaObject:
    """Sum peaks that overlap each gene window. Fragments are not read."""
    from .io_h5 import read_csc_hdf5, write_csc_hdf5
    from .object_utils import assay_h5_paths

    obj = as_obj(x)
    paths = assay_h5_paths(obj, "atac", assay_name)
    if not paths:
        raise ValueError(f"No ATAC assay {assay_name!r}.")
    mat, features, _cells = read_csc_hdf5(paths[0])
    genes_df = _read_genes(genes)
    genes_df = _windows(genes_df, upstream, downstream)
    gi, pi = _gene_peak_hits(genes_df, features)
    if not gi:
        raise ValueError("No peaks overlapped the gene windows.")
    G = sparse.csc_matrix(
        (np.ones(len(gi)), (np.asarray(gi), np.asarray(pi))),
        shape=(len(genes_df), mat.shape[0]),
    )
    scored = (G @ mat.tocsc()).tocsc()
    cells = _cell_ids(obj)
    dest = obj.root / "modalities" / "atac" / "assays" / new_assay_name / "assay_source.h5"
    write_csc_hdf5(
        scored, dest, feature_ids=list(genes_df["gene"]), cell_ids=cells, overwrite=overwrite
    )
    gpath = obj.root / "metadata" / "atac_genes.tsv"
    write_tsv(genes_df, gpath)
    _register(obj, new_assay_name, dest, active=False)
    log_cmd(obj, "gene_activity", f"genes={scored.shape[0]}")
    return reload(obj)


def add_multiome(
    x=None,
    rna_input=None,
    atac_input=None,
    input=None,
    sample_ids: list[str] | None = None,
    sample_id: str | None = None,
    peaks=None,
    *,
    out_dir: str = "iCellR2",
    overwrite: bool = False,
):
    """RNA + ATAC only. ``rna_input`` and ``atac_input`` are paired load10x paths.

    ``input`` sets both when one folder contains the two matrices. Creating
    the object from several samples is the R function, which keeps the
    matrices on disk.
    """
    from .make_obj import make_obj
    from .types import Sample

    if rna_input is None and atac_input is None and input is not None:
        rna_input = atac_input = input
    if rna_input is None or atac_input is None:
        raise ValueError("Provide rna_input and atac_input, or input for one shared folder.")
    rna_inputs = [rna_input] if isinstance(rna_input, (str, Path)) else list(rna_input)
    inputs = [atac_input] if isinstance(atac_input, (str, Path)) else list(atac_input)
    if len(rna_inputs) != len(inputs):
        raise ValueError("rna_input and atac_input must be the same length.")
    if sample_ids is None and sample_id is not None:
        sample_ids = [sample_id]
    if sample_ids is None:
        sample_ids = [_sample_id(p) for p in inputs]
    if x is None:
        if len(inputs) != 1:
            raise ValueError(
                "Python add_multiome creates one RNA sample. "
                "For several samples, build the RNA object first or use R add.multiome()."
            )
        path = _find(rna_inputs[0])["matrix"]
        mat, features, barcodes = _read_matrix(path, "Gene Expression")
        sample = Sample(
            sample_id=sample_ids[0],
            modality="rna",
            matrix=mat,
            feature_ids=features,
            cell_ids=barcodes,
        )
        x = make_obj(sample, out_dir=out_dir, overwrite=overwrite)
    return add_atac(x, inputs, sample_ids, peaks=peaks, feature_type="Peaks")


def atac_rna_merge(x, *, rna_dims=range(1, 31), atac_dims=range(2, 31)) -> SodaObject:
    """Scaled concat of RNA PCA and ATAC PCA. Does not replace reductions/pca."""
    from .object_utils import read_dense_h5, write_dense_h5

    obj = as_obj(x)
    rna_path = obj.root / "reductions" / "pca" / "cell_embeddings.h5"
    atac_path = obj.root / "modalities" / "atac" / "reductions" / "pca" / "cell_embeddings.h5"
    if not rna_path.is_file():
        raise ValueError("RNA PCA is missing. Run run_pca first.")
    if not atac_path.is_file():
        raise ValueError("ATAC PCA is missing. Run run_pca(modality='atac', assay_name='tfidf') first.")
    rna, rna_cells, _ = read_dense_h5(rna_path)
    atac, atac_cells, _ = read_dense_h5(atac_path)
    cells = _cell_ids(obj)
    rna = _take_rows(rna, rna_cells, cells)
    atac = _take_rows(atac, atac_cells, cells)
    rna_ix = [i - 1 for i in rna_dims if 1 <= i <= rna.shape[1]]
    atac_ix = [i - 1 for i in atac_dims if 1 <= i <= atac.shape[1]]
    if not rna_ix or not atac_ix:
        raise ValueError("No PCA dimensions in range.")
    joint = np.hstack([_block_scale(rna[:, rna_ix]), _block_scale(atac[:, atac_ix])])
    red = obj.root / "multimodal" / "rna_atac" / "joint_pca"
    red.mkdir(parents=True, exist_ok=True)
    emb = red / "cell_embeddings.h5"
    cols = [f"RNA_{i+1}" for i in range(len(rna_ix))] + [f"ATAC_{i+1}" for i in range(len(atac_ix))]
    write_dense_h5(joint, emb, cells, cols)
    info = {
        "name": "rna_atac",
        "method": "scaled_pca_concat",
        "embeddings": str(emb),
        "rna_dims": list(rna_dims),
        "atac_dims": list(atac_dims),
    }
    write_json(info, obj.root / "multimodal" / "rna_atac" / "multimodal.json")
    log_cmd(obj, "atac_rna_merge", f"dims={joint.shape[1]}")
    return reload(obj)


def _tfidf(mat: sparse.spmatrix, scale_factor: float) -> sparse.csc_matrix:
    csc = mat.tocsc().astype(np.float64)
    rs = np.asarray(csc.sum(axis=1)).ravel()
    n = csc.shape[1]
    idf = np.zeros(csc.shape[0], dtype=np.float64)
    pos = rs > 0
    idf[pos] = np.log1p(n / rs[pos])
    cs = np.asarray(csc.sum(axis=0)).ravel()
    data = np.array(csc.data, dtype=np.float64, copy=True)
    for j in range(csc.shape[1]):
        a, b = int(csc.indptr[j]), int(csc.indptr[j + 1])
        if a >= b or cs[j] <= 0:
            continue
        rows = csc.indices[a:b]
        data[a:b] = (data[a:b] / cs[j]) * idf[rows] * scale_factor
    return sparse.csc_matrix((data, csc.indices, csc.indptr), shape=csc.shape)


def _block_scale(m: np.ndarray) -> np.ndarray:
    sd = m.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    m = (m - m.mean(axis=0)) / sd
    return m / np.sqrt(m.shape[1])


def _take_rows(mat, rownames, want):
    idx = {c: i for i, c in enumerate(rownames)}
    if any(c not in idx for c in want):
        raise ValueError("PCA embeddings are not aligned to cell_data.")
    return mat[[idx[c] for c in want], :]


def _cell_ids(obj: SodaObject) -> list[str]:
    cd = obj.cell_data
    if "cell_id" in cd.columns:
        return [str(x) for x in cd["cell_id"]]
    return [str(x) for x in cd.index]


def _sample_id(path) -> str:
    name = Path(path).name
    for suffix in (".h5", ".hdf5"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name or "sample1"


def _find(path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        root = path.parent
        matrix = path
    else:
        root = path
        rel = [
            "filtered_peak_bc_matrix.h5",
            "filtered_feature_bc_matrix.h5",
            "raw_peak_bc_matrix.h5",
            "outs/filtered_peak_bc_matrix.h5",
            "outs/filtered_feature_bc_matrix.h5",
        ]
        matrix = None
        for r in rel:
            cand = path / r
            if cand.is_file():
                matrix = cand
                break
        if matrix is None:
            raise FileNotFoundError(f"No peak matrix under {path}")
    frag = None
    for folder in {root, matrix.parent}:
        f = folder / "fragments.tsv.gz"
        if f.is_file():
            frag = str(f.resolve())
    return {"matrix": matrix, "fragments": frag}


def _read_matrix(path: Path, feature_type: str | None):
    import h5py

    path = Path(path)
    if path.is_dir():
        from .load10x import _read_10x_dir

        mat, features, barcodes = _read_10x_dir(path)
        return mat, features, barcodes
    with h5py.File(path, "r") as h5:
        if "matrix" not in h5:
            from .io_h5 import read_csc_hdf5

            return read_csc_hdf5(path)
        g = h5["matrix"]
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(int(v) for v in g["shape"][:])
        barcodes = [x.decode() if isinstance(x, bytes) else str(x) for x in g["barcodes"][:]]
        fg = g["features"]
        key = "name" if "name" in fg else "id"
        features = [x.decode() if isinstance(x, bytes) else str(x) for x in fg[key][:]]
        types = None
        if "feature_type" in fg:
            types = [x.decode() if isinstance(x, bytes) else str(x) for x in fg["feature_type"][:]]
        mat = sparse.csc_matrix((data, indices, indptr), shape=shape)
    if feature_type and types is not None:
        keep = [i for i, t in enumerate(types) if t == feature_type]
        if not keep:
            raise ValueError(f"No features with type {feature_type!r} in {path}")
        mat = mat[keep, :]
        features = [features[i] for i in keep]
    return mat.tocsc(), features, barcodes


def _read_peaks_arg(peaks):
    if peaks is None:
        return None
    if isinstance(peaks, (str, Path)):
        tab = pd.read_csv(peaks, sep="\t")
        return tab
    return peaks


def _peaks_from_names(names: list[str]) -> pd.DataFrame:
    rows = []
    for name in names:
        hit = parse_peak_id(name)
        if hit is None:
            continue
        rows.append(
            {
                "chromosome": hit[0],
                "start": hit[1],
                "end": hit[2],
                "peak_id": f"{hit[0]}_{hit[1]}_{hit[2]}",
            }
        )
    if not rows:
        return pd.DataFrame({"chromosome": [], "start": [], "end": [], "peak_id": names})
    return pd.DataFrame(rows).drop_duplicates("peak_id")


def _map_rows(names: list[str], consensus: pd.DataFrame) -> list[int | None]:
    keys = {
        (str(r.chromosome), int(r.start), int(r.end)): i
        for i, r in enumerate(consensus.itertuples(index=False))
    }
    by_id = {str(r.peak_id): i for i, r in enumerate(consensus.itertuples(index=False))}
    out: list[int | None] = []
    pending = []
    for n, name in enumerate(names):
        hit = parse_peak_id(name)
        if hit is not None and (hit[0], hit[1], hit[2]) in keys:
            out.append(keys[(hit[0], hit[1], hit[2])])
        else:
            out.append(None)
            pending.append(n)
    # overlap against consensus for peaks that are not an exact interval
    by_chr: dict[str, list[int]] = {}
    for i, r in enumerate(consensus.itertuples(index=False)):
        by_chr.setdefault(str(r.chromosome), []).append(i)
    for n in pending:
        hit = parse_peak_id(names[n])
        if hit is None:
            if names[n] in by_id:
                out[n] = by_id[names[n]]
            continue
        best = None
        best_ov = 0
        for i in by_chr.get(hit[0], []):
            row = consensus.iloc[i]
            ov = min(hit[2], int(row.end)) - max(hit[1], int(row.start)) + 1
            if ov > best_ov:
                best_ov = ov
                best = i
        out[n] = best
    return out


def _match_cells(barcodes, cd: pd.DataFrame, sample_id: str, cell_ids: list[str]):
    def dot(z):
        return str(z).replace("-", ".")

    sids = cd["sample_id"].astype(str).tolist() if "sample_id" in cd.columns else [None] * len(cell_ids)
    bars = cd["barcode"].astype(str).tolist() if "barcode" in cd.columns else list(cell_ids)
    use = [i for i, s in enumerate(sids) if s == sample_id] or list(range(len(cell_ids)))
    lut = {}
    for i in use:
        lut[dot(bars[i])] = i
        lut[dot(cell_ids[i])] = i
        lut[dot(f"{sample_id}_{bars[i]}")] = i
    return [lut.get(dot(b)) for b in barcodes]


def _read_genes(genes) -> pd.DataFrame:
    if isinstance(genes, pd.DataFrame):
        df = genes.copy()
        df.columns = [str(c).lower() for c in df.columns]
        return df.rename(columns={"chrom": "chromosome", "chr": "chromosome", "gene_name": "gene", "name": "gene"})
    path = Path(genes)
    if path.suffix.lower() in {".gtf", ".gff", ".gff3"} or str(path).endswith(".gtf.gz"):
        rows = []
        opener = open
        text = path.read_text()
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            bits = line.split("\t")
            if len(bits) < 9 or bits[2] != "gene":
                continue
            name = _attr(bits[8], "gene_name") or _attr(bits[8], "gene_id")
            rows.append(
                {
                    "chromosome": bits[0],
                    "start": int(bits[3]),
                    "end": int(bits[4]),
                    "strand": bits[6],
                    "gene": name,
                }
            )
        if not rows:
            raise ValueError(f"GTF has no gene rows: {path}")
        return pd.DataFrame(rows)
    tab = pd.read_csv(path, sep="\t", header=None, comment="#")
    return pd.DataFrame(
        {
            "chromosome": tab.iloc[:, 0].astype(str),
            "start": tab.iloc[:, 1].astype(int) + 1,
            "end": tab.iloc[:, 2].astype(int),
            "gene": tab.iloc[:, 3].astype(str),
            "strand": tab.iloc[:, 5].astype(str) if tab.shape[1] >= 6 else "+",
        }
    )


def _attr(text: str, key: str):
    import re

    m = re.search(key + r' "([^"]+)"', text)
    return m.group(1) if m else None


def _windows(genes: pd.DataFrame, upstream: int, downstream: int) -> pd.DataFrame:
    genes = genes.dropna(subset=["gene"]).drop_duplicates("gene").copy()
    if "strand" not in genes.columns:
        genes["strand"] = "+"
    minus = genes["strand"].isin(["-", "-1"])
    start_pad = np.where(minus, downstream, upstream)
    end_pad = np.where(minus, upstream, downstream)
    genes["start"] = np.maximum(1, genes["start"].astype(int) - start_pad)
    genes["end"] = genes["end"].astype(int) + end_pad
    return genes.reset_index(drop=True)


def _gene_peak_hits(genes: pd.DataFrame, peak_names: list[str]):
    peaks = []
    for name in peak_names:
        hit = parse_peak_id(name)
        peaks.append(hit)
    gi, pi = [], []
    for g, grow in genes.iterrows():
        for p, hit in enumerate(peaks):
            if hit is None or hit[0] != str(grow.chromosome):
                continue
            ov = min(int(grow.end), hit[2]) - max(int(grow.start), hit[1]) + 1
            if ov > 0:
                gi.append(int(g))
                pi.append(p)
    return gi, pi


def _register(obj: SodaObject, assay_name: str, dest: Path, active: bool, method: str | None = None) -> None:
    man_path = obj.root / "soda.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    mods = man.setdefault("modalities", {})
    m = mods.setdefault("atac", {})
    assays = m.setdefault("assays", {})
    entry = {"active": active, "aggregation": "single", "path": str(dest.resolve())}
    if method:
        entry["method"] = method
    assays[assay_name] = entry
    if active:
        m["active_assay"] = assay_name
    write_json(man, man_path)
