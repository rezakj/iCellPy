"""SODA open / inspect (schema 1.0.0 — shared with iCellR2)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


def _resolve_soda_root(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.exists() and Path(str(p) + ".soda").is_dir():
        p = Path(str(p) + ".soda")
    if not p.is_dir():
        raise FileNotFoundError(f"SODA directory not found: {path}")
    return p.resolve()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open() as f:
        return json.load(f)


def _read_table(stem: Path) -> pd.DataFrame | None:
    # Prefer portable formats; .rds is forbidden in SODA (R-only legacy).
    for ext in (".tsv", ".parquet"):
        cand = Path(str(stem) + ext)
        if not cand.is_file():
            continue
        if ext == ".tsv":
            return pd.read_csv(cand, sep="\t")
        if ext == ".parquet":
            return pd.read_parquet(cand)
    rds = Path(str(stem) + ".rds")
    if rds.is_file():
        raise ValueError(
            f"Found legacy RDS table {rds.name}; re-save from iCellR2 as TSV "
            "or open with R / open.soda()."
        )
    return None


@dataclass
class SodaObject:
    """Handle-only view of a SODA archive (metadata + on-disk paths)."""

    root: Path
    manifest: dict[str, Any] = field(default_factory=dict)
    cell_data: pd.DataFrame = field(default_factory=pd.DataFrame)
    sample_data: pd.DataFrame = field(default_factory=pd.DataFrame)
    project_info: dict[str, Any] = field(default_factory=dict)
    modalities: dict[str, Any] = field(default_factory=dict)
    multimodal: dict[str, Any] = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return int(self.cell_data.shape[0])

    @property
    def n_samples(self) -> int:
        if self.sample_data is None or self.sample_data.empty:
            return 0
        return int(self.sample_data.shape[0])

    def __repr__(self) -> str:
        mods = ",".join(self.modalities.keys()) or "?"
        return (
            f"SodaObject(root={self.root.name!r}, cells={self.n_cells}, "
            f"samples={self.n_samples}, modalities=[{mods}])"
        )


def open_soda(path: str | Path, modality: str | None = None) -> SodaObject:
    """Rebuild a handle-only object from a ``*.soda`` directory."""
    root = _resolve_soda_root(path)
    man = _read_json(root / "soda.json") or {}
    if not man:
        info = root / "soda.info"
        legacy = root / "soda.tsv"
        kv_path = info if info.is_file() else legacy if legacy.is_file() else None
        if kv_path is not None:
            kv = pd.read_csv(kv_path, sep="\t")
            if {"key", "value"}.issubset(kv.columns):
                man = dict(zip(kv["key"].astype(str), kv["value"]))

    meta = root / "metadata"
    cell_data = _read_table(meta / "cell_data")
    sample_data = _read_table(meta / "sample_data")
    project_info = _read_json(meta / "project_info.json") or {}

    if cell_data is None:
        cell_data = pd.DataFrame()
    elif "cell_id" in cell_data.columns:
        cell_data = cell_data.set_index("cell_id", drop=False)

    if sample_data is None:
        sample_data = pd.DataFrame()

    modalities: dict[str, Any] = {}
    mods_root = root / "modalities"
    mod_names = set((man.get("modalities") or {}).keys())
    if mods_root.is_dir():
        mod_names |= {p.name for p in mods_root.iterdir() if p.is_dir()}
    if not mod_names:
        mod_names = {"rna"}

    for mod in sorted(mod_names):
        mdir = mods_root / mod
        assays: dict[str, Any] = {}
        assay_root = mdir / "assays"
        if assay_root.is_dir():
            for ad in assay_root.iterdir():
                if not ad.is_dir():
                    continue
                h5s = list(ad.rglob("*.h5")) + list(ad.rglob("*.hdf5"))
                # Prefer Cell Ranger / R naming: one merged file, not aliases
                preferred = [p for p in h5s if p.name == "assay_source.h5"]
                if preferred:
                    h5s = preferred
                else:
                    # counts/: keep per-sample *.h5; drop duplicate aliases of same stem
                    by_parent: dict[str, list] = {}
                    for p in h5s:
                        by_parent.setdefault(str(p.parent), []).append(p)
                    h5s = []
                    for group in by_parent.values():
                        if len(group) == 1:
                            h5s.extend(group)
                        else:
                            # prefer <sample>.h5 over extras
                            named = [p for p in group if p.stem == Path(p.parent).name]
                            h5s.extend(named or group[:1])
                # Pointer-only samples (copy.raw=FALSE): resolve external 10x H5
                if not h5s:
                    for ptr in sorted(ad.rglob("tenx_pointer.json")):
                        try:
                            src = json.loads(ptr.read_text()).get("source")
                        except Exception:
                            src = None
                        if src and Path(src).is_file():
                            h5s.append(Path(src))
                assays[ad.name] = {
                    "paths": [str(h) for h in sorted(h5s)],
                }
                # Detect lazy_norm: size_factors.tsv with no HDF5
                sf = ad / "size_factors.tsv"
                if not h5s and sf.is_file():
                    assays[ad.name] = {
                        "aggregation": "lazy_norm",
                        "aggregation_type": "lazy_norm",
                        "source_assay": "counts",
                        "size_factors_path": str(sf.resolve()),
                        "paths": [],
                        "path": None,
                    }
        reds: dict[str, Any] = {}
        for red_root in (mdir / "reductions", root / "reductions"):
            if not red_root.is_dir():
                continue
            for rd in red_root.iterdir():
                if not rd.is_dir():
                    continue
                emb = rd / "cell_embeddings.h5"
                meta_json = rd / "reduction.json"
                reds[rd.name] = {
                    "embeddings": str(emb) if emb.is_file() else None,
                    "meta": str(meta_json) if meta_json.is_file() else None,
                }
        modalities[mod] = {
            "assays": assays,
            "reductions": reds,
            "active_assay": (man.get("modalities") or {}).get(mod, {}).get(
                "active_assay"
            ),
        }
        # Prefer explicit manifest assay paths when present (avoids alias double-counts)
        man_assays = ((man.get("modalities") or {}).get(mod) or {}).get("assays") or {}
        for aname, ainfo in man_assays.items():
            if not isinstance(ainfo, dict):
                continue
            entry = dict(assays.get(aname) or {})
            agg = ainfo.get("aggregation") or ainfo.get("aggregation_type")
            if agg:
                entry["aggregation"] = agg
                entry["aggregation_type"] = agg
            if ainfo.get("source_assay"):
                entry["source_assay"] = ainfo["source_assay"]
            if ainfo.get("size_factors_path"):
                entry["size_factors_path"] = ainfo["size_factors_path"]
            if ainfo.get("path"):
                entry["paths"] = [ainfo["path"]]
                entry["path"] = ainfo["path"]
            elif ainfo.get("paths"):
                entry["paths"] = list(ainfo["paths"])
            # lazy_norm may have path=null
            if agg == "lazy_norm":
                entry.setdefault("source_assay", ainfo.get("source_assay") or "counts")
                if not entry.get("size_factors_path"):
                    sf = root / "modalities" / mod / "assays" / aname / "size_factors.tsv"
                    if sf.is_file():
                        entry["size_factors_path"] = str(sf.resolve())
            assays[aname] = entry
        modalities[mod]["assays"] = assays

    if modality is None:
        modality = "rna" if "rna" in modalities else next(iter(modalities))
    modality = modality.lower()
    if modality not in modalities:
        raise KeyError(
            f"Modality {modality!r} not found. Available: {list(modalities)}"
        )

    multimodal: dict[str, Any] = {}
    mm_root = root / "multimodal"
    if not mm_root.is_dir() and (root / "integrations").is_dir():
        mm_root = root / "integrations"
    if mm_root.is_dir():
        for kid in sorted(p for p in mm_root.iterdir() if p.is_dir()):
            meta = kid / "multimodal.json"
            if meta.is_file():
                multimodal[kid.name] = _read_json(meta) or {"dir": str(kid)}
            else:
                multimodal[kid.name] = {"dir": str(kid)}
    if isinstance(man.get("multimodal"), dict):
        for key, val in man["multimodal"].items():
            multimodal.setdefault(key, val)

    obj = SodaObject(
        root=root,
        manifest=man,
        cell_data=cell_data,
        sample_data=sample_data,
        project_info=project_info,
        modalities=modalities,
        multimodal=multimodal,
    )
    # Match R open.soda: merge doublet columns from metadata/qc/doublets.tsv
    try:
        from .doublets import ensure_doublet_cols

        obj, _loaded, _path = ensure_doublet_cols(obj, persist=False)
    except Exception:
        pass
    return obj
