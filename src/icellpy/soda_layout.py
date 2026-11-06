"""Shared SODA directory layout (schema 1.0.0 — mirrors iCellR2)."""

from __future__ import annotations

import shutil
from importlib import resources
from pathlib import Path


# Top-level dirs created at make_obj (empty OK)
SODA_ROOT_DIRS = (
    "metadata",
    "metadata/clustering",
    "modalities",
    "reductions",
    "graphs",
    "images",
    "molecules",
    "segments",
    "multimodal",
    "indexes",
    "cache",
    "plots",
)

# Per-modality dirs
MODALITY_DIRS = (
    "assays",
    "filters",
    "sketches",
    "reductions",  # optional modality-local; R also uses soda/reductions
)

# Session log written by iCellPy (R writes iCellR2.log in the same SODA)
ICELLPY_LOG_NAME = "iCellPy.log"
BENCHMARK_NAME = "benchmark.txt"

# ALLOWED in SODA: .json .h5 .hdf5 .parquet .tsv .txt .log .info .uwot (+ plots)
# FORBIDDEN: .rds


def write_architecture(soda_root: str | Path) -> Path | None:
    """Copy package ``architecture.txt`` into the SODA root (iCellR2 parity)."""
    root = Path(soda_root)
    dest = root / "architecture.txt"
    try:
        src = Path(__file__).resolve().parent / "architecture.txt"
        if src.is_file():
            shutil.copy2(src, dest)
            return dest
    except OSError:
        pass
    try:
        pkg = resources.files("icellpy")
        data = pkg.joinpath("architecture.txt").read_text(encoding="utf-8")
        dest.write_text(data, encoding="utf-8")
        return dest
    except Exception:
        return None


def ensure_soda_layout(soda_root: str | Path, modality: str = "rna") -> Path:
    """Create the full SODA folder tree (even if empty), matching iCellR2."""
    root = Path(soda_root)
    root.mkdir(parents=True, exist_ok=True)
    for d in SODA_ROOT_DIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    mod = root / "modalities" / modality.lower()
    for d in MODALITY_DIRS:
        (mod / d).mkdir(parents=True, exist_ok=True)
    # Touch baseline log + benchmark scaffold (R-style branded files)
    from .session_log import ensure_log_scaffold

    ensure_log_scaffold(root)
    bm = root / BENCHMARK_NAME
    if not bm.exists() or bm.stat().st_size == 0:
        from .benchmark import write_benchmark_txt

        write_benchmark_txt(root)
    # Drop forbidden legacy placeholder if present
    legacy_rds = root / "metadata" / "session_stats.rds"
    if legacy_rds.is_file():
        try:
            legacy_rds.unlink()
        except OSError:
            pass
    write_architecture(root)
    return root
