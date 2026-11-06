"""SODA utilities — validate / refresh / install-cli (iCellR2 parity)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .soda import SodaObject, open_soda
from .soda_layout import write_architecture


def _resolve_root(path: str | Path | SodaObject) -> Path:
    if isinstance(path, SodaObject):
        return Path(path.root).resolve()
    p = Path(path)
    if not p.is_dir() and Path(str(p) + ".soda").is_dir():
        p = Path(str(p) + ".soda")
    if not p.is_dir():
        raise FileNotFoundError(f"SODA directory not found: {path}")
    return p.resolve()


def _rel(root: Path, target: str | Path | None) -> str | None:
    if target is None:
        return None
    t = Path(str(target))
    try:
        if t.is_absolute():
            return str(t.resolve().relative_to(root)).replace("\\", "/")
    except Exception:
        pass
    s = str(target).replace("\\", "/")
    if s.startswith(str(root)):
        try:
            return str(Path(s).resolve().relative_to(root)).replace("\\", "/")
        except Exception:
            pass
    return s


def _make_manifest_relative(root: Path, man: dict[str, Any]) -> dict[str, Any]:
    out = dict(man)
    out["root_dir"] = "."
    out["portable"] = True
    mp = out.get("metadata_paths")
    if isinstance(mp, dict):
        out["metadata_paths"] = {k: _rel(root, v) for k, v in mp.items()}
    mods = out.get("modalities")
    if isinstance(mods, dict):
        new_mods: dict[str, Any] = {}
        for mod, md in mods.items():
            md2 = dict(md or {})
            assays = md2.get("assays")
            if isinstance(assays, dict):
                a2 = {}
                for an, av in assays.items():
                    av2 = dict(av or {})
                    if "path" in av2:
                        av2["path"] = _rel(root, av2.get("path"))
                    if "paths" in av2 and isinstance(av2["paths"], list):
                        av2["paths"] = [_rel(root, p) for p in av2["paths"]]
                    a2[an] = av2
                md2["assays"] = a2
            new_mods[mod] = md2
        out["modalities"] = new_mods
    return out


def validate_soda(
    path: str | Path | SodaObject,
    *,
    error: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Validate a SODA folder (same idea as iCellR2 ``validate.soda``)."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    try:
        root = _resolve_root(path)
    except FileNotFoundError as e:
        errors.append(str(e))
        out = {"ok": False, "errors": errors, "warnings": warnings, "checks": checks}
        if error:
            raise
        if verbose:
            print(f"SODA validate: FAIL\n  - {errors[0]}")
        return out

    checks["root"] = str(root)
    soda_json = root / "soda.json"
    man: dict[str, Any] | None = None
    if not soda_json.is_file():
        errors.append("Missing soda.json")
    else:
        try:
            man = json.loads(soda_json.read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"soda.json parse error: {e}")
            man = None
        if man is not None:
            checks["format"] = man.get("format")
            checks["schema_version"] = man.get("schema_version")
            checks["soda_version"] = man.get("soda_version")
            if str(man.get("format") or "") != "SODA":
                warnings.append("soda.json format field is not 'SODA'")
            if not man.get("schema_version"):
                warnings.append("soda.json missing schema_version")
            rd = str(man.get("root_dir") or "")
            if rd and rd not in (".",) and (rd.startswith("/") or rd.startswith("~") or (len(rd) > 1 and rd[1] == ":")):
                warnings.append("soda.json root_dir is absolute; prefer '.'")
            for nm, p in (man.get("metadata_paths") or {}).items():
                abs_p = root / str(p) if not Path(str(p)).is_absolute() else Path(str(p))
                if not abs_p.exists():
                    warnings.append(f"metadata_paths.{nm} missing: {p}")
            for mod, md in (man.get("modalities") or {}).items():
                for an, av in ((md or {}).get("assays") or {}).items():
                    ap = (av or {}).get("path")
                    if ap:
                        abs_p = root / str(ap) if not Path(str(ap)).is_absolute() else Path(str(ap))
                        adir = root / "modalities" / mod / "assays" / an
                        if not abs_p.exists() and not adir.is_dir():
                            warnings.append(f"Assay path missing for {mod}/{an}: {ap}")

    meta = root / "metadata"
    cell = meta / "cell_data.tsv"
    if not cell.is_file() and not (meta / "cell_data.parquet").is_file():
        # stem search
        alts = list(meta.glob("cell_data.*")) if meta.is_dir() else []
        if not alts:
            errors.append("Missing metadata/cell_data table")
    for f in ("project_info.json", "version.json"):
        if not (meta / f).is_file() and not (meta / f.replace(".json", ".rds")).is_file():
            warnings.append(f"Missing metadata/{f}")

    if not (root / "modalities").is_dir():
        warnings.append("Missing modalities/ directory")
    if not (root / "README.md").is_file():
        warnings.append("Missing README.md (will be written on next refresh)")

    ok = len(errors) == 0
    checks["n_errors"] = len(errors)
    checks["n_warnings"] = len(warnings)
    if verbose:
        print(f"SODA validate: {root}")
        print(f"  status: {'OK' if ok else 'FAIL'}")
        if checks.get("schema_version"):
            print(f"  schema: {checks.get('schema_version')}  soda: {checks.get('soda_version')}")
        if errors:
            print("  errors:")
            for e in errors:
                print(f"   - {e}")
        if warnings:
            print("  warnings:")
            for w in warnings:
                print(f"   - {w}")
    out = {"ok": ok, "errors": errors, "warnings": warnings, "checks": checks}
    if error and not ok:
        raise RuntimeError("\n".join(errors))
    return out


def _write_inventory(root: Path, man: dict[str, Any] | None) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        if rel.startswith(".git/") or "/__pycache__/" in f"/{rel}":
            continue
        entry: dict[str, Any] = {
            "path": rel,
            "bytes": p.stat().st_size,
            "mtime": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
        }
        files.append(entry)
    inv = {
        "root": ".",
        "n_files": len(files),
        "created": datetime.now(timezone.utc).isoformat(),
        "project_name": (man or {}).get("project_name"),
        "files": files,
    }
    (root / "inventory.json").write_text(json.dumps(inv, indent=2) + "\n", encoding="utf-8")
    return inv


def _write_readme(root: Path, man: dict[str, Any] | None) -> None:
    name = (man or {}).get("project_name") or root.name
    text = f"""# {name}

Single Omics Data Archive (SODA).

Open in R:
```r
library(iCellR2)
obj <- open.soda("{root.name}")
```

Open in Python:
```python
import icellpy as ic
obj = ic.open_soda("{root.name}")
```

Validate / refresh:
```
icellpy validate -soda {root.name}
icellpy refresh -soda {root.name}
```
"""
    (root / "README.md").write_text(text, encoding="utf-8")


def _write_file_manifest(root: Path) -> None:
    lines = ["# MANIFEST.txt — relative paths in this SODA archive", ""]
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root)).replace("\\", "/")
            if rel == "MANIFEST.txt":
                continue
            lines.append(rel)
    (root / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_html_index(root: Path, man: dict[str, Any] | None, inventory: dict[str, Any] | None) -> None:
    name = (man or {}).get("project_name") or root.name
    n_files = (inventory or {}).get("n_files", "?")
    mods = ", ".join((man or {}).get("modalities", {}).keys()) or "—"
    html = f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><title>{name} · SODA</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#0f172a}}
h1{{font-size:1.4rem}} .muted{{color:#64748b}} code{{background:#f1f5f9;padding:.1rem .35rem;border-radius:4px}}
.card{{border:1px solid #e2e8f0;border-radius:10px;padding:1rem 1.1rem;margin:1rem 0}}
</style></head><body>
<h1>{name}</h1>
<p class="muted">SODA archive · {n_files} files · modalities: {mods}</p>
<div class="card">
<strong>Open</strong>
<pre>import icellpy as ic
obj = ic.open_soda("{root.name}")

# R
library(iCellR2)
obj &lt;- open.soda("{root.name}")</pre>
</div>
<div class="card">
<strong>Sidecars</strong>
<ul>
<li><a href="soda.json">soda.json</a></li>
<li><a href="inventory.json">inventory.json</a></li>
<li><a href="README.md">README.md</a></li>
<li><a href="MANIFEST.txt">MANIFEST.txt</a></li>
<li><a href="architecture.txt">architecture.txt</a></li>
</ul>
</div>
<footer class="muted">Refreshed by icellpy refresh</footer>
</body></html>
"""
    (root / "index.html").write_text(html, encoding="utf-8")


def refresh_soda(path: str | Path | SodaObject) -> Path:
    """Rebuild portable sidecars (manifest, README, inventory, index, MANIFEST).

    Same role as iCellR2 ``refresh.soda``.
    """
    root = _resolve_root(path)
    sj = root / "soda.json"
    man: dict[str, Any] | None = None
    if sj.is_file():
        man = json.loads(sj.read_text(encoding="utf-8"))
        man = _make_manifest_relative(root, man)
        man["created"] = datetime.now(timezone.utc).isoformat()
        sj.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        # portable soda.info
        info_lines = [
            "key\tvalue",
            f"format\tSODA",
            f"soda_version\t{man.get('soda_version', '1.0.0')}",
            f"schema_version\t{man.get('schema_version', '1.0.0')}",
            f"project_name\t{man.get('project_name', root.name)}",
            "root_dir\t.",
        ]
        (root / "soda.info").write_text("\n".join(info_lines) + "\n", encoding="utf-8")
    inv = _write_inventory(root, man)
    _write_readme(root, man)
    _write_html_index(root, man, inv)
    _write_file_manifest(root)
    write_architecture(root)
    return sj if sj.is_file() else root


def install_cli(dir: str | Path | None = None) -> Path:
    """Symlink ``exec/icellpy`` into ``~/bin`` (or ``dir``). iCellR2 ``install.cli`` parity."""
    dest_dir = Path(dir or Path.home() / "bin").expanduser()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "icellpy"

    # Prefer package-adjacent exec/, then this source tree's exec/, then PATH
    candidates: list[Path] = []
    try:
        import icellpy as pkg

        pkg_root = Path(pkg.__file__).resolve().parent
        # installed: site-packages/icellpy — exec may live next to project
        for p in pkg_root.parents:
            cand = p / "exec" / "icellpy"
            if cand.is_file():
                candidates.append(cand)
                break
    except Exception:
        pass
    env_home = os.environ.get("ICELLPY_CLI_HOME", "")
    if env_home:
        candidates.insert(0, Path(env_home) / "icellpy")
    # source tree relative to this file: .../iCellPy/src/icellpy/soda_utils.py → ../../exec
    src_tree = Path(__file__).resolve().parents[2] / "exec" / "icellpy"
    candidates.append(src_tree)
    which = shutil.which("icellpy")
    if which:
        candidates.append(Path(which))

    src = next((c for c in candidates if c.is_file()), None)
    if src is None:
        raise FileNotFoundError(
            "Could not find exec/icellpy. Reinstall iCellPy or set ICELLPY_CLI_HOME to the exec/ folder."
        )
    src = src.resolve()
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    dest.symlink_to(src)
    try:
        src.chmod(src.stat().st_mode | 0o111)
    except Exception:
        pass
    print(f"[icellpy] install-cli OK\n  linked: {dest} -> {src}")
    print(f"  ensure PATH contains: {dest_dir}")
    return dest
