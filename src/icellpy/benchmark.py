"""SODA ``benchmark.txt`` writer (iCellPy session timing; R has a parallel file)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .soda import SodaObject


def _rss_mb() -> float:
    try:
        import resource

        # macOS: bytes; Linux: KB
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if ru > 1e7:  # likely bytes (darwin)
            return ru / (1024.0 * 1024.0)
        return ru / 1024.0
    except Exception:
        return 0.0


def _fmt_time(sec: float) -> str:
    sec = float(sec or 0.0)
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        return f"{sec / 60.0:.1f}m"
    h = int(sec // 3600)
    m = (sec % 3600) / 60.0
    return f"{h}h {m:.1f}m"


def _fmt_num(x: float | int) -> str:
    try:
        return f"{int(round(float(x))):,}"
    except Exception:
        return "—"


def _stats_path(root: Path) -> Path:
    return root / "metadata" / "session_stats.json"


def load_session_stats(soda_root: Path) -> dict[str, Any]:
    p = _stats_path(Path(soda_root))
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {
        "soda_root": str(Path(soda_root).resolve()),
        "tools": [],
        "n_tools": 0,
        "total_wall": 0.0,
        "total_cpu": 0.0,
        "peak_ram_delta": 0.0,
        "last_step": None,
        "last_finished": None,
    }


def save_session_stats(soda_root: Path, st: dict[str, Any]) -> None:
    p = _stats_path(Path(soda_root))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=2, default=str))


def write_benchmark_txt(soda_root: Path | str, st: dict[str, Any] | None = None) -> Path:
    """Rewrite ``<soda>/benchmark.txt`` from session stats."""
    root = Path(soda_root)
    path = root / "benchmark.txt"
    if st is None:
        st = load_session_stats(root)
    soda_norm = str(root.resolve())
    tools = st.get("tools") or []
    rows: list[str] = []
    path_rows: list[str] = []
    if tools:
        for i, t in enumerate(tools, start=1):
            rate = t.get("cells_per_sec")
            rate_s = _fmt_num(rate) if rate is not None and rate == rate else "—"
            rows.append(
                f"{i:4d}  | {str(t.get('function_name', '?'))[:22]:<22s} | "
                f"{_fmt_time(t.get('wall', 0)):<10s} | {float(t.get('cpu') or 0):8.1f} | "
                f"{max(0.0, float(t.get('peak_delta') or 0)):+8.0f} | {rate_s:>12s} | "
                f"{t.get('timestamp') or '—'}"
            )
            block = [
                f"# {i:4d}  {t.get('function_name', '?')}",
                f"#        input:   {t.get('input_dir') or '—'}",
                f"#        output:  {t.get('output_dir') or '—'}",
            ]
            inns = t.get("inputs") or {}
            outs = t.get("outputs") or {}
            if inns:
                block.append("#        inputs:")
                if isinstance(inns, dict):
                    for j, (nm, val) in enumerate(inns.items(), start=1):
                        key = nm or f"path{j}"
                        block.append(f"#          - {key}: {val}")
                else:
                    for j, val in enumerate(inns, start=1):
                        block.append(f"#          - path{j}: {val}")
            if outs:
                block.append("#        outputs:")
                if isinstance(outs, dict):
                    for j, (nm, val) in enumerate(outs.items(), start=1):
                        key = nm or f"path{j}"
                        block.append(f"#          - {key}: {val}")
                else:
                    for j, val in enumerate(outs, start=1):
                        block.append(f"#          - path{j}: {val}")
            path_rows.extend(block)
    else:
        rows = ["   (no tools finished yet)"]
        path_rows = ["#   (none)"]

    sep = (
        "------+------------------------+------------+----------+----------+--------------+"
        "---------------------------"
    )
    hdr = (
        "   #  | function               | wall       |  CPU (s) | RAM Δ MB |     cells/s | finished"
    )
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    out = [
        "# iCellPy benchmark.txt — timing for every function run in this SODA archive",
        f"# SODA:    {soda_norm}",
        f"# Updated: {now}",
        "#",
        "# Wall = elapsed clock time. CPU = user+system process time.",
        "# RAM Δ = peak process memory growth during the call (MB). cells/s when available.",
        "# This file is rewritten after each finished iCellPy function.",
        "#",
        sep,
        hdr,
        sep,
        *rows,
        sep,
        "#",
        "# INPUT / OUTPUT PATHS",
        "# --------------------",
        *path_rows,
        "#",
        "# TOTALS",
        f"#   Tools finished: {_fmt_num(st.get('n_tools') or len(tools))}",
        f"#   Total wall:     {_fmt_time(st.get('total_wall') or 0)}",
        f"#   Total CPU:      {float(st.get('total_cpu') or 0):.1f}s",
        f"#   Peak RAM Δ:     +{max(0.0, float(st.get('peak_ram_delta') or 0)):.0f} MB",
        f"#   Last step:      {st.get('last_step') or '—'}",
        f"#   Last finished:  {st.get('last_finished') or '—'}",
        "#",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    return path


def record_tool(
    obj: SodaObject,
    name: str,
    *,
    wall: float,
    cpu: float = 0.0,
    peak_delta: float = 0.0,
    n_cells: int | None = None,
    input_dir: str | None = None,
    output_dir: str | None = None,
    msg: str = "",
    arguments: dict | None = None,
    outputs: dict | None = None,
    inputs: dict | None = None,
    banner: list[str] | None = None,
    steps: list[str] | None = None,
    extra_lines: list[str] | None = None,
) -> None:
    """Append one finished tool; rewrite ``benchmark.txt`` + R-style ``iCellPy.log``."""
    from .session_log import append_soda_log, build_tool_log_block, display_name

    root = Path(obj.root)
    st = load_session_stats(root)
    ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    cells_per_sec = None
    if n_cells is not None and wall and wall > 0:
        cells_per_sec = float(n_cells) / float(wall)
    in_dir = input_dir or str(root.resolve())
    out_dir = output_dir or str(root.resolve())
    outs = dict(outputs or {})
    inns = dict(inputs or {})
    entry = {
        "function_name": display_name(name),
        "wall": float(wall),
        "cpu": float(cpu),
        "peak_delta": float(peak_delta),
        "cells_per_sec": cells_per_sec,
        "timestamp": ts,
        "input_dir": in_dir,
        "output_dir": out_dir,
        "inputs": inns,
        "outputs": outs,
        "msg": msg,
    }
    tools = list(st.get("tools") or [])
    tools.append(entry)
    st["tools"] = tools
    st["n_tools"] = len(tools)
    st["total_wall"] = float(st.get("total_wall") or 0) + float(wall)
    st["total_cpu"] = float(st.get("total_cpu") or 0) + float(cpu)
    st["peak_ram_delta"] = max(float(st.get("peak_ram_delta") or 0), float(peak_delta))
    st["last_step"] = display_name(name)
    st["last_finished"] = ts
    st["soda_root"] = str(root.resolve())
    save_session_stats(root, st)
    write_benchmark_txt(root, st)

    block = build_tool_log_block(
        name,
        wall=wall,
        cpu=cpu,
        peak_delta=peak_delta,
        n_cells=n_cells,
        input_dir=in_dir,
        output_dir=out_dir,
        arguments=arguments,
        outputs=outs,
        inputs=inputs,
        banner=banner,
        steps=steps,
        extra_lines=extra_lines,
        msg=msg,
        soda_root=root,
    )
    append_soda_log(root, block, st=st)


@dataclass
class ToolClock:
    """Start at function entry; call ``finish()`` to log like iCellR2."""

    obj: SodaObject
    name: str
    t0: float = field(default_factory=time.perf_counter)
    c0: float = field(default_factory=time.process_time)
    rss0: float = field(default_factory=_rss_mb)
    n_cells: int | None = None
    input_dir: str | None = None
    output_dir: str | None = None
    arguments: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    banner: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    extra_lines: list[str] = field(default_factory=list)

    @classmethod
    def start(cls, obj: SodaObject, name: str, **kwargs) -> "ToolClock":
        return cls(obj=obj, name=name, **kwargs)

    def finish(self, msg: str = "", **kwargs) -> None:
        wall = time.perf_counter() - self.t0
        cpu = time.process_time() - self.c0
        peak_delta = max(0.0, _rss_mb() - self.rss0)
        # allow late overrides
        for k in (
            "n_cells",
            "input_dir",
            "output_dir",
            "arguments",
            "outputs",
            "inputs",
            "banner",
            "steps",
            "extra_lines",
        ):
            if k in kwargs and kwargs[k] is not None:
                setattr(self, k, kwargs[k])
        record_tool(
            self.obj,
            self.name,
            wall=wall,
            cpu=cpu,
            peak_delta=peak_delta,
            n_cells=self.n_cells,
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            msg=msg,
            arguments=self.arguments or None,
            outputs=self.outputs or None,
            inputs=self.inputs or None,
            banner=self.banner or None,
            steps=self.steps or None,
            extra_lines=self.extra_lines or None,
        )
