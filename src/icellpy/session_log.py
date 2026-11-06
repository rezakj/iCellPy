"""iCellPy session log — layout mirrors iCellR2.log as closely as practical."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .soda_layout import BENCHMARK_NAME, ICELLPY_LOG_NAME

BORDER = "═" * 48
RULE = "-" * 48
SUMMARY_MARK = "======== SESSION SUMMARY =================="


def display_name(name: str) -> str:
    """Python ``run_pca`` → log ``run.pca`` (R-style)."""
    return str(name).replace("_", ".")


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


def _stamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _stamp_tz() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _fmt_args(args: Mapping[str, Any] | None) -> list[str]:
    if not args:
        return ["  (none)"]
    lines = []
    for k, v in args.items():
        if isinstance(v, bool):
            vv = "TRUE" if v else "FALSE"
        elif isinstance(v, str):
            vv = f'"{v}"'
        elif v is None:
            vv = "NULL"
        else:
            vv = str(v)
        # R uses dots in arg names in the log
        lines.append(f"  {str(k).replace('_', '.')} = {vv}")
    return lines


def log_path(soda_root: Path | str) -> Path:
    return Path(soda_root) / ICELLPY_LOG_NAME


def _log_body_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text().splitlines()
    except Exception:
        return []
    idx = [i for i, ln in enumerate(lines) if ln.startswith("======== SESSION SUMMARY")]
    if idx:
        cut = idx[0]
        lines = lines[:cut] if cut > 0 else []
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _session_summary_lines(soda_root: Path, st: dict[str, Any]) -> list[str]:
    tools = list(st.get("tools") or [])
    rate_line = None
    if tools:
        last = tools[-1]
        rate = last.get("cells_per_sec")
        if rate is not None and rate == rate:
            rate_line = f"Last rate:     {_fmt_num(round(rate))} cells/s"

    tool_lines: list[str] = []
    if tools:
        keep = tools[-8:]
        if len(tools) > 8:
            tool_lines.append(f"  … {len(tools) - 8} earlier tool(s)")
        for t in keep:
            fn = display_name(str(t.get("function_name", "?")))
            tool_lines.append(
                f"  - {fn:<18s}  wall {_fmt_time(t.get('wall', 0))}  ·  "
                f"CPU {float(t.get('cpu') or 0):.1f}s  ·  "
                f"RAM {max(0.0, float(t.get('peak_delta') or 0)):+.0f} MB"
            )
            tool_lines.append(f"      in:  {t.get('input_dir') or '—'}")
            tool_lines.append(f"      out: {t.get('output_dir') or '—'}")
            outs = t.get("outputs") or {}
            if isinstance(outs, dict) and outs:
                items = list(outs.items())
                for j, (nk, nv) in enumerate(items[:3]):
                    tool_lines.append(f"         {nk}: {nv}")
                if len(items) > 3:
                    tool_lines.append(f"         ... +{len(items) - 3} more")
    else:
        tool_lines = ["  (none yet)"]

    lines = [
        SUMMARY_MARK,
        f"Updated:       {_stamp_tz()}",
        f"SODA:          {st.get('soda_root') or soda_root}",
        f"Benchmark:     {Path(soda_root) / BENCHMARK_NAME}",
        f"Tools finished: {_fmt_num(st.get('n_tools') or len(tools))}",
        f"Total wall:    {_fmt_time(st.get('total_wall') or 0)}",
        f"Total CPU:     {float(st.get('total_cpu') or 0):.1f}s",
        f"Peak RAM Δ:    +{max(0.0, float(st.get('peak_ram_delta') or 0)):.0f} MB",
        f"Last step:     {display_name(str(st.get('last_step') or '—'))}",
        f"Last finished: {st.get('last_finished') or '—'}",
    ]
    if rate_line:
        lines.append(rate_line)
    lines.extend(["Processing:", *tool_lines, "=================================", ""])
    return lines


def write_soda_log(soda_root: Path | str, body_lines: list[str], st: dict[str, Any] | None = None) -> Path:
    """Rewrite ``iCellPy.log`` = header + body + trailing session summary."""
    from .benchmark import load_session_stats

    root = Path(soda_root)
    path = log_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    soda_norm = str(root.resolve())
    body = list(body_lines)
    if not body or not any(ln.startswith("# iCellPy.log") for ln in body):
        header = [
            "# iCellPy.log — human-readable run log for this SODA archive",
            f"# SODA: {soda_norm}",
            f"# Created: {_stamp_tz()}",
            "#",
        ]
        body = header + body
    while body and not body[-1].strip():
        body.pop()
    if st is None:
        st = load_session_stats(root)
    out = body + [""] + _session_summary_lines(root, st)
    path.write_text("\n".join(out) + "\n")
    return path


def append_soda_log(soda_root: Path | str, lines: list[str], st: dict[str, Any] | None = None) -> Path:
    root = Path(soda_root)
    path = log_path(root)
    body = _log_body_lines(path)
    if lines:
        body = body + [ln for ln in lines if ln is not None]
    return write_soda_log(root, body, st=st)


def ensure_log_scaffold(soda_root: Path | str) -> Path:
    """Create empty branded log (header + empty summary) if missing."""
    root = Path(soda_root)
    path = log_path(root)
    if not path.exists() or path.stat().st_size == 0:
        write_soda_log(root, [])
    return path


def build_tool_log_block(
    name: str,
    *,
    wall: float,
    cpu: float = 0.0,
    peak_delta: float = 0.0,
    n_cells: int | None = None,
    input_dir: str | None = None,
    output_dir: str | None = None,
    arguments: Mapping[str, Any] | None = None,
    outputs: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    banner: list[str] | None = None,
    steps: list[str] | None = None,
    extra_lines: list[str] | None = None,
    msg: str = "",
    soda_root: Path | str | None = None,
) -> list[str]:
    """Build one R-style COMMAND + finish banner block for a finished tool."""
    fn = display_name(name)
    in_dir = input_dir or (str(soda_root) if soda_root else "—")
    out_dir = output_dir or (str(soda_root) if soda_root else "—")
    ts = _stamp()

    args = dict(arguments or {})
    if msg and "msg" not in args and "=" in msg:
        # keep free-form msg for banner; don't force into args
        pass
    outs = dict(outputs or {})
    if soda_root is not None:
        root = Path(soda_root)
        outs.setdefault("Archive", str(root.resolve()))
        outs.setdefault("Log", str(log_path(root).resolve()))
        outs.setdefault("Benchmark", str((root / BENCHMARK_NAME).resolve()))

    lines: list[str] = [
        f"[{ts}] COMMAND  {fn}",
        f"  input_dir:  {in_dir}",
        f"  output_dir: {out_dir}",
        "  arguments:",
        *_fmt_args(args),
        "  outputs:",
        *_fmt_args(outs if outs else None),
        "",
        f"[{ts}]",
        BORDER,
        f"  iCellPy  ::  {fn}",
        BORDER,
    ]
    ban = list(banner or [])
    if not ban and msg:
        ban = [msg]
    for ln in ban:
        lines.append(f"  {ln}")
    if ban:
        lines.append("")
    for ln in steps or []:
        lines.append(ln if ln.startswith("[") or ln.startswith(" ") else f"  {ln}")
    lines.append(RULE)
    lines.append(f"  Input dir:   {in_dir}")
    lines.append(f"  Output dir:  {out_dir}")
    if inputs:
        lines.append("  Inputs")
        for lab, p in inputs.items():
            lines.append(f"  {str(lab) + ':':<12s} {p}")
    if outs:
        lines.append("  Outputs")
        for lab, p in outs.items():
            lines.append(f"  {str(lab) + ':':<12s} {p}")
    lines.append("")
    for ln in extra_lines or []:
        if ln:
            lines.append(f"  {ln}" if not str(ln).startswith("  ") else str(ln))
    rate_txt = ""
    if n_cells is not None and wall and wall > 0:
        rate_txt = f"  ·  {_fmt_num(round(float(n_cells) / float(wall)))} cells/s"
    lines.append(
        f"  Done in {_fmt_time(wall)}  ·  CPU {float(cpu):.1f}s  ·  "
        f"+{max(0.0, float(peak_delta)):.0f} MB peak{rate_txt}"
    )
    lines.append(BORDER)
    lines.append("")
    return lines
