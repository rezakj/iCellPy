"""Shared peak set across samples. Same rules as R merge.peaks."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd


def merge_peaks(peaks, gap: int = 0, min_width: int = 1) -> pd.DataFrame:
    """Reduce overlapping peaks to one consensus set.

    ``peaks`` is a list of ids, a list of BED paths, a dict of sample to
    ids or paths, or a table with chromosome, start, and end. Coordinates
    in the result are closed and 1-based. ``chr:start-end``,
    ``chr_start_end``, and ``chr.start.end`` are accepted. A BED file is
    read as 0-based half-open and stored 1-based.

    The map from each input peak to ``peak_id`` is on ``df.attrs["map"]``.
    """
    gap = int(gap)
    min_width = int(min_width)
    if min_width < 1:
        raise ValueError("min_width must be a positive integer")
    raw = _collect(peaks)
    if raw.empty:
        raise ValueError("No peaks to merge")
    cons_parts = []
    map_parts = []
    for chrom, block in raw.groupby("chromosome", sort=False):
        consensus, mapping = _reduce_chrom(block, gap)
        consensus = consensus.loc[(consensus["end"] - consensus["start"] + 1) >= min_width]
        if consensus.empty:
            continue
        kept = set(consensus["peak_id"])
        cons_parts.append(consensus)
        map_parts.append(mapping.loc[mapping["consensus_id"].isin(kept)])
    if not cons_parts:
        raise ValueError("No peaks left after min_width")
    out = pd.concat(cons_parts, ignore_index=True)
    out = out.sort_values(["chromosome", "start", "end"]).reset_index(drop=True)
    mapping = pd.concat(map_parts, ignore_index=True)
    mapping = mapping.sort_values(["sample", "chromosome", "start"]).reset_index(drop=True)
    out.attrs["map"] = mapping
    out.attrs["gap"] = gap
    return out


def _peak_id(chrom: str, start: int, end: int) -> str:
    return f"{chrom}_{int(start)}_{int(end)}"


def _span(chrom: str, start: str, end: str):
    if not chrom:
        return None
    try:
        a = int(start)
        b = int(end)
    except ValueError:
        return None
    if b < a:
        a, b = b, a
    return chrom, a, b


def parse_peak_id(token: str):
    s = str(token).strip()
    if not s or s.lower() == "nan":
        return None
    if ":" in s:
        chrom, _, rest = s.rpartition(":")
        bits = rest.replace(" ", "").split("-")
        if len(bits) != 2:
            return None
        return _span(chrom, bits[0], bits[1])
    norm = s.replace(".", "_")
    bits = norm.split("_")
    if len(bits) >= 3 and bits[-1].isdigit() and bits[-2].isdigit():
        return _span("_".join(bits[:-2]), bits[-2], bits[-1])
    bits = s.split("-")
    if len(bits) >= 3 and bits[-1].isdigit() and bits[-2].isdigit():
        return _span("-".join(bits[:-2]), bits[-2], bits[-1])
    return None


def _collect(peaks) -> pd.DataFrame:
    rows: list[dict] = []

    def add_records(sample: str, records: list[tuple]):
        for chrom, start, end, peak_id in records:
            rows.append(
                {
                    "sample": sample,
                    "chromosome": chrom,
                    "start": int(start),
                    "end": int(end),
                    "peak_id": peak_id,
                }
            )

    if isinstance(peaks, pd.DataFrame):
        tab = _from_table(peaks)
        if "sample" not in tab.columns:
            tab["sample"] = "peaks"
        for sample, block in tab.groupby("sample", sort=False):
            recs = [
                (r.chromosome, r.start, r.end, _peak_id(r.chromosome, r.start, r.end))
                for r in block.itertuples(index=False)
            ]
            add_records(str(sample), recs)
    elif isinstance(peaks, dict):
        for sample, one in peaks.items():
            block = _collect(one)
            block["sample"] = str(sample)
            rows.extend(block.to_dict("records"))
    elif isinstance(peaks, (str, Path)):
        return _collect([peaks])
    else:
        tokens = list(peaks)
        files = [t for t in tokens if _is_path(t)]
        ids = [t for t in tokens if not _is_path(t)]
        for path in files:
            path = Path(path)
            add_records(path.name.split(".")[0] or "peaks", _read_bed(path))
        for token in ids:
            hit = parse_peak_id(str(token))
            if hit is None:
                continue
            add_records("peaks", [(hit[0], hit[1], hit[2], str(token))])
    if not rows:
        return pd.DataFrame(columns=["sample", "chromosome", "start", "end", "peak_id"])
    return pd.DataFrame(rows)


def _is_path(value) -> bool:
    try:
        return Path(str(value)).is_file()
    except OSError:
        return False


def _from_table(df: pd.DataFrame) -> pd.DataFrame:
    rename = {c: str(c).lower() for c in df.columns}
    df = df.rename(columns=rename)
    chrom = next((c for c in ("chromosome", "chrom", "chr", "seqnames", "seqname") if c in df.columns), None)
    start = next((c for c in ("start", "chromstart", "start_pos") if c in df.columns), None)
    end = next((c for c in ("end", "chromend", "stop", "end_pos") if c in df.columns), None)
    if not chrom or not start or not end:
        raise ValueError("A peak table needs chromosome, start, and end columns")
    out = pd.DataFrame(
        {
            "chromosome": df[chrom].astype(str),
            "start": df[start].astype(int),
            "end": df[end].astype(int),
        }
    )
    sample = next((c for c in ("sample", "sample_id", "sample.id") if c in df.columns), None)
    if sample:
        out["sample"] = df[sample].astype(str)
    swap = out["end"] < out["start"]
    if swap.any():
        a = out.loc[swap, "start"].copy()
        out.loc[swap, "start"] = out.loc[swap, "end"]
        out.loc[swap, "end"] = a
    return out


def _read_bed(path: Path) -> list[tuple]:
    opener = gzip.open if str(path).endswith(".gz") else open
    recs = []
    with opener(path, "rt") as fh:
        first = True
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("track") or line.startswith("browser"):
                continue
            bits = line.split("\t") if "\t" in line else line.split()
            if len(bits) < 3:
                raise ValueError(f"BED file needs chromosome, start, and end: {path}")
            if first and not bits[1].lstrip("-").isdigit():
                first = False
                continue
            first = False
            start = int(bits[1]) + 1
            end = int(bits[2])
            if end < start:
                start, end = end, start
            recs.append((bits[0], start, end, _peak_id(bits[0], start, end)))
    if not recs:
        raise ValueError(f"BED file is empty: {path}")
    return recs


def _reduce_chrom(block: pd.DataFrame, gap: int):
    d = block.sort_values(["start", "end", "peak_id"]).reset_index(drop=True)
    slack = 1 + gap
    groups = []
    cs = int(d.loc[0, "start"])
    ce = int(d.loc[0, "end"])
    bucket = [0]
    for i in range(len(d)):
        start = int(d.loc[i, "start"])
        end = int(d.loc[i, "end"])
        if i == 0 or start <= ce + slack:
            if end > ce:
                ce = end
            if i != 0:
                bucket.append(i)
        else:
            groups.append((cs, ce, bucket))
            cs, ce, bucket = start, end, [i]
    groups.append((cs, ce, bucket))
    chrom = str(d.loc[0, "chromosome"])
    cons_rows = []
    map_rows = []
    for cs, ce, idxs in groups:
        pid = _peak_id(chrom, cs, ce)
        samples = d.loc[idxs, "sample"]
        cons_rows.append(
            {
                "chromosome": chrom,
                "start": cs,
                "end": ce,
                "peak_id": pid,
                "n_peaks": len(idxs),
                "n_samples": int(samples.nunique()),
            }
        )
        for i in idxs:
            map_rows.append(
                {
                    "sample": d.loc[i, "sample"],
                    "peak_id": d.loc[i, "peak_id"],
                    "chromosome": chrom,
                    "start": int(d.loc[i, "start"]),
                    "end": int(d.loc[i, "end"]),
                    "consensus_id": pid,
                }
            )
    return pd.DataFrame(cons_rows), pd.DataFrame(map_rows)
