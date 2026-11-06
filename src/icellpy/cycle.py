"""Cell-cycle phase from streamed S and G2M means.

R ``cc()`` uses Tirosh control genes. This path uses the mean of each set,
which stays a few dozen genes on disk.
"""

from __future__ import annotations

import numpy as np

from .markers import i_score
from .object_utils import as_obj, log_cmd, persist_cell_data, reload
from .soda import SodaObject

S_GENES = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2",
    "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "HELLS", "RFC2", "RPA2", "NASP",
    "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2",
    "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM",
    "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8",
]
G2M_GENES = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80",
    "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "SMC4", "CCNB2",
    "CKAP2L", "CKAP2", "AURKB", "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1",
    "KIF20B", "HJURP", "CDCA3", "CDC20", "TTK", "CDC25C", "KIF2C", "RANGAP1",
    "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR", "AURKA",
    "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3",
    "CBX5", "CENPA",
]


def cc(x, s_genes=None, g2m_genes=None, assay_name: str = "data") -> SodaObject:
    obj = i_score(
        x,
        {"S": list(s_genes or S_GENES), "G2M": list(g2m_genes or G2M_GENES)},
        assay_name=assay_name,
        method="mean",
    )
    cd = obj.cell_data
    s = cd["score_S"].to_numpy(dtype=float)
    g = cd["score_G2M"].to_numpy(dtype=float)
    phase = np.array(["G1"] * len(cd), dtype=object)
    phase[(s > g) & (s > 0)] = "S"
    phase[(g > s) & (g > 0)] = "G2M"
    phase[np.isnan(s) | np.isnan(g)] = None
    cd = cd.copy()
    cd["Phase"] = phase
    obj.cell_data = cd
    persist_cell_data(obj)
    log_cmd(obj, "cc", "phase")
    return reload(obj)


def cell_cycle(x, scoring_list=None, assay_name: str = "data", **kwargs) -> SodaObject:
    if not scoring_list:
        return cc(x, assay_name=assay_name)
    obj = i_score(x, scoring_list, assay_name=assay_name, method="mean")
    cd = obj.cell_data
    if {"score_S", "score_G2M"} <= set(cd.columns):
        s = cd["score_S"].to_numpy(dtype=float)
        g = cd["score_G2M"].to_numpy(dtype=float)
        phase = np.array(["G1"] * len(cd), dtype=object)
        phase[(s > g) & (s > 0)] = "S"
        phase[(g > s) & (g > 0)] = "G2M"
        cd = cd.copy()
        cd["Phase"] = phase
        obj.cell_data = cd
        persist_cell_data(obj)
        return reload(obj)
    return obj
