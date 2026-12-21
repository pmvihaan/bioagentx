"""Curated marker panels for heuristic cluster labelling.

Each label maps to {"positive": [...], "negative": [...]}; the score is score_genes(positive) minus
max(score_genes(negative), 0): negative markers only penalise. Panels are canonical markers (cf. the Scanpy PBMC3k tutorial) and are a starting point:
they need expert review before scientific use. Proliferating_cells is a cell STATE, not a lineage.
"""
PANEL_META = {"pbmc_human": {"species": "human", "tissue": "peripheral blood (PBMC)"}}
PANELS: dict[str, dict[str, dict[str, list[str]]]] = {
    "pbmc_human": {
        "CD4_T_cell": {"positive": ["IL7R", "CD3D", "CD3E", "LTB"], "negative": ["CD8A", "CD8B", "NKG7"]},
        "CD8_T_cell": {"positive": ["CD3D", "CD3E", "CD8A", "CD8B", "CCL5"], "negative": []},
        "NK_cell": {"positive": ["NKG7", "GNLY", "GZMB", "PRF1", "FGFBP2"], "negative": ["CD3D", "CD3E", "CD8A"]},
        "B_cell": {"positive": ["MS4A1", "CD79A", "CD79B"], "negative": ["CD3D"]},
        "CD14_monocyte": {"positive": ["CD14", "LYZ", "S100A8", "S100A9"], "negative": []},
        "FCGR3A_monocyte": {"positive": ["FCGR3A", "LST1", "AIF1", "COTL1", "IFITM3"], "negative": ["CD14", "NKG7", "GNLY"]},
        "Dendritic_cell": {"positive": ["FCER1A", "CST3", "CLEC10A"], "negative": ["MS4A1", "CD79A"]},
        "Platelet": {"positive": ["PPBP", "PF4", "GNG11", "SDPR"], "negative": []},
        "Proliferating_cells": {"positive": ["MKI67", "TOP2A", "TYMS", "PCNA", "ZWINT"], "negative": []},
    },
}
