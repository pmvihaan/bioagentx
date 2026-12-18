import json

import pytest

from bioagentx.schemas import PlanStep, WorkflowPlan

QUESTION = ("Analyse this PBMC single-cell RNA-seq dataset, identify cell populations, generate UMAP "
            "visualisations and identify marker genes.")

RESEARCH_JSON = json.dumps({
    "objective": "Identify cell populations and marker genes in a PBMC scRNA-seq dataset",
    "analysis_type": "scRNA-seq clustering and marker analysis",
    "dataset_requirements": ["count matrix as AnnData", "gene symbols in var_names"],
    "expected_outputs": ["UMAP figures", "cluster marker table"],
    "candidate_methods": ["Leiden clustering", "Wilcoxon rank-sum test"],
    "missing_info": ["species not stated"],
    "blocking_missing_info": [],
    "limitations": ["Annotation depends on marker choice"],
})

MARKERS = {"T_cell": ["CD3D", "CD3E"], "B_cell": ["MS4A1", "CD79A"], "Monocyte": ["CD14", "LYZ"]}


def step(i, tool, params=None, deps=None, outs=None):
    return {"id": f"s{i}", "tool": tool, "parameters": params or {}, "depends_on": deps or [],
            "rationale": f"{tool} is needed for the objective", "expected_outputs": outs or []}


def pbmc_steps():
    tools = [("load_anndata", {}), ("qc_metrics", {}), ("filter_cells_genes", {"max_pct_mt": 5}),
             ("normalize_total", {}), ("log1p", {}), ("highly_variable_genes", {}), ("scale", {}), ("pca", {}),
             ("neighbors", {}), ("umap", {}), ("leiden", {}), ("rank_genes_groups", {}),
             ("annotate_cell_types", {"markers": MARKERS}),
             ("plot_umap", {"color": ["leiden", "cell_type_candidate"]}), ("save_adata", {})]
    return [step(i, t, p, deps=[f"s{i-1}"] if i > 1 else []) for i, (t, p) in enumerate(tools, 1)]


def plan_json(steps=None):
    return json.dumps({"steps": steps or pbmc_steps(), "skipped_steps": [],
                       "validation_requirements": ["outputs exist", "no NaN in embeddings"],
                       "limitations": ["single sample; no batch correction"]})


@pytest.fixture
def pbmc_plan():
    return WorkflowPlan.model_validate_json(plan_json())
