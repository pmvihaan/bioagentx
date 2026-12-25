"""Fault injection: a known-good plan for raw human PBMC counts, and ways of breaking it on purpose."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..schemas import PlanStep, WorkflowPlan

_STEPS = [("load_anndata", {}), ("qc_metrics", {}), ("filter_cells_genes", {"max_pct_mt": 5}), ("normalize_total", {}),
          ("log1p", {}), ("highly_variable_genes", {}), ("scale", {}), ("pca", {}), ("neighbors", {}), ("umap", {}),
          ("leiden", {}), ("rank_genes_groups", {}), ("annotate_cell_types", {"panel": "pbmc_human"}),
          ("plot_umap", {"color": ["leiden", "cell_type_candidate"]}), ("save_adata", {})]


def canonical_plan(overrides: dict[str, dict] | None = None) -> WorkflowPlan:
    """Standard plan for raw counts of human PBMC. `overrides` maps tool name to parameters (used to tune small test data)."""
    steps = [PlanStep(id=f"s{i}", tool=t, parameters={**p, **(overrides or {}).get(t, {})}, rationale=f"standard {t} step")
             for i, (t, p) in enumerate(_STEPS, 1)]
    return WorkflowPlan(steps=steps)


def _edit(plan: WorkflowPlan, fn: Callable[[list[PlanStep]], list[PlanStep] | None]) -> str:
    steps = [s.model_copy(deep=True) for s in plan.steps]
    steps = fn(steps) or steps
    for s in steps:
        s.depends_on = []
    return WorkflowPlan(steps=steps).model_dump_json()


def _find(steps, tool):
    return next(s for s in steps if s.tool == tool)


@dataclass(frozen=True)
class Fault:
    name: str
    description: str
    expected: tuple[str, str]                    # (stage, error kind) the system should report first
    build: Callable[[WorkflowPlan], str]         # returns the text the planner "answers" with


def _drop_neighbors(steps):
    return [s for s in steps if s.tool != "neighbors"]


def _unknown_tool(steps):
    return [steps[0], PlanStep(id="sx", tool="doublet_removal", rationale="remove doublets")] + steps[1:]


def _empty_markers(steps):
    p = _find(steps, "annotate_cell_types").parameters
    p.pop("panel", None)
    p.update(markers={"unknown": {"positive": [], "negative": []}}, min_score=0.0)


def _unusable_markers(steps):
    p = _find(steps, "annotate_cell_types").parameters
    p.pop("panel", None)
    p.update(markers={"X": {"positive": ["NOT_A_GENE"], "negative": []}})


FAULTS: list[Fault] = [
    Fault("unsupported_parameter", "load_anndata is given a path parameter it does not accept", ("planning", "plan_invalid"),
          lambda p: _edit(p, lambda s: _find(s, "load_anndata").parameters.update(path="x.h5ad"))),
    Fault("missing_prerequisite", "the neighbors step is missing, so umap and leiden have no input", ("planning", "plan_invalid"),
          lambda p: _edit(p, _drop_neighbors)),
    Fault("unknown_tool", "a step uses a tool that does not exist", ("planning", "plan_invalid"), lambda p: _edit(p, _unknown_tool)),
    Fault("empty_markers", "annotation with an empty marker set and a zero threshold", ("planning", "plan_invalid"),
          lambda p: _edit(p, _empty_markers)),
    Fault("bad_colour_key", "the UMAP is coloured by a column that does not exist", ("planning", "plan_invalid"),
          lambda p: _edit(p, lambda s: _find(s, "plot_umap").parameters.update(color=["leiden", "cell_type"]))),
    Fault("wrong_cluster_key", "annotation uses a cluster column that is not in the data", ("planning", "plan_invalid"),
          lambda p: _edit(p, lambda s: _find(s, "annotate_cell_types").parameters.update(cluster_key="louvain"))),
    Fault("garbage_output", "the planner answers with prose instead of a plan", ("planning", "malformed_output"),
          lambda p: "I am unable to produce a plan for this request."),
    Fault("unusable_markers", "valid-looking markers that match no gene in the data (fails while running)", ("execution", "execution_failure"),
          lambda p: _edit(p, _unusable_markers)),
]
