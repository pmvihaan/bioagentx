import ast
import re

import pytest

from bioagentx.agents.coding import CodingAgent
from bioagentx.schemas import CodingInput, PlanStep, WorkflowPlan
from bioagentx.tools.catalog import TOOLS
from tests.conftest import plan_json


def gen(plan, seed=7):
    return CodingAgent().run(CodingInput(plan=plan, seed=seed))


def test_generated_code_parses_and_matches_plan(pbmc_plan):
    r = gen(pbmc_plan)
    assert r.ok, r.record.error
    tree = ast.parse(r.output.source)
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for s in pbmc_plan.steps:
        assert f"step_{s.id}_{s.tool}" in funcs
    step_funcs = {f for f in funcs if f.startswith("step_")}
    assert len(step_funcs) == len(pbmc_plan.steps)  # no step outside the plan
    assert r.output.step_ids == [s.id for s in pbmc_plan.steps]


def test_reproducibility_and_no_absolute_paths(pbmc_plan):
    src = gen(pbmc_plan, seed=7).output.source
    assert "SEED = 7" in src and "random_state=ctx[\"seed\"]" in src
    strings = [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in strings if re.match(r"^(/|[A-Za-z]:\\)", s) and "BIOAGENTX" not in s and len(s) > 1 and " " not in s
                and s not in ("/")]


def test_defaults_resolved_into_params_and_plan_override_applied(pbmc_plan):
    src = gen(pbmc_plan).output.source
    ns = {}
    params_src = src.split("PARAMS = ")[1].split("\n\n\ndef ")[0]
    params = ast.literal_eval(params_src)
    assert params["s6"] == {"n_top_genes": 2000, "flavor": "seurat"}
    assert params["s3"]["max_pct_mt"] == 5 and params["s3"]["min_genes"] == 200
    assert params["s11"]["resolution"] == 1.0


def test_expected_outputs_and_dependencies(pbmc_plan):
    a = gen(pbmc_plan).output
    for f in ["qc_violin.png", "marker_genes.csv", "cluster_annotation_candidates.csv", "umap_leiden.png",
              "umap_cell_type_candidate.png", "processed.h5ad", "run_metadata.json"]:
        assert f in a.expected_outputs
    assert "igraph" in a.dependencies and "scanpy>=1.10" in a.dependencies
    assert any("heuristic" in x for x in a.assumptions)


def test_unknown_tool_unsupported_param_and_missing_required_rejected():
    def run(steps):
        return gen(WorkflowPlan(steps=steps)).record.error

    base = PlanStep(id="s1", tool="load_anndata", rationale="r")
    assert "no template" in run([base, PlanStep(id="s2", tool="shell", rationale="r")])["message"]
    assert "unsupported parameter" in run([PlanStep(id="s1", tool="load_anndata", rationale="r",
                                                    parameters={"evil": 1})])["message"]
    assert "requires one of parameters" in run([base, PlanStep(id="s2", tool="annotate_cell_types", rationale="r")])["message"]
    assert "invalid step id" in run([PlanStep(id="s1; import os", tool="load_anndata", rationale="r")])["message"]


def test_rationale_cannot_inject_code():
    plan = WorkflowPlan(steps=[PlanStep(id="s1", tool="load_anndata", rationale='x\nimport os; os.system("rm -rf /")\n"""')])
    src = gen(plan).output.source
    ast.parse(src)
    assert not any(isinstance(n, ast.Import) and any(a.name == "os" for a in n.names) for n in ast.walk(ast.parse(src)))


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_every_catalog_template_is_valid_python(tool):
    spec = TOOLS[tool]
    params = {"markers": {"T": ["CD3D"]}} if tool == "annotate_cell_types" else {}
    steps = [PlanStep(id="s1", tool="load_anndata", rationale="r")]
    if tool != "load_anndata":
        steps.append(PlanStep(id="s2", tool=tool, parameters=params, rationale="r"))
    ast.parse(gen(WorkflowPlan(steps=steps)).output.source)


def _annot(params):
    steps = [PlanStep(id="s1", tool="load_anndata", rationale="r"),
             PlanStep(id="s2", tool="annotate_cell_types", parameters=params, rationale="r")]
    return gen(WorkflowPlan(steps=steps))


def test_panel_resolved_into_params_with_thresholds_and_review_note():
    r = _annot({"panel": "pbmc_human"})
    assert r.ok, r.record.error
    params = ast.literal_eval(r.output.source.split("PARAMS = ")[1].split("\n\n\ndef ")[0])["s2"]
    assert "CD8_T_cell" in params["markers"] and params["panel"] == "pbmc_human"
    assert params["min_score"] == 0.2 and params["min_margin"] == 0.1
    assert any("expert review" in a for a in r.output.assumptions)
    ast.parse(r.output.source)


def test_panel_errors():
    assert "unknown panel" in _annot({"panel": "mouse_brain"}).record.error["message"]
    assert "not both" in _annot({"panel": "pbmc_human", "markers": {"T": ["CD3D"]}}).record.error["message"]
    assert "requires one of parameters" in _annot({}).record.error["message"]


def test_positive_negative_marker_dict_accepted():
    assert _annot({"markers": {"NK": {"positive": ["NKG7"], "negative": ["CD3D"]}}}).ok


def test_empty_marker_sets_and_lowered_thresholds_rejected_by_coder():
    assert "no positive marker genes" in _annot({"markers": {"unknown": {"positive": [], "negative": []}}}).record.error["message"]
    assert "no positive marker genes" in _annot({"markers": {"x": []}}).record.error["message"]
    assert "below the minimum" in _annot({"panel": "pbmc_human", "min_score": 0.0}).record.error["message"]
    assert _annot({"panel": "pbmc_human", "min_score": 0.5, "min_margin": 0.3}).ok          # raising is allowed
