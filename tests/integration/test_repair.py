import json
from pathlib import Path

import pytest

from bioagentx.agents.data import DataAgent
from bioagentx.app import build_orchestrator
from bioagentx.llm import FakeLLMClient
from bioagentx.mocks import MockDataAgent, MockExecutionService, MockValidationAgent
from bioagentx.schemas import ExecutionResult, RunStatus
from tests.conftest import QUESTION, RESEARCH_JSON, pbmc_steps, plan_json


def build(tmp_path, *, planning, repair, execution=None, repairs=2, data=None):
    llms = {"research": FakeLLMClient([RESEARCH_JSON]), "planning": FakeLLMClient(planning), "repair": FakeLLMClient(repair)}
    orch = build_orchestrator(data_agent=data or MockDataAgent(), execution_service=execution or MockExecutionService(),
                              validation_agent=MockValidationAgent(), client_factory=lambda n: llms[n],
                              results_root=tmp_path, max_repairs=repairs)
    return orch, llms


def variant(**overrides):
    steps = pbmc_steps()
    for s in steps:
        if s["tool"] in overrides:
            s["parameters"] = overrides[s["tool"]]
    return plan_json(steps)


def failing_then(ok_after, outputs=None):
    calls = []

    def fn(req):
        calls.append(req)
        d = Path(req.results_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"attempt{len(calls)}.txt").write_text("x")
        if len(calls) > ok_after:
            return ExecutionResult(status="success", completed_steps=[f"s{i}" for i in range(1, 16)], output_files=list(req.expected_outputs))
        return ExecutionResult(status="failure", failed_step="s14", completed_steps=[f"s{i}" for i in range(1, 14)],
                               traceback="Traceback (most recent call last):\n  ...\nKeyError: 'cell_type'")
    return MockExecutionService(fn=fn), calls


def test_invalid_plan_is_repaired_with_the_rejected_plan_as_feedback(tmp_path):
    bad = variant(load_anndata={"path": "x.h5ad"})
    orch, llms = build(tmp_path, planning=[bad], repair=[plan_json()])
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.COMPLETED and st.errors == [] and st.stage_status["planning"] == "repaired"
    assert [r.outcome for r in st.repairs] == ["recovered"] and st.error_history[0]["kind"] == "plan_invalid"
    sent = llms["repair"].calls[0][1]["content"]
    assert '"path": "x.h5ad"' in sent and "unsupported parameter" in sent            # sees what was rejected and why
    assert [h.agent for h in st.history].count("repair") == 1


def test_malformed_planner_output_is_repaired_from_scratch(tmp_path):
    orch, llms = build(tmp_path, planning=["not json"], repair=[plan_json()])
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.COMPLETED and st.repairs[0].fault.kind == "malformed_output"
    assert '"previous_plan": null' in llms["repair"].calls[0][1]["content"]


def test_execution_failure_is_repaired_and_failed_attempt_files_are_kept(tmp_path):
    ex, calls = failing_then(1)
    orch, llms = build(tmp_path, planning=[plan_json()], repair=[variant(highly_variable_genes={"n_top_genes": 500})], execution=ex)
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.COMPLETED and len(calls) == 2 and "500" in calls[1].code and "500" not in calls[0].code
    rec = st.repairs[0]
    assert rec.outcome == "recovered" and rec.fault.step_id == "s14" and any("highly_variable_genes" in c for c in rec.changes)
    out = Path(st.results_dir)
    assert (out.parent / "outputs_attempt1" / "attempt1.txt").exists() and (out / "attempt2.txt").exists()
    assert "KeyError" in llms["repair"].calls[0][1]["content"]
    assert "Self-correction attempts" in "\n".join(s.title for s in st.report.sections)
    assert "## Self-correction in this run" in (out.parent / "guide.md").read_text(encoding="utf-8")


def test_repairs_are_bounded(tmp_path):
    ex, calls = failing_then(99)
    plans = [variant(highly_variable_genes={"n_top_genes": 400}), variant(highly_variable_genes={"n_top_genes": 300}), variant(pca={"n_comps": 10})]
    orch, llms = build(tmp_path, planning=[plan_json()], repair=plans, execution=ex, repairs=2)
    st = orch.run(QUESTION, "d.h5ad")
    assert len(calls) == 3 and len(st.repairs) == 2 and st.status == RunStatus.FAILED       # 1 original + 2 repairs, then stop
    assert [r.outcome for r in st.repairs] == ["still_failing", "still_failing"] and len(llms["repair"].calls) == 2


def test_repair_is_off_by_default_and_nothing_runs_twice(tmp_path):
    ex, calls = failing_then(99)
    orch, llms = build(tmp_path, planning=[plan_json()], repair=[plan_json()], execution=ex, repairs=0)
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.FAILED and len(calls) == 1 and st.repairs == [] and not llms["repair"].calls


@pytest.mark.parametrize("repair_json,expected_note", [
    (plan_json(), "identical"),
    (plan_json([{**s, "depends_on": []} for s in pbmc_steps() if s["tool"] != "rank_genes_groups"]), "core output"),
    (variant(annotate_cell_types={"panel": "pbmc_human", "min_score": 0.0}), "below the minimum"),
])
def test_unsafe_or_useless_repairs_are_rejected_without_rerunning(tmp_path, repair_json, expected_note):
    ex, calls = failing_then(99)
    orch, _ = build(tmp_path, planning=[plan_json()], repair=[repair_json], execution=ex)
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.FAILED and len(calls) == 1
    assert st.repairs[0].outcome == "rejected" and expected_note in st.repairs[0].note


def test_non_repairable_faults_never_call_the_repair_agent(tmp_path):
    orch, llms = build(tmp_path, planning=[plan_json()], repair=[plan_json()], data=DataAgent())
    st = orch.run(QUESTION, str(tmp_path / "missing.h5ad"))
    assert st.status == RunStatus.FAILED and st.repairs == [] and not llms["repair"].calls


scanpy = pytest.importorskip("scanpy")
pytest.importorskip("igraph")
from bioagentx.agents.validation import ValidationAgent  # noqa: E402
from bioagentx.execution import LocalRunner  # noqa: E402
from tests.integration.test_scanpy_e2e import synthetic  # noqa: E402,F401  (fixture)


def test_real_scanpy_failure_is_repaired_by_dropping_the_unusable_annotation(tmp_path, synthetic):
    def tuned(steps):
        steps[2]["parameters"] = {"max_pct_mt": 20, "min_genes": 20, "min_cells": 3}
        steps[5]["parameters"] = {"n_top_genes": 300}
        steps[7]["parameters"] = {"n_comps": 20}
        steps[8]["parameters"] = {"n_pcs": 15}
        return steps

    first = tuned(pbmc_steps())
    first[12]["parameters"] = {"markers": {"X": {"positive": ["NOT_A_GENE"], "negative": []}}}       # valid on paper, fails at runtime
    fixed = [{**s, "depends_on": []} for s in tuned(pbmc_steps()) if s["tool"] != "annotate_cell_types"]
    for s in fixed:
        if s["tool"] == "plot_umap":
            s["parameters"] = {"color": ["leiden"]}
    llms = {"research": FakeLLMClient([RESEARCH_JSON]), "planning": FakeLLMClient([plan_json(first)]),
            "repair": FakeLLMClient([plan_json(fixed)])}
    orch = build_orchestrator(data_agent=DataAgent(), execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                              client_factory=lambda n: llms[n], results_root=tmp_path / "runs", max_repairs=1)
    st = orch.run(QUESTION, str(synthetic), seed=1)
    assert st.status == RunStatus.COMPLETED, (st.errors, st.repairs)
    rec = st.repairs[0]
    assert rec.outcome == "recovered" and rec.fault.step_id == "s13" and "removed annotate_cell_types" in rec.changes
    out = Path(st.results_dir)
    assert (out / "marker_genes.csv").exists() and (out / "umap_leiden.png").exists() and not (out / "cluster_annotation_candidates.csv").exists()
    assert (out.parent / "outputs_attempt1" / "workflow.py").exists()
    assert st.validation.passed
