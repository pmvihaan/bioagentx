import json
from pathlib import Path

import pytest

from bioagentx.app import build_orchestrator
from bioagentx.llm import FakeLLMClient, LLMTransportError
from bioagentx.mocks import MockDataAgent, MockExecutionService, MockValidationAgent, pbmc_profile
from bioagentx.orchestrator import AgentRegistry, Orchestrator, Stage, phase1_workflow
from bioagentx.schemas import ExecutionResult, RunStatus, ValidationCheck, ValidationReport
from tests.conftest import QUESTION, RESEARCH_JSON, plan_json


def make(tmp_path, research=None, planning=None, execution=None, validation=None, profile=None, retries=1):
    llms = {"research": FakeLLMClient(research if research is not None else [RESEARCH_JSON]),
            "planning": FakeLLMClient(planning if planning is not None else [plan_json()])}
    data = MockDataAgent(profile)
    ex = execution or MockExecutionService()
    val = validation or MockValidationAgent()
    orch = build_orchestrator(data_agent=data, execution_service=ex, validation_agent=val,
                              client_factory=lambda n: llms[n], results_root=tmp_path, max_comm_retries=retries)
    return orch, llms, data, ex, val


def test_end_to_end_success_with_mocks(tmp_path):
    orch, llms, data, ex, val = make(tmp_path)
    st = orch.run(QUESTION, "pbmc3k.h5ad", seed=11)
    assert st.status == RunStatus.COMPLETED, st.errors
    assert [r.agent for r in st.history] == ["research", "data", "planning", "coding", "execution", "validation", "reporting"]
    assert all(r.status == "success" for r in st.history)
    assert all(v == "completed" for v in st.stage_status.values())
    assert len(ex.requests) == 1 and "SEED = 11" in ex.requests[0].code          # submitted exactly once
    assert ex.requests[0].dataset_path == "pbmc3k.h5ad"
    assert st.report.status == "success"
    assert val.calls[0].expected_outputs == st.code.expected_outputs
    out = Path(st.results_dir).parent
    assert (out / "run_state.json").exists() and (out / "report.md").read_text().startswith("# BioAgentX")
    assert json.loads((out / "run_state.json").read_text())["status"] == "completed"


def test_handoffs_send_only_required_slices(tmp_path):
    orch, llms, data, ex, val = make(tmp_path)
    st = orch.run(QUESTION, "pbmc3k.h5ad")
    plan_msg = llms["planning"].calls[0][1]["content"]
    assert "objective" in plan_msg and "n_obs" in plan_msg and QUESTION not in plan_msg  # task+profile, no raw question/history
    rec = {r.agent: r for r in st.history}
    assert set(rec["coding"].input) == {"plan", "seed"}
    assert set(rec["data"].input) == {"dataset_path"}
    assert rec["research"].provider == "fake" and rec["research"].usage["prompt_tokens"] == 10


def test_execution_failure_is_reported_not_repaired(tmp_path):
    failed = ExecutionResult(status="failure", exit_code=1, failed_step="s6", completed_steps=["s1", "s2"],
                             traceback="Traceback...\nKeyError: 'x'")
    orch, llms, data, ex, val = make(tmp_path, execution=MockExecutionService(failed))
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.FAILED
    assert len(ex.requests) == 1                      # no retry / repair loop
    assert st.stage_status["validation"] == "skipped" and not val.calls
    assert st.report.status == "failed"
    results = next(s.body for s in st.report.sections if s.title == "Results")
    assert "No results" in results and "s6" in results
    assert any(e["kind"] == "execution_failure" for e in st.errors)


def test_validation_failure_marks_run_failed(tmp_path):
    bad = ValidationReport(checks=[ValidationCheck(name="finite_values", status="fail", detail="NaN in X_pca")])
    orch, *_ = make(tmp_path, validation=MockValidationAgent(bad))
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.FAILED and st.report.status == "failed"


def test_missing_dataset_halts_for_input_and_still_reports(tmp_path):
    orch, llms, data, ex, val = make(tmp_path)
    st = orch.run(QUESTION, None)
    assert st.status == RunStatus.NEEDS_INPUT and "dataset" in st.halt_reason
    assert not data.calls and not ex.requests and not llms["planning"].calls
    assert st.report.status == "incomplete"
    assert {k: v for k, v in st.stage_status.items()} == {
        "research": "completed", "data": "skipped", "planning": "skipped", "coding": "skipped",
        "execution": "skipped", "validation": "skipped", "reporting": "completed"}


def test_malformed_planner_output_aborts_without_correction_loop(tmp_path):
    orch, llms, data, ex, val = make(tmp_path, planning=["not json at all", plan_json()])
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.FAILED and len(llms["planning"].calls) == 1
    assert st.stage_status["planning"] == "failed" and st.stage_status["coding"] == "skipped"
    assert not ex.requests and st.report.status == "incomplete"
    assert st.errors[0]["kind"] == "malformed_output"


def test_invalid_scientific_plan_rejected(tmp_path):
    from tests.conftest import step
    plan = plan_json([step(1, "load_anndata"), step(2, "normalize_total")])
    orch, *_ , ex, _v = make(tmp_path, planning=[plan], profile=pbmc_profile(expression_state="log_normalized"))
    st = orch.run(QUESTION, "d.h5ad")
    assert st.errors[0]["kind"] == "plan_invalid" and not ex.requests


def test_transport_failure_retried_once_then_succeeds(tmp_path):
    orch, llms, *_ = make(tmp_path, research=[LLMTransportError("HTTP 503"), RESEARCH_JSON], retries=1)
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.COMPLETED
    research = [r for r in st.history if r.agent == "research"]
    assert [(r.attempt, r.status) for r in research] == [(1, "error"), (2, "success")]


def test_transport_failure_retries_are_bounded(tmp_path):
    errs = [LLMTransportError("HTTP 503")] * 5
    orch, llms, *_ = make(tmp_path, research=errs, retries=2)
    st = orch.run(QUESTION, "d.h5ad")
    assert st.status == RunStatus.FAILED and len(llms["research"].calls) == 3
    assert st.errors[0]["kind"] == "llm_transport" and st.report is not None


def test_workflow_validation_unique_names_and_registered_agents(tmp_path):
    orch, *_ = make(tmp_path)
    wf = phase1_workflow()
    with pytest.raises(ValueError):
        Orchestrator(orch.registry, wf + [wf[0]])
    with pytest.raises(KeyError):
        Orchestrator(AgentRegistry(), wf)


def test_registry_routing_and_duplicates():
    from bioagentx.agents.coding import CodingAgent
    reg = AgentRegistry()
    reg.register(CodingAgent(), {"code-generation"})
    assert reg.route("code-generation").name == "coding"
    with pytest.raises(ValueError):
        reg.register(CodingAgent())
    with pytest.raises(KeyError):
        reg.route("nope")


def test_real_data_agent_profile_reaches_planner(tmp_path):
    import anndata, numpy as np, pandas as pd, scipy.sparse as sp
    from bioagentx.agents.data import DataAgent
    rng = np.random.default_rng(0)
    ad = anndata.AnnData(sp.csr_matrix(rng.poisson(1, (150, 1200)).astype("float32")),
                         var=pd.DataFrame(index=["MT-A"] + [f"G{i}" for i in range(1199)]))
    path = tmp_path / "d.h5ad"
    ad.write_h5ad(path)
    orch, llms, _data, ex, _v = make(tmp_path)
    orch.registry._agents["data"] = DataAgent()
    st = orch.run(QUESTION, str(path))
    assert st.status == RunStatus.COMPLETED, st.errors
    assert st.profile.expression_state == "raw_counts" and st.profile.n_obs == 150
    assert '"expression_state": "raw_counts"' in llms["planning"].calls[0][1]["content"]
