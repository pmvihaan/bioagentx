import json
import re
from pathlib import Path

import pytest

from bioagentx.app import build_orchestrator
from bioagentx.llm import FakeLLMClient, LLMTransportError
from bioagentx.mocks import MockDataAgent, MockExecutionService, MockValidationAgent, pbmc_profile
from bioagentx.orchestrator import AgentRegistry, Orchestrator, Stage, default_workflow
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
    wf = default_workflow()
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


STDOUT = ("[BIOAGENTX] filtering: cells 2700->2695, genes 32738->13714\n[BIOAGENTX] highly variable genes: 2000\n"
          "[BIOAGENTX] leiden clusters: 9\n[BIOAGENTX] annotation: 2 cluster(s) unassigned\n")


def guide_of(st):
    return (Path(st.results_dir).parent / "guide.md").read_text(encoding="utf-8")


def test_guide_written_with_real_numbers_and_all_sections(tmp_path):
    ok = ExecutionResult(status="success", exit_code=0, stdout=STDOUT, duration_s=2.0,
                         completed_steps=[f"s{i}" for i in range(1, 16)],
                         output_files=["marker_genes.csv", "umap_leiden.png", "cluster_annotation_candidates.csv", "processed.h5ad",
                                       "run_metadata.json", "qc_violin.png", "umap_cell_type_candidate.png"],
                         package_versions={"python": "3.12", "scanpy": "1.12"})
    orch, *_ = make(tmp_path, execution=MockExecutionService(ok))
    st = orch.run(QUESTION, "pbmc3k.h5ad")
    g = guide_of(st)
    for heading in ["## 1. The short version", "## 2. Words you will see", "## 3. How the pipeline ran", "## 4. What your data looked like",
                    "## 5. The analysis, step by step", "## 6. Steps that were deliberately not used", "## 7. What you got",
                    "## 8. How to read the results", "## 9. How far to trust it", "## 11. Reproducing this run"]:
        assert heading in g, heading
    assert "2700 cells and 32738 genes" in g                               # from the profile
    assert "**9 clusters**" in g and "7 of 9 clusters received" in g        # from the run's own output
    assert "cells 2700 to 2695, genes 32738 to 13714" in g and "2000 genes selected" in g
    assert "(written by the AI, not verified)" in g and "AI model (fake-model)" in g and "plain code" in g
    assert "Passing the checks" in g and "scanpy 1.12" in g and "## 10." not in g
    assert "\u2014" not in g                                              # house style: no em dashes


def test_guide_for_failed_execution_names_step_and_gives_advice(tmp_path):
    bad = ExecutionResult(status="failure", exit_code=1, failed_step="s6", completed_steps=["s1", "s2", "s3", "s4", "s5"],
                          traceback="Traceback (most recent call last):\n  ...\nValueError: bad hvg")
    orch, *_ = make(tmp_path, execution=MockExecutionService(bad))
    g = guide_of(orch.run(QUESTION, "d.h5ad"))
    assert "did NOT finish successfully" in g and "## 10. What went wrong" in g
    assert "stopped at step `s6`" in g and "ValueError: bad hvg" in g and "FAILED here" in g and "not reached" in g
    assert "The analysis script crashed" in g


def test_guide_for_missing_dataset_and_planner_failure(tmp_path):
    orch, *_ = make(tmp_path)
    g = guide_of(orch.run(QUESTION, None))
    assert "needs more information" in g and "Needs your input" in g and "No plan was produced" in g
    orch2, *_ = make(tmp_path, planning=["not json"])
    g2 = guide_of(orch2.run(QUESTION, "d.h5ad"))
    assert "malformed_output" in g2 and "Nothing downstream was run" in g2


def exec_writing_files(clusters=None, status="success"):
    """Mock execution that really writes an output file, so folder renaming can be observed."""
    def fn(req):
        d = Path(req.results_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "marker_genes.csv").write_text("x")
        out = STDOUT if clusters is None else f"[BIOAGENTX] leiden clusters: {clusters}\n"
        return ExecutionResult(status=status, stdout=out, completed_steps=[] if status != "success" else [f"s{i}" for i in range(1, 16)],
                               output_files=["marker_genes.csv"], failed_step="s3" if status != "success" else None)
    return MockExecutionService(fn=fn)


def folder_of(st):
    return Path(st.results_dir).parent.name


def test_auto_name_has_dataset_state_run_number_and_cluster_count(tmp_path):
    orch, *_ = make(tmp_path, execution=exec_writing_files(clusters=8), validation=MockValidationAgent(
        ValidationReport(checks=[ValidationCheck(name="x", status="pass")])))
    st = orch.run(QUESTION, "data/pbmc3k.h5ad")
    assert folder_of(st) == "pbmc3k_raw_run01_8-clusters" and st.run_name == folder_of(st) and st.run_name_source == "auto"
    assert st.renamed_from == "pbmc3k_raw_run01"
    out = Path(st.results_dir)
    assert (out / "marker_genes.csv").exists() and (out.parent / "run_state.json").exists()
    assert not (tmp_path / "pbmc3k_raw_run01").exists()                       # renamed, not copied
    saved = json.loads((out.parent / "run_state.json").read_text())
    assert saved["run_name"] == "pbmc3k_raw_run01_8-clusters" and saved["renamed_from"] == "pbmc3k_raw_run01"
    assert "`pbmc3k_raw_run01_8-clusters`" in (out.parent / "guide.md").read_text(encoding="utf-8")


def test_run_numbers_increase_and_state_is_part_of_the_name(tmp_path):
    ok = ValidationReport(checks=[ValidationCheck(name="x", status="pass")])
    names = []
    for _ in range(2):
        orch, *_ = make(tmp_path, execution=exec_writing_files(clusters=8), validation=MockValidationAgent(ok))
        names.append(folder_of(orch.run(QUESTION, "pbmc3k.h5ad")))
    orch, *_ = make(tmp_path, execution=exec_writing_files(clusters=6), validation=MockValidationAgent(ok),
                    profile=pbmc_profile(expression_state="unknown"))
    names.append(folder_of(orch.run(QUESTION, "pbmc3k.h5ad")))
    assert names == ["pbmc3k_raw_run01_8-clusters", "pbmc3k_raw_run02_8-clusters", "pbmc3k_unknown_run01_6-clusters"]


def test_failed_and_needs_input_runs_are_named_by_outcome(tmp_path):
    orch, *_ = make(tmp_path, execution=exec_writing_files(status="failure"))
    st = orch.run(QUESTION, "pbmc3k.h5ad")
    assert folder_of(st) == "pbmc3k_raw_run01_failed" and (Path(st.results_dir) / "marker_genes.csv").exists()
    orch, *_ = make(tmp_path)
    st = orch.run(QUESTION, None)
    assert folder_of(st) == "run_run01_needs-input" and st.status == RunStatus.NEEDS_INPUT and (Path(st.results_dir).parent / "run_state.json").exists()


def test_failure_before_the_data_stage_still_gets_an_informative_name(tmp_path):
    from bioagentx.agents.data import DataAgent
    orch, *_ = make(tmp_path)
    orch.registry._agents["data"] = DataAgent()
    st = orch.run(QUESTION, str(tmp_path / "missing_sample.h5ad"))
    assert st.status == RunStatus.FAILED and folder_of(st) == "missing-sample_run01_failed"
    assert "`missing-sample_run01_failed`" in (Path(st.results_dir).parent / "guide.md").read_text(encoding="utf-8")


def test_user_name_overrides_and_is_not_suffixed_but_stays_unique(tmp_path):
    orch, *_ = make(tmp_path, execution=exec_writing_files(clusters=8))
    st = orch.run(QUESTION, "pbmc3k.h5ad", run_name="My Final Run!")
    assert folder_of(st) == "my-final-run" and st.run_name_source == "user" and st.renamed_from is None
    orch, *_ = make(tmp_path, execution=exec_writing_files(clusters=8))
    assert folder_of(orch.run(QUESTION, "pbmc3k.h5ad", run_name="my final run")) == "my-final-run-2"
