from bioagentx.agents.reporting import ReportingAgent
from bioagentx.mocks import pbmc_profile
from bioagentx.schemas import (CodeArtifact, ExecutionResult, ReportInput, ResearchTask, ValidationCheck,
                               ValidationReport, WorkflowPlan)
from tests.conftest import plan_json

CODE = CodeArtifact(source="print(1)", step_ids=["s1"], dependencies=["scanpy"], expected_outputs=["a.png"],
                    execution_instructions="python workflow.py", seed=3)


def make(**kw):
    base = dict(question="q", task=ResearchTask(objective="obj", analysis_type="a", limitations=["L1"]),
                profile=pbmc_profile(issues=["12 duplicated gene names"]),
                plan=WorkflowPlan.model_validate_json(plan_json()), code=CODE)
    base.update(kw)
    return ReportInput(**base)


def section(rep, title):
    return next(s.body for s in rep.sections if s.title == title)


def test_success_report():
    ex = ExecutionResult(status="success", exit_code=0, duration_s=4.2, completed_steps=["s1", "s2"],
                         output_files=["umap_leiden.png", "marker_genes.csv", "cluster_annotation_candidates.csv"],
                         package_versions={"scanpy": "1.10.2", "python": "3.12.1"})
    val = ValidationReport(checks=[ValidationCheck(name="outputs", status="pass", detail="ok")])
    rep = ReportingAgent().run(make(execution=ex, validation=val)).output
    assert rep.status == "success"
    assert "scanpy: 1.10.2" in section(rep, "Software and versions")
    assert "umap_leiden.png" in section(rep, "Visualisations")
    assert "hypotheses" in section(rep, "Interpretation and hypotheses")
    assert "12 duplicated gene names" in section(rep, "Limitations") and "L1" in section(rep, "Limitations")
    assert "Seed: 3" in section(rep, "Reproducibility information")
    assert "Results" in rep.to_markdown()


def test_failed_execution_report_claims_no_results():
    ex = ExecutionResult(status="failure", exit_code=1, failed_step="s6", completed_steps=["s1", "s2"],
                         traceback="Traceback (most recent call last):\n  ...\nValueError: bad hvg")
    rep = ReportingAgent().run(make(execution=ex)).output
    res = section(rep, "Results")
    assert rep.status == "failed" and "No results" in res and "s6" in res and "ValueError: bad hvg" in res
    assert "did not complete" in section(rep, "Interpretation and hypotheses")
    assert "not provided" in section(rep, "Interpretation and hypotheses") or "Not provided" in section(rep, "Interpretation and hypotheses")
    assert "Validation did not run" in section(rep, "Validation findings")
    assert "Output files produced" not in res


def test_validation_failure_marks_report_failed():
    ex = ExecutionResult(status="success", output_files=[])
    val = ValidationReport(checks=[ValidationCheck(name="outputs", status="fail", detail="missing a.png")])
    assert ReportingAgent().run(make(execution=ex, validation=val)).output.status == "failed"


def test_report_with_missing_upstream_is_incomplete_and_honest():
    rep = ReportingAgent().run(ReportInput(question="q", halt_reason="missing essential information: dataset")).output
    assert rep.status == "incomplete"
    assert "Run halted" in section(rep, "Research objective")
    assert "not executed" in section(rep, "Results")


def test_methods_show_catalog_description_and_label_rationale_unverified():
    from bioagentx.schemas import PlanStep
    plan = WorkflowPlan(steps=[PlanStep(id="s1", tool="rank_genes_groups", rationale="uses the raw counts layer")])
    rep = ReportingAgent().run(make(plan=plan)).output
    m = section(rep, "Methods")
    assert "Differential expression per group" in m and "not verified" in m and "raw counts layer" in m
