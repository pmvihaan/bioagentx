from bioagentx.reflection import classify
from bioagentx.schemas import (ExecutionResult, RunState, ValidationCheck, ValidationReport, WorkflowPlan)
from tests.conftest import plan_json


def st(errors, **kw):
    return RunState(task_id="t", question="q", results_dir="r", errors=errors, **kw)


def test_repairable_faults_are_classified_with_context():
    plan = WorkflowPlan.model_validate_json(plan_json())
    f, p = classify(st([{"stage": "planning", "kind": "plan_invalid", "message": "bad", "detail": {"plan": plan.model_dump(mode="json")}}]))
    assert f.kind == "plan_invalid" and p == plan
    f, p = classify(st([{"stage": "planning", "kind": "malformed_output", "message": "not json"}]))
    assert f.stage == "planning" and p is None
    ex = ExecutionResult(status="failure", failed_step="s6", traceback="Traceback\n  x\nKeyError: 'cell_type'")
    f, p = classify(st([{"stage": "execution", "kind": "execution_failure", "message": "boom"}], execution=ex, plan=plan))
    assert f.step_id == "s6" and "KeyError" in f.detail and p == plan
    v = ValidationReport(checks=[ValidationCheck(name="finite_values", status="fail", detail="NaN in X")])
    f, _ = classify(st([{"stage": "validation", "kind": "validation_failed", "message": "x"}], validation=v, plan=plan))
    assert "finite_values: NaN in X" in f.detail
    assert classify(st([{"stage": "coding", "kind": "code_generation", "message": "x"}], plan=plan))[0].stage == "coding"


def test_non_repairable_faults_are_ignored():
    for stage, kind in [("research", "llm_transport"), ("planning", "llm_error"), ("data", "dataset_not_found"),
                        ("execution", "execution_timeout"), ("coding", "missing_input")]:
        assert classify(st([{"stage": stage, "kind": kind, "message": "x"}])) is None
    assert classify(st([])) is None
    assert classify(st([{"stage": "execution", "kind": "execution_failure", "message": "x"}], halt_reason="needs input")) is None
