"""Turns the first recorded error of a run into a structured fault, if a plan-level repair could address it."""
from __future__ import annotations

from ..schemas import FaultInfo, RunState, WorkflowPlan

# (stage, error kind) pairs where changing the plan may help. API, dataset and configuration errors are excluded.
REPAIRABLE = {("planning", "plan_invalid"), ("planning", "malformed_output"), ("coding", "code_generation"),
              ("execution", "execution_failure"), ("validation", "validation_failed")}


def classify(state: RunState) -> tuple[FaultInfo, WorkflowPlan | None] | None:
    """Return (fault, plan the fault concerns) or None when there is nothing repairable."""
    if state.halt_reason or not state.errors:
        return None
    e = state.errors[0]
    stage, kind = e.get("stage"), e.get("kind")
    if (stage, kind) not in REPAIRABLE:
        return None
    step_id, detail, plan = None, "", state.plan
    if stage == "planning":
        raw = (e.get("detail") or {}).get("plan")
        plan = WorkflowPlan.model_validate(raw) if raw else None
    elif stage == "execution" and state.execution:
        step_id = state.execution.failed_step
        detail = "\n".join((state.execution.traceback or state.execution.stderr or "").strip().splitlines()[-12:])
    elif stage == "validation" and state.validation:
        detail = "; ".join(f"{c.name}: {c.detail}" for c in state.validation.checks if c.status == "fail")
    return FaultInfo(kind=kind, stage=stage, message=str(e.get("message", "")), step_id=step_id, detail=detail), plan
