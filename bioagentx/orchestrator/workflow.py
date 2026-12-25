"""Stage definitions and the default workflow (a linear sequence with conditions)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import BaseModel

from ..schemas import (CodingInput, DataRequest, ExecutionRequest, PlanInput, ReportInput, ResearchRequest,
                       RunState, ValidationInput)
from .communication import require


@dataclass
class Stage:
    name: str
    agent: str
    build_input: Callable[[RunState], BaseModel]
    apply: Callable[[RunState, BaseModel], None]
    condition: Callable[[RunState], bool] | None = None
    on_failure: Literal["abort", "continue"] = "abort"
    always_run: bool = False          # runs even after an upstream abort/halt (reporting)


def _research_in(s: RunState):
    require(s, "question")
    return ResearchRequest(question=s.question, dataset_path=s.dataset_path)


def _research_apply(s: RunState, out):
    s.research = out
    if out.blocking_missing_info:
        s.halt_reason = "missing essential information: " + "; ".join(out.blocking_missing_info)


def _data_in(s: RunState):
    require(s, "dataset_path")
    return DataRequest(dataset_path=s.dataset_path)


def _plan_in(s: RunState):
    require(s, "research", "profile")
    return PlanInput(task=s.research, profile=s.profile)


def _code_in(s: RunState):
    require(s, "plan")
    return CodingInput(plan=s.plan, seed=s.seed)


def _exec_in(s: RunState):
    require(s, "code", "dataset_path")
    return ExecutionRequest(code=s.code.source, dataset_path=s.dataset_path, results_dir=s.results_dir,
                            expected_outputs=s.code.expected_outputs)


def _exec_apply(s: RunState, out):
    s.execution = out
    if out.status != "success":
        s.errors.append({"stage": "execution", "kind": f"execution_{out.status}",
                         "message": f"workflow {out.status}" + (f" at step {out.failed_step}" if out.failed_step else "")})


def _val_in(s: RunState):
    require(s, "plan", "profile", "execution", "code")
    return ValidationInput(plan=s.plan, profile=s.profile, execution=s.execution,
                           expected_outputs=s.code.expected_outputs, results_dir=s.results_dir)


def _val_apply(s: RunState, out):
    s.validation = out
    if not out.passed:
        s.errors.append({"stage": "validation", "kind": "validation_failed",
                         "message": "; ".join(c.name for c in out.checks if c.status == "fail")})


def _report_in(s: RunState):
    return ReportInput(question=s.question, task=s.research, profile=s.profile, plan=s.plan, code=s.code,
                       execution=s.execution, validation=s.validation, errors=list(s.errors),
                       halt_reason=s.halt_reason, repairs=list(s.repairs))


def _set(attr):
    return lambda s, out: setattr(s, attr, out)


def default_workflow() -> list[Stage]:
    exec_ok = lambda s: s.execution is not None and s.execution.status == "success"  # noqa: E731
    return [
        Stage("research", "research", _research_in, _research_apply),
        Stage("data", "data", _data_in, _set("profile")),
        Stage("planning", "planning", _plan_in, _set("plan")),
        Stage("coding", "coding", _code_in, _set("code")),
        Stage("execution", "execution", _exec_in, _exec_apply),
        Stage("validation", "validation", _val_in, _val_apply, condition=exec_ok),
        Stage("reporting", "reporting", _report_in, _set("report"), always_run=True),
    ]
