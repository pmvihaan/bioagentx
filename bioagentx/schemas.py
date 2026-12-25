"""Data models passed between agents and stored in the run state."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


ExpressionState = Literal["raw_counts", "normalized", "log_normalized", "scaled", "unknown"]


# ---- Research -------------------------------------------------------------
class ResearchRequest(_Model):
    question: str
    dataset_path: str | None = None


class ResearchTask(_Model):
    objective: str
    analysis_type: str
    species: str | None = None
    tissue: str | None = None
    dataset_requirements: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    candidate_methods: list[str] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    blocking_missing_info: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# ---- Data -----------------------------------------------------------------
class DataRequest(_Model):
    dataset_path: str


class DatasetProfile(_Model):
    path: str | None = None
    n_obs: int
    n_vars: int
    obs_columns: list[str] = Field(default_factory=list)
    var_columns: list[str] = Field(default_factory=list)
    layers: list[str] = Field(default_factory=list)
    obsm_keys: list[str] = Field(default_factory=list)
    uns_keys: list[str] = Field(default_factory=list)
    obsp_keys: list[str] = Field(default_factory=list)
    varm_keys: list[str] = Field(default_factory=list)
    has_raw: bool = False
    x_dtype: str | None = None
    expression_state: ExpressionState = "unknown"
    duplicate_obs_ids: int = 0
    duplicate_var_ids: int = 0
    has_missing_values: bool = False
    issues: list[str] = Field(default_factory=list)


# ---- Planning -------------------------------------------------------------
class PlanStep(_Model):
    id: str
    tool: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    rationale: str
    expected_outputs: list[str] = Field(default_factory=list)


class SkippedStep(_Model):
    tool: str
    reason: str


class PlanInput(_Model):
    task: ResearchTask
    profile: DatasetProfile


class FaultInfo(_Model):
    kind: str
    stage: str
    message: str
    step_id: str | None = None
    detail: str = ""            # traceback excerpt or failed validation checks


class RepairInput(_Model):
    task: ResearchTask | None = None
    profile: DatasetProfile | None = None
    previous_plan: WorkflowPlan | None = None
    fault: FaultInfo
    attempt: int = 1


class RepairRecord(_Model):
    attempt: int
    fault: FaultInfo
    outcome: Literal["recovered", "still_failing", "repair_failed", "rejected"]
    changes: list[str] = Field(default_factory=list)
    note: str = ""


class WorkflowPlan(_Model):
    steps: list[PlanStep]
    skipped_steps: list[SkippedStep] = Field(default_factory=list)
    validation_requirements: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# ---- Coding ---------------------------------------------------------------
class CodingInput(_Model):
    plan: WorkflowPlan
    seed: int = 0


class CodeArtifact(_Model):
    source: str
    step_ids: list[str]
    dependencies: list[str]
    expected_outputs: list[str]
    execution_instructions: str
    assumptions: list[str] = Field(default_factory=list)
    seed: int = 0


# ---- Execution ------------------------------------------------------------
class ExecutionRequest(_Model):
    code: str
    dataset_path: str
    results_dir: str
    expected_outputs: list[str] = Field(default_factory=list)
    timeout_s: float = 900.0


class ExecutionResult(_Model):
    status: Literal["success", "failure", "timeout"]
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    traceback: str | None = None
    failed_step: str | None = None
    completed_steps: list[str] = Field(default_factory=list)
    duration_s: float = 0.0
    output_files: list[str] = Field(default_factory=list)
    package_versions: dict[str, str] = Field(default_factory=dict)


# ---- Validation -----------------------------------------------------------
class ValidationInput(_Model):
    plan: WorkflowPlan
    profile: DatasetProfile
    execution: ExecutionResult
    expected_outputs: list[str] = Field(default_factory=list)
    results_dir: str


class ValidationCheck(_Model):
    name: str
    status: Literal["pass", "fail", "warn"]
    detail: str = ""


class ValidationReport(_Model):
    checks: list[ValidationCheck]
    notes: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status != "fail" for c in self.checks)


# ---- Reporting ------------------------------------------------------------
class ReportInput(_Model):
    question: str
    task: ResearchTask | None = None
    profile: DatasetProfile | None = None
    plan: WorkflowPlan | None = None
    code: CodeArtifact | None = None
    execution: ExecutionResult | None = None
    validation: ValidationReport | None = None
    errors: list[dict[str, Any]] = Field(default_factory=list)
    halt_reason: str | None = None
    repairs: list[RepairRecord] = Field(default_factory=list)


class ReportSection(_Model):
    title: str
    body: str


class Report(_Model):
    status: Literal["success", "failed", "incomplete"]
    sections: list[ReportSection]

    def to_markdown(self) -> str:
        parts = [f"# BioAgentX analysis report ({self.status})"]
        parts += [f"## {s.title}\n\n{s.body}" for s in self.sections]
        return "\n\n".join(parts) + "\n"


# ---- Run state ------------------------------------------------------------
class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_INPUT = "needs_input"


class AgentCallRecord(_Model):
    agent: str
    stage: str | None = None
    attempt: int = 1
    status: Literal["success", "error"]
    started_at: datetime
    duration_s: float
    input: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    provider: str | None = None
    model: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)


class RunState(_Model):
    task_id: str
    question: str
    dataset_path: str | None = None
    results_dir: str
    run_name: str | None = None
    run_name_source: str | None = None   # auto | user
    run_folder: str | None = None
    renamed_from: str | None = None
    seed: int = 0
    status: RunStatus = RunStatus.PENDING
    halt_reason: str | None = None
    stage_status: dict[str, str] = Field(default_factory=dict)
    research: ResearchTask | None = None
    profile: DatasetProfile | None = None
    plan: WorkflowPlan | None = None
    code: CodeArtifact | None = None
    execution: ExecutionResult | None = None
    validation: ValidationReport | None = None
    report: Report | None = None
    errors: list[dict[str, Any]] = Field(default_factory=list)
    error_history: list[dict[str, Any]] = Field(default_factory=list)
    repairs: list[RepairRecord] = Field(default_factory=list)
    history: list[AgentCallRecord] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None


RepairInput.model_rebuild()
