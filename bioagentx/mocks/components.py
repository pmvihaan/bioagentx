"""Mocks for Developer 2's components (Data Agent, Execution Service, Validation Agent)."""
from __future__ import annotations

from typing import Callable

from ..agents.base import BaseAgent
from ..schemas import (DataRequest, DatasetProfile, ExecutionRequest, ExecutionResult, ValidationCheck,
                       ValidationInput, ValidationReport)


def pbmc_profile(**overrides) -> DatasetProfile:
    base = dict(path="pbmc3k.h5ad", n_obs=2700, n_vars=32738, obs_columns=["n_genes"], var_columns=["gene_ids"],
                expression_state="raw_counts")
    return DatasetProfile(**{**base, **overrides})


class MockDataAgent(BaseAgent[DataRequest, DatasetProfile]):
    name = "data"
    responsibility = "MOCK: returns a configured DatasetProfile."
    input_model = DataRequest
    output_model = DatasetProfile

    def __init__(self, profile: DatasetProfile | None = None):
        self.profile = profile or pbmc_profile()
        self.calls: list[DataRequest] = []

    def execute(self, inp: DataRequest) -> DatasetProfile:
        self.calls.append(inp)
        return self.profile


class MockExecutionService:
    """Returns a configured result (or computes one via `fn`) and records every submission."""

    def __init__(self, result: ExecutionResult | None = None, fn: Callable[[ExecutionRequest], ExecutionResult] | None = None):
        self._result, self._fn = result, fn
        self.requests: list[ExecutionRequest] = []

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.requests.append(request)
        if self._fn:
            return self._fn(request)
        if self._result:
            return self._result
        return ExecutionResult(status="success", exit_code=0, duration_s=1.0,
                               completed_steps=[], output_files=list(request.expected_outputs),
                               package_versions={"python": "3.12", "scanpy": "mock"})


class MockValidationAgent(BaseAgent[ValidationInput, ValidationReport]):
    name = "validation"
    responsibility = "MOCK: checks only that expected output names are listed by the execution result."
    input_model = ValidationInput
    output_model = ValidationReport

    def __init__(self, report: ValidationReport | None = None):
        self.report = report
        self.calls: list[ValidationInput] = []

    def execute(self, inp: ValidationInput) -> ValidationReport:
        self.calls.append(inp)
        if self.report:
            return self.report
        missing = [f for f in inp.expected_outputs if f not in inp.execution.output_files]
        check = ValidationCheck(name="expected_outputs_listed", status="fail" if missing else "pass",
                                detail=f"missing: {missing}" if missing else "all expected outputs listed")
        return ValidationReport(checks=[check], notes=["mock validation: no content checks performed"])
