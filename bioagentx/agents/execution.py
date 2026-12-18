"""Adapter exposing an ExecutionService through the BaseAgent interface so runs are logged uniformly."""
from __future__ import annotations

from ..execution.service import ExecutionService
from ..schemas import ExecutionRequest, ExecutionResult
from .base import AgentError, BaseAgent


class ExecutionAgent(BaseAgent[ExecutionRequest, ExecutionResult]):
    name = "execution"
    responsibility = "Submit generated code once to the execution service and return its result."
    input_model = ExecutionRequest
    output_model = ExecutionResult

    def __init__(self, service: ExecutionService):
        self.service = service

    def execute(self, inp: ExecutionRequest) -> ExecutionResult:
        try:
            return self.service.execute(inp)
        except Exception as exc:  # service defect, not a workflow failure
            raise AgentError(f"execution service error: {type(exc).__name__}: {exc}", kind="execution_service") from exc
