"""Stable execution interface. A future self-correction engine plugs in by calling execute()
and consuming ExecutionResult (status, traceback, failed_step, completed_steps, versions, outputs)."""
from __future__ import annotations

from typing import Protocol

from ..schemas import ExecutionRequest, ExecutionResult


class ExecutionService(Protocol):
    def execute(self, request: ExecutionRequest) -> ExecutionResult: ...
