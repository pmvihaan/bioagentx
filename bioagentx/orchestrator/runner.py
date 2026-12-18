"""Custom orchestration engine: runs stages in order, owns state, logging, failure handling.

No agent framework is used. Each stage runs at most once (no loops, no agent-to-agent calls);
only communication failures (error kind 'llm_transport') are retried, a bounded number of times.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..schemas import RunState, RunStatus, utcnow
from .communication import StageInputError
from .registry import AgentRegistry
from .state import new_state
from .workflow import Stage, phase1_workflow

log = logging.getLogger("bioagentx.orchestrator")
RETRYABLE_KINDS = {"llm_transport"}


class Orchestrator:
    def __init__(self, registry: AgentRegistry, workflow: list[Stage] | None = None, *,
                 results_root: str | Path = "results", max_comm_retries: int = 1):
        self.registry = registry
        self.workflow = workflow or phase1_workflow()
        names = [s.name for s in self.workflow]
        if len(set(names)) != len(names):
            raise ValueError("workflow stage names must be unique")
        for s in self.workflow:  # fail fast on mis-wiring
            self.registry.get(s.agent)
        self.results_root = Path(results_root)
        self.max_comm_retries = max_comm_retries

    def run(self, question: str, dataset_path: str | None = None, *, seed: int = 0) -> RunState:
        state = new_state(question, dataset_path, self.results_root, seed)
        state.status = RunStatus.RUNNING
        log.info("run %s started", state.task_id)
        blocked = False
        aborted = False
        for stage in self.workflow:
            if stage.name in state.stage_status:  # circular / duplicate execution guard
                raise RuntimeError(f"stage {stage.name} already executed")
            if blocked and not stage.always_run:
                state.stage_status[stage.name] = "skipped"
                continue
            if stage.condition and not stage.condition(state):
                state.stage_status[stage.name] = "skipped"
                continue
            ok = self._run_stage(state, stage)
            if not ok and stage.on_failure == "abort":
                blocked = aborted = True
            if state.halt_reason:
                blocked = True
        self._finalise(state, aborted)
        return state

    def _run_stage(self, state: RunState, stage: Stage) -> bool:
        agent = self.registry.get(stage.agent)
        try:
            inp = stage.build_input(state)
        except StageInputError as exc:
            state.errors.append({"stage": stage.name, "kind": "missing_input", "message": str(exc)})
            state.stage_status[stage.name] = "failed"
            return False
        for attempt in range(1, self.max_comm_retries + 2):
            result = agent.run(inp, stage=stage.name, attempt=attempt)
            state.history.append(result.record)
            log.info("stage=%s agent=%s attempt=%d status=%s %.2fs", stage.name, agent.name, attempt,
                     result.record.status, result.record.duration_s)
            if result.ok:
                stage.apply(state, result.output)
                state.stage_status[stage.name] = "completed"
                return True
            if result.record.error["kind"] not in RETRYABLE_KINDS:
                break
        state.errors.append({"stage": stage.name, **result.record.error})
        state.stage_status[stage.name] = "failed"
        return False

    def _finalise(self, state: RunState, aborted: bool) -> None:
        if state.halt_reason:
            state.status = RunStatus.NEEDS_INPUT
        elif state.errors or aborted:
            state.status = RunStatus.FAILED
        else:
            state.status = RunStatus.COMPLETED
        state.finished_at = utcnow()
        out = Path(state.results_dir).parent
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")
        if state.report:
            (out / "report.md").write_text(state.report.to_markdown(), encoding="utf-8")
        log.info("run %s finished: %s", state.task_id, state.status.value)
