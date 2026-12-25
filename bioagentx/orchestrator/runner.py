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
import re

from ..reflection.faults import classify
from ..schemas import RepairInput, RepairRecord
from .naming import STATE_TAG, auto_folder, finish_suffix, unique_name
from .state import new_state
from .workflow import Stage, default_workflow

log = logging.getLogger("bioagentx.orchestrator")
RETRYABLE_KINDS = {"llm_transport"}


class Orchestrator:
    def __init__(self, registry: AgentRegistry, workflow: list[Stage] | None = None, *,
                 results_root: str | Path = "results", max_comm_retries: int = 1, max_repairs: int = 0):
        self.registry = registry
        self.workflow = workflow or default_workflow()
        names = [s.name for s in self.workflow]
        if len(set(names)) != len(names):
            raise ValueError("workflow stage names must be unique")
        for s in self.workflow:  # fail fast on mis-wiring
            self.registry.get(s.agent)
        self.results_root = Path(results_root)
        self.max_comm_retries = max_comm_retries
        self.max_repairs = max_repairs

    def run(self, question: str, dataset_path: str | None = None, *, seed: int = 0,
            run_name: str | None = None) -> RunState:
        state = new_state(question, dataset_path, self.results_root, seed, run_name)
        state.status = RunStatus.RUNNING
        log.info("run %s started", state.task_id)
        blocked = False
        aborted = False
        repaired = False
        for stage in self.workflow:
            if stage.always_run and not repaired:
                repaired = True
                self._repair(state)
                if state.repairs:               # a repair re-ran the failed stages, so recompute the outcome
                    aborted = bool(state.errors)
            if stage.name in state.stage_status:  # circular / duplicate execution guard
                raise RuntimeError(f"stage {stage.name} already executed")
            if blocked and not stage.always_run:
                state.stage_status[stage.name] = "skipped"
                continue
            if stage.condition and not stage.condition(state):
                state.stage_status[stage.name] = "skipped"
                continue
            ok = self._run_stage(state, stage)
            if ok and stage.name == "data":
                self._name_with_state(state)
            if not ok and stage.on_failure == "abort":
                blocked = aborted = True
            if state.halt_reason:
                blocked = True
        self._finalise(state, aborted)
        return state

    def _run_from(self, state: RunState, start: str) -> None:
        """Re-run stages from `start` up to (not including) the always-run stages."""
        names = [s.name for s in self.workflow]
        for stage in self.workflow[names.index(start):]:
            if stage.always_run:
                break
            if stage.condition and not stage.condition(state):
                state.stage_status[stage.name] = "skipped"
                continue
            if not self._run_stage(state, stage) and stage.on_failure == "abort":
                break

    def _repair(self, state: RunState) -> None:
        """Bounded plan-level self-correction: ask the repair agent for a corrected plan, rerun, repeat."""
        if not self.max_repairs or not self.registry.has("repair"):
            return
        for attempt in range(1, self.max_repairs + 1):
            found = classify(state)
            if not found or not state.profile or not state.research:
                return
            fault, plan = found
            res = self.registry.get("repair").run(
                RepairInput(task=state.research, profile=state.profile, previous_plan=plan, fault=fault, attempt=attempt),
                stage=f"repair-{attempt}", attempt=attempt)
            state.history.append(res.record)
            rec = RepairRecord(attempt=attempt, fault=fault, outcome="repair_failed")
            state.repairs.append(rec)
            if not res.ok:
                rec.note = str(res.record.error["message"])[:300]
                rec.outcome = "rejected" if res.record.error["kind"] in ("repair_rejected", "plan_invalid") else "repair_failed"
                return
            rec.changes = _diff(plan, res.output)
            state.error_history.extend(state.errors)
            state.errors = []
            out = Path(state.results_dir)
            if out.exists():                        # keep the failed attempt's files for inspection
                out.rename(out.parent / f"outputs_attempt{attempt}")
            state.plan, state.code, state.execution, state.validation = res.output, None, None, None
            state.stage_status["planning"] = "repaired"
            self._run_from(state, "coding")
            rec.outcome = "still_failing" if state.errors else "recovered"
            if not state.errors:
                return

    def _set_folder(self, state: RunState, folder: str) -> None:
        state.run_name = state.run_folder = folder
        state.results_dir = str(self.results_root / folder / "outputs")

    def _name_with_state(self, state: RunState) -> None:
        """Add the data state (raw, scaled, ...) to an automatic name. Nothing is on disk yet at this point."""
        if state.run_name_source != "auto" or not state.profile or Path(state.results_dir).parent.exists():
            return
        stem = Path(state.dataset_path).stem if state.dataset_path else ""
        self._set_folder(state, auto_folder(self.results_root, stem, STATE_TAG.get(state.profile.expression_state)))

    def _append_outcome(self, state: RunState) -> None:
        """Append the outcome (cluster count, failed, needs-input) to an automatic name; rename the folder if it exists."""
        if state.run_name_source != "auto":
            return
        m = re.search(r"leiden clusters: (\d+)", state.execution.stdout) if state.execution else None
        suffix = finish_suffix(state.status.value, int(m.group(1)) if m else None)
        if not suffix:
            return
        old_name = state.run_folder
        new_name = unique_name(self.results_root, f"{old_name}_{suffix}")
        old = self.results_root / old_name
        try:
            if old.exists():
                old.rename(self.results_root / new_name)
        except OSError:
            log.warning("could not rename %s; keeping the original name", old)
            return
        state.renamed_from = old_name
        self._set_folder(state, new_name)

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
        self._append_outcome(state)
        out = Path(state.results_dir).parent
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")
        if state.report:
            (out / "report.md").write_text(state.report.to_markdown(), encoding="utf-8")
        try:  # the guide is a convenience output: a bug there must never fail a run
            from ..agents.reporting.guide import build_guide
            (out / "guide.md").write_text(build_guide(state), encoding="utf-8")
        except Exception:  # noqa: BLE001
            log.exception("could not write guide.md")
        log.info("run %s finished: %s", state.task_id, state.status.value)


def _diff(old, new) -> list[str]:
    o = {s.tool: s.parameters for s in old.steps} if old else {}
    n = {s.tool: s.parameters for s in new.steps}
    out = [f"added {t}" for t in n if t not in o] + [f"removed {t}" for t in o if t not in n]
    out += [f"{t}: {o[t]} -> {n[t]}" for t in n if t in o and o[t] != n[t]]
    return out[:12]
