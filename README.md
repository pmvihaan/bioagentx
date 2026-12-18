# BioAgentX (Phase 1: Developer 1 scope)

Custom-orchestrated multi-agent bioinformatics system. No agent framework (LangGraph/LangChain/CrewAI/AutoGen)
is used; orchestration is ~150 lines of plain Python in `bioagentx/orchestrator/`.

## Status
| Component | State |
|---|---|
| LLM layer (OpenAI-compatible, per-agent config, retries, fake client) | implemented, tested |
| BaseAgent / LLMAgent (typed I/O, timing, usage, error containment) | implemented, tested |
| Research, Planning (LLM + deterministic plan validation) | implemented, tested with fake LLM only |
| Coding (deterministic template generator, per-step functions) | implemented; generated code run under real Scanpy on synthetic data |
| Reporting (deterministic, built only from recorded results) | implemented, tested |
| Orchestrator (registry, RunState, stages, conditions, bounded comm retries, JSON run log) | implemented, tested |
| LocalRunner (subprocess, timeout, traceback, failed-step, versions, outputs) | **initial version**; Developer 2 owns the real service |
| Data Agent, Validation Agent | **MOCKS** (`bioagentx/mocks`) |
| Real LLM calls, real PBMC3k run | **not done** (no API key / dataset download in this environment) |
| Self-reflection, auto-repair, debugging agent | deliberately absent |

## Design notes
- Coding Agent uses no LLM: each plan step maps to a vetted catalog template (`tools/catalog.py`); unknown tools or
  parameters are rejected, defaults are resolved into the script's `PARAMS`. Output is step-structured and prints
  `[BIOAGENTX-STEP] <id> <tool> START|DONE|FAILED` markers so failures localise to a step.
- Planner output is validated deterministically (prerequisites, order, double-normalisation, raw-count rules);
  invalid plans are rejected, never auto-repaired.
- Only `llm_transport` errors are retried (bounded). Malformed model output is an error, not a retry.
- Future self-correction hook: `ExecutionService.execute(ExecutionRequest) -> ExecutionResult` (status, traceback,
  failed_step, completed_steps, versions, outputs) plus `RunState.history`.
- Schemas in `schemas.py` are local Phase-1 models pending contract reconciliation with Developer 2.

## Run
```
pip install -e .[dev]            # core + tests
pip install -e .[bio]            # needed to execute generated workflows
pytest                           # 82 tests (2 need scanpy+igraph; skipped otherwise)
```
Production wiring: `build_orchestrator(settings=load_settings("llm.yaml"), data_agent=..., execution_service=LocalRunner(), validation_agent=...)`.
See `bioagentx/config/llm.example.yaml`.

## Known limitations
- LocalRunner is not a filesystem sandbox (separate process, minimal env, cwd, timeout, optional RLIMIT_AS only).
- `pydantic-settings` not used; config is Pydantic + YAML + env-var key names.
- Annotation is a heuristic marker-score table; reports label it as hypotheses.
