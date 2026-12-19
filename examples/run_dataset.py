"""Usage: python examples\\run_dataset.py <dataset.h5ad> "<question>" [llm.yaml]"""
import logging
import sys
from pathlib import Path

from bioagentx.agents.data import DataAgent
from bioagentx.agents.validation import ValidationAgent
from bioagentx.app import build_orchestrator
from bioagentx.execution import LocalRunner
from bioagentx.llm import load_settings

logging.basicConfig(level=logging.INFO, format="%(message)s")
path, question = sys.argv[1], sys.argv[2]
cfg = sys.argv[3] if len(sys.argv) > 3 else "llm.yaml"

orch = build_orchestrator(settings=load_settings(cfg), data_agent=DataAgent(), execution_service=LocalRunner(),
                          validation_agent=ValidationAgent(), results_root="results")
state = orch.run(question, path, seed=0)

if state.profile:
    p = state.profile
    print(f"\nprofile: {p.n_obs} cells x {p.n_vars} genes, expression_state={p.expression_state}")
    for i in p.issues:
        print("  issue:", i)
print("status:", state.status.value)
print("stages:", state.stage_status)
print("errors:", state.errors)
if state.plan:
    print("plan:", " > ".join(s.tool for s in state.plan.steps))
    print("skipped:", [(s.tool, s.reason) for s in state.plan.skipped_steps])
for r in state.history:
    print(f"  {r.agent:<10} {r.status:<7} {r.duration_s:6.1f}s  {r.model}  {r.usage}")
print("output dir:", Path(state.results_dir).parent)
