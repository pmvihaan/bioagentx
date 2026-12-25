"""Usage: python examples\\run_dataset.py <dataset.h5ad> "<question>" [--name my-run] [--config llm.yaml]

Run folders are named YYYY-MM-DD_HHMM_<name>. Name priority: --name, then a [name: x] tag at the start of the
question, then a title suggested by the Research Agent, then the dataset file name.
"""
import argparse
import logging
from pathlib import Path

from bioagentx.agents.data import DataAgent
from bioagentx.agents.validation import ValidationAgent
from bioagentx.app import build_orchestrator
from bioagentx.execution import LocalRunner
from bioagentx.llm import load_settings

logging.basicConfig(level=logging.INFO, format="%(message)s")
ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("question")
ap.add_argument("--name", default=None, help="short name for this run (used in the results folder name)")
ap.add_argument("--max-repairs", type=int, default=0, help="allow up to N plan-level self-correction attempts after a failure")
ap.add_argument("--config", default="llm.yaml")
a = ap.parse_args()

orch = build_orchestrator(settings=load_settings(a.config), data_agent=DataAgent(), execution_service=LocalRunner(),
                          validation_agent=ValidationAgent(), results_root="results", max_repairs=a.max_repairs)
state = orch.run(a.question, a.dataset, seed=0, run_name=a.name)

if state.profile:
    p = state.profile
    print(f"\nprofile: {p.n_obs} cells x {p.n_vars} genes, expression_state={p.expression_state}")
    for i in p.issues:
        print("  issue:", i)
print("run name:", state.run_name, f"(source: {state.run_name_source}, id {state.task_id})")
for r in state.repairs:
    print(f"repair {r.attempt}: {r.fault.kind} -> {r.outcome}", r.changes)
print("status:", state.status.value)
print("stages:", state.stage_status)
print("errors:", state.errors)
if state.plan:
    print("plan:", " > ".join(s.tool for s in state.plan.steps))
    print("skipped:", [(s.tool, s.reason) for s in state.plan.skipped_steps])
for r in state.history:
    print(f"  {r.agent:<10} {r.status:<7} {r.duration_s:6.1f}s  {r.model}  {r.usage}")
print("output dir:", Path(state.results_dir).parent)
