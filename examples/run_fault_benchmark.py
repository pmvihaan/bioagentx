"""Usage: python examples\\run_fault_benchmark.py <raw human PBMC .h5ad> [--max-repairs 2] [--config llm.yaml]

Breaks a known-good plan in 8 ways and measures whether the system catches and repairs each one.
Only the repair step calls the LLM (about 8 short calls). Report: benchmarks/reports/faults_<dataset>_<time>.md
"""
import argparse
import time
from pathlib import Path

from bioagentx.agents.data import DataAgent
from bioagentx.agents.validation import ValidationAgent
from bioagentx.app import build_orchestrator
from bioagentx.benchmark.fault_runner import RESEARCH_JSON, run_fault_benchmark, to_csv, to_markdown
from bioagentx.execution import LocalRunner
from bioagentx.llm import FakeLLMClient, build_client, load_settings

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--max-repairs", type=int, default=2)
ap.add_argument("--config", default="llm.yaml")
a = ap.parse_args()
settings = load_settings(a.config)
stem = Path(a.dataset).stem
Q = "Analyse this human PBMC single-cell RNA-seq dataset (10x Genomics, single sample), identify cell populations, generate UMAP visualisations and identify marker genes."


def make(plan_text):
    def clients(name):
        if name == "research":
            return FakeLLMClient([RESEARCH_JSON])
        if name == "planning":
            return FakeLLMClient([plan_text])
        return build_client(settings.for_agent("repair"))
    return build_orchestrator(data_agent=DataAgent(), execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                              client_factory=clients, results_root=Path("results") / f"faultbench_{stem}", max_repairs=a.max_repairs)


base, results = run_fault_benchmark(dataset=a.dataset, question=Q, make_orchestrator=make)
if base.status.value != "completed":
    raise SystemExit(f"the clean baseline run did not complete ({base.status.value}): {base.errors}")
md = to_markdown(results, stem, a.max_repairs)
out = Path("benchmarks/reports")
out.mkdir(parents=True, exist_ok=True)
path = out / f"faults_{stem}_{time.strftime('%Y%m%d-%H%M')}"
path.with_suffix(".md").write_text(md, encoding="utf-8")
to_csv(results, path.with_suffix(".csv"))
print(md)
print("saved:", path.with_suffix(".md"))
