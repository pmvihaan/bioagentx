"""Usage: python examples\\run_benchmark.py <dataset.h5ad> "<question>" [--seeds 5] [--truth-column COL] [--no-freeze] [--config llm.yaml]

Repeats the run over seeds and writes benchmarks/reports/<dataset>_<time>.md and .csv.
"""
import argparse
import time
from pathlib import Path

from bioagentx.agents.data import DataAgent
from bioagentx.agents.validation import ValidationAgent
from bioagentx.app import build_orchestrator
from bioagentx.benchmark.runner import run_benchmark, summarise, to_csv, to_markdown
from bioagentx.execution import LocalRunner
from bioagentx.llm import load_settings

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("question")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--truth-column", default=None, help="obs column with reference labels (e.g. paul15_clusters)")
ap.add_argument("--truth-file", default=None, help="another .h5ad whose obs[--truth-column] gives reference labels (cells matched by name)")
ap.add_argument("--no-freeze", action="store_true", help="call the LLM on every run instead of replaying the first plan")
ap.add_argument("--max-repairs", type=int, default=0, help="allow N self-correction attempts per run")
ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between runs (use 20-60 if you hit HTTP 429)")
ap.add_argument("--config", default="llm.yaml")
a = ap.parse_args()

stem = Path(a.dataset).stem
settings = load_settings(a.config)


def make(client_factory):
    return build_orchestrator(settings=None if client_factory else settings, client_factory=client_factory,
                              data_agent=DataAgent(), execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                              results_root=Path("results") / f"benchmark_{stem}", max_repairs=a.max_repairs)


truth = None
if a.truth_file:
    import anndata
    truth = anndata.read_h5ad(a.truth_file, backed="r").obs[a.truth_column].astype(str)
records = run_benchmark(dataset=a.dataset, question=a.question, seeds=list(range(a.seeds)), make_orchestrator=make,
                        truth_column=a.truth_column, truth=truth, freeze_plan=not a.no_freeze, pause_s=a.pause)
summary = summarise(records)
md = to_markdown(records, summary, stem, not a.no_freeze)
out = Path("benchmarks/reports")
out.mkdir(parents=True, exist_ok=True)
base = out / f"{stem}_{time.strftime('%Y%m%d-%H%M')}"
base.with_suffix(".md").write_text(md, encoding="utf-8")
to_csv(records, base.with_suffix(".csv"))
print(md)
print("saved:", base.with_suffix(".md"))
