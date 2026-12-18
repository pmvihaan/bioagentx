import logging
import sys
from pathlib import Path

import scanpy as sc

from bioagentx.app import build_orchestrator
from bioagentx.execution import LocalRunner
from bioagentx.llm import load_settings
from bioagentx.mocks import MockDataAgent, MockValidationAgent, pbmc_profile
from bioagentx.agents.validation import ValidationAgent

logging.basicConfig(level=logging.INFO, format="%(message)s")

DATA = Path("data/pbmc3k.h5ad")
if DATA.exists():
    adata = sc.read_h5ad(DATA)
else:
    DATA.parent.mkdir(exist_ok=True)
    adata = sc.datasets.pbmc3k()          # raw counts, downloaded once
    adata.write_h5ad(DATA)

# Data Agent is still a mock, so build the profile from the real file.
profile = pbmc_profile(
    path=str(DATA), n_obs=adata.n_obs, n_vars=adata.n_vars,
    obs_columns=list(adata.obs.columns), var_columns=list(adata.var.columns),
    expression_state="raw_counts",        # asserted here; the real Data Agent should detect this
)

orch = build_orchestrator(
    settings=load_settings(sys.argv[1] if len(sys.argv) > 1 else "llm.yaml"),
    data_agent=MockDataAgent(profile),
    execution_service=LocalRunner(),
    validation_agent=ValidationAgent(),
    results_root="results",
)

state = orch.run(
    "Analyse this human PBMC single-cell RNA-seq dataset (10x Genomics, single sample, raw counts), "
    "identify cell populations, generate UMAP visualisations and identify marker genes.",
    str(DATA), seed=0,
)

print("\nstatus:", state.status.value)
print("stages:", state.stage_status)
print("errors:", state.errors)
for r in state.history:
    print(f"  {r.agent:<10} {r.status:<7} {r.duration_s:6.1f}s  {r.model}  {r.usage}")
print("output dir:", Path(state.results_dir).parent)