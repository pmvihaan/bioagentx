"""Inject each fault, let the system repair it, and measure detection, recovery and whether the science is unchanged."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..schemas import ResearchTask, RunState
from .faults import FAULTS, Fault, canonical_plan
from .metrics import ari, mean_sd

RESEARCH_JSON = ResearchTask(objective="Identify cell populations and marker genes in human PBMC data", analysis_type="scRNA-seq clustering",
                             species="human", tissue="peripheral blood (PBMC)").model_dump_json()


@dataclass
class FaultResult:
    fault: str
    expected: str
    first_error: str = "none"
    caught: bool = False
    outcomes: list = field(default_factory=list)
    final_status: str = ""
    ari_vs_clean: float | None = None
    changes: list = field(default_factory=list)
    tokens: int = 0


def _labels(state: RunState):
    p = Path(state.results_dir) / "processed.h5ad"
    if state.status.value != "completed" or not p.exists():
        return None
    import anndata
    obs = anndata.read_h5ad(p).obs
    return obs["leiden"].astype(str) if "leiden" in obs else None


def _first_error(state: RunState) -> str:
    errs = state.error_history or state.errors
    return f"{errs[0].get('stage')}:{errs[0].get('kind')}" if errs else "none"


def run_fault_benchmark(*, dataset: str, question: str, make_orchestrator: Callable[[str], object],
                        faults: list[Fault] | None = None, plan_overrides: dict | None = None):
    """make_orchestrator(plan_text) returns an Orchestrator whose planner answers with plan_text.
    Returns (baseline_state, [FaultResult])."""
    clean = canonical_plan(plan_overrides)
    base = make_orchestrator(clean.model_dump_json()).run(question, dataset, seed=0)
    base_labels = _labels(base)
    results = []
    for f in faults or FAULTS:
        st = make_orchestrator(f.build(clean)).run(question, dataset, seed=0)
        r = FaultResult(fault=f.name, expected=":".join(f.expected), first_error=_first_error(st), final_status=st.status.value,
                        outcomes=[x.outcome for x in st.repairs], changes=[c for x in st.repairs for c in x.changes],
                        tokens=sum(sum(h.usage.values()) for h in st.history if h.agent == "repair"))
        r.caught = r.first_error == r.expected
        lab = _labels(st)
        if lab is not None and base_labels is not None:
            r.ari_vs_clean = ari(base_labels, lab)
        results.append(r)
    return base, results


def summarise(results: list[FaultResult]) -> dict:
    rec = [r for r in results if "recovered" in r.outcomes and r.final_status == "completed"]
    return {"faults": len(results), "caught": sum(r.caught for r in results), "recovered": len(rec),
            "ari_vs_clean": mean_sd([r.ari_vs_clean for r in rec])[0], "repair_tokens": sum(r.tokens for r in results)}


def _f(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def to_markdown(results: list[FaultResult], title: str, max_repairs: int) -> str:
    s = summarise(results)
    rows = "\n".join(f"| {r.fault} | {r.expected} | {r.first_error} | {'yes' if r.caught else 'NO'} | {', '.join(r.outcomes) or '-'} | "
                     f"{r.final_status} | {_f(r.ari_vs_clean)} | {'; '.join(r.changes)[:110]} |" for r in results)
    return f"""# Fault-injection benchmark: {title}

Each fault is injected into a known-good plan for raw human PBMC counts. The system may attempt up to {max_repairs} repairs.

| Measure | Value |
|---|---|
| Faults injected | {s['faults']} |
| Caught as expected (right stage and error kind) | {s['caught']} / {s['faults']} |
| Recovered (completed after repair) | {s['recovered']} / {s['faults']} |
| Mean ARI of recovered runs vs the clean run | {_f(s['ari_vs_clean'])} |
| Repair tokens | {s['repair_tokens']} |

| Fault | Expected first error | Observed first error | Caught | Repair outcomes | Final status | ARI vs clean | Changes made |
|---|---|---|---|---|---|---|---|
{rows}

## Terms

- **Caught:** the system reported the injected fault at the expected stage and with the expected error kind (planning faults should be stopped by the plan validator before any code runs).
- **Recovered:** a repair produced a plan that ran to completion and passed validation.
- **ARI vs clean (Adjusted Rand Index):** agreement between the clusters of the repaired run and of the clean run with the same seed. 1 means the repair did not change the clustering; lower means the repair changed the science.
- **Repair outcomes:** recovered, still_failing (rerun failed again), rejected (the repair broke a rule, for example it repeated the failed plan or dropped a core output), repair_failed (the repair agent itself errored).
"""


def to_csv(results: list[FaultResult], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fault", "expected", "first_error", "caught", "outcomes", "final_status", "ari_vs_clean", "repair_tokens"])
        for r in results:
            w.writerow([r.fault, r.expected, r.first_error, r.caught, "|".join(r.outcomes), r.final_status, r.ari_vs_clean, r.tokens])
