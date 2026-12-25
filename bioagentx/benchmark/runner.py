"""Repeat a run over several seeds and summarise accuracy, stability and plan variation.

freeze_plan=True: the first run uses the live LLM; later seeds replay its recorded research and plan, so differences
come from the seed only and cost no extra LLM calls. freeze_plan=False: every run calls the LLM (total variability).
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..llm import FakeLLMClient
from ..schemas import RunState
from .metrics import ari, mean_sd, nmi, pairwise_ari, plan_signature


@dataclass
class RunRecord:
    seed: int
    status: str
    run_name: str
    n_clusters: int | None = None
    ari_truth: float | None = None
    nmi_truth: float | None = None
    unassigned_frac: float | None = None
    plan_sig: tuple = ()
    duration_s: float = 0.0
    tokens: int = 0
    live: bool = True
    failure: str = ""
    repairs: int = 0
    labels: object = field(default=None, repr=False)


def _record(state: RunState, seed: int, truth_column: str | None, truth=None, live: bool = True) -> RunRecord:
    rec = RunRecord(seed=seed, status=state.status.value, run_name=state.run_name or state.task_id,
                    plan_sig=plan_signature(state.plan) if state.plan else (),
                    duration_s=(state.finished_at - state.started_at).total_seconds() if state.finished_at else 0.0,
                    tokens=sum(sum(h.usage.values()) for h in state.history if h.provider != "replay"), live=live, repairs=len(state.repairs))
    if state.errors:
        e = state.errors[0]
        rec.failure = f"{e.get('stage')}:{e.get('kind')}: {str(e.get('message', ''))[:90]}"
    path = Path(state.results_dir) / "processed.h5ad"
    if state.status.value != "completed" or not path.exists():
        return rec
    import anndata
    obs = anndata.read_h5ad(path).obs
    if "leiden" in obs:
        rec.labels = obs["leiden"].astype(str)
        rec.n_clusters = int(rec.labels.nunique())
        ref = truth if truth is not None else (obs[truth_column] if truth_column and truth_column in obs else None)
        if ref is not None:
            rec.ari_truth, rec.nmi_truth = ari(ref, rec.labels), nmi(ref, rec.labels)
    if "cell_type_candidate" in obs:
        rec.unassigned_frac = float((obs["cell_type_candidate"] == "unassigned").mean())
    return rec


def run_benchmark(*, dataset: str, question: str, seeds: list[int],
                  make_orchestrator: Callable[[Callable | None], object],
                  truth_column: str | None = None, truth=None, freeze_plan: bool = True,
                  pause_s: float = 0.0) -> list[RunRecord]:
    """make_orchestrator(client_factory_or_None) must return an Orchestrator (None means the live LLM)."""
    records: list[RunRecord] = []
    replay = None
    for i, seed in enumerate(seeds):
        if i and pause_s:
            time.sleep(pause_s)          # eases provider rate limits between live runs
        live = not (freeze_plan and replay)
        orch = make_orchestrator(None if live else replay)
        state = orch.run(question, dataset, seed=seed)
        records.append(_record(state, seed, truth_column, truth, live))
        if freeze_plan and replay is None and state.research and state.plan:
            n = len(seeds)
            payload = {"research": state.research.model_dump_json(), "planning": state.plan.model_dump_json()}
            replay = lambda name, p=payload, n=n: FakeLLMClient([p[name]] * n, provider="replay", model="replay")  # noqa: E731
    return records


def summarise(records: list[RunRecord]) -> dict:
    done = [r for r in records if r.status == "completed"]
    labelings = [r.labels for r in done if r.labels is not None]
    between = pairwise_ari(labelings)
    cl = [r.n_clusters for r in done if r.n_clusters is not None]
    return {
        "runs": len(records), "completed": len(done), "live_llm_runs": sum(r.live for r in records), "repairs": sum(r.repairs for r in records), "distinct_plans": len({r.plan_sig for r in records if r.plan_sig}),
        "clusters_min": min(cl, default=None), "clusters_max": max(cl, default=None),
        "ari_truth": mean_sd([r.ari_truth for r in done]), "nmi_truth": mean_sd([r.nmi_truth for r in done]),
        "ari_between_mean": mean_sd(between)[0], "ari_between_min": min(between, default=math.nan),
        "unassigned": mean_sd([r.unassigned_frac for r in done]),
        "duration_s": mean_sd([r.duration_s for r in records])[0], "tokens": sum(r.tokens for r in records),
    }


def _f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def to_markdown(records: list[RunRecord], summary: dict, title: str, freeze_plan: bool) -> str:
    s = summary
    ms = lambda t: f"{_f(t[0])} +/- {_f(t[1])}"  # noqa: E731
    rows = "\n".join(f"| {r.seed} | {r.status} | {r.run_name} | {r.n_clusters or '-'} | {_f(r.ari_truth)} | {_f(r.nmi_truth)} | "
                     f"{_f(r.unassigned_frac)} | {r.duration_s:.1f} | {r.failure.replace('|', '/')} |" for r in records)
    return f"""# Benchmark: {title}

Mode: {('plan frozen after the first successful plan (seed effect only); live LLM runs: ' + str(s['live_llm_runs']) + ' of ' + str(s['runs'])) if freeze_plan else 'live LLM on every run (total variability)'}

| Measure | Value |
|---|---|
| Runs / completed | {s['runs']} / {s['completed']} |
| Distinct plans | {s['distinct_plans']} |
| Clusters (min-max) | {('n/a (no Leiden step in the plan)' if s['clusters_min'] is None else str(s['clusters_min']) + '-' + str(s['clusters_max']))} |
| ARI vs truth (mean +/- sd) | {ms(s['ari_truth'])} |
| NMI vs truth (mean +/- sd) | {ms(s['nmi_truth'])} |
| ARI between runs (mean / min) | {_f(s['ari_between_mean'])} / {_f(s['ari_between_min'])} |
| Cells left unassigned (mean +/- sd) | {ms(s['unassigned'])} |
| Mean run time (s) | {s['duration_s']:.1f} |
| Total LLM tokens | {s['tokens']} |
| Repair attempts | {s['repairs']} |

| Seed | Status | Run | Clusters | ARI truth | NMI truth | Unassigned | Time (s) | Failure |
|---|---|---|---|---|---|---|---|---|
{rows}

## Terms

- **ARI (Adjusted Rand Index):** compares two ways of grouping the same cells. It looks at every pair of cells and checks whether both groupings agree that the pair belongs together or apart. 1 means identical groupings, 0 means no better than random, and it can dip slightly below 0. It is corrected for chance and penalises a different number of clusters heavily.
- **NMI (Normalised Mutual Information):** how much knowing one grouping tells you about the other, from 0 (nothing) to 1 (everything). It is more forgiving than ARI when the cluster counts differ.
- **vs truth:** agreement with the reference labels supplied with the dataset. These are the authors' or a standard pipeline's own groupings, not an absolute ground truth.
- **Between runs:** ARI between every pair of runs. Near 1 means the result is stable across seeds.
- **Seed:** the number that fixes the random choices of a run.
- **Distinct plans:** how many different analysis plans were used. More than 1 means the AI planner chose different workflows or settings.
- **Live LLM runs:** runs where the planner was actually asked. Later runs replay the first plan when the plan is frozen.
- **Unassigned:** share of cells in clusters left without a cell-type name because the evidence was too weak.
"""


def to_csv(records: list[RunRecord], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "status", "run", "n_clusters", "ari_truth", "nmi_truth", "unassigned_frac", "duration_s", "tokens", "live", "failure", "repairs"])
        for r in records:
            w.writerow([r.seed, r.status, r.run_name, r.n_clusters, r.ari_truth, r.nmi_truth, r.unassigned_frac, r.duration_s, r.tokens, r.live, r.failure, r.repairs])
