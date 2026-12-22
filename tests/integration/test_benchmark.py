import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scanpy")
pytest.importorskip("igraph")
import anndata as ad  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from bioagentx.agents.data import DataAgent  # noqa: E402
from bioagentx.agents.validation import ValidationAgent  # noqa: E402
from bioagentx.app import build_orchestrator  # noqa: E402
from bioagentx.benchmark.runner import run_benchmark, summarise, to_csv, to_markdown  # noqa: E402
from bioagentx.execution import LocalRunner  # noqa: E402
from bioagentx.llm import FakeLLMClient  # noqa: E402
from tests.conftest import QUESTION, RESEARCH_JSON, plan_json  # noqa: E402


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    genes = ["MT-CO1", "MT-ND1", "CD3D", "CD3E", "MS4A1", "CD79A", "CD14", "LYZ"] + [f"G{i}" for i in range(992)]
    n = 600
    grp = rng.integers(0, 3, n)
    X = rng.poisson(0.5, (n, len(genes))).astype(np.float32)
    for g, (a, b) in enumerate([(2, 4), (4, 6), (6, 8)]):
        m = int((grp == g).sum())
        X[grp == g, a:b] += rng.poisson(6, (m, b - a))
        X[grp == g, 8 + 30 * g:8 + 30 * g + 30] += rng.poisson(3, (m, 30))
    a = ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({"truth": grp.astype(str)}, index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=genes))
    p = tmp_path / "bench.h5ad"
    a.write_h5ad(p)
    return p


def test_frozen_plan_benchmark_over_seeds(tmp_path, dataset):
    import json
    steps = json.loads(plan_json())["steps"]
    steps[2]["parameters"] = {"max_pct_mt": 20, "min_genes": 20, "min_cells": 3}
    steps[5]["parameters"] = {"n_top_genes": 300}
    steps[7]["parameters"] = {"n_comps": 20}
    steps[8]["parameters"] = {"n_pcs": 15}
    first = {"research": RESEARCH_JSON, "planning": plan_json(steps)}

    def make(factory):
        f = factory or (lambda name: FakeLLMClient([first[name]]))
        return build_orchestrator(data_agent=DataAgent(), execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                                  client_factory=f, results_root=tmp_path / "runs")

    recs = run_benchmark(dataset=str(dataset), question=QUESTION, seeds=[0, 1, 2], make_orchestrator=make,
                         truth_column="truth", freeze_plan=True)
    s = summarise(recs)
    assert s["runs"] == 3 and s["completed"] == 3 and s["distinct_plans"] == 1       # plan replayed, not re-asked
    assert s["ari_truth"][0] > 0.9 and s["ari_between_min"] > 0.9
    assert s["unassigned"][0] is not None and s["tokens"] > 0
    md = to_markdown(recs, s, "bench", True)
    assert "ARI between runs" in md and "seed effect only" in md
    to_csv(recs, tmp_path / "b.csv")
    assert len((tmp_path / "b.csv").read_text().splitlines()) == 4


def test_failed_first_run_is_reported_and_freezing_starts_at_first_good_plan(tmp_path, dataset):
    import json
    steps = json.loads(plan_json())["steps"]
    steps[2]["parameters"] = {"max_pct_mt": 20, "min_genes": 20, "min_cells": 3}
    steps[5]["parameters"] = {"n_top_genes": 300}
    steps[7]["parameters"] = {"n_comps": 20}
    steps[8]["parameters"] = {"n_pcs": 15}
    good = {"research": RESEARCH_JSON, "planning": plan_json(steps)}
    live_calls = []

    def make(factory):
        if factory is None:
            live_calls.append(1)
            bad_first = len(live_calls) == 1
            f = lambda name: FakeLLMClient(["not json"] if (bad_first and name == "planning") else [good[name]])  # noqa: E731
        else:
            f = factory
        return build_orchestrator(data_agent=DataAgent(), execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                                  client_factory=f, results_root=tmp_path / "runs")

    truth = ad.read_h5ad(dataset).obs["truth"]
    recs = run_benchmark(dataset=str(dataset), question=QUESTION, seeds=[0, 1, 2], make_orchestrator=make,
                         truth=truth, freeze_plan=True)
    s = summarise(recs)
    assert [r.status for r in recs] == ["failed", "completed", "completed"] and [r.live for r in recs] == [True, True, False]
    assert "planning:malformed_output" in recs[0].failure and s["live_llm_runs"] == 2 and s["completed"] == 2
    assert recs[1].ari_truth is not None and recs[1].ari_truth > 0.9                  # truth passed as a Series
    md = to_markdown(recs, s, "bench", True)
    assert "live LLM runs: 2 of 3" in md and "planning:malformed_output" in md
