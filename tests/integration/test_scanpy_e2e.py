"""Real Scanpy execution of generated code on a small synthetic dataset (skipped if scanpy/igraph missing)."""
import json

import pytest

pytest.importorskip("scanpy")
pytest.importorskip("igraph")
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from bioagentx.app import build_orchestrator  # noqa: E402
from bioagentx.execution import LocalRunner  # noqa: E402
from bioagentx.llm import FakeLLMClient  # noqa: E402
from bioagentx.mocks import MockDataAgent, MockValidationAgent, pbmc_profile  # noqa: E402
from bioagentx.schemas import RunStatus  # noqa: E402
from tests.conftest import QUESTION, RESEARCH_JSON, plan_json  # noqa: E402


@pytest.fixture
def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    genes = ["MT-CO1", "MT-ND1", "CD3D", "CD3E", "MS4A1", "CD79A", "CD14", "LYZ"] + [f"G{i}" for i in range(992)]
    n = 600
    grp = rng.integers(0, 3, n)
    X = rng.poisson(0.5, (n, len(genes))).astype(np.float32)
    for g, (a, b) in enumerate([(2, 4), (4, 6), (6, 8)]):
        m = int((grp == g).sum())
        X[grp == g, a:b] += rng.poisson(6, (m, b - a))                      # named marker genes
        lo = 8 + 30 * g                                                       # + 30 group-specific genes
        X[grp == g, lo:lo + 30] += rng.poisson(3, (m, 30))
    a = ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=genes))
    a.obs["truth"] = grp
    path = tmp_path / "synth.h5ad"
    a.write_h5ad(path)
    return path


def test_generated_workflow_runs_with_real_scanpy(tmp_path, synthetic):
    steps = json.loads(plan_json())["steps"]
    steps[2]["parameters"] = {"max_pct_mt": 20, "min_genes": 20, "min_cells": 3}
    steps[5]["parameters"] = {"n_top_genes": 300}
    steps[7]["parameters"] = {"n_comps": 20}
    steps[8]["parameters"] = {"n_pcs": 15}
    llms = {"research": FakeLLMClient([RESEARCH_JSON]), "planning": FakeLLMClient([plan_json(steps)])}
    orch = build_orchestrator(data_agent=MockDataAgent(pbmc_profile(n_obs=600, n_vars=1000)),
                              execution_service=LocalRunner(), validation_agent=MockValidationAgent(),
                              client_factory=lambda n: llms[n], results_root=tmp_path / "runs")
    st = orch.run(QUESTION, str(synthetic), seed=1)
    assert st.status == RunStatus.COMPLETED, (st.errors, st.execution and st.execution.traceback)
    ex = st.execution
    assert ex.completed_steps == [f"s{i}" for i in range(1, 16)]
    assert not any(f.startswith(".") for f in ex.output_files)
    for f in ["marker_genes.csv", "umap_leiden.png", "processed.h5ad", "cluster_annotation_candidates.csv"]:
        assert f in ex.output_files
    meta = json.loads((tmp_path / "runs" / st.task_id / "outputs" / "run_metadata.json").read_text())
    assert meta["seed"] == 1 and "scanpy" in meta["packages"]
    # planted structure recovered: each leiden cluster maps to one planted group
    out = tmp_path / "runs" / st.task_id / "outputs"
    adata = ad.read_h5ad(out / "processed.h5ad")
    ct = pd.crosstab(adata.obs["leiden"], adata.obs["truth"])
    assert (ct.max(axis=1) / ct.sum(axis=1)).min() > 0.9
    ann = pd.read_csv(out / "cluster_annotation_candidates.csv", index_col=0)
    assert set(ann["candidate_label"]) == {"T_cell", "B_cell", "Monocyte"}


def test_scanpy_failure_localised_to_step_and_not_repaired(tmp_path, synthetic):
    steps = json.loads(plan_json())["steps"]
    steps[2]["parameters"] = {"max_pct_mt": 20, "min_genes": 20, "min_cells": 3}
    steps[5]["parameters"] = {"n_top_genes": 300}
    steps[7]["parameters"] = {"n_comps": 20}
    steps[8]["parameters"] = {"n_pcs": 15}
    steps[12]["parameters"] = {"markers": {"X": ["NOT_A_GENE"]}}     # no overlap -> deliberate runtime failure
    llms = {"research": FakeLLMClient([RESEARCH_JSON]), "planning": FakeLLMClient([plan_json(steps)])}
    orch = build_orchestrator(data_agent=MockDataAgent(pbmc_profile()), execution_service=LocalRunner(),
                              validation_agent=MockValidationAgent(), client_factory=lambda n: llms[n],
                              results_root=tmp_path / "runs")
    st = orch.run(QUESTION, str(synthetic))
    assert st.status == RunStatus.FAILED and st.execution.status == "failure"
    assert st.execution.failed_step == "s13" and "overlap" in st.execution.traceback
    assert st.execution.completed_steps[-1] == "s12"
    assert st.report.status == "failed"
