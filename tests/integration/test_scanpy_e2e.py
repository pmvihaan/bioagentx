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
from bioagentx.agents.validation import ValidationAgent  # noqa: E402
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
                              execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                              client_factory=lambda n: llms[n], results_root=tmp_path / "runs")
    st = orch.run(QUESTION, str(synthetic), seed=1)
    assert st.status == RunStatus.COMPLETED, (st.errors, st.execution and st.execution.traceback)
    vals = {c.name: c for c in st.validation.checks}
    assert st.validation.passed and vals["processed_object_loadable"].status == "pass", [(c.name, c.status, c.detail) for c in st.validation.checks]
    print([(c.name, c.status, c.detail) for c in st.validation.checks])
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


def test_annotation_uses_negative_markers_and_abstains(tmp_path):
    """CD8-like cells (T + cytotoxic genes) must not be called NK; a cluster matching no panel is unassigned."""
    from bioagentx.agents.coding import CodingAgent
    from bioagentx.execution import LocalRunner
    from bioagentx.schemas import CodingInput, ExecutionRequest, PlanStep, WorkflowPlan

    rng = np.random.default_rng(0)
    named = ["CD3D", "CD3E", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A"]
    genes = named + [f"G{i}" for i in range(993)]
    n, k = 800, 4
    grp = rng.integers(0, k, n)          # 0 CD4-like T, 1 NK, 2 CD8-like T, 3 unknown (matches no panel gene)
    X = rng.poisson(0.5, (n, len(genes))).astype(np.float32)
    boost = {0: ["CD3D", "CD3E"], 1: ["NKG7", "GNLY"], 2: ["CD3D", "CD3E", "CD8A", "NKG7"]}
    for g, cols in boost.items():
        for c in cols:
            X[grp == g, genes.index(c)] += rng.poisson(8, int((grp == g).sum()))
    for g in range(k):                    # group-specific structure so Leiden separates all four
        lo = 7 + 40 * g
        X[grp == g, lo:lo + 40] += rng.poisson(3, (int((grp == g).sum()), 40))
    a = ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]), var=pd.DataFrame(index=genes))
    a.obs["truth"] = grp
    data = tmp_path / "s.h5ad"
    a.write_h5ad(data)

    panel = {"CD4_T": {"positive": ["CD3D", "CD3E"], "negative": ["CD8A", "NKG7"]},
             "CD8_T": {"positive": ["CD3D", "CD3E", "CD8A"], "negative": []},
             "NK": {"positive": ["NKG7", "GNLY"], "negative": ["CD3D", "CD3E", "CD8A"]},
             "B": {"positive": ["MS4A1", "CD79A"], "negative": ["CD3D"]}}
    S = lambda i, t, p=None: PlanStep(id=f"s{i}", tool=t, parameters=p or {}, rationale="r")  # noqa: E731
    plan = WorkflowPlan(steps=[S(1, "load_anndata"), S(2, "normalize_total"), S(3, "log1p"),
                               S(4, "highly_variable_genes", {"n_top_genes": 300}), S(5, "scale"),
                               S(6, "pca", {"n_comps": 20}), S(7, "neighbors", {"n_pcs": 15}), S(8, "leiden"),
                               S(9, "annotate_cell_types", {"markers": panel}), S(10, "save_adata")])
    code = CodingAgent().run(CodingInput(plan=plan, seed=0)).output
    res = LocalRunner().execute(ExecutionRequest(code=code.source, dataset_path=str(data),
                                                 results_dir=str(tmp_path / "out"), timeout_s=300))
    assert res.status == "success", res.traceback
    out = ad.read_h5ad(tmp_path / "out" / "processed.h5ad")
    ct = pd.crosstab(out.obs["truth"], out.obs["cell_type_candidate"])
    print(ct)
    major = ct.idxmax(axis=1)
    assert major[0] == "CD4_T" and major[1] == "NK" and major[2] == "CD8_T"   # CD8-like NOT labelled NK
    assert major[3] == "unassigned"
    table = pd.read_csv(tmp_path / "out" / "cluster_annotation_candidates.csv", index_col=0)
    assert {"candidate_label", "best_label", "best_score", "margin"} <= set(table.columns)


def test_workflow_on_already_processed_scaled_dataset(tmp_path, synthetic):
    """Scaled X + .raw + existing embeddings/clusters: reuse them, produce markers/labels/figures."""
    import scanpy as sc
    from bioagentx.agents.coding import CodingAgent
    from bioagentx.agents.data import DataAgent
    from bioagentx.agents.planning import validate_plan
    from bioagentx.execution import LocalRunner
    from bioagentx.schemas import CodingInput, DataRequest, ExecutionRequest, PlanStep, ValidationInput, WorkflowPlan
    from bioagentx.agents.validation import ValidationAgent

    a = ad.read_h5ad(synthetic)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=300)
    a.raw = a.copy()
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=20)
    sc.pp.neighbors(a, n_pcs=15)
    sc.tl.umap(a)
    sc.tl.leiden(a, flavor="igraph", n_iterations=2, directed=False)
    a.obs = a.obs.rename(columns={"leiden": "louvain"})
    proc = tmp_path / "processed.h5ad"
    a.write_h5ad(proc)

    profile = DataAgent().run(DataRequest(dataset_path=str(proc))).output
    assert profile.expression_state == "scaled" and "X_umap" in profile.obsm_keys

    markers = {"T_cell": ["CD3D", "CD3E"], "B_cell": ["MS4A1", "CD79A"], "Monocyte": ["CD14", "LYZ"]}
    S = lambda i, t, p=None: PlanStep(id=f"s{i}", tool=t, parameters=p or {}, rationale="r")  # noqa: E731
    plan = WorkflowPlan(steps=[S(1, "load_anndata"), S(2, "rank_genes_groups", {"groupby": "louvain"}),
                               S(3, "annotate_cell_types", {"markers": markers, "cluster_key": "louvain"}),
                               S(4, "plot_umap", {"color": ["louvain", "cell_type_candidate"]}), S(5, "save_adata")])
    validate_plan(plan, profile)
    code = CodingAgent().run(CodingInput(plan=plan)).output
    res = LocalRunner().execute(ExecutionRequest(code=code.source, dataset_path=str(proc),
                                                 results_dir=str(tmp_path / "out"), timeout_s=300))
    assert res.status == "success", res.traceback
    for f in ["marker_genes.csv", "cluster_annotation_candidates.csv", "umap_louvain.png", "umap_cell_type_candidate.png"]:
        assert f in res.output_files
    val = ValidationAgent().run(ValidationInput(plan=plan, profile=profile, execution=res,
                                                expected_outputs=code.expected_outputs, results_dir=str(tmp_path / "out"))).output
    assert val.passed, [(c.name, c.status, c.detail) for c in val.checks]


def test_annotation_works_with_mouse_style_gene_symbols(tmp_path, synthetic):
    from bioagentx.agents.coding import CodingAgent
    from bioagentx.execution import LocalRunner
    from bioagentx.schemas import CodingInput, ExecutionRequest, PlanStep, WorkflowPlan
    a = ad.read_h5ad(synthetic)
    a.var_names = [g.capitalize() for g in a.var_names]          # Cd3d, Ms4a1, ...
    path = tmp_path / "mouse_like.h5ad"
    a.write_h5ad(path)
    S = lambda i, t, p=None: PlanStep(id=f"s{i}", tool=t, parameters=p or {}, rationale="r")  # noqa: E731
    panel = {"T_cell": ["CD3D", "CD3E"], "B_cell": ["MS4A1", "CD79A"], "Monocyte": ["CD14", "LYZ"]}   # upper-case panel
    plan = WorkflowPlan(steps=[S(1, "load_anndata"), S(2, "normalize_total"), S(3, "log1p"),
                               S(4, "highly_variable_genes", {"n_top_genes": 300}), S(5, "scale"), S(6, "pca", {"n_comps": 20}),
                               S(7, "neighbors", {"n_pcs": 15}), S(8, "leiden"), S(9, "annotate_cell_types", {"markers": panel})])
    code = CodingAgent().run(CodingInput(plan=plan)).output
    res = LocalRunner().execute(ExecutionRequest(code=code.source, dataset_path=str(path),
                                                 results_dir=str(tmp_path / "out"), timeout_s=300))
    assert res.status == "success", res.traceback
    ann = pd.read_csv(tmp_path / "out" / "cluster_annotation_candidates.csv", index_col=0)
    assert {"T_cell", "B_cell", "Monocyte"} <= set(ann["candidate_label"])
