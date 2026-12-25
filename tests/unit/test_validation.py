import json

import numpy as np
import pandas as pd
import pytest

anndata = pytest.importorskip("anndata")
import scipy.sparse as sp  # noqa: E402

from bioagentx.agents.validation import ValidationAgent  # noqa: E402
from bioagentx.mocks import pbmc_profile  # noqa: E402
from bioagentx.schemas import ExecutionResult, PlanStep, ValidationInput, WorkflowPlan  # noqa: E402

PANEL = {"NK": {"positive": ["NKG7"], "negative": ["CD3D"]}, "T": {"positive": ["CD3D"], "negative": []}}
TOOLS = ["load_anndata", "pca", "umap", "leiden", "rank_genes_groups", "annotate_cell_types", "save_adata"]
OUTPUTS = ["marker_genes.csv", "cluster_annotation_candidates.csv", "processed.h5ad", "run_metadata.json"]


def build(tmp_path, *, key="leiden", lower=False, nan=False, one_cluster=False, mislabel=False, drop=None, skip_marker_group=False):
    rng = np.random.default_rng(0)
    n = 60
    genes = ["CD3D", "NKG7", "G1", "G2"]
    if lower:
        genes = [g.capitalize() for g in genes]
    lab = np.array(["0"] * 30 + ["1"] * 30) if not one_cluster else np.array(["0"] * n)
    X = rng.poisson(0.2, (n, 4)).astype(np.float32)
    X[:30, 0] += 3          # cluster 0 = T (CD3D high)
    X[30:, 1] += 3          # cluster 1 = NK (NKG7 high)
    if mislabel:
        X[30:, 0] += 3      # NK cluster also expresses CD3D in every cell
    if nan:
        X[0, 0] = np.nan
    ad = anndata.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({key: lab}, index=[f"c{i}" for i in range(n)]),
                         var=pd.DataFrame(index=genes))
    ad.obsm["X_pca"] = rng.normal(size=(n, 2))
    ad.obsm["X_umap"] = rng.normal(size=(n, 2))
    ad.write_h5ad(tmp_path / "processed.h5ad")
    rows = [("0", genes[0], 9.0), ("1", genes[1], 9.0)]
    if skip_marker_group:
        rows = rows[:1]
    pd.DataFrame([{"group": g, "names": nme, "scores": s, "pvals_adj": 0.001, "logfoldchanges": 2.0}
                  for g, nme, s in rows]).to_csv(tmp_path / "marker_genes.csv", index=False)
    pd.DataFrame({"candidate_label": ["T", "NK"], "best_label": ["T", "NK"]}, index=["0", "1"]).to_csv(
        tmp_path / "cluster_annotation_candidates.csv")
    (tmp_path / "run_metadata.json").write_text(json.dumps({"seed": 0, "packages": {"scanpy": "1"}}))
    if drop:
        (tmp_path / drop).unlink()


def run(tmp_path, completed=None, expected=None, tools=None, key="leiden"):
    extra = {"annotate_cell_types": {"markers": PANEL, "cluster_key": key}, "rank_genes_groups": {"groupby": key}}
    steps = [PlanStep(id=f"s{i}", tool=t, rationale="r", parameters=extra.get(t, {}))
             for i, t in enumerate(tools or TOOLS, 1)]
    plan = WorkflowPlan(steps=steps)
    ex = ExecutionResult(status="success", completed_steps=completed or [s.id for s in steps])
    inp = ValidationInput(plan=plan, profile=pbmc_profile(n_obs=60, n_vars=4), execution=ex,
                          expected_outputs=OUTPUTS if expected is None else expected, results_dir=str(tmp_path))
    r = ValidationAgent().run(inp)
    assert r.ok, r.record.error
    return {c.name: c for c in r.output.checks}, r.output


def test_clean_run_passes(tmp_path):
    build(tmp_path)
    checks, rep = run(tmp_path)
    assert rep.passed and all(c.status == "pass" for c in checks.values()), {k: (v.status, v.detail) for k, v in checks.items()}
    assert any("biological correctness" in n for n in rep.notes)


def test_missing_output_fails(tmp_path):
    build(tmp_path, drop="marker_genes.csv")
    checks, rep = run(tmp_path)
    assert checks["expected_outputs_present"].status == "fail" and not rep.passed
    assert checks["marker_table"].status == "fail"


def test_expected_output_outside_results_dir_is_not_read(tmp_path):
    sub = tmp_path / "out"
    sub.mkdir()
    build(sub)
    (tmp_path / "secret.csv").write_text("x")
    checks, _ = run(sub, expected=["../secret.csv"])
    assert checks["expected_outputs_present"].status == "fail"


def test_nan_fails(tmp_path):
    build(tmp_path, nan=True)
    checks, rep = run(tmp_path)
    assert checks["finite_values"].status == "fail" and "X" in checks["finite_values"].detail and not rep.passed


def test_single_cluster_fails(tmp_path):
    build(tmp_path, one_cluster=True)
    assert run(tmp_path)[0]["clustering"].status == "fail"


def test_incomplete_steps_fail(tmp_path):
    build(tmp_path)
    assert run(tmp_path, completed=["s1", "s2"])[0]["all_plan_steps_completed"].status == "fail"


def test_marker_group_missing_fails(tmp_path):
    build(tmp_path, skip_marker_group=True)
    c = run(tmp_path)[0]["marker_table"]
    assert c.status == "fail" and "['1']" in c.detail


def test_label_contradicting_negative_marker_warns_but_passes(tmp_path):
    build(tmp_path, mislabel=True)
    checks, rep = run(tmp_path)
    c = checks["label_marker_consistency"]
    assert c.status == "warn" and "cluster 1 labelled NK but CD3D" in c.detail
    assert rep.passed  # advisory only


def test_unloadable_object_fails_and_skips_content_checks(tmp_path):
    build(tmp_path)
    (tmp_path / "processed.h5ad").write_bytes(b"not an h5ad")
    checks, rep = run(tmp_path)
    assert checks["processed_object_loadable"].status == "fail" and not rep.passed
    assert "clustering" not in checks and any("skipped" in n for n in rep.notes)


def test_label_checks_are_case_insensitive_for_mouse_style_symbols(tmp_path):
    build(tmp_path, mislabel=True, lower=True)
    c = run(tmp_path)[0]["label_marker_consistency"]
    assert c.status == "warn" and "cluster 1 labelled NK but" in c.detail


REUSE_TOOLS = ["load_anndata", "rank_genes_groups", "annotate_cell_types", "plot_umap", "save_adata"]


def test_marker_and_label_checks_run_when_the_plan_reuses_an_existing_cluster_column(tmp_path):
    build(tmp_path, key="louvain")
    checks, rep = run(tmp_path, tools=REUSE_TOOLS, key="louvain")
    for name in ("clustering", "marker_table", "annotation_table", "label_marker_consistency"):
        assert name in checks and checks[name].status == "pass", name
    assert rep.passed


def test_checks_for_reused_cluster_column_can_still_fail(tmp_path):
    build(tmp_path, key="louvain", skip_marker_group=True)
    checks, rep = run(tmp_path, tools=REUSE_TOOLS, key="louvain")
    assert checks["marker_table"].status == "fail" and not rep.passed
    build(tmp_path, key="louvain", mislabel=True)
    assert run(tmp_path, tools=REUSE_TOOLS, key="louvain")[0]["label_marker_consistency"].status == "warn"
