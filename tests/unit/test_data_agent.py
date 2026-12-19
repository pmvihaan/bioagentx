import numpy as np
import pandas as pd
import pytest

sc = pytest.importorskip("scanpy")
import anndata  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from bioagentx.agents.data import DataAgent  # noqa: E402
from bioagentx.agents.planning import validate_plan  # noqa: E402
from bioagentx.schemas import DataRequest, PlanStep, WorkflowPlan  # noqa: E402


def counts_adata(n=300, g=1200, names=None, dense=False, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.8, (n, g)).astype(np.float32) * rng.integers(1, 6, (n, 1))
    X[:, 0] += 1
    names = names or (["MT-CO1", "MT-ND1"] + [f"G{i}" for i in range(g - 2)])
    ad = anndata.AnnData(X if dense else sp.csr_matrix(X), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
                         var=pd.DataFrame(index=names))
    return ad


def profile(ad, tmp_path, name="d.h5ad"):
    p = tmp_path / name
    ad.write_h5ad(p)
    r = DataAgent().run(DataRequest(dataset_path=str(p)))
    assert r.ok, r.record.error
    return r.output


def test_raw_counts_sparse_and_dense(tmp_path):
    for dense in (False, True):
        pr = profile(counts_adata(dense=dense), tmp_path, f"r{dense}.h5ad")
        assert pr.expression_state == "raw_counts" and (pr.n_obs, pr.n_vars) == (300, 1200)


def test_pipeline_stages_detected(tmp_path):
    ad = counts_adata()
    sc.pp.normalize_total(ad, target_sum=1e4)
    assert profile(ad, tmp_path, "n.h5ad").expression_state == "normalized"
    sc.pp.log1p(ad)
    pl = profile(ad, tmp_path, "l.h5ad")
    assert pl.expression_state == "log_normalized" and "log1p" in pl.uns_keys
    sc.pp.highly_variable_genes(ad, n_top_genes=300)
    ad.raw = ad.copy()
    sc.pp.scale(ad, max_value=10)
    ps = profile(ad, tmp_path, "s.h5ad")
    assert ps.expression_state == "scaled" and ps.has_raw
    assert any("z-score" in i for i in ps.issues) and any(".raw is present" in i for i in ps.issues)


def test_log_normalised_without_constant_row_sums_uses_uns_marker(tmp_path):
    ad = counts_adata()
    sc.pp.normalize_total(ad)               # median target -> not constant after subsetting below
    sc.pp.log1p(ad)
    ad = ad[:, :800].copy()                 # subsetting breaks constant row sums
    assert profile(ad, tmp_path).expression_state == "log_normalized"


def test_unknown_when_ambiguous(tmp_path):
    rng = np.random.default_rng(1)
    ad = anndata.AnnData(sp.csr_matrix(rng.exponential(50, (200, 1000)).astype(np.float32)),
                         var=pd.DataFrame(index=[f"G{i}" for i in range(1000)]))
    pr = profile(ad, tmp_path)
    assert pr.expression_state == "unknown" and any("could not be determined" in i for i in pr.issues)


def test_quality_issues(tmp_path):
    ad = counts_adata(names=[f"ENSG{i:011d}" for i in range(1200)])
    ad.X = sp.csr_matrix(ad.X.toarray())
    X = ad.X.tolil()
    X[0, :] = 0                              # empty cell
    X[:, 5] = 0                              # empty gene
    ad.X = X.tocsr()
    ad.obs["donor"] = [None if i < 5 else "a" for i in range(ad.n_obs)]
    ad.layers["counts"] = ad.X.copy()
    pr = profile(ad, tmp_path)
    text = " | ".join(pr.issues)
    assert "Ensembl" in text and "no MT-/mt- genes" in text
    assert "1 cells have zero counts" in text and "1 genes have zero counts" in text
    assert pr.has_missing_values and "donor" in text
    assert pr.layers == ["counts"]


def test_duplicates_and_small_dataset(tmp_path):
    ad = counts_adata(n=50, g=500)
    ad = anndata.AnnData(ad.X, obs=pd.DataFrame(index=["c1"] * 50), var=pd.DataFrame(index=["MT-A"] + ["G"] * 499))
    pr = profile(ad, tmp_path)
    assert pr.duplicate_obs_ids == 49 and pr.duplicate_var_ids == 498
    assert any("small dataset" in i for i in pr.issues)


def test_nan_flagged(tmp_path):
    ad = counts_adata(dense=True)
    ad.X[3, 3] = np.nan
    pr = profile(ad, tmp_path)
    assert pr.has_missing_values and any("NaN" in i for i in pr.issues)


def test_errors(tmp_path):
    a = DataAgent()
    assert a.run(DataRequest(dataset_path=str(tmp_path / "nope.h5ad"))).record.error["kind"] == "dataset_not_found"
    (tmp_path / "x.csv").write_text("a")
    assert a.run(DataRequest(dataset_path=str(tmp_path / "x.csv"))).record.error["kind"] == "dataset_unsupported"
    (tmp_path / "bad.h5ad").write_bytes(b"junk")
    assert a.run(DataRequest(dataset_path=str(tmp_path / "bad.h5ad"))).record.error["kind"] == "dataset_unreadable"


def test_profile_drives_planner_rules(tmp_path):
    ad = counts_adata()
    sc.pp.normalize_total(ad)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=300)
    ad.raw = ad.copy()
    sc.pp.scale(ad, max_value=10)
    pr = profile(ad, tmp_path)
    S = lambda i, t: PlanStep(id=f"s{i}", tool=t, rationale="r")  # noqa: E731
    with pytest.raises(Exception, match="already scaled"):
        validate_plan(WorkflowPlan(steps=[S(1, "load_anndata"), S(2, "normalize_total"), S(3, "log1p"), S(4, "pca")]), pr)
    validate_plan(WorkflowPlan(steps=[S(1, "load_anndata"), S(2, "pca"), S(3, "neighbors"), S(4, "umap"), S(5, "leiden")]), pr)
