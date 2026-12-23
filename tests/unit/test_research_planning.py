import json

import pytest

from bioagentx.agents.planning import PlanningAgent, validate_plan
from bioagentx.agents.research import ResearchAgent
from bioagentx.llm import FakeLLMClient
from bioagentx.mocks import pbmc_profile
from bioagentx.schemas import PlanInput, ResearchRequest, ResearchTask, WorkflowPlan
from tests.conftest import QUESTION, RESEARCH_JSON, pbmc_steps, plan_json, step


def test_research_interprets_pbmc_question():
    fake = FakeLLMClient([RESEARCH_JSON])
    r = ResearchAgent(fake).run(ResearchRequest(question=QUESTION, dataset_path="d.h5ad"))
    assert r.ok and "marker" in r.output.objective.lower() or "cell" in r.output.objective.lower()
    assert r.output.missing_info == ["species not stated"] and r.output.blocking_missing_info == []
    assert QUESTION in fake.calls[0][1]["content"]  # only the request is sent


def test_research_blocks_when_no_dataset():
    r = ResearchAgent(FakeLLMClient([RESEARCH_JSON])).run(ResearchRequest(question=QUESTION))
    assert r.ok and any("dataset" in b for b in r.output.blocking_missing_info)


def test_research_missing_required_field_is_error():
    r = ResearchAgent(FakeLLMClient(['{"analysis_type": "x"}'])).run(ResearchRequest(question="q", dataset_path="d"))
    assert r.record.error["kind"] == "malformed_output"


def plan_of(steps):
    return WorkflowPlan.model_validate_json(plan_json(steps))


def test_planning_accepts_full_pbmc_plan():
    r = PlanningAgent(FakeLLMClient([plan_json()])).run(
        PlanInput(task=ResearchTask(objective="o", analysis_type="a"), profile=pbmc_profile()))
    assert r.ok and [s.tool for s in r.output.steps][0] == "load_anndata" and len(r.output.steps) == 15


def bad(steps, profile=None):
    with pytest.raises(Exception) as e:
        validate_plan(plan_of(steps), profile or pbmc_profile())
    return str(e.value)


def test_rejects_unknown_tool():
    assert "unknown tool" in bad([step(1, "load_anndata"), step(2, "run_rm_rf")])


def test_rejects_missing_prerequisite():
    msg = bad([step(1, "load_anndata"), step(2, "leiden")])
    assert "requires neighbors" in msg


def test_rejects_wrong_order():
    steps = pbmc_steps()
    steps[7], steps[8] = steps[8], steps[7]  # neighbors before pca
    assert "requires pca" in bad(steps)


def test_must_start_with_load():
    assert "first step must be load_anndata" in bad([step(1, "pca"), step(2, "load_anndata")])


def test_rejects_forward_dependency_and_duplicate_ids():
    assert "not an earlier step" in bad([step(1, "load_anndata", deps=["s2"]), step(2, "pca")])
    dup = [step(1, "load_anndata"), {**step(1, "pca")}]
    assert "duplicate step id" in bad(dup)


def test_raw_counts_require_normalisation_before_pca():
    msg = bad([step(1, "load_anndata"), step(2, "pca")])
    assert "normalize_total + log1p" in msg


def test_double_normalisation_rejected_for_log_normalised_data():
    steps = [step(1, "load_anndata"), step(2, "normalize_total"), step(3, "log1p"), step(4, "pca")]
    msg = bad(steps, pbmc_profile(expression_state="log_normalized"))
    assert "double-normalise" in msg and "double-transform" in msg


def test_preprocessed_dataset_plan_without_normalisation_is_valid():
    steps = [step(1, "load_anndata"), step(2, "highly_variable_genes"), step(3, "pca"), step(4, "neighbors"),
             step(5, "umap"), step(6, "leiden")]
    validate_plan(plan_of(steps), pbmc_profile(expression_state="log_normalized"))


def test_qc_on_normalised_data_rejected():
    assert "needs raw counts" in bad([step(1, "load_anndata"), step(2, "qc_metrics")],
                                     pbmc_profile(expression_state="log_normalized"))


def test_mt_filter_requires_qc_and_groupby_checked():
    assert "requires qc_metrics" in bad([step(1, "load_anndata"), step(2, "filter_cells_genes", {"max_pct_mt": 5})])
    steps = [step(1, "load_anndata"), step(2, "rank_genes_groups", {"groupby": "batch"})]
    assert "not in dataset obs columns" in bad(steps)


def test_planning_requires_markers_or_panel_and_checks_panel_name():
    base = [step(1, "load_anndata"), step(2, "pca"), step(3, "neighbors"), step(4, "leiden")]
    lg = pbmc_profile(expression_state="log_normalized")
    assert "requires one of parameters" in bad(base + [step(5, "annotate_cell_types")], lg)
    assert "unknown panel" in bad(base + [step(5, "annotate_cell_types", {"panel": "nope"})], lg)
    validate_plan(plan_of(base + [step(5, "annotate_cell_types", {"panel": "pbmc_human"})]), lg)
    validate_plan(plan_of(base + [step(5, "annotate_cell_types",
                                       {"markers": {"T": {"positive": ["CD3D"], "negative": []}}})]), lg)


def test_rejects_unsupported_parameter_at_planning():
    assert "unsupported parameter" in bad([step(1, "load_anndata", {"path": "x.h5ad"})])


def processed_profile(**kw):
    base = dict(expression_state="scaled", obsm_keys=["X_pca", "X_umap"], obsp_keys=["connectivities", "distances"],
                obs_columns=["louvain"], has_raw=True)
    return pbmc_profile(**{**base, **kw})


REUSE = [step(1, "load_anndata"),
         step(2, "rank_genes_groups", {"groupby": "louvain"}),
         step(3, "annotate_cell_types", {"panel": "pbmc_human", "cluster_key": "louvain"}),
         step(4, "plot_umap", {"color": ["louvain", "cell_type_candidate"]})]


def test_existing_results_in_dataset_satisfy_prerequisites():
    validate_plan(plan_of(REUSE), processed_profile())


def test_reuse_rejected_when_dataset_lacks_the_results():
    assert "requires umap" in bad(REUSE, processed_profile(obsm_keys=["X_pca"]))
    assert "not in dataset obs columns" in bad(REUSE, processed_profile(obs_columns=[]))


def test_annotation_and_plot_key_checks():
    base = [step(1, "load_anndata"), step(2, "pca"), step(3, "neighbors"), step(4, "umap")]
    lg = pbmc_profile(expression_state="log_normalized")
    assert "needs cluster column 'leiden'" in bad(base + [step(5, "annotate_cell_types", {"panel": "pbmc_human"})], lg)
    assert "cannot colour by ['cell_type_candidate']" in bad(base + [step(5, "plot_umap", {"color": ["cell_type_candidate"]})], lg)
    assert "cannot colour by ['leiden']" in bad(base + [step(5, "plot_umap", {"color": ["leiden"]})], lg)


def test_panel_species_mismatch_rejected_and_match_or_unknown_allowed():
    from bioagentx.schemas import ResearchTask
    steps = [step(1, "load_anndata"), step(2, "pca"), step(3, "neighbors"), step(4, "leiden"),
             step(5, "annotate_cell_types", {"panel": "pbmc_human"})]
    lg = pbmc_profile(expression_state="log_normalized")
    mk = lambda sp: ResearchTask(objective="o", analysis_type="a", species=sp)  # noqa: E731
    with pytest.raises(Exception, match="is for human but the stated species is 'Mus musculus'"):
        validate_plan(plan_of(steps), lg, mk("Mus musculus"))
    validate_plan(plan_of(steps), lg, mk("Homo sapiens"))
    validate_plan(plan_of(steps), lg, mk(None))          # species not stated: not blocked


def test_planner_rejects_empty_markers_and_forced_labels():
    base = [step(1, "load_anndata"), step(2, "pca"), step(3, "neighbors"), step(4, "leiden")]
    lg = pbmc_profile(expression_state="log_normalized")
    empty = {"markers": {"unknown": {"positive": [], "negative": []}}, "min_score": 0.0}
    msg = bad(base + [step(5, "annotate_cell_types", empty)], lg)
    assert "no positive marker genes" in msg and "below the minimum" in msg
    validate_plan(plan_of(base + [step(5, "annotate_cell_types", {"panel": "pbmc_human", "min_score": 0.4})]), lg)


def test_planner_prompt_explains_existing_cluster_columns():
    from bioagentx.agents.planning.agent import PROMPT
    assert "exists only if your plan runs a leiden step" in PROMPT and "cluster_key" in PROMPT and "groupby" in PROMPT


def test_plot_color_must_be_an_existing_or_created_column():
    base = [step(1, "load_anndata"), step(2, "pca"), step(3, "neighbors"), step(4, "umap"), step(5, "leiden")]
    lg = pbmc_profile(expression_state="log_normalized")
    assert "cannot colour by ['cell_type']" in bad(base + [step(6, "plot_umap", {"color": ["leiden", "cell_type"]})], lg)
    assert "cannot colour by ['CD3D']" in bad(base + [step(6, "plot_umap", {"color": ["CD3D"]})], lg)
    validate_plan(plan_of(base + [step(6, "plot_umap", {"color": ["leiden", "batch"]})]), pbmc_profile(expression_state="log_normalized", obs_columns=["batch"]))
