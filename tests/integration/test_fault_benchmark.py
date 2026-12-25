import pytest

pytest.importorskip("scanpy")
pytest.importorskip("igraph")
from bioagentx.agents.data import DataAgent  # noqa: E402
from bioagentx.agents.validation import ValidationAgent  # noqa: E402
from bioagentx.app import build_orchestrator  # noqa: E402
from bioagentx.benchmark.fault_runner import RESEARCH_JSON, run_fault_benchmark, summarise, to_markdown  # noqa: E402
from bioagentx.benchmark.faults import FAULTS, canonical_plan  # noqa: E402
from bioagentx.execution import LocalRunner  # noqa: E402
from bioagentx.llm import FakeLLMClient  # noqa: E402
from bioagentx.schemas import WorkflowPlan  # noqa: E402
from tests.conftest import QUESTION  # noqa: E402
from tests.integration.test_scanpy_e2e import synthetic  # noqa: E402,F401  (fixture)

TUNE = {"filter_cells_genes": {"max_pct_mt": 20, "min_genes": 20, "min_cells": 3}, "highly_variable_genes": {"n_top_genes": 300},
        "pca": {"n_comps": 20}, "neighbors": {"n_pcs": 15}}


def test_fault_catalogue_is_complete_and_every_fault_changes_the_plan():
    clean = canonical_plan().model_dump_json()
    assert len(FAULTS) == 8 and len({f.name for f in FAULTS}) == 8
    for f in FAULTS:
        assert f.build(canonical_plan()) != clean


def test_faults_are_caught_repaired_and_do_not_change_the_clusters(tmp_path, synthetic):
    chosen = [f for f in FAULTS if f.name in ("unsupported_parameter", "bad_colour_key", "unusable_markers")]
    good = canonical_plan(TUNE)
    no_annotation = WorkflowPlan(steps=[s.model_copy(update={"depends_on": []}) for s in good.steps if s.tool != "annotate_cell_types"])
    for s in no_annotation.steps:
        if s.tool == "plot_umap":
            s.parameters = {"color": ["leiden"]}

    def make(plan_text):
        repair = no_annotation if "NOT_A_GENE" in plan_text else good       # a stand-in for the repair model's answer
        llms = {"research": FakeLLMClient([RESEARCH_JSON]), "planning": FakeLLMClient([plan_text]),
                "repair": FakeLLMClient([repair.model_dump_json()])}
        return build_orchestrator(data_agent=DataAgent(), execution_service=LocalRunner(), validation_agent=ValidationAgent(),
                                  client_factory=lambda n: llms[n], results_root=tmp_path / "runs", max_repairs=1)

    base, results = run_fault_benchmark(dataset=str(synthetic), question=QUESTION, make_orchestrator=make, faults=chosen, plan_overrides=TUNE)
    assert base.status.value == "completed"
    s = summarise(results)
    assert s["faults"] == 3 and s["caught"] == 3 and s["recovered"] == 3
    assert all(r.ari_vs_clean is not None and r.ari_vs_clean > 0.99 for r in results)        # repairs kept the science identical
    runtime = next(r for r in results if r.fault == "unusable_markers")
    assert runtime.first_error == "execution:execution_failure" and "removed annotate_cell_types" in runtime.changes
    md = to_markdown(results, "synthetic", 1)
    assert "Recovered (completed after repair) | 3 / 3" in md and "ARI vs clean" in md and "## Terms" in md
