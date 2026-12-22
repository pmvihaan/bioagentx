import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from bioagentx.benchmark.metrics import ari, mean_sd, nmi, pairwise_ari, plan_signature  # noqa: E402
from bioagentx.schemas import PlanStep, WorkflowPlan  # noqa: E402


def S(vals, names=None):
    return pd.Series(vals, index=names or [f"c{i}" for i in range(len(vals))])


def test_renamed_identical_partitions_score_one_and_random_scores_near_zero():
    a = S(["a"] * 50 + ["b"] * 50)
    b = S(["x"] * 50 + ["y"] * 50)
    assert ari(a, b) == pytest.approx(1.0) and nmi(a, b) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(ari(a, S(rng.integers(0, 2, 100)))) < 0.1


def test_alignment_by_cell_name_and_empty_overlap():
    a = S(["a", "a", "b", "b"], ["c1", "c2", "c3", "c4"])
    b = S(["x", "x", "y"], ["c1", "c2", "c3"])
    assert ari(a, b) == pytest.approx(1.0)
    assert math.isnan(ari(a, S(["x"], ["zzz"])))


def test_pairwise_and_mean_sd():
    a = S([0, 0, 1, 1]); b = S([1, 1, 0, 0]); c = S([0, 1, 0, 1])
    assert len(pairwise_ari([a, b, c])) == 3
    m, sd = mean_sd([1.0, 0.0, math.nan, None])
    assert m == pytest.approx(0.5) and sd == pytest.approx(math.sqrt(0.5)) and math.isnan(mean_sd([])[0])


def test_plan_signature_ignores_dict_key_order_but_not_values():
    p = lambda params: WorkflowPlan(steps=[PlanStep(id="s1", tool="leiden", parameters=params, rationale="r")])  # noqa: E731
    assert plan_signature(p({"a": 1, "b": 2})) == plan_signature(p({"b": 2, "a": 1}))
    assert plan_signature(p({"resolution": 1.0})) != plan_signature(p({"resolution": 0.5}))
