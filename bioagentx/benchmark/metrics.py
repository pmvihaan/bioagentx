"""Benchmark metrics: clustering agreement and plan variation. scikit-learn is imported lazily."""
from __future__ import annotations

import itertools
import json
import math
import statistics


def _align(a, b):
    idx = a.index.intersection(b.index)
    return a.loc[idx].astype(str), b.loc[idx].astype(str)


def ari(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score
    x, y = _align(a, b)
    return float(adjusted_rand_score(x, y)) if len(x) else math.nan


def nmi(a, b) -> float:
    from sklearn.metrics import normalized_mutual_info_score
    x, y = _align(a, b)
    return float(normalized_mutual_info_score(x, y)) if len(x) else math.nan


def pairwise_ari(labelings: list) -> list[float]:
    return [ari(a, b) for a, b in itertools.combinations(labelings, 2)]


def plan_signature(plan) -> tuple[str, ...]:
    """Order-sensitive fingerprint of a plan: each step's tool and parameters."""
    return tuple(f"{s.tool}:{json.dumps(s.parameters, sort_keys=True, default=str)}" for s in plan.steps)


def mean_sd(xs) -> tuple[float, float]:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return math.nan, math.nan
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)
