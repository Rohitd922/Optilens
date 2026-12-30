"""Audit budgeted planning against every single intervention on six supply chains."""
from __future__ import annotations

from dataclasses import replace
from math import comb
import platform

import numpy as np
import scipy

from .benchmarks import (capacitated_facility, facility_location, lot_sizing,
                         seeded_facility, seeded_transportation, transportation)
from .history import ExperimentHistory, model_id
from .planner import Intervention, plan_experiments
from .solver import solve


_COST = 1.0
_TOL = 1e-6


def _alternatives(model):
    """Build independent oracle models without using the planner's edit code."""
    for i, name in enumerate(model.row_names):
        if name.startswith("supply_"):
            cap = float(model.row_upper[i] + 4)
            yield (Intervention("row_upper", name, cap, cost=_COST),
                   model.with_row_bounds(name, upper=cap))
        elif name.startswith("capacity_"):
            # The row is load - capacity * open <= 0. Keep closed sites closed.
            variable = name.replace("capacity_", "open_")
            j = model.var_names.index(variable)
            matrix = model.A.copy()
            matrix[i, j] -= 4
            yield (Intervention("coefficient", name, float(matrix[i, j]),
                                cost=_COST, variable=variable), replace(model, A=matrix))
    for j, name in enumerate(model.var_names):
        if name.startswith(("open_", "setup_")):
            costs = model.c.copy()
            costs[j] *= 0.5
            yield (Intervention("objective", name, float(costs[j]), cost=_COST),
                   model.with_objective(costs))


def _random_best(gains, budget):
    """Expected best net gain from a uniform subset, allowing no action."""
    n = len(gains)
    k = min(n, budget)
    if not k:
        return 0.0
    # For maximum index i in sorted order, choose k-1 of the i lower indices.
    return sum(max(0.0, gain) * comb(i, k - 1) for i, gain in enumerate(sorted(gains))) / comb(n, k)


def _case(model, budget):
    choices, alternatives = zip(*_alternatives(model))
    with ExperimentHistory(":memory:") as history:
        base = history.run(model)
        plan = plan_experiments(history, base["run_id"], list(choices), budget=budget)

        calls = len(history.list_runs()) - 1
        same_models = all(history.get(r["run_id"])["model_id"] == model_id(alternatives[r["index"]])
                          for r in plan["candidates"] if r["run_id"] is not None)

    # No oracle outcome is available to the planner or stored in its history.
    gains = []
    for alternative in alternatives:
        result = solve(alternative)
        gains.append(model.direction * (base["objective"] - result.objective) - _COST
                     if result.status == "optimal" else None)

    rows = plan["candidates"]
    best = plan["best_net_gain"]
    bound = plan["regret_bound"]
    complete = None not in gains
    oracle = max([0.0] + gains) if complete else None
    regret = max(0.0, oracle - best) if complete else None
    passed = (complete and all(row["state"] != "unresolved" for row in rows)
              and same_models and calls == plan["calls"]
              and 0 <= plan["auxiliary_calls"] <= calls <= budget
              and sorted(r["index"] for r in rows) == list(range(len(gains)))
              and (bound is None or regret <= bound + _TOL))
    realized = [0.0]
    for row in rows:
        gain = gains[row["index"]]
        if gain is None:
            continue
        if row["upper_bound"] is not None:
            passed &= gain <= row["upper_bound"] + _TOL
        if row["state"] in ("evaluated", "reused"):
            realized.append(gain)
            passed &= row["net_gain"] is not None and abs(row["net_gain"] - gain) <= _TOL
        elif row["state"] == "screened":
            passed &= gain <= best + _TOL

    return {"name": model.name, "candidates": len(choices), "calls": plan["calls"],
            "auxiliary_calls": plan["auxiliary_calls"], "oracle_calls": len(gains),
            "best_edit": plan["best_edit"],
            "screened": sum(r["state"] == "screened" for r in rows),
            "deferred": sum(r["state"] == "deferred" for r in rows),
            "unresolved": sum(r["state"] == "unresolved" for r in rows),
            "oracle_unresolved": gains.count(None), "best_net_gain": best,
            "oracle_best_net_gain": oracle, "regret": regret, "regret_bound": bound,
            "random_expected_net_gain": _random_best(gains, budget) if complete else None,
            "hit": complete and abs(best - oracle) <= _TOL,
            "passed": bool(passed and abs(best - max(realized)) <= _TOL)}


def run_planning_benchmarks(budget=3):
    """Count calls after one baseline per case. Oracle calls are separate.

    A hit means matching the exhaustive best within tolerance. A miss is valid
    if the planner reports consistent outcomes and valid bounds.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    models = (transportation(), facility_location()[0], capacitated_facility()[0],
              lot_sizing()[0], seeded_transportation()[0], seeded_facility()[0])
    cases = [_case(model, budget) for model in models]
    return {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__},
            "budget_per_case": budget, "implementation_cost": _COST, "cases": cases,
            "total_candidates": sum(c["candidates"] for c in cases),
            "baseline_calls": len(cases), "total_calls": sum(c["calls"] for c in cases),
            "total_auxiliary_calls": sum(c["auxiliary_calls"] for c in cases),
            "hits": sum(c["hit"] for c in cases),
            "all_passed": all(c["passed"] for c in cases)}
