"""Independent single and pair oracle for the supplied supply-chain edit pools."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
import platform
import random

import numpy as np
import scipy

from .benchmarks import (capacitated_facility, facility_location, lot_sizing,
                         seeded_facility, seeded_transportation, transportation)
from .history import ExperimentHistory, model_id
from .planning_benchmarks import _alternatives, _TOL
from .portfolio import plan_portfolio
from .solver import solve


def _oracle(model, choices, baseline, *, half_steps=None):
    """Construct benchmark models directly, without calling Intervention.apply."""
    # Map each optional +2 index to the +4 alternative on the same cell.
    half_steps = half_steps or {}
    gains, identities = {}, {}
    for size in (1, 2):
        for ids in combinations(range(len(choices)), size):
            if any(half_steps.get(i) in ids for i in ids):
                continue
            costs, supply, matrix = model.c.copy(), model.row_upper.copy(), model.A.copy()
            for i in ids:
                edit = choices[i]
                if edit.kind == "row_upper":
                    supply[model.row_names.index(edit.name)] += 4
                elif edit.kind == "coefficient":
                    row = model.row_names.index(edit.name)
                    col = model.var_names.index(edit.variable)
                    matrix[row, col] -= 2 if i in half_steps else 4
                elif edit.kind == "objective":
                    costs[model.var_names.index(edit.name)] *= 0.5
                else:
                    raise ValueError("unexpected benchmark intervention")
            child = replace(model, A=matrix, row_upper=supply, c=costs)
            result = solve(child)
            if (result.status != "optimal" or not result.feasibility.feasible
                    or (not model.is_mip and not result.lp_certificate.verified)):
                raise RuntimeError(f"oracle failed for {model.name} {ids}: {result.status}")
            gains[ids] = model.direction * (baseline - result.objective) - size
            identities[ids] = model_id(child)
    return gains, identities


def _greedy(n, gains, budget, order=None):
    """Replay exact marginal greedy with an input-order scan, charging every lookup."""
    order = range(n) if order is None else order
    selected, best, calls = (), 0.0, 0
    for _ in range(2):
        winner = selected
        for i in order:
            if i in selected:
                continue
            if calls == budget:
                return best, calls, winner
            ids = tuple(sorted((*selected, i)))
            calls += 1
            if gains[ids] > best + _TOL:
                best, winner = gains[ids], ids
        if winner == selected:
            break
        selected = winner
    return best, calls, selected


def _models():
    return (transportation(), facility_location()[0], capacitated_facility()[0],
            lot_sizing()[0], seeded_transportation()[0], seeded_facility()[0])


def _interactions(gains):
    values = {ids: g - sum(gains[i,] for i in ids)
              for ids, g in gains.items() if len(ids) == 2}
    return {"positive": sum(v > _TOL for v in values.values()),
            "negative": sum(v < -_TOL for v in values.values()),
            "additive": sum(abs(v) <= _TOL for v in values.values()),
            "minimum": min(values.values()), "maximum": max(values.values())}


def _shuffled_greedy(n, gains, budget, optimum, trials=1000, seed=42):
    """Use the same random permutation in both rounds of each simulated run."""
    rng = random.Random(seed)
    results = [_greedy(n, gains, budget, rng.sample(range(n), n))[0] for _ in range(trials)]
    return dict(trials=trials, seed=seed, mean_net_gain=sum(results) / trials,
                hit_rate=sum(optimum - g <= _TOL for g in results) / trials)


def _case(model, budget):
    choices = [e for e, _ in _alternatives(model)]
    with ExperimentHistory(":memory:") as history:
        base = history.run(model)
        plan = plan_portfolio(history, base["run_id"], choices, budget=budget,
                              implementation_budget=2, max_size=2)
        runs = history.list_runs()[1:]
        snapshots = {r["run_id"]: r["model_id"] for r in runs}

    # The planner has no access to oracle data. Greedy looks up only the values
    # it would query, charging each lookup as one call, even for a partial scan.
    gains, identities = _oracle(model, choices, base["objective"])
    n = len(choices)
    greedy, used, greedy_ids = _greedy(n, gains, budget)
    full, full_calls, full_ids = _greedy(n, gains, len(gains))
    optimum = max([0.0] + list(gains.values()))
    best, bound = plan["best_net_gain"], plan["regret_bound"]
    regret = max(0.0, optimum - best)
    rows = plan["candidates"]
    passed = (len(rows) == len(gains) and {tuple(r["indices"]) for r in rows} == set(gains)
              and len(runs) == plan["calls"] <= budget
              and plan["calls"] == plan["auxiliary_calls"] + sum(r["state"] == "evaluated" for r in rows)
              and (bound is None or regret <= bound + _TOL)
              and (plan["interval_minimax_regret"] is None or
                   (bound is not None and bound <= plan["interval_minimax_regret"] + _TOL)))
    realized = [0.0]
    for r in rows:
        ids = tuple(r["indices"])
        g = gains[ids]
        passed &= (r["cost"] == len(ids) and r["incumbent_gain"] <= g + _TOL
                   and (r["upper_bound"] is None or g <= r["upper_bound"] + _TOL))
        if r["state"] == "evaluated":
            realized.append(g)
            passed &= (snapshots[r["run_id"]] == identities[ids] and abs(r["net_gain"] - g) <= _TOL)
        elif r["state"] == "screened":
            passed &= g <= best + _TOL
        else:
            passed &= r["state"] == "deferred"
    passed &= abs(best - max(realized)) <= _TOL
    passed &= abs(best - gains.get(tuple(plan["best_indices"]), 0.0)) <= _TOL

    return dict(name=model.name, baseline=base["objective"], singles=n, pairs=len(gains) - n,
                oracle_calls=len(gains), oracle_best_net_gain=optimum, interactions=_interactions(gains),
                calls=plan["calls"], auxiliary_calls=plan["auxiliary_calls"],
                screened=sum(r["state"] == "screened" for r in rows),
                best_indices=plan["best_indices"], best_objective=plan["best_objective"],
                best_net_gain=best, regret=regret, regret_bound=bound,
                interval_minimax_regret=plan["interval_minimax_regret"], hit=regret <= _TOL,
                greedy=dict(net_gain=greedy, calls=used, indices=greedy_ids, hit=optimum - greedy <= _TOL),
                shuffled_greedy=_shuffled_greedy(n, gains, budget, optimum),
                full_greedy=dict(net_gain=full, calls=full_calls, indices=full_ids,
                                 hit=optimum - full <= _TOL), passed=bool(passed))


def run_portfolio_benchmarks(budget=4):
    """Compare against exhaustive singles/pairs and both capped and full greedy."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    cases = [_case(m, budget) for m in _models()]
    return dict(environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__),
                budget_per_case=budget, implementation_budget=2, max_size=2, fee_per_edit=1,
                baseline_calls=len(cases), cases=cases, all_passed=all(c["passed"] for c in cases),
                oracle_calls=sum(c["oracle_calls"] for c in cases), calls=sum(c["calls"] for c in cases),
                hits=sum(c["hit"] for c in cases),
                certified=sum(c["regret_bound"] is not None and c["regret_bound"] <= _TOL for c in cases),
                greedy_hits=sum(c["greedy"]["hit"] for c in cases),
                full_greedy_hits=sum(c["full_greedy"]["hit"] for c in cases))
