"""Reproduce with python -m optilens.transfer_benchmarks > audit.json."""
from __future__ import annotations

from dataclasses import replace
import json
from math import inf
import platform
from time import perf_counter

import numpy as np
import scipy

from .benchmarks import seeded_facility
from .history import ExperimentHistory, model_id
from .model import ModelBuilder
from .planning_benchmarks import _alternatives, _TOL
from .portfolio import _apply, _conflicts, plan_portfolio
from .portfolio_benchmarks import _models, _oracle
from .solver import certify, solve


def integrated_model(model, edits, cap, size, conflicts=()):
    """Direct edit flags for the benchmark families. No portfolio enumeration."""
    blocked = _conflicts(model, edits, conflicts)
    b = ModelBuilder("integrated", model.sense, model.offset)
    x = [b.var(f"x{j}", c, model.var_lower[j], model.var_upper[j], model.domains[j])
         for j, c in enumerate(model.c)]
    flags = [b.var(f"t{i}", model.direction * e.cost, domain="B") for i, e in enumerate(edits)]
    b.row("size", dict.fromkeys(flags, 1), upper=size)
    b.row("budget", {t: e.cost for t, e in zip(flags, edits)}, upper=cap)
    for a, k in sorted(blocked):
        b.row(f"exclude_{a}_{k}", {flags[a]: 1, flags[k]: 1}, upper=1)
    rows = [{x[model.A.indices[k]]: model.A.data[k]
             for k in range(model.A.indptr[i], model.A.indptr[i + 1])}
            for i in range(model.shape[0])]
    for i, (t, e) in enumerate(zip(flags, edits)):
        if e.kind == "row_upper":
            r = model.row_names.index(e.name)
            if model.row_lower[r] != -inf:
                raise ValueError("benchmark expects one-sided supply rows")
            rows[r][t] = model.row_upper[r] - e.value
            continue
        if e.kind not in ("objective", "coefficient"):
            raise ValueError("unsupported benchmark edit")
        j = model.var_names.index(e.variable or e.name)
        if model.domains[j] != "B":
            raise ValueError("benchmark products require a binary operating variable")
        cost = e.value - model.c[j] if e.kind == "objective" else 0
        w = b.var(f"w{i}", cost, upper=1)
        b.row(f"flag_{i}", {w: 1, t: -1}, upper=0)
        b.row(f"operating_{i}", {w: 1, x[j]: -1}, upper=0)
        b.row(f"both_{i}", {w: 1, t: -1, x[j]: -1}, lower=-1)
        if e.kind == "coefficient":
            r = model.row_names.index(e.name)
            rows[r][w] = e.value - model.A[r, j]
    for i, row in enumerate(rows):
        b.row(f"r{i}", row, model.row_lower[i], model.row_upper[i])
    return b.build()


def _integrated(model, edits, conflicts, z):
    start = perf_counter()
    joint = integrated_model(model, edits, 2, 2, conflicts)
    result = solve(joint)
    if (result.status != "optimal" or result.best_bound is None or
            not certify(joint, result.x, _TOL).feasible or
            abs(result.objective - result.best_bound) > _TOL):
        raise RuntimeError(f"integrated solve failed for {model.name}")
    n = model.shape[1]
    ids = tuple(i for i, v in enumerate(result.x[n:n+len(edits)]) if v > 0.5)
    check = certify(_apply(model, edits, ids), result.x[:n], _TOL)
    total = check.objective + model.direction * sum(edits[i].cost for i in ids)
    if not check.feasible or abs(total - result.objective) > _TOL:
        raise RuntimeError("integrated solution failed projection")
    return dict(indices=ids, gain=model.direction * (z - total), calls=1,
                bound=result.best_bound, objective=total, nodes=result.mip_node_count,
                seconds=perf_counter() - start, solver_seconds=result.elapsed_seconds)


def _run(model, edits, conflicts, budget, strategy):
    with ExperimentHistory(":memory:") as h:
        base = h.run(model)
        start = perf_counter()
        plan = plan_portfolio(h, base["run_id"], edits, implementation_budget=2, max_size=2,
                              budget=budget, conflicts=conflicts, strategy=strategy)
        elapsed = perf_counter() - start
        runs = {r["run_id"]: h.get(r["run_id"]) for r in h.list_runs()[1:]}
    return base["objective"], plan, runs, elapsed


def _audit(plan, runs, elapsed, gains, identities):
    optimum = max([0.0, *gains.values()])
    best, bound = plan["best_net_gain"], plan["regret_bound"]
    risk, rows = plan["interval_minimax_regret"], plan["candidates"]
    checks = [
        len(runs) == plan["calls"] <= plan["budget"],
        len(runs) == plan["auxiliary_calls"] + sum(r["state"] == "evaluated" for r in rows),
        len(gains) == len(rows) and set(gains) == {tuple(r["indices"]) for r in rows},
        bound is None or -_TOL <= optimum - best <= bound + _TOL,
        risk is None or (bound is not None and bound <= risk + _TOL),
        abs(best - gains.get(tuple(plan["best_indices"]), 0)) <= _TOL,
        abs(best - max([0.0] + [r["net_gain"] for r in rows if r["net_gain"] is not None])) <= _TOL,
    ]
    for row in rows:
        ids = tuple(row["indices"])
        g = gains[ids]
        checks.extend([row["incumbent_gain"] <= g + _TOL,
                       row["upper_bound"] is None or g <= row["upper_bound"] + _TOL])
        if "initial_floor" in row:
            checks.extend([row["initial_floor"] <= row["incumbent_gain"] + _TOL,
                           row["initial_upper"] is None or (row["upper_bound"] is not None and
                           row["upper_bound"] <= row["initial_upper"] + _TOL)])
        if row["state"] == "evaluated":
            checks.extend([runs[row["run_id"]]["model_id"] == identities[ids],
                           abs(row["net_gain"] - g) <= _TOL])
        elif row["state"] == "screened":
            checks.append(g <= best + _TOL)
        else:
            checks.append(row["state"] == "deferred")
    if not all(checks):
        raise RuntimeError(f"audit failed for {plan['strategy']} budget {plan['budget']}")
    return dict(calls=len(runs), auxiliary=plan["auxiliary_calls"], gain=best,
                indices=plan["best_indices"], regret_bound=bound, hit=optimum-best <= _TOL,
                certified=bound is not None and bound <= _TOL, seconds=elapsed,
                solver_seconds=sum(r["result"]["elapsed_seconds"] for r in runs.values()),
                screened=sum(r["state"] == "screened" for r in rows))


def case(model, stress=False, *, tiers=False, strategies=("interval", "reuse", "transfer"), budgets=(4, 500)):
    edits = [e for e, _ in _alternatives(model)]
    conflicts = []
    half_steps = {}
    if tiers:
        if stress or not any(e.kind == "coefficient" for e in edits):
            raise ValueError("tier audit expects a regular capacitated facility menu")
        for i, e in enumerate(edits.copy()):
            if e.kind == "coefficient":
                half_steps[len(edits)] = i
                edits.append(replace(e, value=e.value + 2, cost=0.5))
    if stress:
        edits = [replace(e, cost=(0.5, 1.0, 1.5)[i % 3]) for i, e in enumerate(edits)]
        conflicts = [(i, i + len(edits)//2) for i in range(len(edits)//2)]
    # All policies use fresh histories. Run the oracle last, outside all budgets.
    trials = {}
    for k in budgets:
        for strategy in strategies:
            z, *trial = _run(model, edits, conflicts, k, strategy)
            trials[f"{strategy}_{k}"] = trial
    joint = _integrated(model, edits, conflicts, z)
    raw, identities = _oracle(model, edits, z, half_steps=half_steps)
    # The original oracle charges one per edit. Undo this before repricing.
    fees = {ids: sum(edits[i].cost for i in ids) for ids in raw}
    gains = {ids: g + len(ids) - fees[ids] for ids, g in raw.items()
             if ids not in conflicts and fees[ids] <= 2}
    optimum = max([0.0, *gains.values()])
    if (abs(joint["gain"] - optimum) > _TOL or
            abs(gains.get(joint["indices"], 0.0) - joint["gain"]) > _TOL or
            (joint["indices"] and joint["indices"] not in gains)):
        raise RuntimeError(f"integrated mismatch for {model.name}")
    audits = {}
    for key, args in trials.items():
        plan, runs, elapsed = args
        audit = _audit(plan, runs, elapsed, gains, identities)
        if plan["strategy"] in ("multi", "tiered"):
            batch = plan["relaxation_batch"]
            executed = [s for s in batch["steps"] if s["run_id"] is not None]
            auxiliary = [plan["envelope_run_id"]]
            if model.is_mip:
                auxiliary.append(plan["pricing_run_id"])
            auxiliary.extend(s["run_id"] for s in executed)
            ids = [i for i in auxiliary if i is not None]
            queried = {r["run_id"] for r in plan["candidates"] if r["state"] == "evaluated"}
            groups = [(s["indices"], s["run_id"]) for s in executed]
            if plan["envelope_run_id"] is not None:
                groups.append((plan["envelope_indices"], plan["envelope_run_id"]))
            blocked = _conflicts(model, edits, conflicts)
            for group, rid in groups:
                if (tuple(group) in gains or any(i in group and j in group for i, j in blocked)
                        or runs[rid]["model_id"] != model_id(_apply(model, edits, group))):
                    raise RuntimeError("invalid auxiliary model")
            if (len(set(ids)) != len(ids) or set(ids) != runs.keys() - queried
                    or len(ids) != plan["auxiliary_calls"] or len(ids) > max(0, plan["budget"] - 1)
                    or batch["planned_coverage"] > batch["targets"]
                    or any(tuple(s["indices"]) in gains or s["status"] != "optimal"
                           for s in executed)):
                raise RuntimeError("invalid auxiliary accounting")
            audit.update(partial_calls=len(executed), method=batch["method"],
                         planned_coverage=batch["planned_coverage"], targets=batch["targets"])
            if key == "multi_4" and executed:
                audit["trace"] = executed
        audits[key] = audit
    return dict(name=model.name, stress=stress, baseline=z, oracle_gain=optimum,
                oracle_calls=len(raw), admissible=len(gains), integrated=joint,
                trials=audits)


def run():
    cases = [case(m) for m in _models()]
    cases.extend(case(seeded_facility(5, 12, seed)[0], True) for seed in (71, 72, 73, 74, 75))
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                tolerance=_TOL, implementation_budget=2, max_size=2, cases=cases, all_passed=True)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
