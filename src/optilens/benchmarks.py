"""Reproducible toy and seeded transportation, facility and inventory benchmarks.

References for small instances are hand/combinatorially derived; generated
instances are smoke/performance tests, not external published benchmarks.
"""
from __future__ import annotations

from itertools import combinations, product
from time import perf_counter
import platform
import scipy
import numpy as np
from .model import ModelBuilder
from .solver import solve, certify
from .debugger import diagnose
from .history import ExperimentHistory, SolverConfig


def transportation():
    """Two plants, three markets: optimal cost 43, shipments [4, 1, 0; 0, 3, 4]."""
    supply = (5, 7)
    demand = (4, 4, 4)
    costs = ((2, 3, 8), (7, 4, 5))
    b = ModelBuilder("transportation")
    for i, j in product(range(2), range(3)):
        b.var(f"ship_{i}_{j}", cost=costs[i][j])
    for i in range(2):
        b.row(f"supply_{i}", {f"ship_{i}_{j}": 1 for j in range(3)}, upper=supply[i])
    for j in range(3):
        b.row(f"demand_{j}", {f"ship_{i}_{j}": 1 for i in range(2)}, lower=demand[j], upper=demand[j])
    return b.build()


def facility_location():
    """Uncapacitated facility location with three sites and four customers."""
    fixed = (9, 13, 8)
    cost = ((2, 7, 5, 8), (6, 2, 2, 4), (4, 5, 6, 1))
    b = ModelBuilder("facility_location")
    for i in range(3):
        b.var(f"open_{i}", cost=fixed[i], domain="B")
        for j in range(4):
            b.var(f"assign_{i}_{j}", cost=cost[i][j], domain="B")
            b.row(f"link_{i}_{j}", {f"assign_{i}_{j}": 1, f"open_{i}": -1}, upper=0)
    for j in range(4):
        b.row(f"assign_customer_{j}", {f"assign_{i}_{j}": 1 for i in range(3)}, lower=1, upper=1)
    expected = min(sum(fixed[i] for i in S) + sum(min(cost[i][j] for i in S) for j in range(4))
                   for k in range(1, 4) for S in combinations(range(3), k))
    return b.build(), expected


def capacitated_facility():
    """Single-source capacitated facility location; exact enumeration of 4^6 assignments."""
    capacity = (9, 10, 8, 12)
    demand = (3, 4, 2, 5, 3, 4)
    fixed = (14, 16, 11, 19)
    cost = ((2, 6, 3, 7, 5, 8), (5, 2, 6, 3, 7, 4),
            (7, 6, 2, 5, 1, 5), (4, 3, 4, 2, 5, 1))
    b = ModelBuilder("capacitated_facility")
    for i in range(4):
        b.var(f"open_{i}", cost=fixed[i], domain="B")
        for j in range(6):
            b.var(f"assign_{i}_{j}", cost=demand[j]*cost[i][j], domain="B")
        cap = {f"assign_{i}_{j}": demand[j] for j in range(6)}
        cap[f"open_{i}"] = -capacity[i]
        b.row(f"capacity_{i}", cap, upper=0)
    for j in range(6):
        b.row(f"customer_{j}", {f"assign_{i}_{j}": 1 for i in range(4)}, lower=1, upper=1)
    expected = float("inf")
    for assignment in product(range(4), repeat=6):
        load = [sum(demand[j] for j, k in enumerate(assignment) if k == i) for i in range(4)]
        if all(load[i] <= capacity[i] for i in range(4)):
            expected = min(expected, sum(fixed[i] for i in set(assignment)) +
                           sum(demand[j]*cost[i][j] for j, i in enumerate(assignment)))
    return b.build(), expected


def production_mix():
    """Legacy OptiLens example, used to check max-LP sensitivity."""
    b = ModelBuilder("production_mix", sense="max")
    b.var("A", cost=20)
    b.var("B", cost=30)
    b.row("labor", {"A": 1, "B": 2}, upper=100)
    b.row("material", {"A": 1, "B": 1}, upper=80)
    b.row("demand_A", {"A": 1}, upper=40)
    return b.build()


def lot_sizing():
    """Four periods, binary setup, nonnegative inventory, no backlog, initial/final zero."""
    demand = (2, 3, 1, 4)
    setup, holding = 5, 1
    b = ModelBuilder("lot_sizing")
    for t, d in enumerate(demand):
        b.var(f"order_{t}", upper=sum(demand[t:]))
        b.var(f"setup_{t}", domain="B", cost=setup)
        b.var(f"inventory_{t}", upper=0 if t == len(demand)-1 else np.inf, cost=holding)
        b.row(f"setup_link_{t}", {f"order_{t}": 1, f"setup_{t}": -sum(demand[t:])}, upper=0)
        balance = {f"order_{t}": 1, f"inventory_{t}": -1}
        if t:
            balance[f"inventory_{t-1}"] = 1
        b.row(f"balance_{t}", balance, lower=d, upper=d)
    # Independent Wagner-Whitin-style enumeration of order epochs. With constant
    # nonnegative unit/holding costs and uncapacitated replenishment, an epoch
    # covers demand until the next order; enumerating all epoch sets is exact.
    T = len(demand)
    expected = min(sum(setup + sum(holding * (t - a) * demand[t] for t in range(a, z))
                       for a, z in zip((0,) + S, S + (T,)))
                   for k in range(T) for S in combinations(range(1, T), k))
    return b.build(), expected


def seeded_transportation(plants=30, markets=80, seed=42):
    rng = np.random.default_rng(seed)
    demand = rng.integers(5, 30, size=markets)
    # A known feasible baseline assignment; extra supply creates flexibility.
    baseline = np.zeros(plants, dtype=int)
    for j, d in enumerate(demand):
        baseline[j % plants] += d
    supply = baseline + rng.integers(1, 15, size=plants)
    costs = rng.integers(1, 50, size=(plants, markets))
    b = ModelBuilder(f"seeded_transportation_{plants}x{markets}_seed{seed}")
    for i, j in product(range(plants), range(markets)):
        b.var(f"ship_{i}_{j}", cost=float(costs[i, j]))
    for i in range(plants):
        b.row(f"supply_{i}", {f"ship_{i}_{j}": 1 for j in range(markets)}, upper=float(supply[i]))
    for j in range(markets):
        b.row(f"demand_{j}", {f"ship_{i}_{j}": 1 for i in range(plants)},
              lower=float(demand[j]), upper=float(demand[j]))
    model = b.build()
    baseline_x = [float(demand[j]) if j % plants == i else 0.0
                  for i, j in product(range(plants), range(markets))]
    assert certify(model, baseline_x).feasible
    return model, model.objective(baseline_x)


def seeded_facility(sites=8, customers=24, seed=17):
    """Seeded single-source capacitated location with a constructed feasible baseline."""
    rng = np.random.default_rng(seed)
    demand = rng.integers(1, 10, size=customers)
    fixed = rng.integers(20, 55, size=sites)
    cost = rng.integers(1, 18, size=(sites, customers))
    assignment = [j % sites for j in range(customers)]
    capacity = np.array([sum(demand[j] for j in range(customers) if assignment[j] == i)
                         for i in range(sites)]) + rng.integers(3, 13, size=sites)
    b = ModelBuilder(f"seeded_facility_{sites}x{customers}_seed{seed}")
    for i in range(sites):
        b.var(f"open_{i}", cost=float(fixed[i]), domain="B")
        for j in range(customers):
            b.var(f"assign_{i}_{j}", cost=float(demand[j]*cost[i,j]), domain="B")
        coeffs = {f"assign_{i}_{j}": float(demand[j]) for j in range(customers)}
        coeffs[f"open_{i}"] = -float(capacity[i])
        b.row(f"capacity_{i}", coeffs, upper=0)
    for j in range(customers):
        b.row(f"customer_{j}", {f"assign_{i}_{j}": 1 for i in range(sites)}, lower=1, upper=1)
    m = b.build()
    baseline = []
    for i in range(sites):
        baseline.append(float(i in assignment))
        baseline.extend(float(assignment[j] == i) for j in range(customers))
    assert certify(m, baseline).feasible
    return m, m.objective(baseline)


def infeasible_supply():
    m = transportation()
    return m.with_row_bounds("supply_1", upper=5)


def unbounded_procurement():
    b = ModelBuilder("unbounded_procurement", sense="max")
    b.var("purchase", cost=-2)
    b.var("sales", cost=5)
    b.row("flow_balance", {"purchase": 1, "sales": -1}, lower=0, upper=0)
    return b.build()


def run_benchmarks(time_limit=30, *, history: ExperimentHistory | None = None):
    """Measure actual solver time, compare independent small-instance objectives."""
    facility, facility_ref = facility_location()
    lot, lot_ref = lot_sizing()
    cap, cap_ref = capacitated_facility()
    large, baseline = seeded_transportation()
    large_mip, mip_baseline = seeded_facility()
    cases = [(transportation(), 43.0, None), (facility, facility_ref, None), (cap, cap_ref, None), (lot, lot_ref, None),
             (large, None, baseline), (large_mip, None, mip_baseline)]
    records = []
    started = perf_counter()
    for model, expected, upper in cases:
        if history is None:
            result = solve(model, time_limit=time_limit).to_dict()
        else:
            run = history.run(model, config=SolverConfig(time_limit=time_limit))
            result = run["result"]
        objective = result["objective"]
        certificate = result["lp_certificate"]
        correct = (result["status"] == "optimal" and (result["feasibility"] or {}).get("feasible")
                   and (expected is None or abs(objective - expected) < 1e-6)
                   and (upper is None or objective <= upper + 1e-6))
        records.append({"name": model.name, "variables": model.shape[1], "rows": model.shape[0],
                        "nonzeros": model.A.nnz, "status": result["status"], "objective": objective,
                        "reference_objective": expected, "feasible_baseline_cost": upper,
                        "lp_certificate_verified": None if certificate is None else certificate["verified"],
                        "mip_best_bound": result["best_bound"] if model.is_mip else None,
                        "seconds": result["elapsed_seconds"], "passed": bool(correct)})
        if history is not None:
            records[-1]["run_id"] = run["run_id"]
            records[-1]["model_id"] = run["model_id"]
    bad = diagnose(infeasible_supply(), time_limit=time_limit)
    ray = diagnose(unbounded_procurement(), time_limit=time_limit)
    diagnostics_pass = (bad["solve"]["status"] == "infeasible"
                        and bad["conflict"]["deletion_minimal"]
                        and bad["row_repair"]["status"] == "optimal"
                        and abs(bad["row_repair"]["weighted_violation"] - 2) < 1e-6
                        and ray["unboundedness"]["status"] == "improving_ray")
    return {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "platform": platform.platform()},
            "cases": records, "infeasibility": bad, "unboundedness": ray,
            "diagnostics_passed": diagnostics_pass,
            "all_passed": diagnostics_pass and all(r["passed"] for r in records),
            "elapsed_seconds": perf_counter() - started}
