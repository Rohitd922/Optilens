"""Deterministic optimization diagnosis. No language model or network needed."""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from time import monotonic
import numpy as np
from scipy.sparse import coo_matrix, hstack
from .model import LinearModel
from .solver import solve, certify, SolveResult


def structure(model):
    """Report objective/constraint scaling and empty rows/columns; no guessed semantics."""
    A = model.A
    nonzero = np.abs(A.data)
    empty_rows = np.flatnonzero(A.getnnz(axis=1) == 0)
    empty_cols = np.flatnonzero(A.getnnz(axis=0) == 0)
    return {"variables": model.shape[1], "rows": model.shape[0], "nonzeros": A.nnz,
            "domains": {d: model.domains.count(d) for d in ("C", "I", "B")},
            "coefficient_range": [float(nonzero.min()), float(nonzero.max())] if nonzero.size else None,
            "empty_rows": [model.row_names[i] for i in empty_rows],
            "contradictory_empty_rows": [model.row_names[i] for i in empty_rows
                                           if model.row_lower[i] > 0 or model.row_upper[i] < 0],
            "unconstrained_columns": [model.var_names[j] for j in empty_cols]}


def activities(model, result: SolveResult, tol=1e-6):
    """Compute constraint activities and binding sides from a verified incumbent."""
    if result.x is None:
        return []
    x = np.asarray(result.x)
    if not certify(model, x, tol).feasible:
        raise ValueError("result is not feasible for this model")
    rows = []
    for i, value in enumerate(model.A @ x):
        lo, hi = model.row_lower[i], model.row_upper[i]
        lower_slack = float(value - lo) if np.isfinite(lo) else None
        upper_slack = float(hi - value) if np.isfinite(hi) else None
        binding = [side for side, s in (("lower", lower_slack), ("upper", upper_slack))
                   if s is not None and abs(s) <= tol]
        rows.append({"name": model.row_names[i], "activity": float(value),
                     "lower_slack": lower_slack, "upper_slack": upper_slack, "binding_sides": binding})
    return rows


@dataclass
class Conflict:
    status: str
    items: list[dict]
    solve_calls: int
    deletion_minimal: bool
    unresolved_tests: int
    note: str


def _conflict_items(model):
    for i, (lo, hi) in enumerate(zip(model.row_lower, model.row_upper)):
        if np.isfinite(lo) or np.isfinite(hi):
            yield ("row", i)
    for j, (lo, hi, domain) in enumerate(zip(model.var_lower, model.var_upper, model.domains)):
        # Binary domain [0,1] is intrinsic; tighter explicit bounds may be dropped.
        if np.isfinite(lo) and (domain != "B" or lo > 0):
            yield ("lower_bound", j)
        if np.isfinite(hi) and (domain != "B" or hi < 1):
            yield ("upper_bound", j)


def _describe(model, item):
    kind, i = item
    return {"kind": kind, "name": model.row_names[i] if kind == "row" else model.var_names[i]}


def _remove(model, item):
    kind, i = item
    if kind == "row":
        return model.with_row_bounds(model.row_names[i], lower=-np.inf, upper=np.inf)
    if kind == "lower_bound":
        return model.with_var_bounds(model.var_names[i], lower=0 if model.domains[i] == "B" else -np.inf)
    return model.with_var_bounds(model.var_names[i], upper=1 if model.domains[i] == "B" else np.inf)


def find_conflict(model, *, max_calls=100, time_limit=30.0):
    """Deletion-filter conflict over whole rows and explicit variable bounds.

    A returned infeasible subset is solver-supported; deletion-minimal is true
    only when all retained items were proven necessary by successful feasibility
    checks. Integrality/binary domains are fixed background conditions.
    This is not a minimum-cardinality conflict and not an exact proof certificate.
    """
    if max_calls < 1 or not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("positive solve-call and time budgets required")
    deadline = monotonic() + time_limit
    calls = 0
    def probe(m):
        nonlocal calls
        remaining = deadline - monotonic()
        if calls >= max_calls or remaining <= 0:
            return None
        calls += 1
        return solve(m, time_limit=remaining)
    current = model.with_objective(np.zeros(model.shape[1]), sense="min", offset=0)
    initial = probe(current)
    if initial is None or initial.status != "infeasible":
        status = "feasible" if initial is not None and initial.x is not None else "unknown"
        return Conflict(status, [], calls, False, 0, "No infeasibility established by feasibility solve.")
    items = list(_conflict_items(model))
    retained, unresolved = [], 0
    for item in items:
        trial = _remove(current, item)
        r = probe(trial)
        if r is not None and r.status == "infeasible":
            current = trial
        else:
            retained.append(item)
            if r is None or r.x is None:
                unresolved += 1
    return Conflict("infeasible", [_describe(model, item) for item in retained], calls,
                    unresolved == 0, unresolved,
                    "Whole-row and explicit-bound deletion filter; domains held fixed. "
                    "Not necessarily minimum-cardinality.")


def feasibility_relaxation(model, *, row_weights=None, time_limit=None):
    """Find minimum weighted L1 row violation; hard variable bounds/domains stay fixed.

    row_weights maps relaxable row names to positive costs per unit of violation.
    If None, all rows may be relaxed at unit cost. The original model is unchanged.
    """
    if row_weights is None:
        row_weights = dict.fromkeys(model.row_names, 1.0)
    if set(row_weights) - set(model.row_names):
        raise ValueError("unknown row in weights")
    if any(not np.isfinite(w) or w <= 0 for w in row_weights.values()):
        raise ValueError("all relaxation weights must be positive and finite")
    m, n = model.shape
    sides, used = [], set(model.var_names)
    for i, name in enumerate(model.row_names):
        if name not in row_weights:
            continue
        for side, sign, bound in (("lower", 1, model.row_lower[i]), ("upper", -1, model.row_upper[i])):
            if np.isfinite(bound):
                slack_name = f"__repair_{i}_{side}"
                while slack_name in used:
                    slack_name += "_"
                used.add(slack_name)
                sides.append((i, side, sign, float(row_weights[name]), slack_name))
    k = len(sides)
    slack_matrix = coo_matrix(([s[2] for s in sides],
                              ([s[0] for s in sides], list(range(k)))), shape=(m, k))
    augmented = LinearModel(model.name + "_repair", hstack([model.A, slack_matrix], format="csr"),
                            np.r_[np.zeros(n), [s[3] for s in sides]],
                            model.row_lower, model.row_upper, np.r_[model.var_lower, np.zeros(k)],
                            np.r_[model.var_upper, np.full(k, np.inf)],
                            model.var_names + tuple(s[4] for s in sides), model.row_names,
                            model.domains + ("C",) * k)
    r = solve(augmented, time_limit=time_limit)
    changes = []
    original_check = None
    if r.x is not None:
        for (i, side, sign, weight, _), value in zip(sides, r.x[n:]):
            if value > 1e-6:
                old = model.row_lower[i] if side == "lower" else model.row_upper[i]
                changes.append({"row": model.row_names[i], "side": side, "violation": value,
                                "old_bound": float(old), "proposed_bound": float(old - sign * value),
                                "weight": weight})
        original_check = asdict(certify(model, r.x[:n], 1e-6))
    return {"status": r.status, "weighted_violation": r.objective, "changes": changes,
            "original_candidate": None if r.x is None else dict(zip(model.var_names, r.x[:n])),
            "original_feasibility": original_check,
            "note": "Only selected row sides may be relaxed; variable bounds/domains remain hard. "
                    "Objective is weighted violation, not original operating cost."}


def recession_direction(model, *, time_limit=None, tol=1e-6):
    """For continuous LPs, find a feasible base and a normalized improving ray."""
    if model.is_mip:
        return {"status": "unsupported", "note": "LP ray verification is not a MILP certificate."}
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive and finite")
    deadline = None if time_limit is None else monotonic() + time_limit
    base = solve(model.with_objective(np.zeros(model.shape[1]), sense="min", offset=0),
                 time_limit=time_limit, tol=tol)
    if base.x is None:
        return {"status": "unknown", "note": "No verified feasible base point."}
    remaining = None if deadline is None else deadline - monotonic()
    if remaining is not None and remaining <= 0:
        return {"status": "unknown", "note": "Time budget exhausted before ray solve."}
    # An improving direction must satisfy homogeneous versions of finite bounds.
    lo = np.where(np.isfinite(model.row_lower), 0.0, -np.inf)
    hi = np.where(np.isfinite(model.row_upper), 0.0, np.inf)
    vl = np.where(np.isfinite(model.var_lower), 0.0, -1.0)
    vu = np.where(np.isfinite(model.var_upper), 0.0, 1.0)
    ray_model = replace(model, row_lower=lo, row_upper=hi, var_lower=vl, var_upper=vu, offset=0)
    r = solve(ray_model, time_limit=remaining, tol=tol)
    if r.x is not None and model.direction * r.objective < -tol:
        return {"status": "improving_ray", "base": dict(zip(model.var_names, base.x)),
                "direction": dict(zip(model.var_names, r.x)), "objective_slope": r.objective,
                "direction_feasibility": asdict(r.feasibility)}
    return {"status": "not_found" if r.status == "optimal" else "unknown",
            "note": "No improving ray verified at the requested numerical tolerance."}


def compare_row_change(model, row, *, lower=None, upper=None, time_limit=None):
    """Exact reoptimization, not extrapolation of the local LP marginal."""
    if lower is None and upper is None:
        raise ValueError("specify a lower and/or upper row bound")
    base = solve(model, time_limit=time_limit)
    alternative = solve(model.with_row_bounds(row, lower=lower, upper=upper), time_limit=time_limit)
    delta = None if base.status != "optimal" or alternative.status != "optimal" else alternative.objective - base.objective
    return {"row": row, "baseline": base.to_dict(), "alternative": alternative.to_dict(),
            "optimal_objective_change": delta}


def diagnose(model, *, time_limit=30, max_conflict_calls=100):
    """Run bounded solver-backed diagnostics. Each stage has its own time budget."""
    r = solve(model, time_limit=time_limit)
    # HiGHS can return an ambiguous infeasible-or-unbounded presolve result.
    if r.status == "unknown":
        r = solve(model, time_limit=time_limit, presolve=False)
    out = {"structure": structure(model), "solve": r.to_dict()}
    if r.x is not None:
        out["row_activities"] = activities(model, r)
        if model.is_mip:
            lp = solve(model.relaxed(), time_limit=time_limit)
            out["lp_relaxation"] = lp.to_dict()
            if lp.status == "optimal" and r.status == "optimal":
                out["absolute_integrality_gap"] = model.direction * (r.objective - lp.objective)
    elif r.status == "infeasible":
        out["conflict"] = asdict(find_conflict(model, max_calls=max_conflict_calls, time_limit=time_limit))
        out["row_repair"] = feasibility_relaxation(model, time_limit=time_limit)
    elif r.status == "unbounded":
        out["unboundedness"] = recession_direction(model, time_limit=time_limit)
    return out
