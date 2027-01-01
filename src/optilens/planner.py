"""Single-edit planning and shared numerical bounds for compatible interventions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from math import inf, isfinite
from numbers import Real
from pathlib import Path

from .history import ExperimentHistory, model_id
from .model import LinearModel


@dataclass(frozen=True)
class Intervention:
    """An allowed edit. Value is the new endpoint or coefficient, cost is paid once."""
    kind: str
    name: str
    value: float
    cost: float = 0.0
    variable: str | None = None

    def __post_init__(self):
        for key in ("value", "cost"):
            x = getattr(self, key)
            if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
                raise ValueError(f"{key} must be a finite number")
            object.__setattr__(self, key, float(x))
        if self.cost < 0:
            raise ValueError("implementation cost must be nonnegative")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("specify a target name")
        if self.kind == "coefficient":
            if not isinstance(self.variable, str) or not self.variable:
                raise ValueError("coefficient edits require a variable")
        elif self.variable is not None:
            raise ValueError("variable is only used for coefficient edits")

    def apply(self, model: LinearModel) -> LinearModel:
        """Preserve feasibility of the baseline decision for every allowed edit."""
        if self.kind in ("row_lower", "row_upper", "var_lower", "var_upper"):
            row = self.kind.startswith("row")
            i = (model.row_names if row else model.var_names).index(self.name)
            if row and model.row_lower[i] == model.row_upper[i]:
                raise ValueError("equality rows cannot be relaxed by the planner")
            before = getattr(model, self.kind)[i]
            side = self.kind.split("_")[1]
            relaxed = self.value < before if side == "lower" else self.value > before
            if not relaxed:
                raise ValueError(f"{self.kind} must strictly relax a finite bound")
            change = model.with_row_bounds if row else model.with_var_bounds
            return change(self.name, **{side: self.value})

        if self.kind == "objective":
            j = model.var_names.index(self.name)
            if self.value == model.c[j]:
                raise ValueError("objective coefficient must change")
            costs = model.c.copy()
            costs[j] = self.value
            return model.with_objective(costs)

        if self.kind == "coefficient":
            i = model.row_names.index(self.name)
            j = model.var_names.index(self.variable)
            old = model.A[i, j]
            if model.var_lower[j] < 0 or not (
                (model.row_lower[i] == -inf and model.row_upper[i] < inf and self.value < old)
                or (model.row_upper[i] == inf and model.row_lower[i] > -inf and self.value > old)
            ):
                raise ValueError("coefficient edit must relax a one-sided row for a nonnegative variable")
            matrix = model.A.tolil()
            matrix[i, j] = self.value
            return replace(model, A=matrix.tocsr())
        raise ValueError(f"unknown intervention kind {self.kind!r}")


def _q(x):
    return Fraction(float(x))


def _box_min(r, lower, upper):
    """Minimum of r*x over a box coordinate. Never multiply zero by infinity."""
    if not r:
        return 0
    endpoint = lower if r > 0 else upper
    return r * _q(endpoint) if isfinite(endpoint) else -inf


class _DualBound:
    """Reuse sign-valid row prices, recomputing reduced costs against the actual box.

    Work in minimization orientation. Rational sums of the stored binary floats
    avoid rounding a small adverse residual on an unbounded column to zero.
    This is a bound on the encoded model, not a proof of solver optimality.
    """

    def __init__(self, model, certificate):
        d = model.direction
        self.model = model
        self.y = {}
        self.r = [d * _q(c) for c in model.c]
        self.lower = d * _q(model.offset)
        for i, name in enumerate(model.row_names):
            # Combining ranged-row prices and choosing the minimizing endpoint
            # is valid even when both sides have reported marginals.
            price = sum(d * _q(certificate[field].get(name, 0)) for field in
                        ("row_lower_marginals", "row_upper_marginals", "row_equality_marginals"))
            if (price > 0 and model.row_lower[i] == -inf) or (price < 0 and model.row_upper[i] == inf):
                price = 0
            self.y[name] = price
            if price:
                self.lower += _box_min(price, model.row_lower[i], model.row_upper[i])
                for k in range(model.A.indptr[i], model.A.indptr[i + 1]):
                    self.r[model.A.indices[k]] -= price * _q(model.A.data[k])
        self.terms = [_box_min(r, lo, hi) for r, lo, hi in
                      zip(self.r, model.var_lower, model.var_upper)]
        # Prices from another portfolio may be unbounded on the reference
        # model yet valid on the target. Defer those columns until repricing.
        self.unbounded = {j for j, term in enumerate(self.terms) if term == -inf}
        self.lower += sum(term for term in self.terms if term != -inf)

    def joint_lower_bound(self, edits):
        """Combine all residual changes BEFORE minimizing a shared variable term."""
        m = self.model
        bound = self.lower
        columns = {}
        for edit in edits:
            if edit.kind.startswith("row_"):
                i = m.row_names.index(edit.name)
                y = self.y[edit.name]
                price = max(y, 0) if edit.kind == "row_lower" else min(y, 0)
                bound += price * (_q(edit.value) - _q(getattr(m, edit.kind)[i]))
                continue

            j = m.var_names.index(edit.variable or edit.name)
            lo, hi, r = columns.get(j, (m.var_lower[j], m.var_upper[j], self.r[j]))
            if edit.kind == "var_lower":
                lo = edit.value
            elif edit.kind == "var_upper":
                hi = edit.value
            elif edit.kind == "objective":
                r += m.direction * (_q(edit.value) - _q(m.c[j]))
            else:
                i = m.row_names.index(edit.name)
                r -= self.y[edit.name] * (_q(edit.value) - _q(m.A[i, j]))
            columns[j] = lo, hi, r

        if not self.unbounded.issubset(columns):
            return -inf
        for j, (lo, hi, r) in columns.items():
            bound += _box_min(r, lo, hi)
            if j not in self.unbounded:
                bound -= self.terms[j]
        return bound


def _optimal(run, mip):
    result = run["result"]
    return (result["status"] == "optimal" and result["objective"] is not None
            and (result["feasibility"] or {}).get("feasible") is True
            and (mip or (result["lp_certificate"] or {}).get("verified") is True))


def _pricing(history, baseline_id, base, model, budget, needs_prices):
    auxiliary, pricing = 0, base
    if model.is_mip:
        relaxed = model.relaxed()
        pricing = history.matching_child(baseline_id, model_id(relaxed), base["config"])
        if pricing is None and needs_prices and budget >= 2:
            pricing = history.run(relaxed, parent_id=baseline_id)
            auxiliary = 1
    dual = None
    if pricing is not None and _optimal(pricing, False):
        dual = _DualBound(model, pricing["result"]["lp_certificate"])

    return auxiliary, pricing, dual


def _score_set(model, base, selected, fee, dual):
    """Bound net gain by repricing the incumbent and the joint dual residual."""
    d, z = model.direction, _q(base["objective"])
    floor, ceiling, source = 0, inf, None
    if dual is not None:
        ceiling = d * z - dual.joint_lower_bound(selected)
        if ceiling != inf:
            source = "lp_dual"
    box = 0
    for e in selected:
        if e.kind == "objective":
            j = model.var_names.index(e.name)
            delta = d * (_q(e.value) - _q(model.c[j]))
            floor -= delta * _q(base["result"]["x"][j])
            box -= _box_min(delta, model.var_lower[j], model.var_upper[j])
    # The MILP bound transfers only if the feasible set is unchanged.
    bound = base["result"]["best_bound"]
    if model.is_mip and bound is not None and all(e.kind == "objective" for e in selected):
        cap = max(0, d * (z - _q(bound))) + box
        if cap < ceiling:
            ceiling, source = cap, "objective_box"
    if ceiling == inf or ceiling < floor - _q(base["config"]["tol"]):
        return float(floor - _q(fee)), None, None
    return float(floor - _q(fee)), float(max(floor, ceiling) - _q(fee)), source


def _record_outcome(row, run, base, model, *, reused):
    row.update(run_id=run["run_id"], status=run["status"])
    if not _optimal(run, model.is_mip):
        row["state"] = "unresolved"
        return
    gross = model.direction * (base["objective"] - run["objective"])
    gain = gross - (row["cost"] if "cost" in row else row["edit"]["cost"])
    tol = base["config"]["tol"]
    if (gain < row["incumbent_gain"] - tol or
            (row["upper_bound"] is not None and gain > row["upper_bound"] + tol)):
        raise ValueError(f"run {run['run_id']} contradicts the numerical gain bounds")
    row.update(state="reused" if reused else "evaluated", net_gain=gain,
               objective=run["objective"], gross_gain=gross)


def _evaluate(history, base, model, rows, best, calls, budget, make_child, *, tolerance=0, on_success=None):
    """Spend the remaining calls in order and retain all unresolved bounds."""
    for row in rows:
        if row["state"] == "reused":
            continue
        if row["upper_bound"] is not None and row["upper_bound"] <= best + tolerance:
            row["state"] = "screened"
        elif calls < budget:
            child = make_child(row)
            run = history.run(child, parent_id=base["run_id"])
            calls += 1
            _record_outcome(row, run, base, model, reused=False)
            if row["state"] == "evaluated":
                best = max(best, row["net_gain"])
                if on_success is not None:
                    on_success(row["indices"], run)

    winner = next((r for r in rows if best > 0 and r["net_gain"] == best), None)
    pending = [r["upper_bound"] for r in rows if r["net_gain"] is None]
    regret = None if None in pending else max([best] + pending) - best
    return calls, best, winner, regret


def _rank(rows, best, tol):
    """Confirm the strongest available incumbent improvement, then explore."""
    def optimistic(row):
        upper = row["upper_bound"]
        return (-(inf if upper is None else upper), row["index"])

    rows.sort(key=optimistic)
    first = max((r for r in rows if r["state"] != "reused"),
                key=lambda r: r["incumbent_gain"], default=None)
    if first is not None and first["incumbent_gain"] > best + tol:
        rows.remove(first)
        first["priority"] = "incumbent_improvement"
        rows.insert(0, first)


def plan_experiments(history: ExperimentHistory, baseline_id: int, candidates, *, budget: int):
    """Select at most one supplied action, counting every new solve after the baseline.

    Reuse optimal children only from this baseline and configuration. Preserve
    all evidence, including unresolved solves, and never chain interventions.
    """
    return _plan(history, baseline_id, list(candidates), budget, previous=None)


def resume_plan(history: ExperimentHistory, plan_id: int, *, budget: int):
    """Reconsider a saved pool with additional calls and all compatible evidence."""
    prior = history.get_plan(plan_id)
    if prior.get("kind") == "portfolio":
        from .portfolio import _resume_portfolio
        return _resume_portfolio(history, prior, budget)
    rows = sorted(prior["candidates"], key=lambda row: row["index"])
    edits = [Intervention(**row["edit"]) for row in rows]
    return _plan(history, prior["baseline_id"], edits, budget, previous=prior["plan_id"])


def _plan(history, baseline_id, edits, budget, previous):
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    base = history.get(baseline_id)
    model = history.model(baseline_id)
    if not _optimal(base, model.is_mip):
        raise ValueError("planning requires an optimal baseline with verification evidence")
    tol = base["config"]["tol"]
    if not edits:
        raise ValueError("provide at least one intervention")

    # Validate the entire pool before writing or solving. Costs are external
    # to the optimization and must never cause duplicate solves.
    seen, cached = set(), {}
    for i, edit in enumerate(edits):
        if not isinstance(edit, Intervention):
            raise TypeError("each candidate must be an Intervention")
        identity = model_id(edit.apply(model))
        if identity in seen:
            raise ValueError(f"duplicate mathematical intervention at index {i}")
        seen.add(identity)
        old = history.matching_child(baseline_id, identity, base["config"])
        if old is not None and _optimal(old, model.is_mip):
            cached[i] = old

    needs_prices = any(e.kind != "objective" and i not in cached for i, e in enumerate(edits))
    auxiliary, pricing, dual = _pricing(history, baseline_id, base, model, budget, needs_prices)

    rows = []
    for i, edit in enumerate(edits):
        floor, ceiling, source = _score_set(model, base, [edit], edit.cost, dual)
        row = {"index": i, "edit": asdict(edit), "incumbent_gain": floor,
               "upper_bound": ceiling, "bound_source": source, "net_gain": None,
               "priority": "upper_bound" if ceiling is not None else "unknown_bound",
               "state": "deferred", "run_id": None, "status": None}
        if i in cached:
            _record_outcome(row, cached[i], base, model, reused=True)
        rows.append(row)

    best = max([0.0] + [r["net_gain"] for r in rows if r["state"] == "reused"])
    _rank(rows, best, tol)
    calls, best, winner, regret = _evaluate(
        history, base, model, rows, best, auxiliary, budget,
        lambda row: edits[row["index"]].apply(model), tolerance=tol)
    return history._save_plan({
        "method": "incumbent_then_upper_bound_v1", "planner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_id": base["run_id"], "previous_plan_id": previous,
        "baseline_objective": base["objective"], "sense": model.sense, "tolerance": tol,
        "budget": budget, "calls": calls, "auxiliary_calls": auxiliary,
        "pricing_run_id": pricing["run_id"] if pricing is not None else None,
        "candidates": rows, "best_net_gain": best, "regret_bound": regret,
        "best_edit": winner["edit"] if winner else None,
        "best_index": winner["index"] if winner else None,
        "best_run_id": winner["run_id"] if winner else None,
    })
