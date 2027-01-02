"""Finite, budgeted search over compatible interventions on a saved optimum."""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from math import inf, isfinite
from numbers import Real
from pathlib import Path

from .history import ExperimentHistory, model_id
from .multi import refine
from .planner import Intervention, _evaluate, _optimal, _pricing, _record_outcome, _score_set
from .transfer import Tiers, envelope_indices, transfer


def _conflicts(model, edits, conflicts):
    """Validate before spending calls. A cell can receive only one assignment."""
    blocked = set()
    for pair in conflicts:
        a, b = pair
        if (any(type(i) is not int or not 0 <= i < len(edits) for i in (a, b))
                or a == b):
            raise ValueError("conflicts require two distinct valid zero-based indices")
        blocked.add(tuple(sorted((a, b))))
    seen, targets, negative, coefficients = set(), {}, {}, {}
    for i, e in enumerate(edits):
        if not isinstance(e, Intervention):
            raise TypeError("each candidate must be an Intervention")
        e.apply(model)
        cell = (e.kind, e.name, e.variable)
        if (cell, e.value) in seen:
            raise ValueError(f"duplicate mathematical intervention at index {i}")
        seen.add((cell, e.value))
        for j in targets.setdefault(cell, []):
            blocked.add((j, i))
        targets[cell].append(i)
        if e.kind == "var_lower" and e.value < 0:
            negative.setdefault(e.name, []).append(i)
        if e.kind == "coefficient":
            coefficients.setdefault(e.variable, []).append(i)
    # Coefficient relaxation assumes a nonnegative column in every ordering.
    for name, indices in negative.items():
        for i in indices:
            for j in coefficients.get(name, ()):
                blocked.add(tuple(sorted((i, j))))
    return blocked


def _portfolios(edits, cap, size, blocked):
    # Compare decimal fee inputs exactly, including 0.1 + 0.2 against 0.3.
    fees = [Fraction(str(e.cost)) for e in edits]
    limit = Fraction(str(cap))
    stack = [((), limit)]
    while stack:
        ids, remaining = stack.pop()
        if ids:
            yield ids, float(limit - remaining)
        if len(ids) < size:
            for j in range(len(edits) - 1, ids[-1] if ids else -1, -1):
                if fees[j] <= remaining and not any((i, j) in blocked for i in ids):
                    stack.append((ids + (j,), remaining - fees[j]))


def _apply(model, edits, ids):
    for i in ids:
        model = edits[i].apply(model)
    return model


def _select(rows, best, calls):
    """Minimax regret for independent intervals and verified-only selection.

    Compare the largest K ceilings with the largest floor plus K-1 ceilings.
    A skipped call can be spent on the next row. Keep reused rows out of K.
    """
    def upper(r):
        return inf if r["upper_bound"] is None else r["upper_bound"]

    def key(r):
        return (-upper(r), -r["incumbent_gain"], len(r["indices"]), r["indices"])

    rows.sort(key=key)
    pending = [r for r in rows if r["state"] != "reused"]
    k = min(calls, len(pending))

    def worst(order):
        if k == len(order):
            return 0.0
        floor = max([best] + [r["incumbent_gain"] for r in order[:k]])
        return max(0.0, upper(order[k]) - floor)

    risk = worst(pending)
    if k:
        anchor = max(pending, key=lambda r: r["incumbent_gain"])
        if anchor["incumbent_gain"] > best:
            anchored = [anchor] + [r for r in pending if r is not anchor]
            anchored_risk = worst(anchored)
            if anchored_risk <= risk:
                pending, risk = anchored, anchored_risk
    for i, row in enumerate(pending):
        row["planned"] = i < k
    rows[:] = pending + [r for r in rows if r["state"] == "reused"]
    return None if risk == inf else risk


def plan_portfolio(history: ExperimentHistory, baseline_id: int, candidates, *,
                   implementation_budget: float, budget: int, max_size: int = 2,
                   conflicts=(), strategy="interval", max_auxiliary=None):
    """Maximize net gain with a fee cap and a separate cap on new solver calls.

    Enumerates every affordable compatible subset up to max_size. Pass pairs
    of zero-based input indices in conflicts for additional business exclusions.
    Use strategy="transfer" for adaptive bounds and a shared MIP relaxation,
    or "reuse" for cross-portfolio evidence with the original pricing policy.
    "multi" adds a maximum-coverage batch of partial relaxations.
    "tiered" also transfers bounds across ordered levels of one cell.
    Both accept max_auxiliary to cap new auxiliary calls per invocation.
    """
    return _plan(history, baseline_id, list(candidates), implementation_budget,
                 budget, max_size, conflicts, previous=None, strategy=strategy,
                 max_auxiliary=max_auxiliary)


def _resume_portfolio(history, prior, budget):
    edits = [Intervention(**e) for e in prior["interventions"]]
    return _plan(history, prior["baseline_id"], edits, prior["implementation_budget"],
                 budget, prior["max_size"], prior["conflicts"], prior["plan_id"],
                 prior.get("strategy", "interval"), prior.get("max_auxiliary"))


def _evidence(history, baseline_id, base, model, budget, pools, cached, edits, blocked, strategy, tiers):
    """Buy at most one auxiliary solve, retaining compatible cached evidence."""
    needs_prices = any(ids not in cached and any(edits[i].kind != "objective" for i in ids)
                       for ids, _ in pools)
    envelope, envelope_run, spent = (), None, 0
    if strategy in ("transfer", "multi", "tiered") and model.is_mip:
        envelope = envelope_indices(pools, edits, blocked, tiers)
        if envelope:
            child = _apply(model, edits, envelope)
            envelope_run = history.matching_child(baseline_id, model_id(child), base["config"])
            if needs_prices and envelope_run is None and budget >= 2:
                envelope_run = history.run(child, parent_id=baseline_id)
                spent = 1
            needs_prices = False
        elif not needs_prices and not cached and len(pools) > 1:
            # Buy LP prices only when the objective boxes leave room above
            # the strongest attainable floor. Reserve one call for verification.
            scores = [_score_set(model, base, [edits[i] for i in ids], fee, None)
                      for ids, fee in pools]
            floor = max([0.0] + [lo for lo, _, _ in scores])
            needs_prices = any(hi is None or hi > floor for _, hi, _ in scores)
    auxiliary, pricing, dual = _pricing(history, baseline_id, base, model, budget - spent, needs_prices)
    return auxiliary + spent, pricing, dual, envelope, envelope_run


def _plan(history, baseline_id, edits, cap, budget, size, conflicts, previous, strategy,
          max_auxiliary):
    if strategy not in ("interval", "reuse", "transfer", "multi", "tiered"):
        raise ValueError("strategy must be interval, reuse, transfer, multi or tiered")
    if max_auxiliary is not None and (
            strategy not in ("multi", "tiered") or type(max_auxiliary) is not int or max_auxiliary < 0):
        raise ValueError("max_auxiliary requires multi or tiered and a nonnegative integer")
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if type(size) is not int or size < 0:
        raise ValueError("max_size must be a nonnegative integer")
    if isinstance(cap, bool) or not isinstance(cap, Real) or not isfinite(cap) or cap < 0:
        raise ValueError("implementation_budget must be a finite nonnegative number")
    cap = float(cap)
    base, model = history.get(baseline_id), history.model(baseline_id)
    if not _optimal(base, model.is_mip):
        raise ValueError("planning requires an optimal baseline with verification evidence")
    tol = base["config"]["tol"]
    blocked = _conflicts(model, edits, conflicts)
    pools = list(_portfolios(edits, cap, size, blocked))
    cached = {}
    if any(r["parent_id"] == baseline_id and r["status"] == "optimal" for r in history.list_runs()):
        for ids, _ in pools:
            identity = model_id(_apply(model, edits, ids))
            run = history.matching_child(baseline_id, identity, base["config"])
            if run is not None and _optimal(run, model.is_mip):
                cached[ids] = run

    limit = max(0, budget - 1)
    if max_auxiliary is not None:
        limit = min(limit, max_auxiliary)
    tiers = Tiers(model, pools, edits) if strategy == "tiered" and model.is_mip else None
    auxiliary, pricing, dual, envelope, envelope_run = _evidence(
        history, baseline_id, base, model, budget if limit else 0, pools, cached,
        edits, blocked, strategy, tiers)

    rows = []
    for ids, fee in pools:
        selected = [edits[i] for i in ids]
        floor, upper, source = _score_set(model, base, selected, fee, dual)
        row = dict(indices=ids, cost=fee, incumbent_gain=floor, upper_bound=upper,
                   bound_source=source, planned=False, state="deferred", run_id=None, status=None, net_gain=None)
        if strategy != "interval":
            row["floor_run_id"] = baseline_id
            row["upper_run_id"] = (pricing["run_id"] if source == "lp_dual" else
                                   baseline_id if source == "objective_box" else None)
        if ids in cached:
            _record_outcome(row, cached[ids], base, model, reused=True)
        rows.append(row)

    extra = {}
    on_success = None
    if strategy != "interval":
        def on_success(ids, run):
            transfer(model, base, edits, rows, ids, run, tiers)

        if envelope_run is not None and _optimal(envelope_run, True):
            on_success(envelope, envelope_run)
        for ids, run in cached.items():
            on_success(ids, run)
        if tiers is not None:
            extra["structural_tiers"] = tiers.chains
        if strategy in ("multi", "tiered"):
            spent, batch = refine(history, base, model, edits, rows, blocked, envelope,
                                  envelope_run, limit - auxiliary,
                                  lambda ids: _apply(model, edits, ids), on_success, tiers)
            auxiliary += spent
            extra.update(max_auxiliary=max_auxiliary, relaxation_batch=batch)
        for row in rows:
            row["initial_floor"] = row["incumbent_gain"]
            row["initial_upper"] = row["upper_bound"]

    best = max([0.0] + [r["net_gain"] for r in rows if r["state"] == "reused"])
    risk = _select(rows, best, budget - auxiliary)
    calls, best, winner, regret = _evaluate(
        history, base, model, rows, best, auxiliary, budget,
        lambda row: _apply(model, edits, row["indices"]), on_success=on_success)
    return history._save_plan({
        **extra,
        "kind": "portfolio", "method": f"{strategy}_minimax_v1", "strategy": strategy,
        "envelope_run_id": envelope_run["run_id"] if envelope_run else None,
        "envelope_indices": envelope if envelope_run else [],
        "source_sha256": {n: sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                          for n in ("planner.py", "portfolio.py", "transfer.py", "multi.py")},
        "baseline_id": base["run_id"], "previous_plan_id": previous,
        "baseline_objective": base["objective"], "sense": model.sense, "tolerance": tol,
        "budget": budget, "calls": calls, "auxiliary_calls": auxiliary,
        "pricing_run_id": pricing["run_id"] if pricing is not None else None,
        "implementation_budget": cap, "max_size": size, "conflicts": sorted(blocked),
        "interventions": [asdict(e) for e in edits], "candidates": rows,
        "interval_minimax_regret": risk,
        "best_net_gain": best, "regret_bound": regret,
        "best_indices": winner["indices"] if winner else [],
        "best_cost": winner["cost"] if winner else 0.0,
        "best_objective": winner["objective"] if winner else base["objective"],
        "best_run_id": winner["run_id"] if winner else None,
    })
