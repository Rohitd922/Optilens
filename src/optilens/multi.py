"""Budgeted selection of compatible MILP relaxations. No planning solver."""
from __future__ import annotations

from itertools import combinations
from math import comb, inf

from .history import model_id
from .planner import _optimal
from .transfer import _Witness, covered_edits, structural


def _family(model, edits, menu, blocked, envelope, run, tiers):
    """Generate operating models outside the menu, never a conflicting union."""
    if not model.is_mip:
        return []
    if envelope:
        if run is None or not _optimal(run, True):
            return []
        # A deletion retaining the exact optimum cannot improve the true
        # relaxation value. Test the full changed rows, not just row labels.
        witness = _Witness(model, run["result"]["x"])
        groups = set()
        for i in envelope:
            rest = tuple(j for j in envelope if i != j)
            alternatives = [rest]
            if tiers is not None:
                for level in tiers.weaker(i):
                    if all((min(level, j), max(level, j)) not in blocked for j in rest):
                        alternatives.append(tuple(sorted((*rest, level))))
            for ids in alternatives:
                if ids and ids not in menu and witness.reprice([edits[j] for j in ids]) is None:
                    groups.add(ids)
        return sorted(groups)

    # If the global union conflicts, grow a compatible union from each
    # distinct support in input order. Never buy a model already on the menu.
    supports = {structural(ids, edits) for ids in menu}
    universe = sorted(set().union(*supports))
    if tuple(universe) in menu:
        return []
    groups = set()
    for support in supports:
        if not support:
            continue
        group = set(support)
        for i in universe:
            if all((min(i, j), max(i, j)) not in blocked for j in group):
                group.add(i)
        ids = tuple(sorted(group))
        if ids not in menu:
            groups.add(ids)
    return sorted(groups)


def _live(rows, edits):
    """Focus on structural targets above the best attainable gain floor."""
    floor = max([0.0] + [r["net_gain"] if r["net_gain"] is not None else r["incumbent_gain"]
                         for r in rows])
    targets = {}
    for r in rows:
        if r["net_gain"] is not None:
            continue
        support = structural(r["indices"], edits)
        ceiling = r["upper_bound"] if r["upper_bound"] is not None else inf
        if support and ceiling > floor:
            targets[r["indices"]] = support
    return floor, targets


def _greedy(coverage, quota):
    """Maximum coverage heuristic on frozen target sets, with stable ties."""
    covered, order = set(), []
    for _ in range(min(quota, len(coverage))):
        key = min(coverage, key=lambda g: (-len(coverage[g] - covered), g))
        gain = len(coverage[key] - covered)
        if not gain:
            break
        order.append((key, gain))
        covered.update(coverage[key])
    return order


def _select_groups(coverage, quota):
    """Prove optimal coverage when cheap. Charge no optimizer calls."""
    useful = {g: targets for g, targets in coverage.items() if targets}
    q = min(quota, len(useful))
    if not q:
        return [], "empty"
    greedy = _greedy(useful, q)
    if sum(n for _, n in greedy) == len(set().union(*useful.values())):
        return greedy, "full_union"
    if comb(len(useful), q) > 4096:
        return greedy, "greedy"

    def score(batch):
        return len(set().union(*(useful[g] for g in batch)))

    # Monotonicity allows padding to q. Keep the greedy order on ties.
    best = max(combinations(sorted(useful), q), key=score)
    if score(best) > sum(n for _, n in greedy):
        greedy = _greedy({g: useful[g] for g in best}, q)
    return greedy, "enumerated"


def refine(history, base, model, edits, rows, blocked, envelope, run, quota,
           make_child, propagate, tiers=None):
    """Replay free evidence, select a batch, then stop early when possible."""
    menu = {r["indices"] for r in rows}
    family = _family(model, edits, menu, blocked, envelope, run, tiers)
    parent = base["run_id"]
    cached, available, trace = [], [], []
    for ids in family:
        old = history.matching_child(parent, model_id(make_child(ids)), base["config"])
        if old is not None and _optimal(old, True):
            propagate(ids, old)
            cached.append(dict(indices=ids, run_id=old["run_id"]))
        else:
            available.append(ids)

    floor, targets = _live(rows, edits)
    coverage = {}
    for ids in available:
        group = covered_edits(ids, edits, tiers)
        coverage[ids] = {t for t, support in targets.items() if support <= group}
    order, method = _select_groups(coverage, quota)
    spent = 0
    for ids, marginal in order:
        step = dict(indices=ids, marginal=marginal, covered=len(coverage[ids]),
                    run_id=None, status="skipped")
        trace.append(step)
        # The screening threshold remains the verified gain in _evaluate.
        # The floor here only controls spending on further relaxations.
        before, live = _live(rows, edits)
        if coverage[ids].isdisjoint(live):
            continue
        child = history.run(make_child(ids), parent_id=parent)
        spent += 1
        step.update(run_id=child["run_id"], status=child["status"], floor_before=before)
        if _optimal(child, True):
            propagate(ids, child)
        after, remaining = _live(rows, edits)
        step.update(floor_after=after, live_before=len(live), live_after=len(remaining))
    return spent, dict(quota=quota, method=method, cached=cached, family_size=len(family),
                       floor=floor, targets=len(targets), planned_coverage=sum(g for _, g in order),
                       steps=trace)
