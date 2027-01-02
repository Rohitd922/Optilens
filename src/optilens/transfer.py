"""Transfer evidence among portfolios of a single baseline, without solving."""
from __future__ import annotations

from math import inf

from .planner import _DualBound, _box_min, _q


def structural(ids, edits):
    return frozenset(i for i in ids if edits[i].kind != "objective")


class Tiers:
    """Order admissible structural assignments to each cell, weakest first.

    Construct after _conflicts validates each edit against the baseline.
    A coefficient on an upper-bounded row relaxes downwards, and one on
    a lower-bounded row relaxes upwards. Compare endpoints without subtracting.
    """

    def __init__(self, model, pools, edits):
        cells = {}
        for i in sorted({i for ids, _ in pools for i in structural(ids, edits)}):
            e = edits[i]
            cells.setdefault((e.kind, e.name, e.variable), []).append(i)
        self.chains = []
        self.position = {}
        for (kind, name, _), chain in cells.items():
            decreasing = kind.endswith("_lower")
            if kind == "coefficient":
                decreasing = model.row_lower[model.row_names.index(name)] == -inf
            chain.sort(key=lambda i: edits[i].value, reverse=decreasing)
            self.chains.append(chain)
            for rank, i in enumerate(chain):
                self.position[i] = chain, rank

    def weaker(self, i):
        chain, rank = self.position[i]
        return chain[:rank]


def covered_edits(ids, edits, tiers):
    """Return implied structural edits for containment only, never for application."""
    support = structural(ids, edits)
    if tiers is None:
        return support
    return support.union(*(tiers.weaker(i) for i in support))


def envelope_indices(pools, edits, blocked, tiers=None):
    """Use only jointly compatible structural edits. Never buy a duplicate query."""
    menu = {ids for ids, _ in pools}
    if tiers is None:
        union = tuple(sorted({i for ids in menu for i in structural(ids, edits)}))
    else:
        union = tuple(sorted(chain[-1] for chain in tiers.chains))
    if union in menu or any(a in union and b in union for a, b in blocked):
        return ()
    return union


def _objective(model, edits, ids):
    return {model.var_names.index(edits[i].name): _q(edits[i].value)
            for i in ids if edits[i].kind == "objective"}


def _correction(model, source, target, selected):
    """Minimize the joint objective difference on the TARGET box."""
    lower = {model.var_names.index(e.name): e.value for e in selected if e.kind == "var_lower"}
    upper = {model.var_names.index(e.name): e.value for e in selected if e.kind == "var_upper"}
    total = 0
    for j in source.keys() | target.keys():
        c = _q(model.c[j])
        delta = model.direction * (target.get(j, c) - source.get(j, c))
        total += _box_min(delta, lower.get(j, model.var_lower[j]), upper.get(j, model.var_upper[j]))
    return total


class _Witness:
    """Check a rounded integer / unchanged continuous vector against each target.

    Compute the baseline activities exactly once per source. Only edited rows
    and endpoints can repair a baseline violation or introduce a new one.
    """

    def __init__(self, model, values):
        self.model = model
        self.x = x = [_q(v) if kind == "C" else round(v)
                      for kind, v in zip(model.domains, values)]
        self.value = _q(model.offset) + sum(_q(c) * v for c, v in zip(model.c, x) if v)
        self.activity = []
        self.bad = set()
        for j, v in enumerate(x):
            if v < float(model.var_lower[j]):
                self.bad.add(("var_lower", model.var_names[j]))
            if v > float(model.var_upper[j]):
                self.bad.add(("var_upper", model.var_names[j]))
        for i, name in enumerate(model.row_names):
            a = sum(_q(model.A.data[k]) * x[model.A.indices[k]]
                    for k in range(model.A.indptr[i], model.A.indptr[i + 1]))
            self.activity.append(a)
            if not float(model.row_lower[i]) <= a <= float(model.row_upper[i]):
                self.bad.add(("row", name))

    def reprice(self, selected):
        m, x = self.model, self.x
        value, bad, rows = self.value, self.bad.copy(), {}
        for e in selected:
            if e.kind == "objective":
                j = m.var_names.index(e.name)
                value += (_q(e.value) - _q(m.c[j])) * x[j]
            elif e.kind.startswith("var_"):
                v = x[m.var_names.index(e.name)]
                if (v < e.value if e.kind == "var_lower" else v > e.value):
                    return None
                bad.discard((e.kind, e.name))
            else:
                i = m.row_names.index(e.name)
                r = rows.setdefault(i, [float(m.row_lower[i]), self.activity[i], float(m.row_upper[i])])
                if e.kind == "coefficient":
                    j = m.var_names.index(e.variable)
                    r[1] += (_q(e.value) - _q(m.A[i, j])) * x[j]
                else:
                    r[0 if e.kind == "row_lower" else 2] = e.value
        for i, (lo, a, hi) in rows.items():
            if not lo <= a <= hi:
                return None
            bad.discard(("row", m.row_names[i]))
        return None if bad else value


def transfer(model, base, edits, rows, ids, run, tiers=None):
    """Intersect unresolved intervals with one verified source's evidence."""
    targets = [r for r in rows if r["net_gain"] is None]
    if not targets:
        return
    d, z = model.direction, _q(base["objective"])
    result, rid = run["result"], run["run_id"]
    witness = _Witness(model, result["x"])
    dual = None if model.is_mip else _DualBound(model, result["lp_certificate"])
    source = _objective(model, edits, ids)
    structure = covered_edits(ids, edits, tiers)
    for row in targets:
        target = row["indices"]
        selected = [edits[i] for i in target]
        fee = _q(row["cost"])
        value = witness.reprice(selected)
        if value is not None:
            floor = float(d * (z - value) - fee)
            if floor > row["incumbent_gain"]:
                row.update(incumbent_gain=floor, floor_run_id=rid)

        bound = -inf
        if dual is not None:
            bound = dual.joint_lower_bound(selected)
        elif result["best_bound"] is not None and structural(target, edits) <= structure:
            # A source incumbent alone is never a MIP lower bound.
            bound = min(d * _q(result["best_bound"]), d * _q(run["objective"]))
            bound += _correction(model, source, _objective(model, edits, target), selected)
        upper = row["upper_bound"]
        if bound != -inf:
            cap = float(d * z - bound - fee)
            if upper is None or cap < upper:
                upper = cap
                row.update(bound_source="child_dual" if dual else "mip_containment",
                           upper_run_id=rid)
        if upper is not None:
            if upper < row["incumbent_gain"] - base["config"]["tol"]:
                raise ValueError(f"run {rid} contradicts the transferred gain bounds")
            row["upper_bound"] = max(upper, row["incumbent_gain"])
