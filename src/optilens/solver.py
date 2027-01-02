"""HiGHS adapter and independently evaluated numerical certificates."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from time import perf_counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import vstack
from .model import LinearModel


def _max(a):
    return float(np.max(a, initial=0))


def _endpoint_violation(value, lo, hi):
    return np.maximum(np.maximum(lo - value, value - hi), 0)


@dataclass
class Feasibility:
    feasible: bool
    objective: float | None
    max_row_violation: float
    max_bound_violation: float
    max_integrality_violation: float
    violated_rows: dict[str, float]
    violated_variables: dict[str, float]
    fractional_variables: dict[str, float]


def certify(model: LinearModel, x, tol=1e-7) -> Feasibility:
    """Check the original mathematical model, not the solver's transformed model."""
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    x = np.asarray(x, dtype=float)
    if x.shape != (model.shape[1],) or not np.isfinite(x).all():
        raise ValueError("candidate must be a finite vector with one entry per variable")
    ax = model.A @ x
    if not np.isfinite(ax).all() or not np.isfinite(model.objective(x)):
        raise ValueError("candidate evaluation overflowed")
    rv = _endpoint_violation(ax, model.row_lower, model.row_upper)
    bv = _endpoint_violation(x, model.var_lower, model.var_upper)
    iv = np.array([abs(v - round(v)) if d != "C" else 0.0
                   for d, v in zip(model.domains, x)])
    return Feasibility(max(_max(rv), _max(bv), _max(iv)) <= tol, model.objective(x),
                       _max(rv), _max(bv), _max(iv),
                       {k: float(v) for k, v in zip(model.row_names, rv) if v > tol},
                       {k: float(v) for k, v in zip(model.var_names, bv) if v > tol},
                       {k: float(v) for k, v in zip(model.var_names, iv) if v > tol})


@dataclass
class LPCertificate:
    # Original objective derivatives; equality has its own slot, not duplicated.
    row_lower_marginals: dict[str, float]
    row_upper_marginals: dict[str, float]
    row_equality_marginals: dict[str, float]
    var_lower_marginals: dict[str, float]
    var_upper_marginals: dict[str, float]
    reduced_costs: dict[str, float]
    dual_objective: float
    primal_dual_gap: float
    max_stationarity_residual: float
    max_complementarity_residual: float
    max_dual_sign_violation: float
    verified: bool


@dataclass
class SolveResult:
    status: str
    message: str
    elapsed_seconds: float
    x: list[float] | None = None
    objective: float | None = None
    feasibility: Feasibility | None = None
    lp_certificate: LPCertificate | None = None
    best_bound: float | None = None
    mip_gap: float | None = None
    mip_node_count: int | None = None

    def to_dict(self):
        return asdict(self)


def _finite_or_none(v):
    return float(v) if v is not None and np.isfinite(v) else None


def _lp_form(model):
    lo, hi = model.row_lower, model.row_upper
    eq = np.flatnonzero(np.isfinite(lo) & (lo == hi))
    upper = np.flatnonzero(np.isfinite(hi) & (lo != hi))
    lower = np.flatnonzero(np.isfinite(lo) & (lo != hi))
    Aub = vstack([model.A[upper], -model.A[lower]], format="csr") if len(upper) + len(lower) else None
    bub = np.r_[hi[upper], -lo[lower]] if Aub is not None else None
    return eq, upper, lower, Aub, bub


def _lp_certificate(model, raw, x, eq, upper, lower, tol):
    m, n = model.shape
    d = model.direction
    ye, yu, yl = np.zeros(m), np.zeros(m), np.zeros(m)
    ye[eq] = d * raw.eqlin.marginals
    yu[upper] = d * raw.ineqlin.marginals[:len(upper)]
    yl[lower] = -d * raw.ineqlin.marginals[len(upper):]
    zl, zu = d * np.asarray(raw.lower.marginals), d * np.asarray(raw.upper.marginals)
    ax = model.A @ x
    fl, fu = np.isfinite(model.var_lower), np.isfinite(model.var_upper)
    dual_obj = (model.offset + ye[eq] @ model.row_upper[eq] + yu[upper] @ model.row_upper[upper]
                + yl[lower] @ model.row_lower[lower] + zl[fl] @ model.var_lower[fl]
                + zu[fu] @ model.var_upper[fu])
    stationarity = _max(np.abs(model.c - model.A.T @ (ye + yu + yl) - zl - zu))
    comp = max(_max(np.abs(yu[upper] * (model.row_upper[upper] - ax[upper]))),
               _max(np.abs(yl[lower] * (ax[lower] - model.row_lower[lower]))),
               _max(np.abs(zl[fl] * (x[fl] - model.var_lower[fl]))),
               _max(np.abs(zu[fu] * (model.var_upper[fu] - x[fu]))))
    sign = max(_max(d * yu[upper]), _max(-d * yl[lower]), _max(-d * zl[fl]),
               _max(d * zu[fu]), _max(np.abs(zl[~fl])), _max(np.abs(zu[~fu])))
    gap = abs(model.objective(x) - dual_obj)
    verified = certify(model, x, tol).feasible and max(stationarity, comp, sign, gap) <= tol
    def mapping(names, indices, values):
        return {names[i]: float(values[i]) for i in indices}
    return LPCertificate(mapping(model.row_names, lower, yl), mapping(model.row_names, upper, yu),
                         mapping(model.row_names, eq, ye), mapping(model.var_names, np.flatnonzero(fl), zl),
                         mapping(model.var_names, np.flatnonzero(fu), zu),
                         mapping(model.var_names, range(n), zl + zu), float(dual_obj), float(gap),
                         stationarity, comp, sign, bool(verified))


def solve(model: LinearModel, *, time_limit=None, mip_rel_gap=None, tol=1e-6, presolve=True):
    """Solve with HiGHS; verify incumbents and LP optimality numerically.

    LP marginals follow the ORIGINAL min/max objective and untransformed row
    bounds. MILP solutions never carry LP shadow prices.
    """
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive and finite")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if mip_rel_gap is not None and (not np.isfinite(mip_rel_gap) or mip_rel_gap < 0):
        raise ValueError("mip_rel_gap must be finite and nonnegative")
    start = perf_counter()
    opt = {"presolve": presolve}
    if time_limit is not None:
        opt["time_limit"] = float(time_limit)
    if model.is_mip:
        if mip_rel_gap is not None:
            opt["mip_rel_gap"] = float(mip_rel_gap)
        else:
            opt["mip_rel_gap"] = 0.0
        constraints = LinearConstraint(model.A, model.row_lower, model.row_upper) if model.shape[0] else None
        raw = milp(model.direction * model.c, integrality=[int(s != "C") for s in model.domains],
                   bounds=Bounds(model.var_lower, model.var_upper), constraints=constraints, options=opt)
    else:
        eq, upper, lower, Aub, bub = _lp_form(model)
        raw = linprog(model.direction * model.c, A_ub=Aub, b_ub=bub,
                      A_eq=model.A[eq] if len(eq) else None,
                      b_eq=model.row_upper[eq] if len(eq) else None,
                      bounds=np.column_stack([model.var_lower, model.var_upper]),
                      method="highs", options=opt)
    statuses = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded", 4: "unknown"}
    status = statuses.get(raw.status, "unknown")
    message = str(raw.message)
    result = SolveResult(status, message, perf_counter() - start)
    if getattr(raw, "x", None) is not None:
        try:
            check = certify(model, raw.x, tol)
        except ValueError:
            check = None
        if check is not None:
            result.feasibility = check
        if check is not None and check.feasible:
            result.x = raw.x.tolist()
            result.objective = check.objective
        elif status == "optimal":
            result.status = "unverified"
            result.message += " | candidate failed independent feasibility check"
    if result.status == "optimal" and result.x is None:
        result.status = "unverified"
    if not model.is_mip and result.status == "optimal":
        result.lp_certificate = _lp_certificate(model, raw, raw.x, eq, upper, lower, tol)
        if not result.lp_certificate.verified:
            result.status = "unverified"
            result.message += " | LP primal-dual checks failed at requested tolerance"
        else:
            result.best_bound = result.lp_certificate.dual_objective
    if model.is_mip:
        bb = _finite_or_none(getattr(raw, "mip_dual_bound", None))
        result.best_bound = None if bb is None else model.direction * bb + model.offset
        if result.best_bound is not None and result.objective is not None:
            result.mip_gap = abs(result.objective - result.best_bound) / max(1e-10, abs(result.objective))
        count = getattr(raw, "mip_node_count", None)
        result.mip_node_count = None if count is None or not np.isfinite(count) else int(count)
        # A nonzero user gap is a stopping tolerance, not proof of exact optimality.
        if result.status == "optimal" and result.objective is not None and result.best_bound is not None:
            if abs(result.objective - result.best_bound) > tol:
                result.status = "gap_satisfied"
    return result
