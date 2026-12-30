"""Import existing optimization models into the numerical engine."""
from __future__ import annotations

import numpy as np
from .model import ModelBuilder


def from_pulp_model(problem):
    """Translate a PuLP LpProblem into the sparse OptiLens representation.

    Uses the model, not its solver output. PuLP is an optional dependency.
    Linear coefficients, objective constants, original senses, bounds and
    integer/binary domains are preserved. No LLM client is imported.
    """
    try:
        import pulp
    except ImportError as exc:
        raise ImportError("Install optilens[pulp] to import PuLP models") from exc
    if not isinstance(problem, pulp.LpProblem):
        raise TypeError("expected a PuLP LpProblem")
    if problem.sense not in (pulp.LpMinimize, pulp.LpMaximize):
        raise ValueError("unsupported objective sense")
    if problem.sos1 or problem.sos2:
        raise ValueError("unsupported PuLP feature: SOS1/SOS2 constraints; OptiLens imports linear rows only")
    objective = problem.objective
    costs = {} if objective is None else dict(objective.items())
    offset = 0 if objective is None else float(objective.constant)
    b = ModelBuilder(problem.name, "min" if problem.sense == pulp.LpMinimize else "max", offset)
    # PuLP detects duplicate names through its public validation API.
    problem.checkDuplicateVars()
    for v in problem.variables():
        if v.isBinary():
            domain = "B"
        elif v.cat == pulp.LpInteger:
            domain = "I"
        elif v.cat == pulp.LpContinuous:
            domain = "C"
        else:
            raise ValueError(f"unsupported domain for {v.name}: {v.cat}")
        b.var(v.name, cost=float(costs.get(v, 0)),
              lower=-np.inf if v.lowBound is None else float(v.lowBound),
              upper=np.inf if v.upBound is None else float(v.upBound), domain=domain)
    for name, row in problem.constraints.items():
        rhs = -float(row.constant)
        lo = rhs if row.sense in (pulp.LpConstraintGE, pulp.LpConstraintEQ) else -np.inf
        hi = rhs if row.sense in (pulp.LpConstraintLE, pulp.LpConstraintEQ) else np.inf
        if row.sense not in (pulp.LpConstraintGE, pulp.LpConstraintLE, pulp.LpConstraintEQ):
            raise ValueError(f"unsupported constraint sense for {name}")
        b.row(name, {v.name: float(coef) for v, coef in row.items()}, lower=lo, upper=hi)
    return b.build()
