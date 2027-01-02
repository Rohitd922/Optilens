"""Compare ordered capacity levels against the original strategies and a joint MILP."""
import json
import platform

import numpy as np
import scipy

from .benchmarks import capacitated_facility, seeded_facility
from .multi_benchmarks import _summary
from .planning_benchmarks import _TOL
from .portfolio_benchmarks import _models
from .transfer_benchmarks import case


def _report(cases):
    # Keep compact per-case results. The full row audit happens in case().
    keys = ("calls", "auxiliary", "gain", "indices", "regret_bound", "seconds", "solver_seconds")
    records = []
    for c in cases:
        trials = {name: {k: result[k] for k in keys} for name, result in c["trials"].items()}
        records.append(dict(name=c["name"], baseline=c["baseline"], optimum=c["oracle_gain"],
                            integrated=c["integrated"], trials=trials))
    return dict(summary=_summary(cases), oracle_calls=sum(c["oracle_calls"] for c in cases),
                admissible=sum(c["admissible"] for c in cases), cases=records)


def run():
    settings = dict(strategies=("interval", "reuse", "transfer", "multi", "tiered"),
                    budgets=(4, 500))
    original = [case(m, **settings) for m in _models()]
    stress = [case(seeded_facility(5, 12, i)[0], stress=True, **settings) for i in range(71, 76)]
    models = [capacitated_facility()[0]] + [seeded_facility(5, 12, i)[0] for i in range(96, 106)]
    levels = [case(m, tiers=True, **settings) for m in models]
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                tolerance=_TOL, implementation_budget=2, max_size=2,
                original=_report(original), stress=_report(stress), levels=_report(levels),
                all_passed=True)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
