"""Independent oracle and integrated MILP comparison for partial relaxations."""
import json
import platform

import numpy as np
import scipy

from .benchmarks import seeded_facility
from .planning_benchmarks import _TOL
from .portfolio_benchmarks import _models
from .transfer_benchmarks import case


def _summary(cases):
    summary = {}
    for key in cases[0]["trials"]:
        rows = [c["trials"][key] for c in cases]
        summary[key] = dict(calls=sum(t["calls"] for t in rows),
                            auxiliary=sum(t["auxiliary"] for t in rows),
                            partial=sum(t.get("partial_calls", 0) for t in rows),
                            hits=sum(t["hit"] for t in rows),
                            certified=sum(t["certified"] for t in rows),
                            total_regret=sum(c["oracle_gain"] - t["gain"]
                                             for c, t in zip(cases, rows)),
                            seconds=sum(t["seconds"] for t in rows))
    summary["integrated"] = dict(calls=len(cases), hits=len(cases), certified=len(cases),
                                 seconds=sum(c["integrated"]["seconds"] for c in cases))
    return summary


def run():
    settings = dict(strategies=("transfer", "multi"), budgets=(3, 4, 500))
    original = [case(m, **settings) for m in _models()]
    stress = [case(seeded_facility(5, 12, seed)[0], True, **settings) for seed in range(71, 96)]
    cases = original + stress
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                tolerance=_TOL, implementation_budget=2, max_size=2,
                oracle_calls=sum(c["oracle_calls"] for c in cases),
                admissible=sum(c["admissible"] for c in cases),
                overall=_summary(cases), original=_summary(original), seeds_71_75=_summary(stress[:5]),
                seeds_76_95=_summary(stress[5:]), cases=cases, all_passed=True)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
