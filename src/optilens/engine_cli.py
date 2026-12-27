"""CLI for deterministic engine and debugger. No credentials required."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from .model import LinearModel
from .solver import solve, certify
from .debugger import diagnose, compare_row_change, feasibility_relaxation
from .benchmarks import (transportation, facility_location, capacitated_facility,
                         lot_sizing, production_mix, seeded_transportation, seeded_facility, infeasible_supply,
                         unbounded_procurement, run_benchmarks)


def _examples():
    return {
        "transportation": transportation,
        "facility": lambda: facility_location()[0],
        "capacitated-facility": lambda: capacitated_facility()[0],
        "lot-sizing": lambda: lot_sizing()[0],
        "production-mix": production_mix,
        "seeded-transportation": lambda: seeded_transportation()[0],
        "seeded-facility": lambda: seeded_facility()[0],
        "infeasible-supply": infeasible_supply,
        "unbounded-procurement": unbounded_procurement,
    }


def _read(path):
    return LinearModel.from_json(Path(path).read_text(encoding="utf-8"))


def _emit(data):
    print(json.dumps(data, indent=2, allow_nan=False))


def main(argv=None):
    p = argparse.ArgumentParser(prog="optilens", description="Deterministic LP/MILP engine and debugger")
    sub = p.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("example", help="Export a benchmark model as model JSON")
    ex.add_argument("name", choices=_examples())
    for name in ("solve", "debug", "benchmark", "compare", "repair"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--time-limit", type=float, default=30)
        if name != "benchmark":
            cmd.add_argument("model", help="Path to OptiLens model JSON")
        if name == "debug":
            cmd.add_argument("--max-conflict-calls", type=int, default=100)
        if name == "compare":
            cmd.add_argument("row")
            cmd.add_argument("--lower", type=float)
            cmd.add_argument("--upper", type=float)
        if name == "repair":
            cmd.add_argument("--weights", help="JSON object mapping relaxable row names to positive costs")
    args = p.parse_args(argv)
    try:
        if args.command == "example":
            print(_examples()[args.name]().to_json())
            return 0
        if args.command == "benchmark":
            data = run_benchmarks(args.time_limit)
            _emit(data)
            return 0 if data["all_passed"] else 1
        model = _read(args.model)
        if args.command == "solve":
            r = solve(model, time_limit=args.time_limit)
            _emit(r.to_dict())
            return 0 if r.status == "optimal" else 1
        if args.command == "debug":
            _emit(diagnose(model, time_limit=args.time_limit, max_conflict_calls=args.max_conflict_calls))
        elif args.command == "compare":
            _emit(compare_row_change(model, args.row, lower=args.lower, upper=args.upper,
                                    time_limit=args.time_limit))
        else:
            weights = None if args.weights is None else json.loads(args.weights)
            _emit(feasibility_relaxation(model, row_weights=weights, time_limit=args.time_limit))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(2, f"optilens: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
