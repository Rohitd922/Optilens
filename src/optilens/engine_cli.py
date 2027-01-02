"""CLI for deterministic engine and debugger. No credentials required."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from .model import LinearModel
from .solver import solve
from .history import ExperimentHistory, SolverConfig
from .planner import Intervention, plan_experiments, resume_plan
from .portfolio import plan_portfolio
from .portfolio_benchmarks import run_portfolio_benchmarks
from .planning_benchmarks import run_planning_benchmarks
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


def _history_parser(sub):
    cmd = sub.add_parser("history", help="Record, inspect and replay experiments in SQLite")
    cmd.add_argument("database")
    actions = cmd.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="Summarize saved runs")
    actions.add_parser("plans", help="List saved experiment plans")
    show = actions.add_parser("show-plan", help="Inspect a saved plan and its evidence")
    show.add_argument("plan_id", type=int)
    resume = actions.add_parser("resume-plan", help="Reconsider a saved pool with additional solves")
    resume.add_argument("plan_id", type=int)
    resume.add_argument("--budget", type=int, required=True)
    plan = actions.add_parser("plan", help="Rank and evaluate allowed single changes")
    plan.add_argument("run_id", type=int, help="Saved optimal baseline")
    plan.add_argument("candidates", help="Path to a JSON array of intervention objects")
    plan.add_argument("--budget", required=True, type=int, help="Maximum new solves, including LP pricing")
    portfolio = actions.add_parser("portfolio", help="Combine compatible interventions")
    portfolio.add_argument("run_id", type=int)
    portfolio.add_argument("candidates", help="Path to a JSON array of intervention objects")
    portfolio.add_argument("--budget", required=True, type=int, help="New solver calls including pricing")
    portfolio.add_argument("--implementation-budget", required=True, type=float, help="Total fee limit")
    portfolio.add_argument("--max-size", type=int, default=2)
    portfolio.add_argument("--strategy", choices=("interval", "reuse", "transfer", "multi"), default="interval")
    portfolio.add_argument("--max-auxiliary", type=int,
                           help="Cap new auxiliary calls within the multi strategy budget")
    portfolio.add_argument("--conflict", nargs=2, type=int, action="append", default=[],
                           metavar=("I", "J"), help="Exclude this pair of zero-based indices, repeatable")
    run = actions.add_parser("run", help="Solve and save a model, optionally as a branch")
    run.add_argument("model")
    run.add_argument("--parent", type=int)
    run.add_argument("--time-limit", type=float)
    run.add_argument("--tol", type=float)
    run.add_argument("--mip-rel-gap", type=float)
    run.add_argument("--presolve", action=argparse.BooleanOptionalAction)
    for name in ("show", "model", "replay", "change"):
        action = actions.add_parser(name)
        action.add_argument("run_id", type=int)
        if name == "change":
            action.add_argument("row")
            action.add_argument("--lower", type=float)
            action.add_argument("--upper", type=float)


def _history(args):
    with ExperimentHistory(args.database) as history:
        if args.action == "list":
            return history.list_runs()
        if args.action == "plans":
            return history.list_plans()
        if args.action == "show-plan":
            return history.get_plan(args.plan_id)
        if args.action == "resume-plan":
            return resume_plan(history, args.plan_id, budget=args.budget)
        if args.action in ("plan", "portfolio"):
            choices = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
            if not isinstance(choices, list) or not all(isinstance(c, dict) for c in choices):
                raise ValueError("expected a JSON array of intervention objects")
            edits = [Intervention(**c) for c in choices]
            if args.action == "portfolio":
                return plan_portfolio(history, args.run_id, edits, budget=args.budget,
                                      implementation_budget=args.implementation_budget,
                                      max_size=args.max_size, conflicts=args.conflict,
                                      strategy=args.strategy, max_auxiliary=args.max_auxiliary)
            return plan_experiments(history, args.run_id, edits, budget=args.budget)
        if args.action == "show":
            return history.get(args.run_id)
        if args.action == "model":
            return history.model(args.run_id).to_dict()
        if args.action == "replay":
            return history.replay(args.run_id)
        if args.action == "change":
            return history.change(args.run_id, args.row, lower=args.lower, upper=args.upper)
        options = history.get(args.parent)["config"] if args.parent is not None else {}
        for key in ("time_limit", "tol", "mip_rel_gap", "presolve"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        return history.run(_read(args.model), parent_id=args.parent, config=SolverConfig(**options))


def main(argv=None):
    p = argparse.ArgumentParser(prog="optilens", description="Deterministic LP/MILP engine and debugger")
    sub = p.add_subparsers(dest="command", required=True)
    _history_parser(sub)
    audit = sub.add_parser("planning-benchmark", help="Compare planning with exhaustive reoptimization")
    audit.add_argument("--budget", type=int, default=3, help="New solves per model")
    pairs = sub.add_parser("portfolio-benchmark", help="Compare portfolio search with pairs and greedy")
    pairs.add_argument("--budget", type=int, default=4, help="New solves per model")
    ex = sub.add_parser("example", help="Export a benchmark model as model JSON")
    ex.add_argument("name", choices=_examples())
    for name in ("solve", "debug", "benchmark", "compare", "repair"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--time-limit", type=float, default=30)
        if name == "benchmark":
            cmd.add_argument("--history", help="SQLite database for the six benchmark solves")
        else:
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
        if args.command in ("planning-benchmark", "portfolio-benchmark"):
            audit = run_portfolio_benchmarks if args.command == "portfolio-benchmark" else run_planning_benchmarks
            data = audit(args.budget)
            _emit(data)
            return 0 if data["all_passed"] else 1
        if args.command == "history":
            data = _history(args)
            _emit(data)
            if args.action in ("plan", "portfolio", "resume-plan"):
                return 1 if any(c["state"] == "unresolved" for c in data["candidates"]) else 0
            if args.action in ("run", "change"):
                return 0 if data["status"] == "optimal" else 1
            if args.action == "replay":
                check = data["replay"]
                return 0 if check["outcome_matches"] and check.get("baseline_matches", True) else 1
            return 0
        if args.command == "example":
            print(_examples()[args.name]().to_json())
            return 0
        if args.command == "benchmark":
            if args.history is None:
                data = run_benchmarks(args.time_limit)
            else:
                with ExperimentHistory(args.history) as history:
                    data = run_benchmarks(args.time_limit, history=history)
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
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, OverflowError) as exc:
        p.exit(2, f"optilens: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
