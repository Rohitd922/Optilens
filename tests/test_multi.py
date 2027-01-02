from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from optilens import (ExperimentHistory, Intervention, ModelBuilder, SolveResult,
                      plan_portfolio, resume_plan, solve)
from optilens.benchmarks import seeded_facility
from optilens.engine_cli import main
from optilens.multi import _greedy, _select_groups
from optilens.planning_benchmarks import _alternatives
from optilens.transfer_benchmarks import case


def _stress():
    m = seeded_facility(5, 12, 74)[0]
    edits = [replace(e, cost=(0.5, 1, 1.5)[i % 3]) for i, (e, _) in enumerate(_alternatives(m))]
    return m, edits, [(i, i + 5) for i in range(5)]


def _plan(h, edits, conflicts, budget, **options):
    return plan_portfolio(h, 1, edits, implementation_budget=2, conflicts=conflicts,
                          budget=budget, strategy="multi", **options)


class SelectionTests(unittest.TestCase):
    def test_exact_replaces_greedy_when_sets_overlap(self):
        coverage = {0: {0, 1, 2, 3}, 1: {0, 1, 4}, 2: {2, 3, 5}}
        self.assertEqual(_greedy(coverage, 2), [(0, 4), (1, 1)])
        self.assertEqual(_select_groups(coverage, 2), ([(1, 3), (2, 3)], "enumerated"))
        self.assertEqual(_select_groups(coverage, 0), ([], "empty"))
        order, method = _select_groups({i: {i} for i in reversed(range(16))}, 8)
        self.assertEqual(method, "greedy")
        self.assertEqual(order, [(i, 1) for i in range(8)])

    def test_greedy_ratio_and_exact_value_against_all_subsets(self):
        rng = random.Random(12)
        for _ in range(40):
            coverage = {i: {j for j in range(12) if rng.randrange(4) == 0} for i in range(7)}
            for q in range(1, 6):
                optimum = max(len(set().union(*(coverage[i] for i in batch)))
                              for batch in combinations(coverage, q))
                greedy = sum(n for _, n in _greedy(coverage, q))
                order, _ = _select_groups(coverage, q)
                self.assertEqual(sum(n for _, n in order), optimum)
                self.assertGreaterEqual(greedy, (1-(1-1/q)**q)*optimum - 1e-10)


class MultiTests(unittest.TestCase):
    def test_seed_74_fresh_direct_and_exhaustive(self):
        result = case(_stress()[0], True, strategies=("multi", "transfer"), budgets=(4,))
        multi = result["trials"]["multi_4"]
        self.assertEqual(result["oracle_gain"], 56)
        self.assertEqual(result["integrated"]["gain"], 56)
        self.assertEqual(multi["indices"], [1, 7])
        self.assertEqual((multi["gain"], multi["regret_bound"]), (56, 0))
        self.assertEqual((multi["calls"], multi["auxiliary"]), (4, 3))
        self.assertEqual([step["marginal"] for step in multi["trace"]], [12, 2])
        self.assertEqual([step["live_after"] for step in multi["trace"]], [2, 0])

    def test_zero_cost_resume_and_provenance(self):
        model, edits, conflicts = _stress()
        with ExperimentHistory(":memory:") as h:
            h.run(model)
            with patch("optilens.history.solve", wraps=solve) as spy:
                p = _plan(h, edits, conflicts, 4, max_auxiliary=3)
                q = resume_plan(h, p["plan_id"], budget=0)
                self.assertEqual(spy.call_count, 4)
            self.assertEqual((q["strategy"], q["max_auxiliary"]), ("multi", 3))
            self.assertEqual((q["calls"], q["regret_bound"]), (0, 0))
            self.assertEqual(q["best_run_id"], p["best_run_id"])
            steps = p["relaxation_batch"]["steps"]
            self.assertEqual({s["run_id"] for s in steps},
                             {s["run_id"] for s in q["relaxation_batch"]["cached"]})
            self.assertNotIn(p["best_run_id"], [s["run_id"] for s in steps])
            self.assertEqual([h.get(s["run_id"])["objective"] for s in steps], [427, 403])
            winner = next(r for r in p["candidates"] if r["indices"] == [1, 7])
            self.assertEqual(winner["floor_run_id"], steps[1]["run_id"])
            self.assertEqual(winner["upper_run_id"], steps[1]["run_id"])

    def test_reserve_call_limits_and_validation(self):
        model, edits, conflicts = _stress()
        for budget, limit, expected in [(0, None, 0), (1, None, 0), (4, 0, 0),
                                        (4, 1, 1), (4, 2, 2), (3, 100, 2)]:
            with ExperimentHistory(":memory:") as h:
                h.run(model)
                p = _plan(h, edits, conflicts, budget, max_auxiliary=limit)
                self.assertEqual(p["calls"], len(h.list_runs()) - 1)
                self.assertLessEqual(p["calls"], budget)
                self.assertEqual(p["auxiliary_calls"], expected)
                if budget:
                    self.assertIsNotNone(p["best_run_id"])
                for invalid in (-1, True, 1.5):
                    with self.assertRaises(ValueError):
                        _plan(h, edits, conflicts, 4, max_auxiliary=invalid)
                self.assertEqual(p["calls"], len(h.list_runs()) - 1)

    def test_failed_auxiliary_never_supplies_evidence(self):
        model, edits, conflicts = _stress()
        with ExperimentHistory(":memory:") as h:
            h.run(model)
            def fail_second(m, **options):
                if len(h.list_runs()) == 2:
                    return SolveResult("limit", "test", 0)
                return solve(m, **options)
            with patch("optilens.history.solve", side_effect=fail_second):
                p = _plan(h, edits, conflicts, 4)
            first = p["relaxation_batch"]["steps"][0]
            self.assertEqual(first["status"], "limit")
            self.assertEqual(p["calls"], 4)
            self.assertEqual(p["auxiliary_calls"], 3)
            self.assertGreaterEqual(p["regret_bound"], 56 - p["best_net_gain"])
            for r in p["candidates"]:
                self.assertNotIn(first["run_id"], [r["floor_run_id"], r["upper_run_id"]])

    def test_incompatible_structural_edits_and_coverage_without_certification(self):
        b = ModelBuilder("conflict", "max")
        b.var("gap", cost=100, domain="B", upper=0.5)
        edits = []
        for i in range(5):
            x = b.var(f"x{i}", cost=1, domain="B", upper=0)
            edits.append(Intervention("var_upper", x, 1))
        with ExperimentHistory(":memory:") as h:
            h.run(b.build())
            p = _plan(h, edits, [(0, 1)], 4, max_size=1)
            self.assertIsNone(p["envelope_run_id"])
            self.assertIsNotNone(p["pricing_run_id"])
            batch = p["relaxation_batch"]
            self.assertEqual(batch["planned_coverage"], 5)
            for step in batch["steps"]:
                self.assertFalse({0, 1} <= set(step["indices"]))
            self.assertEqual(p["best_net_gain"], 1)
            self.assertEqual(p["regret_bound"], 3)

    def test_partial_deletions_beat_full_union_on_series_constraints(self):
        n = 6
        b = ModelBuilder("series", "max")
        b.var("y", cost=10, domain="B")
        edits = []
        for i in range(n):
            x = b.var(f"x{i}", domain="B", upper=0)
            if i < 3:
                b.row(f"needs{i}", {"y": 1, x: -1}, upper=0)
            edits.append(Intervention("var_upper", x, 1))
        for strategy, calls in (("transfer", 1+n+n*(n-1)//2), ("multi", 4)):
            with ExperimentHistory(":memory:") as h:
                h.run(b.build())
                p = plan_portfolio(h, 1, edits, budget=100, implementation_budget=0,
                                   strategy=strategy)
                self.assertEqual(p["calls"], calls)
                self.assertEqual((p["best_net_gain"], p["regret_bound"]), (0, 0))

    def test_cli(self):
        m, edits, conflicts = _stress()
        with tempfile.TemporaryDirectory() as tmp:
            db, path = Path(tmp)/"test.db", Path(tmp)/"edits.json"
            with ExperimentHistory(db) as h:
                h.run(m)
            path.write_text(json.dumps([asdict(e) for e in edits]))
            args = ["history", str(db), "portfolio", "1", str(path), "--budget", "4",
                    "--implementation-budget", "2", "--strategy", "multi", "--max-auxiliary", "3"]
            for i, j in conflicts:
                args.extend(["--conflict", str(i), str(j)])
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(output.getvalue())["best_net_gain"], 56)
