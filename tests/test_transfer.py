from dataclasses import asdict, replace
from itertools import product
import unittest
from unittest.mock import patch

from optilens import (ExperimentHistory, Intervention, ModelBuilder, SolveResult,
                      SolverConfig, plan_portfolio, resume_plan, solve)
from optilens.benchmarks import capacitated_facility, transportation
from optilens.planner import _DualBound
from optilens.planning_benchmarks import _alternatives
from optilens.portfolio import _apply
from optilens.transfer import _Witness
from optilens.transfer_benchmarks import integrated_model


def choices(model):
    return [e for e, _ in _alternatives(model)]


def plan(h, edits, k, **options):
    return plan_portfolio(h, 1, edits, strategy="transfer", implementation_budget=2,
                          budget=k, **options)


class TransferTests(unittest.TestCase):
    def test_envelope_is_not_a_recommendation_and_resume_is_free(self):
        m = capacitated_facility()[0]
        edits = choices(m)
        with ExperimentHistory(":memory:") as h:
            h.run(m)
            h.run(m)
            auxiliary = _apply(m, edits, range(4))
            h.run(auxiliary, parent_id=2)
            h.run(auxiliary, parent_id=1, config=SolverConfig(presolve=False))
            self.assertIsNone(plan(h, edits, 0)["envelope_run_id"])
            with patch("optilens.history.solve", wraps=solve) as spy:
                p = plan(h, edits, 4)
                q = resume_plan(h, p["plan_id"], budget=0)
                self.assertEqual(spy.call_count, 2)
            self.assertEqual((p["calls"], p["auxiliary_calls"], q["calls"]), (2, 1, 0))
            self.assertEqual(p["envelope_run_id"], q["envelope_run_id"])
            self.assertEqual(p["envelope_indices"], [0, 1, 2, 3])
            self.assertEqual(h.get(p["envelope_run_id"])["objective"], 75)
            self.assertEqual(q["strategy"], "transfer")
            self.assertEqual(q["regret_bound"], 0)
            self.assertEqual(q["best_indices"], [3, 7])
            self.assertEqual(p["best_net_gain"], 19.5)
            self.assertNotEqual(p["envelope_run_id"], p["best_run_id"])
            winner = next(r for r in p["candidates"] if r["indices"] == [3, 7])
            for side in ("floor_run_id", "upper_run_id"):
                self.assertEqual(winner[side], p["envelope_run_id"])
            self.assertEqual(winner["initial_floor"], winner["initial_upper"])
            # Reordered and repriced edits reuse snapshots, never the old gains.
            updated = [replace(e, cost=0.5) for e in reversed(edits)]
            new = plan(h, updated, 0)
            self.assertEqual(new["best_net_gain"], 20.5)
            self.assertEqual(new["best_run_id"], p["best_run_id"])

    def test_envelope_failure_and_conflict_fallback(self):
        m = capacitated_facility()[0]
        with ExperimentHistory(":memory:") as h:
            h.run(m)
            with patch("optilens.history.solve", return_value=SolveResult("limit", "test", 0)):
                p = plan(h, choices(m), 2)
            self.assertEqual((p["calls"], p["auxiliary_calls"]), (2, 1))
            self.assertIsNone(p["best_run_id"])
            self.assertIsNone(p["regret_bound"])
            q = plan(h, choices(m), 2, conflicts=[(1, 3)])
            self.assertIsNone(q["envelope_run_id"])
            self.assertEqual(q["auxiliary_calls"], 1)
            self.assertIsNotNone(q["pricing_run_id"])
            with self.assertRaises(ValueError):
                plan_portfolio(h, 1, choices(m), budget=0, implementation_budget=2, strategy="bad")

    def test_child_lp_dual_and_witness_cross_a_breakpoint(self):
        for sense, sign in (("min", -1), ("max", 1)):
            b = ModelBuilder("breakpoint", sense, offset=32)
            b.var("x", cost=sign)
            b.row("a", {"x": 1}, upper=1)
            b.row("b", {"x": 1}, upper=2)
            edits = [Intervention("row_upper", "a", u) for u in (4, 3)]
            with ExperimentHistory(":memory:") as h:
                h.run(b.build())
                p = plan(h, edits, 1)
                self.assertEqual(p["calls"], 1)
                self.assertEqual(p["regret_bound"], 0)
                r = p["candidates"][1]
                self.assertEqual((r["initial_floor"], r["initial_upper"]), (0, 2))
                self.assertEqual((r["incumbent_gain"], r["upper_bound"]), (1, 1))
                self.assertEqual(r["bound_source"], "child_dual")
                self.assertEqual(r["upper_run_id"], p["best_run_id"])
                self.assertEqual(r["state"], "screened")

    def test_unbounded_reference_residual_is_repaired_only_on_target(self):
        b = ModelBuilder("residual")
        b.var("x", cost=-1)
        b.row("a", {"x": 1}, upper=2)
        model = b.build()
        child = Intervention("objective", "x", 1).apply(model)
        dual = _DualBound(model, asdict(solve(child).lp_certificate))
        self.assertEqual(dual.joint_lower_bound([]), -float("inf"))
        self.assertEqual(dual.joint_lower_bound([Intervention("objective", "x", 1)]), 0)

    def test_reject_infeasible_primal_even_for_a_sub_ulp_excess(self):
        b = ModelBuilder("tiny")
        b.var("x")
        b.var("y")
        b.row("r", {"x": 1, "y": 1}, upper=1)
        w = _Witness(b.build(), [1, 2**-60])
        self.assertIsNone(w.reprice([]))
        self.assertEqual(w.reprice([Intervention("row_upper", "r", 2)]), 0)

    def test_no_mip_bound_transfer_to_incomparable_relaxations(self):
        b = ModelBuilder("independent", "max")
        for name, profit in (("a", 1), ("b", 20)):
            b.var(name, cost=profit, upper=0, domain="I")
        edits = [Intervention("var_upper", v, 1) for v in "ab"]
        with ExperimentHistory(":memory:") as h:
            h.run(b.build())
            h.run(edits[0].apply(b.build()), parent_id=1)
            p = plan(h, edits, 0, max_size=1)
            self.assertIsNone(p["regret_bound"])
            self.assertEqual(p["candidates"][0]["incumbent_gain"], 0)
            self.assertEqual(plan(h, edits, 1, max_size=1)["best_net_gain"], 20)

    def test_enumerated_integer_bounds_both_senses_and_mixed_edits(self):
        for sense, sign in (("min", -1), ("max", 1)):
            b = ModelBuilder("mixed", sense, offset=-7)
            b.var("x", cost=sign * 2, upper=2, domain="I")
            b.var("y", cost=-sign, lower=1, upper=3, domain="I")
            b.row("cap", {"x": 2, "y": 1}, upper=4)
            b.row("min", {"x": 1, "y": 1}, lower=2)
            m = b.build()
            edits = [Intervention("var_upper", "x", 4, 0.1), Intervention("var_lower", "y", -1),
                     Intervention("coefficient", "cap", 1, 0.2, "x"),
                     Intervention("row_upper", "cap", 6), Intervention("row_lower", "min", 1),
                     Intervention("objective", "x", sign * 4), Intervention("objective", "y", sign)]
            with ExperimentHistory(":memory:") as h:
                base = h.run(m)
                p = plan(h, edits, 6, max_size=3)
                gains = [0]
                for row in p["candidates"]:
                    child = _apply(m, edits, row["indices"])
                    values = [sign * (child.objective([x, y]) - base["objective"]) - row["cost"]
                              for x, y in product(range(5), range(-1, 4))
                              if x <= child.var_upper[0] and y >= child.var_lower[1]
                              and child.A[0, 0]*x+y <= child.row_upper[0] and x+y >= child.row_lower[1]]
                    g = max(values)
                    gains.append(g)
                    self.assertLessEqual(row["incumbent_gain"], g + 1e-7)
                    self.assertGreaterEqual(row["upper_bound"], g - 1e-7)
                self.assertLessEqual(max(gains) - p["best_net_gain"], p["regret_bound"] + 1e-7)

    def test_quadratic_query_separation(self):
        n = 6
        b = ModelBuilder("separation", "max")
        edits = []
        for i in range(n):
            x = b.var(f"x{i}", cost=1, domain="B")
            name = b.row(f"cap{i}", {x: 1}, upper=0.25)
            edits.append(Intervention("row_upper", name, 1 if i == n-1 else 0.5))
        for strategy, expected in (("interval", 1+n*(n+1)//2), ("transfer", 2)):
            with ExperimentHistory(":memory:") as h:
                h.run(b.build())
                p = plan_portfolio(h, 1, edits, implementation_budget=0, budget=100,
                                   strategy=strategy)
                self.assertEqual(p["calls"], expected)
                self.assertEqual(p["best_net_gain"], 1)
                self.assertEqual(p["regret_bound"], 0)

    def test_integrated_products_conflicts_fees_and_offset(self):
        m = capacitated_facility()[0]
        for sense, d in (("min", 1), ("max", -1)):
            model = m.with_objective(d * m.c, sense=sense, offset=23)
            edits = [choices(m)[3], replace(choices(m)[7], value=d * 9.5)]
            for conflicts, expected in (([], 67.5), ([(0, 1)], 76)):
                result = solve(integrated_model(model, edits, 2, 2, conflicts))
                self.assertAlmostEqual(result.objective, 23 + d * expected)
        m = transportation()
        self.assertAlmostEqual(solve(integrated_model(m, choices(m), 2, 2)).objective, 41)
