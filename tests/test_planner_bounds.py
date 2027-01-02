import unittest

from optilens import ExperimentHistory, ModelBuilder, solve
from optilens.benchmarks import production_mix
from optilens.planner import Intervention, plan_experiments


def plan(model, candidates, budget=1):
    with ExperimentHistory(":memory:") as history:
        baseline = history.run(model)
        return plan_experiments(history, baseline["run_id"], candidates, budget=budget)


class PlannerBoundTests(unittest.TestCase):
    def test_finite_change_crosses_breakpoint(self):
        # The demand marginal predicts 5 * 40, but material binds at A = 60.
        candidates = [Intervention("row_upper", "labor", 110),
                      Intervention("row_upper", "demand_A", 80)]
        model = production_mix()
        for sense, sign in (("max", 1), ("min", -1)):
            with self.subTest(sense=sense):
                m = model.with_objective(sign * model.c, sense=sense, offset=2500)
                first = plan(m, candidates)
                self.assertEqual(first["calls"], 1)
                self.assertEqual(first["candidates"][0]["index"], 1)
                self.assertAlmostEqual(first["best_net_gain"], 100)
                self.assertGreaterEqual(first["regret_bound"], 50 - 1e-6)
                both = plan(m, candidates, budget=2)
                self.assertEqual(both["calls"], 2)
                self.assertAlmostEqual(both["best_net_gain"], 150)
                self.assertAlmostEqual(both["regret_bound"], 0)

    def test_relaxing_either_end_of_a_range_or_variable_box(self):
        for kind in ("row", "var"):
            for sense, side, value in (("min", "lower", 2), ("max", "upper", 9)):
                with self.subTest(kind=kind, sense=sense):
                    b = ModelBuilder("range", sense=sense, offset=-35)
                    if kind == "row":
                        b.var("x", cost=3, upper=10)
                        b.row("limit", {"x": 1}, lower=4, upper=7)
                    else:
                        b.var("x", cost=3, lower=4, upper=7)
                    target = "limit" if kind == "row" else "x"
                    edit = Intervention(f"{kind}_{side}", target, value, cost=1)
                    trial = plan(b.build(), [edit])["candidates"][0]
                    self.assertAlmostEqual(trial["net_gain"], 5)
                    self.assertGreaterEqual(trial["upper_bound"], 5 - 1e-6)
                    self.assertLess(trial["upper_bound"], 5.001)

    def test_coefficient_relaxation_signs(self):
        for sense, side, coefficient, gain in (("min", "lower", 4, 6), ("max", "upper", 1, 12)):
            with self.subTest(sense=sense):
                b = ModelBuilder("yield", sense=sense)
                b.var("x", cost=3, upper=10)
                b.row("limit", {"x": 2}, **{side: 8})
                edit = Intervention("coefficient", "limit", coefficient, variable="x")
                trial = plan(b.build(), [edit])["candidates"][0]
                self.assertAlmostEqual(trial["net_gain"], gain)
                self.assertGreaterEqual(trial["upper_bound"], gain - 1e-6)

    def test_small_dual_residual_with_a_large_box(self):
        b = ModelBuilder("scaled")
        b.var("x", cost=-1e-8, upper=1e9)
        # Some HiGHS versions treat 1e-8 as zero. Recompute the residual
        # times the box endpoint rather than trusting the baseline dual gap.
        result = plan(b.build(), [Intervention("objective", "x", -2e-7)])
        row = result["candidates"][0]
        self.assertGreaterEqual(row["upper_bound"], row["net_gain"] - 1e-6)
        self.assertAlmostEqual(row["objective"], -200)

    def test_slack_in_both_solutions_does_not_screen_integer_improvement(self):
        b = ModelBuilder("swap", sense="max", offset=-20)
        b.var("x", cost=10, upper=0.5)
        b.var("y", cost=6, domain="B")
        b.row("shared", {"x": 1, "y": 1}, upper=1)
        b.row("limit", {"y": 1}, upper=0.75)
        m = b.build()
        # Integer incumbent (0.5, 0), LP optimum (0.5, 0.5), new optimum (0, 1).
        lp = solve(m.relaxed())
        self.assertAlmostEqual(lp.lp_certificate.row_upper_marginals["limit"], 0)
        result = plan(m, [Intervention("row_upper", "limit", 1)], budget=2)
        self.assertEqual(result["auxiliary_calls"], 1)
        self.assertEqual(result["calls"], 2)
        self.assertAlmostEqual(result["best_net_gain"], 1)
        self.assertGreaterEqual(result["candidates"][0]["upper_bound"], 1 - 1e-6)
