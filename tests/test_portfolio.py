from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from itertools import combinations, product
import json
from math import inf
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from optilens import (ExperimentHistory, Intervention, ModelBuilder, SolverConfig,
                      SolveResult, plan_portfolio, resume_plan, solve)
from optilens.benchmarks import capacitated_facility
from optilens.engine_cli import main
from optilens.portfolio import _select
from optilens.portfolio_benchmarks import _case, _greedy

EXPAND = Intervention("coefficient", "capacity_3", -16, 1, "open_3")
DISCOUNT = Intervention("objective", "open_3", 9.5, 1)


def _assignments():
    """No solver or model builder. Enumerate 4^6 assignments once for all 37 cases."""
    demand = (3, 4, 2, 5, 3, 4)
    capacity = (9, 10, 8, 12)
    fixed = (14, 16, 11, 19)
    shipping = ((2, 6, 3, 7, 5, 8), (5, 2, 6, 3, 7, 4),
                (7, 6, 2, 5, 1, 5), (4, 3, 4, 2, 5, 1))
    best = {ids: inf for k in range(3) for ids in combinations(range(8), k)}
    for a in product(range(4), repeat=6):
        loads = [0] * 4
        for i, d in zip(a, demand):
            loads[i] += d
        if any(loads[i] > capacity[i] + 4 for i in range(4)):
            continue
        required = {i for i in range(4) if loads[i] > capacity[i]}
        cost = sum(demand[j] * shipping[i][j] for j, i in enumerate(a))
        for ids in best:
            if required.issubset(ids):
                opening = sum(fixed[i] * (0.5 if i + 4 in ids else 1) for i in set(a))
                best[ids] = min(best[ids], cost + opening)
    return best


class PortfolioTests(unittest.TestCase):
    def test_all_facility_pairs(self):
        exact = _assignments()
        self.assertEqual([exact[i] for i in ((), (3,), (7,), (3, 7))], [87, 75, 77.5, 65.5])
        case = _case(capacitated_facility()[0], 4)
        self.assertTrue(case["passed"])
        self.assertEqual(case["interactions"], dict(positive=1, negative=1, additive=26,
                                                     minimum=-8, maximum=1))
        self.assertAlmostEqual(case["oracle_best_net_gain"], 19.5)
        with ExperimentHistory(":memory:") as h:
            h.run(capacitated_facility()[0])
            edits = [Intervention("coefficient", f"capacity_{i}", -q - 4, 1, f"open_{i}")
                     for i, q in enumerate((9, 10, 8, 12))]
            edits += [Intervention("objective", f"open_{i}", f / 2, 1)
                      for i, f in enumerate((14, 16, 11, 19))]
            with patch("optilens.history.solve", wraps=solve) as spy:
                p = plan_portfolio(h, 1, edits, budget=37, implementation_budget=2)
                self.assertEqual(spy.call_count, p["calls"])
            self.assertEqual(p["best_indices"], [3, 7])
            self.assertEqual(p["best_net_gain"], 19.5)
            self.assertEqual(p["regret_bound"], 0)
            self.assertEqual(len(p["candidates"]), 36)
            for r in p["candidates"]:
                gain = 87 - exact[tuple(r["indices"])] - r["cost"]
                self.assertLessEqual(r["incumbent_gain"], gain + 1e-6)
                self.assertGreaterEqual(r["upper_bound"], gain - 1e-6)
                if r["net_gain"] is not None:
                    self.assertAlmostEqual(r["net_gain"], gain)

    def test_series_bottlenecks_break_greedy(self):
        b = ModelBuilder("series", sense="max", offset=-9)
        b.var("flow", cost=100)
        b.var("other", cost=1)
        for label, var in (("a", "flow"), ("b", "flow"), ("c", "other")):
            b.row(label, {var: 1}, upper=0)
        edits = [Intervention("row_upper", label, 1) for label in "abc"]
        with ExperimentHistory(":memory:") as h:
            h.run(b.build())
            p = plan_portfolio(h, 1, edits, implementation_budget=0, budget=6)
            self.assertEqual(p["best_net_gain"], 100)
            self.assertEqual(p["best_indices"], [0, 1])
            self.assertEqual(p["regret_bound"], 0)
            gains = {(0,): 0, (1,): 0, (2,): 1, (0, 1): 100, (0, 2): 1, (1, 2): 1}
            self.assertEqual(_greedy(3, gains, 6), (1, 5, (2,)))

    def test_same_coordinate_joint_residual_and_three_edits(self):
        # A price and a box change multiply. Adding singleton ceilings would miss the interaction.
        for sign, sense in ((1, "max"), (-1, "min")):
            b = ModelBuilder("joint", sense=sense, offset=13)
            b.var("x", cost=sign, upper=1)
            b.row("cap", {"x": 2}, upper=4)
            edits = [Intervention("var_upper", "x", 4, 0.1),
                     Intervention("objective", "x", 2 * sign, 0.2),
                     Intervention("coefficient", "cap", 1, 0, "x")]
            with ExperimentHistory(":memory:") as h:
                h.run(b.build())
                p = plan_portfolio(h, 1, edits, budget=7, max_size=3, implementation_budget=0.3)
                self.assertEqual(len(p["candidates"]), 7)
                self.assertAlmostEqual(p["best_net_gain"], 6.7)
                self.assertEqual(p["best_indices"], [0, 1, 2])
                self.assertEqual(p["best_cost"], 0.3)
                self.assertEqual(p["regret_bound"], 0)
                p = plan_portfolio(h, 1, edits, budget=0, max_size=3, implementation_budget=0.29)
                self.assertFalse(any({0, 1} <= set(r["indices"]) for r in p["candidates"]))

    def test_conflicts_and_do_nothing(self):
        b = ModelBuilder("cap", sense="max")
        b.var("x", cost=1, upper=5)
        b.row("row", {"x": 1}, upper=2)
        edits = [Intervention("row_upper", "row", u, 10) for u in (3, 4)]
        edits += [Intervention("var_lower", "x", -1, 10),
                  Intervention("coefficient", "row", 0.5, 10, "x")]
        with ExperimentHistory(":memory:") as h:
            h.run(b.build())
            p = plan_portfolio(h, 1, edits, budget=5, implementation_budget=30,
                               max_size=3, conflicts=[(3, 0)])
            self.assertEqual(p["conflicts"], [[0, 1], [0, 3], [2, 3]])
            self.assertEqual({tuple(r["indices"]) for r in p["candidates"]},
                             {(0,), (1,), (2,), (3,), (0, 2), (1, 2), (1, 3)})
            self.assertEqual((p["best_indices"], p["best_cost"], p["best_net_gain"]), ([], 0, 0))
            self.assertEqual(p["calls"], 0)
            for cap, size in ((0, 2), (50, 0)):
                empty = plan_portfolio(h, 1, edits, budget=3, implementation_budget=cap, max_size=size)
                self.assertEqual(empty["candidates"], [])
                self.assertEqual(empty["regret_bound"], 0)

    def test_validation_precedes_solves(self):
        with ExperimentHistory(":memory:") as h:
            h.run(capacitated_facility()[0])
            for args in (dict(conflicts=[(0, 0)]), dict(conflicts=[(1, 2)]),
                         dict(max_size=True), dict(max_size=-1), dict(budget=1.2),
                         dict(implementation_budget=inf), dict(implementation_budget=-1),
                         dict(candidates=[EXPAND, replace(EXPAND, cost=2)])):
                with self.assertRaises(ValueError):
                    plan_portfolio(h, 1, **(dict(candidates=[EXPAND, DISCOUNT], budget=3,
                                                 implementation_budget=2) | args))
            self.assertEqual(len(h.list_runs()), 1)
            self.assertEqual(h.list_plans(), [])

    def test_resume_reprice_and_cache_isolation(self):
        with ExperimentHistory(":memory:") as h:
            m = capacitated_facility()[0]
            h.run(m)
            h.run(m)
            joint = EXPAND.apply(DISCOUNT.apply(m))
            h.run(joint, parent_id=2)
            h.run(joint, parent_id=1, config=SolverConfig(presolve=False))
            p = plan_portfolio(h, 1, [EXPAND, DISCOUNT], budget=0, implementation_budget=2)
            self.assertIsNone(p["regret_bound"])
            self.assertIsNone(p["best_run_id"])
            first = resume_plan(h, p["plan_id"], budget=2)
            self.assertEqual(first["auxiliary_calls"], 1)
            second = resume_plan(h, first["plan_id"], budget=3)
            self.assertEqual(second["pricing_run_id"], first["pricing_run_id"])
            self.assertEqual(second["previous_plan_id"], first["plan_id"])
            self.assertEqual(second["auxiliary_calls"], 0)
            self.assertEqual(h.get_plan(p["plan_id"]), p)
            run = h.get(second["best_run_id"])
            self.assertEqual(run["parent_id"], 1)
            self.assertEqual(len(run["changes"]), 2)
            self.assertTrue(h.replay(run["run_id"])["replay"]["outcome_matches"])
            updated = plan_portfolio(h, 1, [replace(DISCOUNT, cost=2), EXPAND],
                                     budget=0, implementation_budget=3)
            self.assertEqual(updated["best_net_gain"], 18.5)
            self.assertEqual(updated["best_run_id"], run["run_id"])

    def test_failed_pricing_and_failed_child_are_charged(self):
        with ExperimentHistory(":memory:") as h:
            h.run(capacitated_facility()[0])
            with patch("optilens.history.solve", return_value=SolveResult("limit", "test", 0)) as spy:
                p = plan_portfolio(h, 1, [EXPAND], budget=2, implementation_budget=1)
            self.assertEqual(spy.call_count, 2)
            self.assertEqual(p["calls"], 2)
            self.assertIsNone(p["regret_bound"])
            self.assertEqual(p["candidates"][0]["state"], "unresolved")
            self.assertEqual(p["best_indices"], [])
            self.assertEqual(resume_plan(h, p["plan_id"], budget=1)["best_net_gain"], 11)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, path = Path(tmp) / "p.db", Path(tmp) / "choices.json"
            with ExperimentHistory(db) as h:
                h.run(capacitated_facility()[0])
            path.write_text(json.dumps([asdict(EXPAND), asdict(DISCOUNT)]))
            def cli(*args):
                with redirect_stdout(StringIO()) as out:
                    self.assertEqual(main(["history", str(db), *args]), 0)
                    return json.loads(out.getvalue())
            p = cli("portfolio", "1", str(path), "--budget", "1", "--implementation-budget", "2",
                    "--conflict", "0", "1")
            path.unlink()
            q = cli("resume-plan", str(p["plan_id"]), "--budget", "3")
            self.assertEqual(q["conflicts"], [[0, 1]])
            self.assertEqual(q["best_net_gain"], 11)


class SelectionTests(unittest.TestCase):
    def test_minimax_against_every_batch_and_corner(self):
        rng = random.Random(2026)
        for n in range(1, 7):
            for _ in range(6):
                intervals = [sorted(rng.sample(range(-4, 13), 2)) for i in range(n)]
                incumbent = rng.randrange(5)
                corners = list(product(*intervals))
                def regret(batch):
                    return max(max(0, max(v) - max([incumbent] + [v[i] for i in batch]))
                               for v in corners)
                for k in range(n + 1):
                    rows = [dict(indices=(i,), state="deferred", upper_bound=u, incumbent_gain=l)
                            for i, (l, u) in enumerate(intervals)]
                    risk = _select(rows, incumbent, k)
                    chosen = [r["indices"][0] for r in rows if r["planned"]]
                    self.assertEqual(len(chosen), k)
                    self.assertEqual(regret(chosen), risk)
                    self.assertEqual(risk, min(map(regret, combinations(range(n), k))))
