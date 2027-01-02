"""The operating relaxation order must never relax implementation rules."""
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

from optilens import (ExperimentHistory, Intervention, ModelBuilder, SolveResult,
                      plan_portfolio, resume_plan, solve)
from optilens.benchmarks import capacitated_facility, seeded_facility
from optilens.multi import _family
from optilens.planning_benchmarks import _alternatives
from optilens.portfolio import _apply, _conflicts, _portfolios
from optilens.transfer import Tiers, covered_edits, envelope_indices
from optilens.transfer_benchmarks import case


def _edits(m):
    full = [e for e, _ in _alternatives(m)]
    return full + [replace(e, value=e.value + 2, cost=0.5)
                   for e in full if e.kind == "coefficient"]


def _plan(h, edits, k, **kwargs):
    return plan_portfolio(h, 1, edits, strategy="tiered", implementation_budget=2,
                          budget=k, **kwargs)


class TierTests(unittest.TestCase):
    def test_every_implied_containment_by_integer_enumeration(self):
        b = ModelBuilder("opposite rows")
        b.var("x", upper=2, domain="I")
        b.var("y", lower=1, upper=2, domain="I")
        b.row("a", {"x": 2, "y": 1}, upper=4)
        b.row("b", {"x": -2, "y": 1}, lower=-2)
        m = b.build()
        edits = [Intervention(kind, name, v, variable=var) for kind, name, var, values in (
            ("var_upper", "x", None, (4, 3)), ("var_lower", "y", None, (-1, 0)),
            ("row_upper", "a", None, (5, 6)), ("row_lower", "b", None, (-4, -3)),
            ("coefficient", "a", "x", (0, 1)), ("coefficient", "b", "x", (-1, 0)),
            ("var_lower", "x", None, (-1,)), ("objective", "x", None, (1,)))
                 for v in values]
        blocked = _conflicts(m, edits, [])
        pools = list(_portfolios(edits, 2, 2, blocked))
        tiers = Tiers(m, pools, edits)
        self.assertEqual(tiers.chains, [[1, 0], [3, 2], [4, 5], [7, 6], [9, 8], [10, 11], [12]])
        self.assertFalse(envelope_indices(pools, edits, blocked, tiers))
        feasible = {}
        for ids, _ in pools:
            child = _apply(m, edits, ids)
            feasible[ids] = {(x, y) for x, y in product(range(-1, 5), range(-1, 3))
                             if child.var_lower[0] <= x <= child.var_upper[0]
                             and child.var_lower[1] <= y <= 2
                             and child.A[0, 0]*x + y <= child.row_upper[0]
                             and child.A[1, 0]*x + y >= child.row_lower[1]}
        for source in feasible:
            covered = covered_edits(source, edits, tiers)
            for target in feasible:
                if set(target) - {13} <= covered:
                    self.assertLessEqual(feasible[target], feasible[source])

    def test_cached_bound_direction_fees_and_witness(self):
        for sense, sign in (("min", -1), ("max", 1)):
            b = ModelBuilder("tier direction", sense, offset=23)
            b.var("x", cost=sign, domain="I", upper=0)
            m = b.build()
            edits = [Intervention("var_upper", "x", 2, 0.5),
                     Intervention("var_upper", "x", 4, 1),
                     Intervention("objective", "x", sign*3, 1),
                     Intervention("var_upper", "x", 8, 3)]
            with ExperimentHistory(":memory:") as h:
                h.run(m)
                h.run(edits[0].apply(m), parent_id=1)
                p = _plan(h, edits, 0)
                self.assertEqual(p["structural_tiers"], [[0, 1]])
                self.assertIsNone(p["regret_bound"])
                strong = next(r for r in p["candidates"] if r["indices"] == [1])
                self.assertIsNone(strong["upper_bound"])
                self.assertEqual(strong["incumbent_gain"], 1)
                source = h.run(edits[1].apply(m), parent_id=1)
                q = resume_plan(h, p["plan_id"], budget=0)
                weak = next(r for r in q["candidates"] if r["indices"] == [0, 2])
                # x=4 is infeasible at the weak tier. The earlier x=2 is feasible.
                self.assertEqual(weak["incumbent_gain"], 4.5)
                self.assertEqual(weak["floor_run_id"], 2)
                self.assertEqual(weak["upper_bound"], 4.5)
                self.assertEqual(q["calls"], 0)
                self.assertEqual(q["best_run_id"], source["run_id"])

    def test_reprice_a_stronger_discounted_source_on_the_target_box(self):
        for sense, sign in (("min", -1), ("max", 1)):
            b = ModelBuilder("discount", sense, offset=17)
            b.var("x", cost=sign, upper=0, domain="I")
            m = b.build()
            edits = [Intervention("var_upper", "x", 4), Intervention("var_upper", "x", 2),
                     Intervention("objective", "x", sign*2), Intervention("objective", "x", sign*3)]
            with ExperimentHistory(":memory:") as h:
                h.run(m)
                source = h.run(_apply(m, edits, (0, 2)), parent_id=1)
                p = _plan(h, edits, 0)
                target = next(r for r in p["candidates"] if r["indices"] == [1, 3])
                # Source gains 8. The extra dollar can apply to at most two units.
                self.assertEqual(target["upper_bound"], 10)
                self.assertEqual(target["upper_run_id"], source["run_id"])
                self.assertEqual(target["incumbent_gain"], 0)
                self.assertEqual(p["calls"], 0)

    def test_one_cell_separation_and_source_id(self):
        b = ModelBuilder("many tiers", "max")
        b.var("x", cost=1, domain="B")
        b.row("cap", {"x": 1}, upper=0.25)
        edits = [Intervention("row_upper", "cap", i/16) for i in range(5, 15)]
        for strategy, calls in (("multi", 11), ("tiered", 2)):
            with ExperimentHistory(":memory:") as h:
                h.run(b.build())
                p = plan_portfolio(h, 1, edits, budget=50, implementation_budget=0,
                                   strategy=strategy)
                self.assertEqual((p["calls"], p["regret_bound"]), (calls, 0))
                self.assertIsNone(p["best_run_id"])
                if strategy == "tiered":
                    self.assertEqual(p["candidates"][0]["indices"], [9])
                    self.assertEqual({r["upper_run_id"] for r in p["candidates"][1:]}, {3})

    def test_auxiliary_conflicts_and_no_failed_evidence(self):
        m = capacitated_facility()[0]
        edits = _edits(m)
        blocked = _conflicts(m, edits, [(0, 11)])
        pools = list(_portfolios(edits, 2, 2, blocked))
        tiers = Tiers(m, pools, edits)
        top = envelope_indices(pools, edits, blocked, tiers)
        self.assertEqual(top, (0, 1, 2, 3))
        with ExperimentHistory(":memory:") as h:
            h.run(m)
            with patch("optilens.history.solve", return_value=SolveResult("limit", "limit", 0)):
                p = _plan(h, edits, 3)
                self.assertEqual((p["calls"], p["auxiliary_calls"]), (3, 1))
                self.assertIsNone(p["regret_bound"])
                self.assertIsNone(p["best_run_id"])
            run = h.run(_apply(m, edits, top), parent_id=1)
            groups = _family(m, edits, {ids for ids, _ in pools}, blocked, top, run, tiers)
            self.assertNotIn((0, 1, 2, 11), groups)
            self.assertIn((0, 1, 2), groups)
            p = _plan(h, edits, 2, max_auxiliary=0)
            self.assertEqual(p["auxiliary_calls"], 0)
            self.assertEqual(p["envelope_run_id"], run["run_id"])

    def test_joint_and_independent_oracle(self):
        report = case(capacitated_facility()[0], tiers=True, strategies=("tiered",), budgets=(4,))
        self.assertEqual(report["admissible"], 74)
        self.assertEqual(report["integrated"]["gain"], 19.5)
        self.assertEqual(report["trials"]["tiered_4"]["calls"], 3)
        self.assertTrue(report["trials"]["tiered_4"]["certified"])

    def test_coverage_is_not_a_certificate(self):
        m = seeded_facility(5, 12, 104)[0]
        with ExperimentHistory(":memory:") as h:
            h.run(m)
            with patch("optilens.history.solve", wraps=solve) as spy:
                p = _plan(h, _edits(m), 4)
                batch = p["relaxation_batch"]
                self.assertEqual(batch["planned_coverage"], batch["targets"])
                self.assertEqual((p["best_net_gain"], p["regret_bound"]), (37.5, 10))
                q = resume_plan(h, p["plan_id"], budget=1)
                self.assertEqual((q["best_net_gain"], q["regret_bound"]), (47.5, 0))
                self.assertEqual(spy.call_count, 5)
