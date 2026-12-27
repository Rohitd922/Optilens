import json
import unittest
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from optilens import (LinearModel, ModelBuilder, certify, solve, activities, compare_row_change,
                     diagnose, feasibility_relaxation, find_conflict, recession_direction, structure)
from optilens.benchmarks import (transportation, facility_location, capacitated_facility, lot_sizing,
                                seeded_transportation, seeded_facility, infeasible_supply, unbounded_procurement,
                                production_mix, run_benchmarks)


class ModelTests(unittest.TestCase):
    def test_json_roundtrip_sparse(self):
        model = transportation()
        restored = LinearModel.from_json(model.to_json())
        self.assertEqual(model.to_dict(), restored.to_dict())
        self.assertEqual(restored.A.nnz, 12)

    def test_wrong_version(self):
        d = transportation().to_dict()
        d["schema_version"] = 900
        with self.assertRaises(ValueError):
            LinearModel.from_dict(d)

    def test_invalid_bounds(self):
        b = ModelBuilder("invalid")
        b.var("x", lower=1, upper=0)
        with self.assertRaises(ValueError):
            b.build()

    def test_duplicate_names(self):
        b = ModelBuilder("invalid")
        b.var("x")
        with self.assertRaises(ValueError):
            b.var("x")

    def test_missing_variable(self):
        b = ModelBuilder("invalid")
        with self.assertRaises(ValueError):
            b.row("r", {"missing": 1})

    def test_invalid_coefficient(self):
        b = ModelBuilder("invalid")
        b.var("x", cost=np.nan)
        with self.assertRaises(ValueError):
            b.build()

    def test_binary_bounds(self):
        b = ModelBuilder("invalid")
        b.var("x", lower=-1, domain="B")
        with self.assertRaises(ValueError):
            b.build()

    def test_perturbation_does_not_mutate_parent(self):
        m = transportation()
        new = m.with_row_bounds("supply_0", upper=10)
        self.assertEqual(m.row_upper[0], 5)
        self.assertEqual(new.row_upper[0], 10)
        with self.assertRaises(ValueError):
            m.c[0] = 99


class SolverTests(unittest.TestCase):
    def check_optimal(self, m, expected):
        r = solve(m)
        self.assertEqual(r.status, "optimal", r.message)
        self.assertAlmostEqual(r.objective, expected)
        self.assertTrue(r.feasibility.feasible)
        if not m.is_mip:
            self.assertTrue(r.lp_certificate.verified)
        else:
            self.assertIsNone(r.lp_certificate)
            self.assertAlmostEqual(r.best_bound, expected)
        return r

    def test_transportation(self):
        r = self.check_optimal(transportation(), 43)
        np.testing.assert_allclose(r.x, [4, 1, 0, 0, 3, 4], atol=1e-6)

    def test_facility(self):
        m, expected = facility_location()
        self.check_optimal(m, expected)

    def test_capacitated_facility(self):
        m, expected = capacitated_facility()
        self.check_optimal(m, expected)

    def test_lot_sizing(self):
        m, expected = lot_sizing()
        self.check_optimal(m, expected)

    def test_seeded_transportation(self):
        m, upper = seeded_transportation()
        r = solve(m)
        self.assertEqual(r.status, "optimal")
        self.assertTrue(r.lp_certificate.verified)
        self.assertLessEqual(r.objective, upper)

    def test_seeded_capacitated_facility(self):
        m, upper = seeded_facility()
        r = solve(m)
        self.assertEqual(r.status, "optimal")
        self.assertTrue(r.feasibility.feasible)
        self.assertAlmostEqual(r.objective, r.best_bound)
        self.assertLessEqual(r.objective, upper)

    def test_max_marginals(self):
        r = self.check_optimal(production_mix(), 1700)
        self.assertAlmostEqual(r.lp_certificate.row_upper_marginals["labor"], 15)
        self.assertAlmostEqual(r.lp_certificate.row_upper_marginals["demand_A"], 5)
        self.assertAlmostEqual(r.lp_certificate.row_upper_marginals["material"], 0)

    def test_lower_row_dual_and_offset(self):
        b = ModelBuilder("min", offset=5)
        b.var("x", cost=3)
        b.row("min_x", {"x": 1}, lower=4)
        r = self.check_optimal(b.build(), 17)
        self.assertAlmostEqual(r.lp_certificate.row_lower_marginals["min_x"], 3)
        self.assertAlmostEqual(r.lp_certificate.dual_objective, 17)

    def test_ranged_row_min_and_max(self):
        for sense, value, side in [("min", 2, "lower"), ("max", 5, "upper")]:
            b = ModelBuilder("ranged", sense=sense)
            b.var("x", cost=1, lower=-np.inf)
            b.row("range", {"x": 1}, lower=2, upper=5)
            r = self.check_optimal(b.build(), value)
            self.assertEqual(getattr(r.lp_certificate, f"row_{side}_marginals")["range"], 1)

    def test_equality_with_free_variable(self):
        b = ModelBuilder("free", sense="max")
        b.var("x", cost=4, lower=-np.inf)
        b.row("eq", {"x": 1}, lower=-2, upper=-2)
        r = self.check_optimal(b.build(), -8)
        self.assertEqual(r.lp_certificate.row_equality_marginals["eq"], 4)

    def test_bound_only_model_and_reduced_cost(self):
        b = ModelBuilder("bounds", sense="max")
        b.var("x", cost=2, upper=5)
        r = self.check_optimal(b.build(), 10)
        self.assertEqual(r.lp_certificate.var_upper_marginals["x"], 2)
        self.assertEqual(r.lp_certificate.reduced_costs["x"], 2)

    def test_mip_max_offset_bound(self):
        b = ModelBuilder("mip", sense="max", offset=10)
        b.var("x", cost=3, upper=3, domain="I")
        b.row("r", {"x": 1}, upper=2.5)
        self.check_optimal(b.build(), 16)

    def test_integrality_independent_check(self):
        b = ModelBuilder("integrality")
        b.var("x", domain="B")
        check = certify(b.build(), [0.5])
        self.assertFalse(check.feasible)
        self.assertEqual(check.fractional_variables, {"x": .5})

    def test_row_and_bound_violation(self):
        check = certify(transportation(), [-1, 0, 0, 0, 0, 0])
        self.assertFalse(check.feasible)
        self.assertGreater(check.max_row_violation, 0)
        self.assertEqual(check.max_bound_violation, 1)

    def test_bad_candidate(self):
        with self.assertRaises(ValueError):
            certify(transportation(), [np.nan] * 6)

    def test_infeasible_status_no_solution(self):
        r = solve(infeasible_supply())
        self.assertEqual(r.status, "infeasible")
        self.assertIsNone(r.x)

    def test_unbounded_status_no_solution(self):
        r = solve(unbounded_procurement())
        self.assertEqual(r.status, "unbounded")
        self.assertIsNone(r.objective)


class DebuggerTests(unittest.TestCase):
    def test_activity(self):
        m = production_mix()
        rows = {r["name"]: r for r in activities(m, solve(m))}
        self.assertEqual(rows["labor"]["binding_sides"], ["upper"])
        self.assertAlmostEqual(rows["material"]["upper_slack"], 10)

    def test_exact_counterfactual_changes_marginal(self):
        m = production_mix()
        result = compare_row_change(m, "labor", upper=140)
        self.assertAlmostEqual(result["optimal_objective_change"], 500)
        self.assertAlmostEqual(result["baseline"]["lp_certificate"]["row_upper_marginals"]["labor"], 15)
        self.assertAlmostEqual(result["alternative"]["lp_certificate"]["row_upper_marginals"]["labor"], 10)
        self.assertAlmostEqual(compare_row_change(m, "labor", upper=180)["optimal_objective_change"], 700)

    def test_deletion_minimal_conflict(self):
        m = infeasible_supply()
        c = find_conflict(m)
        self.assertTrue(c.deletion_minimal)
        self.assertEqual(c.status, "infeasible")
        self.assertEqual(len(c.items), 5)
        for item in c.items:
            self.assertEqual(item["kind"], "row")
            trial = m.with_row_bounds(item["name"], lower=-np.inf, upper=np.inf)
            self.assertEqual(solve(trial).status, "optimal")

    def test_budget_limited_conflict_is_not_certified_minimal(self):
        c = find_conflict(infeasible_supply(), max_calls=1)
        self.assertEqual(c.status, "infeasible")
        self.assertFalse(c.deletion_minimal)
        self.assertEqual(c.solve_calls, 1)

    def test_bound_in_conflict(self):
        b = ModelBuilder("bound_conflict")
        b.var("x", upper=1)
        b.row("demand", {"x": 1}, lower=2)
        c = find_conflict(b.build())
        self.assertTrue(c.deletion_minimal)
        self.assertEqual({(i["kind"],i["name"]) for i in c.items},
                         {("row","demand"), ("upper_bound","x")})

    def test_mip_domain_conflict(self):
        b = ModelBuilder("integer_conflict")
        b.var("x", domain="B")
        b.row("fractional_requirement", {"x": 1}, lower=0.5, upper=0.5)
        m = b.build()
        self.assertEqual(solve(m.relaxed()).status, "optimal")
        c = find_conflict(m)
        self.assertTrue(c.deletion_minimal)
        self.assertEqual(c.items, [{"kind":"row","name":"fractional_requirement"}])

    def test_feasibility_relaxation(self):
        r = feasibility_relaxation(infeasible_supply(),
                                   row_weights={"supply_1": 1})
        self.assertEqual(r["status"], "optimal")
        self.assertAlmostEqual(r["weighted_violation"], 2)
        self.assertEqual(r["changes"][0]["proposed_bound"], 7)
        self.assertFalse(r["original_feasibility"]["feasible"])

    def test_unrepairable_hard_rows(self):
        r = feasibility_relaxation(infeasible_supply(), row_weights={})
        self.assertEqual(r["status"], "infeasible")
        self.assertIsNone(r["weighted_violation"])

    def test_ray_is_improving_and_remains_feasible(self):
        m = unbounded_procurement()
        r = recession_direction(m)
        self.assertEqual(r["status"], "improving_ray")
        self.assertAlmostEqual(r["objective_slope"], 3)
        base = np.array([r["base"][v] for v in m.var_names])
        d = np.array([r["direction"][v] for v in m.var_names])
        self.assertTrue(certify(m, base + 1000*d).feasible)
        self.assertAlmostEqual(m.objective(base + 1000*d) - m.objective(base), 3000)

    def test_mip_ray_not_claimed(self):
        m, _ = facility_location()
        self.assertEqual(recession_direction(m)["status"], "unsupported")

    def test_structure_empty_row(self):
        b = ModelBuilder("bad")
        b.var("x")
        b.row("empty", {}, lower=1)
        out = structure(b.build())
        self.assertEqual(out["contradictory_empty_rows"], ["empty"])
        self.assertEqual(out["unconstrained_columns"], ["x"])

    def test_mip_relaxation_gap(self):
        b = ModelBuilder("gap", sense="max")
        b.var("x", cost=1, domain="B")
        b.row("capacity", {"x": 1}, upper=.5)
        out = diagnose(b.build())
        self.assertEqual(out["solve"]["objective"], 0)
        self.assertEqual(out["absolute_integrality_gap"], .5)


class IntegrationTests(unittest.TestCase):
    def test_all_benchmarks(self):
        self.assertTrue(run_benchmarks()["all_passed"])

    def test_cli_json_round_trip(self):
        ex = subprocess.check_output([sys.executable, "-m", "optilens", "example", "production-mix"], text=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model.json"
            p.write_text(ex)
            result = subprocess.check_output([sys.executable, "-m", "optilens", "solve", str(p)], text=True)
            self.assertAlmostEqual(json.loads(result)["objective"], 1700)


if __name__ == "__main__":
    unittest.main()
