from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from optilens import (ExperimentHistory, Intervention, ModelBuilder, SolverConfig, SolveResult,
                      plan_experiments, resume_plan, solve)
from optilens.benchmarks import (capacitated_facility, facility_location, infeasible_supply,
                                 production_mix, transportation)
from optilens.engine_cli import main
from optilens.planning_benchmarks import run_planning_benchmarks


LABOR = Intervention("row_upper", "labor", 140, cost=40)
EXPAND = Intervention("coefficient", "capacity_3", -16, cost=1, variable="open_3")


class PlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "study.sqlite"

    def test_plan_history_and_replay(self):
        with ExperimentHistory(self.path) as h:
            h.run(production_mix(), config=SolverConfig(presolve=False, time_limit=10))
            choices = [Intervention("row_upper", "material", 120), LABOR]
            plan = plan_experiments(h, 1, choices, budget=2)
            self.assertEqual(plan["calls"], 1)
            self.assertEqual(plan["best_index"], 1)
            self.assertEqual(plan["best_net_gain"], 460)
            first, second = plan["candidates"]
            self.assertEqual(first["upper_bound"], 560)
            self.assertEqual(second["state"], "screened")
            self.assertEqual(h.get(first["run_id"])["config"], h.get(1)["config"])
        with ExperimentHistory(self.path) as h:
            self.assertEqual(plan, h.get_plan(1))
            self.assertEqual(h.list_plans()[0]["baseline_id"], 1)
            with patch("optilens.history.solve", side_effect=AssertionError):
                # A new implementation cost changes the decision, not the model.
                edit = Intervention("row_upper", "labor", 140, cost=550)
                updated = plan_experiments(h, 1, [edit], budget=0)
            self.assertEqual(updated["calls"], 0)
            self.assertEqual(updated["candidates"][0]["state"], "reused")
            self.assertEqual(updated["candidates"][0]["net_gain"], -50)
            self.assertIsNone(updated["best_index"])
            self.assertEqual(updated["best_net_gain"], 0)
            self.assertTrue(h.replay(plan["best_run_id"])["replay"]["outcome_matches"])
            self.assertEqual(plan, h.get_plan(1))

    def test_preexisting_database_and_corrupt_plan(self):
        with ExperimentHistory(self.path) as h:
            h.run(production_mix())
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TABLE plans")
            db.execute("DROP INDEX run_lookup")
        with ExperimentHistory(self.path) as h:
            self.assertEqual(plan_experiments(h, 1, [LABOR], budget=0)["calls"], 0)
            self.assertEqual(h.get(1)["objective"], 1700)
            with sqlite3.connect(self.path) as db:
                db.execute("UPDATE plans SET report = '{}'")
            with self.assertRaisesRegex(ValueError, "corrupt plan"):
                h.get_plan(1)

    def test_cache_requires_same_parent_and_settings(self):
        with ExperimentHistory(self.path) as h:
            m = production_mix()
            h.run(m)
            h.run(m)
            h.run(LABOR.apply(m), parent_id=2)
            h.run(LABOR.apply(m), parent_id=1, config=SolverConfig(presolve=False))
            plan = plan_experiments(h, 1, [LABOR], budget=0)
            self.assertEqual(plan["candidates"][0]["state"], "deferred")
            self.assertEqual(plan["regret_bound"], 560)
            self.assertIsNone(plan["best_run_id"])

    def test_mip_budget_and_reuse(self):
        with ExperimentHistory(self.path) as h:
            model = capacitated_facility()[0]
            h.run(model)
            choices = [EXPAND, Intervention("objective", "open_3", 9.5, cost=1)]
            with patch("optilens.history.solve", wraps=solve) as spy:
                a = plan_experiments(h, 1, choices, budget=2)
                self.assertEqual(spy.call_count, a["calls"])
                self.assertEqual(a["auxiliary_calls"], 1)
                self.assertEqual(a["best_net_gain"], 8.5)
                self.assertGreaterEqual(a["regret_bound"], 2.5)
                b = resume_plan(h, a["plan_id"], budget=1)
                self.assertEqual(b["previous_plan_id"], a["plan_id"])
                self.assertEqual(b["pricing_run_id"], a["pricing_run_id"])
                self.assertEqual(b["auxiliary_calls"], 0)
                self.assertEqual(spy.call_count, 3)
                self.assertEqual(b["best_net_gain"], 11)
                self.assertEqual(b["regret_bound"], 0)
            run = h.get(b["best_run_id"])
            self.assertEqual(run["parent_id"], 1)
            self.assertEqual(run["changes"][0]["kind"], "coefficient")
            self.assertEqual(run["objective"], 75)
            self.assertIsNone(run["result"]["lp_certificate"])
            self.assertEqual(h.model(run["run_id"]).row_upper[3], 0)

    def test_unknown_ceiling_and_nonoptimal_runs(self):
        with ExperimentHistory(self.path) as h:
            h.run(capacitated_facility()[0])
            preview = plan_experiments(h, 1, [EXPAND], budget=0)
            self.assertIsNone(preview["regret_bound"])
            with patch("optilens.history.solve", return_value=SolveResult("limit", "test", 0)) as spy:
                plan = plan_experiments(h, 1, [EXPAND], budget=2)
                self.assertEqual(spy.call_count, 2)
                self.assertIsNone(plan["regret_bound"])
                self.assertEqual(plan["candidates"][0]["state"], "unresolved")
                self.assertIsNone(plan["best_run_id"])
                self.assertEqual(len(h.list_runs()), 3)
            # No cached optimum. A single call goes straight to the integer model.
            retry = plan_experiments(h, 1, [EXPAND], budget=1)
            self.assertEqual(retry["best_net_gain"], 11)
            self.assertEqual(retry["auxiliary_calls"], 0)

    def test_inactive_binary_can_become_profitable(self):
        with ExperimentHistory(self.path) as h:
            original = h.run(facility_location()[0])
            self.assertEqual(original["result"]["x"][5], 0)
            plan = plan_experiments(h, 1, [Intervention("objective", "open_1", 6.5)], budget=1)
            self.assertEqual(plan["best_net_gain"], 3.5)
            self.assertEqual(plan["candidates"][0]["incumbent_gain"], 0)

    def test_unbounded_objective_does_not_become_a_recommendation(self):
        m = ModelBuilder("purchase")
        m.var("units", cost=1)
        with ExperimentHistory(self.path) as h:
            h.run(m.build())
            plan = plan_experiments(h, 1, [Intervention("objective", "units", -1)], budget=1)
            row = plan["candidates"][0]
            self.assertIsNone(row["upper_bound"])
            self.assertEqual(row["status"], "unbounded")
            self.assertIsNone(row["net_gain"])
            self.assertIsNone(plan["regret_bound"])

    def test_invalid_pool_writes_nothing(self):
        with ExperimentHistory(self.path) as h:
            h.run(transportation())
            valid = Intervention("row_upper", "supply_0", 10)
            for trial in (valid, Intervention("row_upper", "demand_0", 20),
                          Intervention("row_upper", "supply_0", 1),
                          Intervention("objective", "missing", 1),
                          Intervention("coefficient", "supply_0", 2, variable="ship_0_1")):
                with self.assertRaises(ValueError):
                    plan_experiments(h, 1, [valid, trial], budget=3)
            for budget in (True, -1, 1.5):
                with self.assertRaises(ValueError):
                    plan_experiments(h, 1, [valid], budget=budget)
            self.assertEqual(len(h.list_runs()), 1)
            self.assertEqual(h.list_plans(), [])
            h.run(infeasible_supply())
            with self.assertRaisesRegex(ValueError, "optimal baseline"):
                plan_experiments(h, 2, [valid], budget=3)
        for bad in (float("nan"), float("inf"), -1, True):
            with self.assertRaises(ValueError):
                Intervention("row_upper", "labor", 110, cost=bad)

    def test_cli(self):
        def cli(*args):
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(main(["history", str(self.path), *args]), 0)
                return json.loads(out.getvalue())

        with ExperimentHistory(self.path) as h:
            h.run(production_mix())
        path = self.path.with_suffix(".json")
        path.write_text(json.dumps([asdict(LABOR)]))
        plan = cli("plan", "1", str(path), "--budget", "1")
        path.unlink()
        self.assertEqual(plan["best_net_gain"], 460)
        self.assertEqual(cli("show-plan", "1"), plan)
        self.assertEqual(len(cli("plans")), 1)
        resumed = cli("resume-plan", "1", "--budget", "1")
        self.assertEqual(resumed["calls"], 0)
        self.assertEqual(resumed["best_edit"], plan["best_edit"])
        with self.assertRaises(SystemExit) as exc, redirect_stderr(StringIO()):
            cli("show-plan", "99")
        self.assertEqual(exc.exception.code, 2)

    def test_exhaustive_supply_chain_audit(self):
        report = run_planning_benchmarks(budget=3)
        self.assertEqual(report["total_candidates"], 63)
        self.assertTrue(report["all_passed"])
        self.assertEqual([round(c["oracle_best_net_gain"], 5) for c in report["cases"]],
                         [2, 3, 11, 1.5, 15, 26])
        self.assertLessEqual(report["total_calls"], 18)
        self.assertTrue(all(c["unresolved"] == 0 for c in report["cases"]))
