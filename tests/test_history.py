from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from optilens import (ExperimentHistory, ModelBuilder, SolverConfig, SolveResult,
                      certify, model_changes, solve)
from optilens.benchmarks import (facility_location, production_mix, run_benchmarks,
                                 transportation, unbounded_procurement)
from optilens.engine_cli import main


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "experiments.sqlite"

    def test_snapshot_identity_and_branching(self):
        model = production_mix()
        with ExperimentHistory(self.path) as history:
            original = history.run(model)
            same = history.run(replace(model, offset=0, var_lower=[-0., 0.]),
                               parent_id=1, config=SolverConfig(presolve=False))
            self.assertEqual(original["model_id"], same["model_id"])
            self.assertEqual(same["changes"], [])
            self.assertNotEqual(original["config"], same["config"])
            original["result"]["x"].clear()
        with ExperimentHistory(self.path) as history:
            self.assertEqual(history.model(1).to_dict(), model.to_dict())
            self.assertEqual(len(history.get(1)["result"]["x"]), 2)
            left = history.change(1, "labor", upper=120)
            right = history.change(1, "labor", upper=140)
            self.assertNotEqual(left["model_id"], right["model_id"])
            self.assertEqual([r["parent_id"] for r in history.list_runs()], [None, 1, 1, 1])
            self.assertEqual(history.model(1).row_upper[0], 100)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM models").fetchone()[0], 3)

    def test_replay_pair_with_saved_settings(self):
        config = SolverConfig(time_limit=12, tol=1e-7, presolve=False, mip_rel_gap=0.01)
        with ExperimentHistory(self.path) as history:
            history.run(production_mix(), config=config)
            alt = history.change(1, "labor", upper=140)
            self.assertEqual(alt["changes"], [{"kind": "row_upper", "name": "labor",
                                              "before": 100, "after": 140}])
            self.assertEqual(alt["optimal_objective_change"], 500)
        with ExperimentHistory(self.path) as history, patch("optilens.history.solve", wraps=solve) as spy:
            replay = history.replay(2)
            self.assertEqual([c.kwargs for c in spy.call_args_list], [asdict(config)] * 2)
            self.assertEqual(history.get(2), alt)
            self.assertEqual(replay["parent_id"], 3)
            self.assertEqual(history.get(3)["replay_of"], 1)
            self.assertEqual(replay["replay_of"], 2)
            self.assertEqual(replay["model_id"], alt["model_id"])
            self.assertEqual(replay["optimal_objective_change"], 500)
            self.assertTrue(replay["replay"]["baseline_matches"])
            self.assertTrue(replay["replay"]["outcome_matches"])
            self.assertEqual(replay["result"]["lp_certificate"]["row_upper_marginals"]["labor"], 10)

    def test_facility_closure_replay(self):
        model, _ = facility_location()
        with ExperimentHistory(self.path) as history:
            base = history.run(model)
            history.run(model.with_var_bounds("open_2", upper=0), parent_id=base["run_id"])
            replay = history.replay(2)
            self.assertEqual(replay["changes"], [{"kind": "var_upper", "name": "open_2",
                                                  "before": 1, "after": 0}])
            self.assertAlmostEqual(replay["optimal_objective_change"], 3)
            self.assertAlmostEqual(replay["result"]["best_bound"], 27)
            self.assertIsNone(replay["result"]["lp_certificate"])

    def test_named_math_changes(self):
        model = facility_location()[0]
        costs = model.c.copy()
        costs[0] += 2
        changed = model.with_var_bounds("open_0", upper=0).with_objective(costs, sense="max", offset=5)
        altered = changed.A.copy()
        altered[0, 0] = 0
        alt = replace(changed.relaxed(), A=altered)
        with ExperimentHistory(self.path) as history:
            history.run(model)
            run = history.run(alt, parent_id=1)
            self.assertEqual(history.model(2).to_dict(), alt.to_dict())
            self.assertEqual({c["kind"] for c in run["changes"]},
                             {"var_upper", "domain", "objective_coefficient", "sense",
                              "offset", "coefficient"})
            self.assertIn({"kind": "coefficient", "row": "link_0_0", "var": "open_0",
                           "before": -1, "after": 0}, run["changes"])

    def test_reordering_and_structural_changes(self):
        b = ModelBuilder("production_mix", sense="max")
        b.var("B", cost=30)
        b.var("A", cost=20)
        b.var("C")
        b.row("material", {"A": 1, "B": 1}, upper=80)
        b.row("labor", {"B": 2, "A": 1}, upper=100)
        diff = model_changes(production_mix(), b.build())
        self.assertEqual({c["kind"] for c in diff}, {"var_order", "row_order", "row", "var", "coefficient"})
        self.assertEqual([c["row"] for c in diff if c["kind"] == "coefficient"], ["demand_A"])

    def test_nonoptimal_results_and_recovery(self):
        with ExperimentHistory(self.path) as history:
            history.run(transportation())
            bad = history.change(1, "supply_1", upper=5)
            self.assertEqual(bad["status"], "infeasible")
            self.assertIsNone(bad["optimal_objective_change"])
            fixed = history.change(2, "supply_1", upper=7)
            self.assertEqual(fixed["objective"], 43)
            self.assertIsNone(fixed["optimal_objective_change"])
            self.assertEqual(history.replay(3)["changes"], fixed["changes"])
            ray = history.run(unbounded_procurement())
            self.assertEqual(ray["status"], "unbounded")
            self.assertIsNone(ray["result"]["lp_certificate"])
            self.assertTrue(history.replay(ray["run_id"])["replay"]["outcome_matches"])

    def test_replay_detects_disagreement(self):
        with ExperimentHistory(self.path) as history:
            history.run(transportation())
            limited = SolveResult("limit", "test", 1.0, objective=44.0)
            with patch("optilens.history.solve", return_value=limited):
                run = history.replay(1)
                self.assertFalse(run["replay"]["outcome_matches"])
                self.assertIsNone(history.change(1, "supply_1", upper=8)["optimal_objective_change"])
            self.assertEqual(history.get(1)["status"], "optimal")

    def test_invalid_input_never_adds_a_run(self):
        with ExperimentHistory(self.path) as history:
            history.run(transportation())
            with self.assertRaises(KeyError):
                history.replay(42)
            with self.assertRaises(ValueError):
                history.change(1, "demand_0", upper=1)
            with self.assertRaises(ValueError):
                history.run(transportation(), config=SolverConfig(tol=0))
            with self.assertRaises(ValueError):
                history.change(1, "demand_0")
            self.assertEqual(len(history.list_runs()), 1)

    def test_both_replay_records_roll_back_on_insert_failure(self):
        with ExperimentHistory(self.path) as history:
            history.run(production_mix())
            history.change(1, "labor", upper=140)
            with sqlite3.connect(self.path) as db:
                db.execute("""CREATE TRIGGER fail_second BEFORE INSERT ON runs
                              WHEN NEW.replay_of = 2 BEGIN SELECT RAISE(ABORT, 'test'); END""")
            with self.assertRaises(sqlite3.IntegrityError):
                history.replay(2)
            self.assertEqual(len(history.list_runs()), 2)

    def test_reject_corrupt_records_and_unknown_version(self):
        with ExperimentHistory(self.path) as history:
            history.run(transportation())
            with sqlite3.connect(self.path) as db:
                db.execute("UPDATE models SET snapshot = '{}'")
            with self.assertRaisesRegex(ValueError, "snapshot"):
                history.replay(1)
            with sqlite3.connect(self.path) as db:
                db.execute("UPDATE runs SET details = '{}'")
                db.execute("PRAGMA user_version = 99")
            with self.assertRaisesRegex(ValueError, "corrupt run"):
                history.get(1)
        with self.assertRaisesRegex(ValueError, "schema"):
            ExperimentHistory(self.path)

    def test_benchmark_replay_across_reopen(self):
        with ExperimentHistory(self.path) as history:
            results = run_benchmarks(history=history)
            self.assertTrue(results["all_passed"])
            self.assertEqual(len(history.list_runs()), 6)
        with ExperimentHistory(self.path) as history:
            for case in results["cases"]:
                run = history.replay(case["run_id"])
                self.assertTrue(run["replay"]["outcome_matches"], case["name"])
                self.assertEqual(run["model_id"], case["model_id"])
                model = history.model(run["run_id"])
                evidence = run["result"]
                self.assertTrue(certify(model, evidence["x"]).feasible)
                self.assertTrue(evidence["feasibility"]["feasible"])
                if model.is_mip:
                    self.assertIsNone(evidence["lp_certificate"])
                    self.assertAlmostEqual(evidence["best_bound"], case["objective"])
                    self.assertAlmostEqual(evidence["mip_gap"], 0)
                else:
                    self.assertTrue(evidence["lp_certificate"]["verified"])

    def test_cli_round_trip_without_source(self):
        def cli(*args, code=0):
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(main(["history", str(self.path), *args]), code)
                return json.loads(out.getvalue())

        source = self.path.with_suffix(".json")
        source.write_text(transportation().to_json())
        cli("run", str(source), "--tol", "1e-5", "--no-presolve")
        child = cli("run", str(source), "--parent", "1", "--time-limit", "20")
        self.assertEqual(child["config"]["tol"], 1e-5)
        self.assertFalse(child["config"]["presolve"])
        source.unlink()
        cli("change", "2", "supply_1", "--upper", "5", code=1)
        self.assertEqual(cli("show", "3")["status"], "infeasible")
        self.assertEqual(cli("model", "2"), transportation().to_dict())
        self.assertTrue(cli("replay", "3")["replay"]["outcome_matches"])
        self.assertEqual(len(cli("list")), 5)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            cli("show", "999")
        self.assertEqual(caught.exception.code, 2)
