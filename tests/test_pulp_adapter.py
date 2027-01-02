import importlib.util
import unittest
from optilens import from_pulp_model, solve

PULP = importlib.util.find_spec("pulp") is not None


@unittest.skipUnless(PULP, "optional PuLP dependency not installed")
class PuLPAdapterTests(unittest.TestCase):
    def test_mip_matches_cbc_with_objective_constant(self):
        import pulp
        p = pulp.LpProblem("existing_model", pulp.LpMaximize)
        x = pulp.LpVariable("x", lowBound=0, upBound=5, cat="Integer")
        y = pulp.LpVariable("y", cat="Binary")
        p += 3*x + 2*y + 7
        p += x + 2*y <= 5, "capacity"
        p += x >= 1, "demand"
        m = from_pulp_model(p)
        r = solve(m)
        self.assertEqual(m.domains, ("I", "B"))
        self.assertEqual(r.status, "optimal")
        self.assertEqual(r.objective, 22)
        cbc = pulp.PULP_CBC_CMD(msg=False)
        if cbc.available():
            p.solve(cbc)
            self.assertAlmostEqual(r.objective, pulp.value(p.objective))

    def test_lp_free_variable_and_equality(self):
        import pulp
        p = pulp.LpProblem("free", pulp.LpMinimize)
        x = pulp.LpVariable("x", lowBound=None, upBound=None)
        p += 2*x - 4
        p += x == -3, "equal"
        m = from_pulp_model(p)
        self.assertEqual(solve(m).objective, -10)
        self.assertEqual(m.row_lower[0], -3)

    def test_reject_sos1(self):
        import pulp
        p = pulp.LpProblem("sos1", pulp.LpMaximize)
        x = pulp.LpVariable("x", lowBound=0, upBound=1)
        y = pulp.LpVariable("y", lowBound=0, upBound=1)
        p += x + y
        p.sos1["exclusive"] = {x: 1, y: 2}
        with self.assertRaisesRegex(ValueError, "SOS1/SOS2"):
            from_pulp_model(p)

    def test_reject_sos2(self):
        import pulp
        p = pulp.LpProblem("sos2", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x{i}", lowBound=0, upBound=1) for i in range(3)]
        p += pulp.lpSum(x)
        p.sos2["adjacent"] = {v: i + 1 for i, v in enumerate(x)}
        with self.assertRaisesRegex(ValueError, "SOS1/SOS2"):
            from_pulp_model(p)

    def test_no_objective(self):
        import pulp
        p = pulp.LpProblem("feasibility")
        x = pulp.LpVariable("x", lowBound=0)
        p += x >= 2, "demand"
        self.assertEqual(solve(from_pulp_model(p)).objective, 0)


if __name__ == "__main__":
    unittest.main()
