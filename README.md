# OptiLens — Optimization Insight Agent

OptiLens v0.2 is a **deterministic optimization engine and debugger**, not an LLM wrapper.
The Phase 1–2 implementation builds, solves and investigates sparse LP/MILP models
with SciPy/HiGHS. It works offline after installation; no API key, prompts, GPU or
paid solver is required. The original PuLP/Hugging Face prototype is retained.

## Install and run

Python 3.10+:

```bash
python -m pip install .
optilens benchmark
python -m unittest discover -s tests -v
```

The optional bridge for existing PuLP models is installed with
`python -m pip install ".[pulp]"`. For the historical LLM report, install
`".[legacy]"` instead (and configure the Hugging Face token separately). The
original `python main.py --example` still works with PuLP alone; its historical
`--report` is outside the deterministic engine and has not been connectivity-tested.

## 1. Mathematical model

A versioned JSON-compatible sparse representation implements

```text
minimize or maximize   cᵀx + offset
subject to            row_lower ≤ A x ≤ row_upper
                      var_lower ≤ x ≤ var_upper
                      x_j continuous, integer, or binary
```

Rows may be equalities, one-sided or ranged inequalities; null JSON endpoints
denote absent bounds. Coefficients are stored in sparse coordinate form on disk
and compressed sparse row form in memory. Names, dimensions, domains,
coefficients and bounds are validated. Changes to bounds/objective create new
model instances without altering the original. This is a linear/MILP engine,
not a nonlinear parser; the representation is independent of the HiGHS solver.

```python
from optilens import ModelBuilder, solve, diagnose, compare_row_change

b = ModelBuilder("distribution", sense="min")
b.var("ship_A", cost=2, upper=7)
b.var("ship_B", cost=3, upper=8)
b.row("demand", {"ship_A": 1, "ship_B": 1}, lower=10)
model = b.build()

result = solve(model)
assert result.status == "optimal"
assert result.objective == 23
assert result.lp_certificate.verified
print(result.x)                           # [7, 3]
print(result.lp_certificate.row_lower_marginals)  # demand: 3

# Reoptimizes, rather than assuming the marginal holds globally.
experiment = compare_row_change(model, "demand", lower=12)
print(experiment["optimal_objective_change"])      # 6
```

Existing PuLP code can be used without routing through an LLM:

```python
import pulp
from optilens import from_pulp_model, diagnose

p = pulp.LpProblem("allocation", pulp.LpMinimize)
x = pulp.LpVariable("ship", lowBound=0, upBound=5)
p += 2*x
p += x >= 8, "demand"
report = diagnose(from_pulp_model(p))
print(report["conflict"])
print(report["row_repair"])
```

## 2. Solver and debugger

| Operation | Meaning |
|---|---|
| `solve(model)` | LP/MILP solve; status, primal candidate, objective, elapsed time, MILP bound/gap |
| `certify(model, x)` | Evaluate original row, bound and integrality violations independently of solver presolve |
| `activities(model, result)` | Actual row activities, lower/upper slacks and binding sides |
| `structure(model)` | Domain counts, sparse nonzeros, coefficient range, empty rows and columns |
| `model.relaxed()` | Continuous relaxation retaining all row and variable bounds |
| `compare_row_change(...)` | Reoptimize a changed row bound and quantify the optimal objective change |
| `find_conflict(model)` | Budgeted deletion filter over rows and explicit variable bounds |
| `feasibility_relaxation(model)` | Solve weighted-L1 repair of selected row sides while preserving hard bounds/domains |
| `recession_direction(model)` | Verify a feasible LP base point and improving homogeneous direction |
| `diagnose(model)` | Select relevant diagnostics from solver status |

### Verification and terminology

For LPs, the engine maps HiGHS marginals back to the **original objective sense**
and original row endpoints (equalities have a separate marginal). It checks
primal feasibility, dual sign consistency, stationarity, complementary slackness
and the objective gap independently against the original coefficient matrix.
The default absolute tolerance is 1e-6. Results that fail a check are reported
as unverified; this is numerical verification, not exact rational arithmetic.
Marginals are local RHS derivatives/subgradients and may not be unique under
degeneracy. The exact valid sensitivity range is not computed; use reoptimization
to evaluate finite changes.

MILPs retain integrality in the primal check. Their bounds and optimal status
are solver-reported, not exact proof certificates. No LP shadow prices are
assigned to a MILP solution. The LP relaxation is analyzed separately.
The reported relative MILP gap is recomputed with the original objective
(including its constant offset); it can differ from the solver's stopping gap.
When an accepted gap leaves a material bound difference, the result is labeled
`gap_satisfied`, not exact optimal. The default requested MILP relative gap is 0.

For infeasible models, the conflict search uses a zero objective and repeatedly
removes restrictions. Its output is deletion-minimal within the tested
whole-row/explicit-bound grouping with domains held fixed **only** when all
retained restrictions are established necessary. It is not necessarily
minimum-cardinality. Unknown/budget-limited tests are not treated as proofs.
A repair is a *suggestion*, not an automatic model modification: under given
positive row weights it minimizes sum of absolute row-side violations
while keeping other rows, variable bounds and domains hard.

For unbounded LPs the engine independently verifies a feasible starting point
and normalized improving recession direction. It deliberately does not claim
a MILP recession certificate. Solver time limits are per diagnostic stage,
except the deletion filter and ray search, which share their respective stage
budgets. Runtime includes Python overhead and is not a strict global deadline.

## 3. Command line

```bash
optilens example production-mix > production.json
optilens solve production.json
optilens compare production.json labor --upper 140

optilens example infeasible-supply > infeasible.json
optilens debug infeasible.json
optilens repair infeasible.json --weights '{"supply_1": 1}'

optilens example unbounded-procurement > unbounded.json
optilens debug unbounded.json
optilens benchmark
```

All commands emit JSON. `solve` exits nonzero for nonoptimal statuses,
`benchmark` exits nonzero if any check fails. The `debug` command can return
a successful diagnostic report about an infeasible/unbounded model.
Use `--time-limit` and `debug --max-conflict-calls` to limit computation.
The commands can also be invoked with `python -m optilens` after installation.

## 4. Reproducible supply-chain validation

The suite includes hand-checkable/reference-enumerated small instances and
seeded synthetic scaling cases, not externally published benchmark datasets.

| Case | Variables | Rows | Reference | Measured objective |
|---|---:|---:|---|---:|
| Transportation | 6 | 5 | Hand-derived | 43 |
| Uncapacitated facility location | 15 | 16 | Enumerate 7 opening sets | 24 |
| Capacitated facility location | 28 | 10 | Enumerate 4^6 assignments | 87 |
| Four-period uncapacitated lot sizing | 12 | 8 | Enumerate order epochs | 15 |
| Seeded 30×80 transportation | 2,400 | 110 | LP primal-dual check; feasible baseline 32,670 | 3,557 |
| Seeded 8×24 capacitated facility | 200 | 32 | Verified incumbent, zero reported bound gap; feasible baseline 1,122 | 539 |

The transportation infeasibility variant has aggregate supply 10 versus required
demand 12: a minimum weighted row violation of 2 is required at unit weights.
If only the second plant's capacity is relaxable, its upper bound must increase
from 5 to 7. The procurement model with no market cap has a feasible ray
(purchase, sales) = (1,1), improving its objective by 3 per ray unit.

The original two-product production example also validates local shadow prices:
profit is 1,700 at 100 labor hours, 2,000 at 120, 2,200 at 140 and 2,400 at
160. Its marginal drops from 15 to 10 to 0 as the optimal product mix changes.
A binding constraint alone does not prove resource expansion is valuable.

See [measured results](benchmarks/results.json) for the actual run (including
environment, times, certificates, conflict and repair output).
Tests also cover malformed models, both objective senses, free variables,
ranged rows, bound/equality duals, integrality, budget-limited conflicts,
exact counterfactuals, serialization, CLI and the optional PuLP bridge.
CI is configured for Python 3.10 and 3.12. Local validation used Python 3.12.

## 5. Limits and next milestones

- No language model or autonomous agent loop is connected to this engine.
- Current scope is linear and mixed-integer linear models; QP, nonlinear,
  robust/stochastic models and full algorithm selection are future extensions.
- There is no native Gurobi/Pyomo/LP/MPS import yet; JSON, Python construction
  and optional PuLP import are supported. The PuLP bridge rejects models with
  SOS1/SOS2 constraints rather than silently dropping them.
- No solver-native IIS/Farkas certificate, exact arithmetic, persistent version
  store, or automatic big-M tightening is implemented.
- This benchmark suite validates correctness and basic scale, not state-of-the-art
  performance or generalization across public datasets.
- The original prototype's `schema.py`, `loaders.py` and reporting workflow
  remain separate and should not be confused with the new verified engine.

The next milestone is a persistent experiment and provenance layer, followed
by a tool-calling agent that proposes, executes and records mathematical
experiments using this deterministic core.
