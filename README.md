# OptiLens — Optimization Insight Agent

OptiLens v0.2 is a **deterministic optimization engine and debugger**, not an LLM wrapper.
The engine builds, solves and investigates sparse LP/MILP models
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

## 5. Persistent experiment history

History is opt-in. A local SQLite file holds the models, solver settings and
evidence needed to repeat an experiment. Start with an empty database for
the run numbers below. Otherwise use the IDs returned by each command.

```bash
optilens example production-mix > production.json
optilens history study.sqlite run production.json --time-limit 30
optilens history study.sqlite change 1 labor --upper 140
optilens history study.sqlite show 2
optilens history study.sqlite replay 2
optilens history study.sqlite list
optilens history study.sqlite model 2 > expanded.json
```

Run 1 earns 1,700. Run 2 changes the labor upper bound from 100 to 140
and earns 2,200. Replaying run 2 re-solves both stored models, even if
`production.json` has been deleted. Runs 3 and 4 point back to 1 and 2 via
`replay_of`. Run 4 uses run 3 as its `parent_id` and again reports a change
of +500. The pair commits together. For a longer chain, replay covers only
the selected run and its immediate parent.

For other changes, use `run edited.json --parent 1` after the database path,
or supply a new model in Python. For example, closing facility 2 raises the
minimum cost from 24 to 27.

```python
from optilens import ExperimentHistory, SolverConfig
from optilens.benchmarks import facility_location

model, _ = facility_location()
with ExperimentHistory("facilities.sqlite") as history:
    base = history.run(model, config=SolverConfig(time_limit=30))
    closed = model.with_var_bounds("open_2", upper=0)
    child = history.run(closed, parent_id=base["run_id"])
    assert child["optimal_objective_change"] == 3
    repeated = history.replay(child["run_id"])
    assert repeated["replay"]["baseline_matches"]
    assert repeated["replay"]["outcome_matches"]
```

- Each `run_id` identifies one solve. A SHA-256 `model_id` identifies a
  normalized sparse JSON snapshot, including names and ordering. Repeated
  solves share a snapshot. `list_runs()` returns summaries, `get(id)` returns
  the record and `model(id)` restores the model.
- `changes` compares named rows, variables, bounds, domains, sparse coefficients,
  objective terms, sense and order. A rename appears as removal and addition.
  Missing bounds are JSON null. The objective change is child minus parent,
  only when both statuses are optimal. Check comparability if costs or units change.
- Root defaults are no time limit, `tol=1e-6`, `mip_rel_gap=0` and presolve on.
  Branches inherit settings. CLI flags `--time-limit`, `--tol`, `--mip-rel-gap`
  and `--[no-]presolve` override individual settings. A Python `SolverConfig`
  replaces the whole configuration.
- `result` stores the full solver response, including available primal checks,
  LP certificate or solver-reported MILP bound and gap. Run and change commands
  save nonoptimal statuses and exit 1. Replay exits 1 for an outcome mismatch.
  It compares status, feasibility and LP verification flags, objective, bound
  and gap using the saved absolute tolerance for numbers. Alternative optimal
  vectors and elapsed times can differ. Matching a status such as `limit`
  does not certify optimality.
- Replay uses the installed engine. It reports environment differences
  separately using Python, platform, NumPy, SciPy, package version and source
  hashes. Time-limited solves can vary. Keep the file private because it holds
  complete inputs and solutions. Checksums detect accidental changes on load.
  Anyone with write access can also replace the checksums.

Run `optilens benchmark --history benchmarks.sqlite` to record the six solves
and include run and model IDs in the JSON output. The two diagnostic reports
remain in the benchmark output. Existing commands without history keep their
usual behavior and require no database.

## 6. Choosing experiments under a solve budget

Start from a saved optimum and supply changes you can actually implement. The
planner ranks them by their potential **net improvement** after a one-time cost.
It reoptimizes selected changes, reuses compatible runs, and skips a change if
its numerical upper bound cannot beat the best result within tolerance. Each
alternative starts from the same baseline. Doing nothing earns zero.

Try this with a fresh database. The first call can afford only one reoptimization.
The second call reuses that result and tests the remaining alternative.

```bash
optilens example production-mix > production.json
optilens history planning.sqlite run production.json
cat > choices.json <<'JSON'
[
  {"kind":"row_upper", "name":"labor", "value":110},
  {"kind":"row_upper", "name":"demand_A", "value":80}
]
JSON
optilens history planning.sqlite plan 1 choices.json --budget 1
optilens history planning.sqlite resume-plan 1 --budget 1
optilens history planning.sqlite plans
optilens history planning.sqlite show-plan 2
```

The first plan tests a higher sales limit on product A. Its marginal suggests
a possible gain of 200, but material runs out and profit rises by only 100.
The remaining labor option could still earn 150. The resumed plan tests it,
finds that gain and closes the 50-unit gap. Each report gives the winning
edit, run ID, numerical regret bound and the reason for each candidate's rank.

See [how the bounds and ranking work](docs/planning.md) for the Python API,
assumptions and limitations. Run `optilens planning-benchmark --budget 4` to
audit against all 63 single changes on the six supply-chain models. See the
[recorded audit](benchmarks/planning-results.json).

## 7. Combining interventions under two budgets

Use `portfolio` when multiple permitted edits can be implemented together.
This example raises capacity at site 3 and discounts its opening cost.
With both edits the operating objective falls from 87 to 65.5. Two fees of
1 leave a net improvement of 19.5. Start with a new database.

```bash
optilens example capacitated-facility > sites.json
optilens history sites.sqlite run sites.json
cat > edits.json <<'JSON'
[
  {"kind":"coefficient","name":"capacity_3","variable":"open_3","value":-16,"cost":1},
  {"kind":"objective","name":"open_3","value":9.5,"cost":1}
]
JSON
optilens history sites.sqlite portfolio 1 edits.json --implementation-budget 2 --max-size 2 --budget 4
optilens history sites.sqlite show-plan 1
optilens history sites.sqlite resume-plan 1 --budget 1
optilens portfolio-benchmark --budget 4
```

The fee limit applies to the chosen subset. The call limit includes any new
LP relaxation. The default size cap is two. Repeat `--conflict I J` to exclude
pairs by zero-based input index. All affordable compatible subsets up to the
cap are scored, so keep the menu small. The original `plan` still selects one
edit at most.

See the [portfolio model, proof and counterexamples](docs/portfolio.md) and
[exhaustive pair comparison](benchmarks/portfolio-results.json). A zero
`regret_bound` certifies the best choice in the supplied menu within numerical
accuracy. A null bound means the remaining opportunity has no finite ceiling.

Add `--strategy transfer` to `history ... portfolio` or pass
`strategy="transfer"` to `plan_portfolio` to reuse checked solutions, LP
prices and global MILP bounds. This can spend one call on a shared relaxation
outside the implementation budget. Only an admissible, verified portfolio
can win. `--strategy reuse` keeps the original pricing policy. The default
is `interval`. See the [proofs and integrated MILP comparison](docs/transfer.md)
and the [reproducible audit](benchmarks/transfer.json).

Use `--strategy multi` to choose several partial MILP relaxations.
`--max-auxiliary 3` allows up to three auxiliary calls within the existing
solver budget. The planner reserves one call for an admissible portfolio
when possible. See the [selection proof and seed 74 walkthrough](docs/multi.md)
and [31-case audit](benchmarks/multi.json).

For alternatives such as adding two or four units at the same site, use
`--strategy tiered`. A larger expansion can bound a smaller one while
the two remain mutually exclusive purchases. See the [proof and worked
example](docs/tiers.md) and [integrated MILP comparison](benchmarks/tiers.json).

## 8. Limits and next milestones

- No language model or autonomous agent loop is connected to this engine.
- Current scope is linear and mixed-integer linear models; QP, nonlinear,
  robust/stochastic models and full algorithm selection are future extensions.
- There is no native Gurobi/Pyomo/LP/MPS import yet; JSON, Python construction
  and optional PuLP import are supported. The PuLP bridge rejects models with
  SOS1/SOS2 constraints rather than silently dropping them.
- No solver-native IIS/Farkas certificate, exact arithmetic or automatic big-M
  tightening is implemented.
- This benchmark suite validates correctness and basic scale, not state-of-the-art
  performance or generalization across public datasets.
- The original prototype's `schema.py`, `loaders.py` and reporting workflow
  remain separate and should not be confused with the new verified engine.

A future tool-calling agent could propose experiments through the same Python
API. The history and replay workflow runs entirely inside the deterministic core.
