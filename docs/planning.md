# Choosing one change under a solve budget

Suppose a plant can buy extra capacity or negotiate a lower setup cost. A
planner should compare the two in the same units, include implementation costs
and always allow the current plan to remain in place. OptiLens searches a finite
list of mutually exclusive changes. The analyst decides which changes are
available and how much each costs.

## Example

```python
from optilens import ExperimentHistory, Intervention, plan_experiments, resume_plan
from optilens.benchmarks import capacitated_facility

model, _ = capacitated_facility()
choices = [
    Intervention("coefficient", "capacity_3", -16, cost=1, variable="open_3"),
    Intervention("objective", "open_3", 9.5, cost=1),
]
with ExperimentHistory("sites.sqlite") as history:
    base = history.run(model)
    first = plan_experiments(history, base["run_id"], choices, budget=2)
    second = resume_plan(history, first["plan_id"], budget=1)
    print(first["best_net_gain"], second["best_net_gain"])  # 8.5, 11
    print(history.get(second["best_run_id"])["changes"])
```

The baseline costs 87. Site 3 has capacity 12 when open. The first edit
changes $q_3-12y_3\le 0$ to $q_3-16y_3\le 0$. A closed site still ships zero.
Adding four units to the right-hand side would allow a closed site to ship
four units. The second edit halves the opening cost. The two changes have
separate one-time fees of 1.

With two calls the planner solves the baseline LP relaxation and tests the
discount. Retaining the existing solution already saves 9.5 before the fee.
One more call tests the expansion, reducing cost to 75 for a net gain of 11.

## Allowed edits

Each JSON object has the same fields as `Intervention`. The `value` is the new
number in the model. The optional `cost` defaults to zero and is in objective
units. Include the fee once, outside the optimization objective.

| Kind | Target in `name` | Requirement |
|---|---|---|
| `row_upper` or `row_lower` | Constraint | Relax one finite side of a non-equality row |
| `var_upper` or `var_lower` | Variable | Relax one finite side while respecting the domain |
| `objective` | Variable | Replace its objective coefficient, keeping comparable units |
| `coefficient` | Constraint | Set the coefficient of `variable` to relax a one-sided row with a nonnegative variable |

The planner rejects duplicates and validates the whole list before solving.
Every allowed change keeps the original decision feasible. Business
interpretation still matters. Avoid relaxing logical links, resource accounting
or service requirements just because they have high marginals. The planner
does not infer permission from names. A combination can be valuable even when
each individual change has zero value. The bounds here cover single edits only.

## The mathematical test

Let $s=1$ for minimization and $s=-1$ for maximization. Let $z_0$ be the
baseline objective and $z_a$ the optimal objective after action $a$, in their
original sense. The net gain is

$$
G_a=s(z_0-z_a)-k_a,
$$

where $k_a$ is the fee. Start with $B=0$ for doing nothing. After any successful
reoptimizations, let $B$ be the largest realized net gain including zero.

**Screening rule.** If $G_a\le U_a$ and $U_a\le B+\varepsilon$, solving $a$
cannot improve the best known gain by more than the tolerance. For the set
$P$ of all candidates without an optimal result (including screened ones),

$$
0\le \max(0,\max_a G_a)-B
\le \max\left(\{0\}\cup\{U_a-B:a\in P\}\right).
$$

This follows by splitting the candidates into those already solved and those
still in $P$. The first group contributes at most $B$. Each member of the
second contributes at most its own bound. The right side is `regret_bound`.
An unavailable upper bound is treated as infinite and reported as JSON null.

### How to bound a change without solving it

Write the changed model in minimization orientation as

$$
\min_x s(c_a^\top x+o),\qquad
\ell_a\le A_a x\le u_a,\qquad L_a\le x\le H_a,
$$

retaining the original integer and binary domains. Let $y$ be a vector of
row prices in minimization orientation. For any feasible $x$,

$$
s(c_a^\top x+o)=so+y^\top A_a x+(sc_a-A_a^\top y)^\top x.
$$

The first vector $A_ax$ lies in the row intervals, and $x$ lies in the
variable intervals. Minimize the last two terms separately over those intervals.
For a scalar define $m(r,l,h)=\min_{l\le t\le h}rt$. This is $rl$ if $r>0$,
$rh$ if $r<0$, and zero otherwise. The result is a lower bound

$$
D_a=so+\sum_i m(y_i,\ell_{ai},u_{ai})
+\sum_j m((sc_a-A_a^\top y)_j,L_{aj},H_{aj})
\le s z_a.
$$

Consequently **$U_a=s z_0-D_a-k_a$** bounds the net gain. The inequality
holds for integer decisions as well, since every integer solution lies in the
same intervals. It keeps any gap between the MILP and LP objectives. A zero
LP marginal alone therefore cannot rule out an integer improvement.

OptiLens takes the row prices from the verified baseline LP or its verified
continuous relaxation, converts them to minimization orientation, and recomputes
the residual $sc_a-A_a^\top y$. It evaluates the sparse sums with rational
representations of the stored floats. This avoids silently dropping a tiny
residual times a very large or infinite endpoint. An adverse infinite term
makes that bound unavailable. An endpoint change affects one interval term.
A matrix or objective edit affects one residual coordinate. For a binding
LP capacity with a tight baseline dual, this reduces to the familiar absolute
marginal times the expansion, less the fee. It is an upper bound even after
a change in the optimal basis.

For a MILP objective edit, the feasible set stays fixed. If $b$ is the
original solver-reported bound in the original sense, an additional ceiling is

$$
\max(0,s(z_0-b))-m(s\Delta c_j,L_j,H_j)-k_a.
$$

Indeed the old objective at any feasible point is bounded by $s b$ in
minimization orientation, and the change contributes at least the interval
minimum. The engine takes the tighter available ceiling. This shortcut uses
solver-reported MILP evidence. All reported gains and regret bounds are
numerical and subject to feasibility tolerances, solver statuses and rounding.

### Which experiment runs next

1. Reuse optimal children with the same parent, model snapshot and solver
   configuration. Recompute net gain with the current fee.
2. For a MILP with unevaluated constraint or variable-bound changes, reuse a
   verified LP relaxation if available. Otherwise spend one call on it only
   when at least two calls are available. A single call goes directly to a
   candidate. Objective-only pools can use the box bound without a new LP.
3. The existing feasible decision $x_0$ achieves a net gain of $-k_a$ after a
   relaxation, or $-s\Delta c_j x_{0j}-k_a$ after an objective edit. If the
   best such gain exceeds $B$ by more than the tolerance, test that choice first.
4. Explore remaining candidates by decreasing upper bound with unknowns first,
   breaking ties by input order. Recheck the screening rule against the current
   $B$ before every solve. Only optimal outcomes can raise $B$.

The ordering is a heuristic. A high ceiling can be loose. The bound justifies
screening without requiring the ordering to be optimal. The budget counts new
solver invocations after the saved baseline, including unsuccessful attempts.
It does not bound elapsed time. Each invocation inherits the baseline settings.

## Reading and resuming a plan

`candidates` is ranked. Each row retains its zero-based input `index`,
`edit`, `incumbent_gain`, `upper_bound`, `bound_source` and `priority`.
`evaluated` and `reused` have net gains and a run ID. `screened` could
not beat the incumbent within tolerance. `deferred` ran out of budget.
`unresolved` identifies a nonoptimal solve, including a limit or unbounded
result. Inspect the linked run before acting. A null `best_edit` means that
no evaluated action improved on doing nothing.

A zero budget creates a plan without new solves. `resume-plan` reads the saved
pool, uses any compatible runs now available and appends a new plan linked
to the previous one. Original reports stay unchanged. `history replay`
independently re-solves a selected run and its parent. Plan and run IDs are
separate. The CLI returns 1 for an unresolved candidate and 2 for input errors.

## Supply-chain audit

Run `optilens planning-benchmark --budget K`. Each case starts with a fresh
history and one baseline solve. The synthetic choices add four units of plant
supply or open-site capacity, or halve one opening or setup cost. Every choice
costs one objective unit. The audit constructs and solves all 63 alternatives
independently after planning. It checks model identities, call counts, finite
upper bounds, screening, realized gains and regret. A hit means matching the
best net gain within tolerance. A missed opportunity can pass the audit when
the planner reported the gap honestly.

| Calls allowed per case | New calls used across six cases | Best changes found | Cases with zero regret bound |
|---:|---:|---:|---:|
| 1 | 6 | 5/6 | 3 |
| 3 | 12 | 5/6 | 4 |
| 4 | 14 | 6/6 | 4 |
| 10 | 22 | 6/6 | 6 |

At three calls the small capacitated model picked the discount worth 8.5.
The next call found the expansion worth 11. At four calls, exhaustive solves
confirmed all six winners, but the planner alone still allowed better
alternatives on both capacitated models. At ten calls it used 20 candidate
solves and two relaxation solves and screened 43 choices.

The [four-call run](../benchmarks/planning-results.json) also reports the
expected best net gain from a uniformly random subset using the same call
allowance. That comparator uses the exhaustive outcomes only for evaluation.
With $n$ sorted gains and $k=\min(K,n)>0$, the probability of the maximum
selected zero-based index being $i$ is $\binom{i}{k-1}/\binom{n}{k}$.
The option to do nothing truncates negative gains at zero. These small cases
measure decision quality and call counts. They do not establish runtime
speedups or performance on new instances.
