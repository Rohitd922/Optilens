# Certifying several portfolios with one solve

The [original planner](portfolio.md) prices a menu from one baseline. The
new modes also use information from other solves. In the small capacitated
example, allowing all four expansions costs 75 in operation, compared with
87 at baseline. Every portfolio with at least one expansion has at most
one discount, worth at most 9.5. A mixed pair therefore gains at most
$87-75+9.5-2=19.5$. A single expansion gains at most 11, two expansions at
most 10, and discounts alone gain at most $9.5+8-2=15.5$ for pairs or
$9.5-1=8.5$ for singles. The all-expansions solution actually needs only
site 3 expanded. Repricing it with site 3 discounted attains 19.5. One
verification solve for that pair completes the certificate.

For several partial relaxations, see [budgeted group selection](multi.md).
The `multi` strategy extends `transfer` and revisits seed 74.

## Use and audit

~~~python
from optilens import ExperimentHistory, Intervention, plan_portfolio, resume_plan
from optilens.benchmarks import capacitated_facility

model, _ = capacitated_facility()
edits = [Intervention("coefficient", f"capacity_{i}", -q-4, 1, f"open_{i}")
         for i, q in enumerate((9, 10, 8, 12))]
edits += [Intervention("objective", f"open_{i}", f/2, 1)
          for i, f in enumerate((14, 16, 11, 19))]
with ExperimentHistory(":memory:") as h:
    base = h.run(model)
    p = plan_portfolio(h, base["run_id"], edits, implementation_budget=2,
                       max_size=2, budget=4, strategy="transfer")
    print(p["best_indices"], p["best_net_gain"], p["regret_bound"], p["calls"])
    print(h.get(p["envelope_run_id"])["changes"])
    assert resume_plan(h, p["plan_id"], budget=0)["calls"] == 0
~~~

The CLI accepts `--strategy` on `history ... portfolio`.

| Strategy | Evidence collected before ranking | After each verified query |
|---|---|---|
| `interval` (default) | Original baseline and LP pricing policy | Update the best verified gain |
| `reuse` | Same pricing policy plus cached portfolio evidence | Also tighten unresolved intervals |
| `transfer` | Reuse plus the auxiliary policy below | Same updates as `reuse` |

All modes retain the same affordability, conflict and verification rules.
The solver-call budget includes new auxiliary and failed solves. Existing
verified children must match the parent, snapshot and configuration. A cached
child is repriced at today's fees. A changed menu can reuse exact matches
among its own candidates. Resume preserves the strategy, with old plans
defaulting to `interval`. No model service, network or random policy is used.

For a MILP, collect the union $H$ of structural edits appearing in admissible
portfolios. If jointly compatible and outside the menu, build the operating
model with all of $H$ at baseline costs, retaining integrality. This auxiliary
model relaxes the implementation limits. It cannot win. Use its cached run,
or buy one solve if structural candidates remain and at least two calls
are available. Otherwise the original LP pricing rule applies when the union
is incompatible or already in the menu. A fresh objective-only MILP menu
with multiple portfolios may also buy one LP solve if the largest box
ceiling exceeds the best floor including zero. Cached baseline LP prices
remain usable. The three modes above buy at most one auxiliary solve per invocation.
A failed auxiliary run supplies no evidence. Unbounded candidates may retain
a null ceiling and prevent certification.

The saved report identifies `envelope_indices`, `envelope_run_id` and
`pricing_run_id`. In both new modes, `initial_floor` and `initial_upper`
are the intervals at ranking time. `incumbent_gain`, `upper_bound`,
`floor_run_id` and `upper_run_id` describe the latest bounds and their
sources. Only `net_gain` with a verified target run can replace the incumbent.
For $N$ candidates and $r$ verified sources, propagation visits at most
$rN$ source-target pairs, in addition to enumeration and initial scoring.
A source's sparse activities and dual residuals are computed once. Exact
fraction arithmetic, history writes and candidate matching can dominate
runtime on easy problems.

## Bounds and proofs

Use minimization units throughout. Let $s=1$ for minimization and $s=-1$
for maximization. For portfolio $T$ let $X_T$ include all integrality, row
and bound restrictions, $f_T(x)=s(o+c_T^\top x)$, $v_T=\inf_{X_T} f_T$,
and $G_T=v_0-v_T-k_T$. Fees enter only the final gain. Denote the row
intervals by $R_{Ti}$, the variable box by $B_T$ and the matrix by $A_T$.
Write $m(a,I)=\inf_{t\in I} at$, with $m(0,I)=0$.

### 1. Reusable feasible decisions

For any saved vector $x$ checked to belong to $X_T$,

$$
G_T\ge v_0-f_T(x)-k_T.
$$

This follows by evaluating the target infimum at $x$. Source optimality is
unnecessary for the inequality. The implementation accepts verified runs,
rounds integer coordinates, retains continuous values and checks the result
using rational values of the stored floats. It starts with all violations
of the baseline, then recomputes each edited row with all changes together
and checks the changed endpoints. Every untouched condition retains its
baseline truth value. A vector feasible only after expanding site 3 cannot
justify the same floor for an expansion of site 1.

### 2. Reusable LP prices

For any row vector of prices $y$ expressed in minimization units,

$$
D_T(y)=so+\sum_i m(y_i,R_{Ti})
 +\sum_j m((s c_T-A_T^\top y)_j,B_{Tj})\ \le\ v_T.
$$

For every feasible $x$, split $f_T(x)$ into the offset, $y^\top A_Tx$
and the residual linear form. Each term is at least its corresponding
interval minimum. Taking the infimum proves the claim even for integer
targets. A price from a different LP need not be optimal or dual feasible
for the new objective. The residual is recomputed using the **target**
matrix, costs and box. An adverse unbounded term gives $-\infty$ unless
the target edits repair that term. All finite corrections to the same
column are combined before minimization. The planner uses verified LP
prices only. MILP incumbents supply no row prices.

### 3. Transferring a global MILP bound

Suppose a source $S$ has a valid global lower bound $b_S\le v_S$ and
$X_T\subseteq X_S$. Then

$$
D_{S,T}=b_S+\sum_j m\big(s(c_{Tj}-c_{Sj}), B_{Tj}\big)\ \le\ v_T.
$$

Indeed, for every $x\in X_T$, $f_S(x)\ge b_S$ by containment. Add
$f_T(x)-f_S(x)$, bound the difference over the target box and take the
infimum. The implementation uses the solver's best bound in minimization
units, capped at its feasible objective for numerical consistency. Missing
bounds give no such transfer. A feasible source objective by itself has
the wrong inequality direction.

A sufficient containment test is that every structural edit of $T$ occurs
in $S$. Adding the remaining edits only relaxes conditions. In particular,
coefficient edits preserve the inequality direction because the affected
column stays nonnegative under compatible edits. Objective changes do not
affect feasibility. Consequently $H$ contains every target in this sense.
An arbitrary sibling does not. For example, maximize $a+20b$ with two
nonnegative integers initially capped at zero. Raising only $a$'s cap to
one gives value 1, which cannot bound a sibling raising only $b$'s cap.

### 4. Certificate and query guarantee

Take the maximum feasible floor, and the minimum of all valid ceilings
$v_0-D-k_T$, retaining the original bounds. Intersection preserves
containment. With verified best $g$ including zero and unresolved set $P$,

$$
0\le G^*-g\le \max(\{0\}\cup\{U_T-g:T\in P\}).
$$

Each verified gain is at most $g$. Every other gain is at most its ceiling,
including failed and screened queries. Thus a screen at $U_T\le g$ is safe.
The initial [minimax batch](portfolio.md) keeps its order. Each planned
candidate is either queried or screened against a verified gain at least as
large as its floor. If all queries succeed, the final best therefore reaches
the batch floor, and the outside ceilings can only decrease. This proves
the original conditional regret guarantee. Failed queries require the
posterior bound. There is no minimax claim for choosing the auxiliary solve
or for all policies that exploit correlated outcomes.

**Two-call sufficient condition.** Assume a fresh menu, exact successful
solves and budget at least two. After buying one auxiliary solve suppose
the largest feasible floor $L>0$ equals the largest ceiling. A maximum-floor
anchor leaves zero batch risk. The tie rule queries it first. Its gain
equals $L$, so all other candidates screen. For instance the seeded model
has $v_0=539$, $b_H=515$. Any mixed pair gains at most $539-515+27-2=49$.
A pure expansion gains at most 23. Discounting the two open sites with
largest discounts attains the objective-only ceiling $27+24.5-2=49.5$.

**Separation for the two implemented policies.** For $n\ge5$, maximize
$\sum_i x_i$ over binaries with rows $x_i\le1/4$. Edit $i$ raises its
row to $1/2$ except for edit $n$, which raises it to one. Fees are zero
and the size cap is two. The integer optimum is zero initially and one
exactly when edit $n$ is selected. Baseline LP pricing gives each target
a ceiling at least $n/4>1$ since even the unedited LP attains $n/4$.
With sufficient budget the original policy therefore spends
$1+n+\binom n2$ calls. The union MILP gives value one and a witness feasible
for edit $n$ alone, so transfer takes two calls. This compares specific
query policies. Direct inspection also solves this toy family. It is no
lower bound on general algorithms or on runtime.

All mathematical inequalities assume valid input evidence. Actual reports
depend on solver statuses, baseline accuracy, floating-point conversion
and the configured tolerances. A reported zero is a numerical certificate
for the finite authorized menu. Independent formal MILP proofs are outside
the engine.

## Integrated comparator and reproducibility

Run from an installed checkout.

~~~bash
python -m unittest discover -s tests -v
python -m optilens.transfer_benchmarks > audit.json
~~~

The [audit](../benchmarks/transfer.json) compares fresh histories with a
direct MILP and an independent exhaustive oracle. The integrated formulation
uses binary flags $t_i$, $\sum t_i\le p$, $\sum k_i t_i\le B$ and
$t_i+t_j\le1$ for conflicts. Allow all flags zero. Add $s k_i t_i$ to
the original objective. A supply change adds $\Delta u_i t_i$ on the
right. For a cost or coefficient change on binary $x_j$, add the difference
times $w_i$ in the affected expression, imposing

$$
0\le w_i\le t_i,\quad w_i\le x_j,\quad w_i\ge t_i+x_j-1.
$$

When the flag is zero, $w_i=0$. When one, $w_i=x_j$. Fixing the flags
therefore recovers exactly the operating model and its fees. Conversely
every admissible solution extends by these products, proving equivalence.
The comparator supports only the benchmark edit families. It checks the
projected operating vector, fees and solver bound. It has no access to the
oracle. All strategies are checked against the same enumerated values,
including candidate intervals, screens, realized gains and regret bounds.

### Six original synthetic cases

| Policy | Calls at cap 4 | Hits | Certified | Calls at cap 500 | Full run seconds |
|---|---:|---:|---:|---:|---:|
| Original interval | 15 | 5 | 3 | 137 | 3.941 |
| Reuse, original pricing | 15 | 6 | 4 | 62 | 2.167 |
| Transfer | 11 | 6 | 6 | 11 | 0.318 |
| Direct MILP | 6 | 6 | 6 | 6 | 0.098 |

The caps apply per case. All policies certified all six with the large
budget. The integrated result is one run per case reused for both columns.
The transfer total includes two union MILPs and one LP pricing solve.
For small and seeded capacitated facilities respectively, full counts
fell from 28 and 100 to 13 and 42 with reuse alone, then to 2 and 2.
The 656 oracle solves are separate.

### Five additional synthetic cases

Seeds 71–75 use five sites and twelve customers, cyclic fees 0.5, 1 and 1.5,
and an exclusion between expansion and discount at the same site. The fee
and size caps remain two. The oracle solves 275 singles and pairs, retaining
195 admissible values. With four calls per case, interval found five optima
and certified zero, reuse found five and certified zero, and transfer found
and certified four. On seed 74 transfer obtained 43.5 versus 56. Its bound
of 24.5 covered the loss of 12.5. Several capacity changes shared similar
ceilings, hiding the best one until later. Full certification took 130,
76 and 17 calls respectively. The integrated MILP certified all five in
five calls.

Times are single local observations with no time limit. Planner timings
include ranking, propagation and history work after the baseline. Direct
timings include model assembly, solve and projection without history.
The JSON also reports solver times. The direct MILP was faster in aggregate.
Prefer it for a single decision when all edits can be embedded easily.
The planner is useful when the operating model must remain separately
solvable, evidence must be replayable or fees and menus will be revisited.
The comparison gives no general runtime ranking.

## Research position

[SCIP reoptimization](https://www.scipopt.org/doc/html/REOPT.php) already
addresses restrictions of the feasible region and changing objectives.
[Ralphs on MILP duality](https://coral.ise.lehigh.edu/~ted/files/talks/DualityZIB16.pdf)
discusses primal and dual bounding functions. [Kothari and Luedtke](https://doi.org/10.1007/s12532-026-00324-3)
reuse dual pools across Benders replications. [Integer counterfactual
optimization](https://optimization-online.org/wp-content/uploads/2025/10/Counterfactuals_for_Combinatorial_Optimization-6.pdf)
also considers editable costs, matrices and right-hand sides. [Robust
selection with information discovery](https://arxiv.org/abs/2501.02510)
studies which uncertain items to query before selection.

These precedents rule out broad claims about inventing sensitivity analysis,
dual reuse or budgeted queries. The narrower contribution here is a tested
combination of containment, target residual repair, checked witnesses and
a verified-only query policy, with a policy-specific separation. Priority
for that combination remains unestablished. The next research question is
how to choose several partial unions when one global union is loose. Compare
against a direct formulation and solver-native reoptimization on public
instances under equal time limits, including repeated fee and conflict
changes. Seed 74 illustrates why both time to a good decision and time to
a certificate matter.
