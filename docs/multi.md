# Selecting multiple auxiliary relaxations

The [single relaxation](transfer.md) can admit an operating decision
that needs several expansions simultaneously. A cheaper portfolio might
use only one. Solving again with one expansion removed can bound many
of those portfolios while retaining integrality. The `multi` strategy
chooses which removals to test and leaves at least one call for an actual
portfolio when the budget is positive.

## Seed 74, step by step

Start with the 5-site, 12-customer MILP, cost 434. Indices 0–4 expand
capacity by four units. Indices 5–9 halve the opening cost of sites 0–4.
Fees cycle through 0.5, 1 and 1.5. At most two edits costing at most two
in total can be implemented. Same-site expansion and discount conflict.
There are 39 admissible nonempty portfolios.

| Call | Operating model | Cost before fees | Effect |
|---|---|---:|---|
| 1 | All five expansions, original costs | 391 | The solution needs extra capacity at sites 1 and 3. The best available gain floor is 43.5. Fourteen structural portfolios have higher ceilings. |
| 2 | All expansions except site 1 | 427 | Covers 12 of 14, leaving two above the floor. |
| 3 | All expansions except site 3 | 403 | Covers ten including the two remaining. The solution needs only expansion 1 and opens site 2. |
| 4 | Expand site 1 and discount site 2 | 376 | Verifies indices [1, 7] with fees of two and gain 56. |

The two partial models overlap on eight relevant portfolios. Their union
covers $12+10-8=14$. The second partial model gives an operating lower
bound of 403 before discounts for every portfolio whose expansion set
omits site 3. Discount 7 saves at most 27 because its variable is binary.
For [1, 7] the upper bound on gain is therefore

$$
434-(403-27)-2=56.
$$

The checked decision from call 3 realizes the entire discount and is feasible
for [1, 7], so the lower bound is also 56. Every other ceiling is at most 56.
The final operating solve supplies the required verified recommendation.
The integrated MILP obtains total cost 378 including fees. With three calls,
`multi` could afford only the first deletion before verification and obtained
43.5. The additional call mattered.

## Selecting the queries

Let $E(T)$ denote the non-objective edits of an implementable portfolio
$T$. Let $g$ be the best verified gain including zero, and $[L_T,U_T]$
the current [gain intervals](portfolio.md). Define

$$
F=\max\big(\{g\}\cup\{L_T:T\text{ unresolved}\}\big),\quad
P=\{T\text{ unresolved}:E(T)\ne\varnothing,\ U_T>F\}.
$$

An unknown ceiling is $+\infty$. The floor $F$ is an attainable lower
bound on the best gain. It guides spending. Only $g$ can screen a portfolio.
We exclude pure objective edits as coverage targets because the baseline
already contains their feasible region, but still propagate valid evidence
to them and keep them in the final ranking and certificate.

**Candidate family.** Start with the transfer policy's initial evidence.
When a compatible union $H=\bigcup_T E(T)$ outside the menu is available,
solve it at the baseline objective subject to budget and cache rules.
Consider $H\setminus\{i\}$ for each $i\in H$. Retain a deletion when
the joint solution fails the stricter feasibility check. If an exact
optimizer remains feasible, restricting the feasible region cannot
improve its operating bound in exact optimization, since the same value
is still attained. The check uses the rounded, rechecked witness from
[transfer](transfer.md). Numerical ties or rounding can change which
queries are proposed. This filter has no authority to screen a target.
A failed or unavailable union generates no deletions.

If the union conflicts, retain the transfer LP pricing rule. Starting
from each distinct nonempty $E(T)$, add every compatible structural edit
in index order. Deduplicate the resulting maximal compatible groups.
This constructs a limited family, which can omit other useful groups.
No conflicting group, empty group or already implementable portfolio is
purchased as a partial relaxation. A union already in the menu is handled
by ordinary portfolio evaluation. LP and objective-only menus use the
existing transfer policy.

**Call accounting.** Let $K$ count all new post-baseline solver calls
and $A$ be the optional auxiliary cap (default unlimited). If $a$ calls
were spent on the initial union or LP, the partial budget is

$$
q=\min\{A,\max(0,K-1)\}-a.
$$

The initial solve also respects this cap. Apply matching saved evidence
before fixing $P$, then remove those groups from the purchase list.
Each new attempt costs one call even on failure. Skips and cache hits
are free. Unused calls return to ordinary verification. Resuming applies
the same auxiliary cap to the additional budget and preserves the strategy.

**Maximum coverage formulation.** For each remaining group $S$, define
$C_S=\{T\in P:E(T)\subseteq S\}$. Binary variables $y_S$ request a solve.
Binary variables $u_T$ indicate coverage. The planner chooses a batch by

$$
\begin{aligned}
\max &\quad \sum_{T\in P}u_T \\
\text{s.t.}&\quad u_T\le\sum_{S:T\in C_S}y_S && (T\in P),\\
&\quad \sum_S y_S\le q,\qquad y_S,u_T\in\{0,1\}.
\end{aligned}
$$

This values each distinct portfolio once. A covered target is eligible
for a containment bound. Its actual improvement is unknown until the solve.
The planner implements the selection in Python so there is no uncharged
optimizer invocation.

1. Fix the coverage sets for the batch. Greedily choose the largest number
   of newly covered targets, breaking ties by the tuple of edit indices.
2. If this reaches the union of all available sets, optimality for coverage
   is proved. Otherwise, with $m$ nonempty sets and $r=\min(q,m)$,
   enumerate the size-$r$ batches if $\binom mr\le4096$. Monotonicity
   allows padding any smaller optimum. Use a better batch if one exists,
   ordering its members greedily. Otherwise retain the greedy batch.
3. Before each purchase, skip it if none of its original targets remains
   above the updated floor. Each verified solve propagates its bounds and
   primal decision. Feed the remaining calls and updated intervals into
   the original [minimax selection rule](portfolio.md).

The 4,096 threshold is a computational choice. The coverage matrix costs
up to $O(m |P|)$ entries. The greedy scans use $O(rm|P|)$ set work,
plus at most 4,096 batch evaluations in the enumeration branch. These
costs are separate from generating portfolios and solving operating models.

## Guarantees and limits

### Planned coverage

For a batch $Q$, write $f(Q)=|\bigcup_{S\in Q}C_S|$. Adding $S$ gains
the number of members of $C_S$ still uncovered. As $Q$ grows this can
only decrease. Thus $f$ is monotone submodular. If $r>0$, at each round
at most $r$ sets from a best batch can cover the remaining gap to its
value. The largest available marginal is at least the gap divided by $r$.
Iterating the resulting contraction gives

$$
 f(Q_{\rm greedy})\ \ge\
 \left[1-(1-1/r)^r\right]\max_{|Q|\le r} f(Q)
 \ \ge\ (1-1/e)\max_{|Q|\le r} f(Q).
$$

Zero quota gives zero coverage. The exact branch can only improve this
bound. The guarantee concerns the proposed batch on a fixed family.
It gives no approximation ratio for actual regret, time or certifications.
Skipped groups already have no remaining targets above the spending floor.
Failures still count and can leave unresolved targets.

For deletion groups, an additional counting property holds. A target
escapes every deletion of an index in $D$ exactly when $D\subseteq E(T)$.
Thus any $p+1$ distinct available deletions cover all targets of size at
most $p$. Fewer suffice if no relevant target contains all deleted indices.

### Certificate after observing the solves

Work in minimization units with sign $s=1$ for a minimum and $s=-1$ for
a maximum. Let $v_0$ be the signed baseline value, $k_T$ the fee,
$B_T$ the target box, $c_T$ its objective vector and $b_S$ the signed
global lower bound from a verified auxiliary solve at baseline costs $c_0$.
For any target with $E(T)\subseteq S$, every target decision is feasible
in $S$ by the allowed relaxation directions. Adding the minimum possible
objective difference gives

$$
 U_{S,T}=v_0-b_S-\inf_{x\in B_T}s(c_T-c_0)^\top x-k_T
 \ \ge\ G_T.
$$

Combining all valid ceilings by minimum preserves validity. The same
argument shows that, relative to the union ceiling, each covering deletion
reduces that ceiling by $b_S-b_H$ when both are finite. Taking the best
available bound uses the **largest** positive reduction, never their sum.
A new primal floor is accepted only after checking the target constraints.
Therefore, after ordinary verification with final best $g'$,

$$
0\le G^*-g'\le
\max\big(\{0\}\cup\{U'_T-g':T\text{ still unresolved}\}\big).
$$

If all updated ceilings are at most the largest updated floor including
the verified best, one successful verification of a maximizing floor
suffices, or none if already verified. The original anchor tie rule makes
that choice. All certificates depend on solver evidence and numerical
tolerances. Only the final selection stage has the original conditional
interval minimax guarantee.

**Full coverage can leave a gap.** Maximize $100w+\sum_{i=1}^5 x_i$
over binaries with $w\le1/2$ and all $x_i$ initially capped at zero.
Each edit raises one cap to one. Allow one edit and declare the first two
incompatible. The two maximal compatible groups each allow four edits.
They cover all five singletons and each has value four. After verifying
one singleton at value one, a gap of three remains under these bounds.
The true regret is zero. This case is tested.

**A separation from single-union transfer.** For $n\ge4$, maximize $10y$
over binary $y,x_1,\ldots,x_n$ with $y\le x_i$ for $i=1,2,3$. All
$x_i$ have upper bound zero. Each free edit lifts one cap to one, and
at most two edits may be implemented. Every admissible gain is zero but
the full union gains ten. Under the existing order, single-union transfer
tests all singletons before pairs. Each verified source can only bound
subsets of its structural edits, already evaluated when pairs are reached.
With sufficient budget it uses $1+n+\binom n2$ calls. Deleting any of the
first three edits makes the auxiliary value zero. Their three groups
cover all singles and pairs. With $K\ge5$ and no tighter auxiliary cap,
`multi` spends four calls including the initial union and screens all
targets against zero. This is a separation of the two implemented policies.

## Reproduction

~~~python
from dataclasses import replace
from optilens import ExperimentHistory, plan_portfolio
from optilens.benchmarks import seeded_facility
from optilens.planning_benchmarks import _alternatives

m, _ = seeded_facility(5, 12, 74)
edits = [replace(e, cost=(0.5, 1, 1.5)[i % 3])
         for i, (e, _) in enumerate(_alternatives(m))]
with ExperimentHistory(":memory:") as h:
    base = h.run(m)
    p = plan_portfolio(h, base["run_id"], edits, implementation_budget=2,
                       conflicts=[(i, i+5) for i in range(5)], max_size=2,
                       strategy="multi", max_auxiliary=3, budget=4)
    print(p["relaxation_batch"])
    print(p["best_indices"], p["best_net_gain"], p["regret_bound"])
~~~

The CLI accepts `--strategy multi --max-auxiliary 3` on `history ... portfolio`.
The report records group indices, selection method, planned coverage, cached
and purchased run IDs, status, and changes in floors and target counts.
For a full audit run

~~~bash
python -m unittest discover -s tests -v
python -m optilens.multi_benchmarks > audit.json
~~~

## Results

The [recorded run](../benchmarks/multi.json) covers the six original
synthetic models, seeds 71–75 including the motivating case and 20 additional
seeds 76–95 using the same heterogeneous fees and exclusions. Each policy
and budget starts with a fresh history. The exhaustive oracle runs last,
solving 2,031 singles and pairs and retaining 1,631 admissible targets.
The audit checks their intervals, screens, selected values, regret and
call accounting. The [integrated MILP](transfer.md) gets one joint solve
per case with a projected feasibility and objective check. Its formulation
is specific to the benchmark edit families.

| Per-case cap | Policy | Calls | Optima found | Certified | Sum of losses | Seconds |
|---|---|---:|---:|---:|---:|---:|
| 3 | Transfer | 80 | 23 | 13 | 37 | 1.806 |
| 3 | Multi | 80 | 23 | 14 | 38.5 | 1.680 |
| 4 | Transfer | 98 | 26 | 19 | 31.5 | 1.938 |
| 4 | Multi | 97 | 25 | 23 | 14 | 2.015 |
| 500 | Transfer | 155 | 31 | 31 | 0 | 2.847 |
| 500 | Multi | 126 | 31 | 31 | 0 | 2.598 |
| One joint solve | Integrated | 31 | 31 | 31 | 0 | 0.648 |

Loss is oracle gain minus verified gain in each case's model units. Its
sum is descriptive and sensitive to scaling. Times are single local runs
excluding baselines and oracles. Planner times include history, ranking and
propagation. Integrated times include joint model assembly and projection
without history. The direct MILP was fastest overall.

At four calls, the original six still took 11 calls with six certificates
for either policy. On seeds 76–95, multi raised certificates from 9 to 12
but reduced hits from 16 to 14. Seed 80 took 15 calls for full certification
versus 11 for transfer. Buying extra bounds can displace good direct
queries or provide little tightening. The added strategy is opt-in.
