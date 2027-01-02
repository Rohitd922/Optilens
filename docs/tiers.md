# Sharing bounds across capacity levels

A facility can expand by two units for 0.5 or four units for 1.
Buying both would assign two values to the same coefficient. Yet a
solution that ships within the smaller capacity also fits the larger
one. This lets a single solve at the larger level bound both choices.
The cheaper level can still win after fees.

The opt-in `tiered` strategy extends [multi](multi.md) to this case.
The default remains [interval](portfolio.md). The strategy uses the
same solver, verified history and call budget as the other planners.
There is no learned component.

## Worked certificate

In the [four-site model](portfolio.md), add the two-unit options above.
Allow up to two edits with total fees at most two. The 12 singles and
62 compatible pairs include four two-unit expansion and discount pairs
with the largest possible discount, 9.5 at site 3.

| Call | Operating model | Operating cost | What this proves |
|---|---|---:|---|
| 1 | Four extra units at every site | 75 | No admissible operating model at original costs beats 75. The solution uses extra capacity only at site 3. |
| 2 | Two extra units at site 3, four elsewhere | 83 | All portfolios using a two-unit expansion and one discount have gain at most 12. |
| 3 | Four extra units and half the opening cost at site 3 | 65.5 | With fees of 2, the verified gain is 19.5. |

Here is the arithmetic. The baseline costs 87. The first solution fits
the winning pair and realizes the entire discount, giving a floor of
$87-75+9.5-2=19.5$. The same expression bounds every full expansion
and discount pair from above. A smaller expansion still has a ceiling of
$87-75+9.5-1.5=20$. Call 2 bounds these pairs by
$87-83+9.5-1.5=12$. Expansions alone save at most 12 even before fees.
Discounts alone cannot save more than $9.5+8-2=15.5$ for a pair or
$9.5-1=8.5$ for a single. Thus call 3 closes the certificate. Only this
last model is eligible for implementation.

## Bounds from first principles

Work in minimization units with sign $s=1$ for a minimum and $s=-1$
for a maximum. For target $T$ let $X_T$ be the operating feasible set,
$B_T$ its variable box, $R_{Ti}$ its row intervals and $A_T$ its matrix.
Write $f_T(x)=s(o+c_T^\top x)$, $v_T=\inf_{x\in X_T}f_T(x)$ and
$G_T=v_0-v_T-k_T$ for net gain after fees. Subscript 0 denotes no edits.
Use $m(a,I)=\inf_{u\in I}au$, including $m(0,I)=0$.

**Primal floor.** Recheck a saved decision $x$ on the target, including
all edited rows, bounds and integrality. If feasible, $v_T\le f_T(x)$,
so $L_T=v_0-f_T(x)-k_T\le G_T$. Even if a source is a relaxation,
its optimizer may violate the target. A failed feasibility check yields
no such floor. The [implementation](../src/optilens/transfer.py) rounds
integer coordinates and checks the stored continuous values and changed
rows with rational arithmetic.

**LP dual ceiling.** For any row prices $y$ in minimization units,

$$
D_T(y)=so+\sum_i m(y_i,R_{Ti})
 +\sum_j m((sc_T-A_T^\top y)_j,B_{Tj})\le v_T .
$$

Indeed, split the linear term into $y^\top A_Tx$ and the residual
$(sc_T-A_T^\top y)^\top x$. Each term is bounded below by its
interval minimum for every feasible $x$, even with integrality.
This justifies reuse across changed matrices and objectives after
recomputing the residual on the target. An adverse infinite endpoint
can make the bound useless. The engine takes prices from verified LPs.
A MILP's global bound has a different role.

**Ordered containment.** Group structural edits by (kind, name, variable).
Include the original value as level zero. Order levels from restrictive
to permissive. Upper endpoints increase, lower endpoints decrease.
On a one-sided upper row, coefficients decrease, and on a one-sided
lower row they increase. Objective edits have no structural level.
Write $T\preceq S$ when every structural level in $T$ is at most the
corresponding level in $S$, treating missing levels as zero.

Then $X_T\subseteq X_S$. Variable intervals and row endpoints only
widen. On a row with coefficient changes, every changed column is
nonnegative on $X_T$. In fact, validation requires a nonnegative
baseline lower bound, and any negative lower-bound edit in $T$ would
also require one in $S$, contradicting compatibility of $S$ with its
coefficient edit. Hence the row activity moves weakly down for upper
rows and weakly up for lower rows. Unchanged rows and integrality are
preserved. This proves the inclusion even for simultaneous changes.
Testing only the number of expansions or total capacity would fail for
incomparable sites.

**MILP ceiling.** Suppose $b_S\le v_S$ is a valid global bound and
$T\preceq S$. Every $x\in X_T$ satisfies

$$
f_T(x)=f_S(x)+s(c_T-c_S)^\top x
\ge b_S+\sum_j m(s(c_{Tj}-c_{Sj}),B_{Tj})=:D_{S,T}.
$$

Taking the infimum proves $G_T\le v_0-D_{S,T}-k_T$. Only the target
fee enters. A source incumbent by itself has the opposite inequality.
A source with a different objective is valid after the box correction.

**When a whole range is exact.** Suppose $W\preceq T\preceq S$
and an optimal decision $x_S$ is feasible for $W$. Then it is also
feasible for $T$. If $b_S=f_S(x_S)$ and $x_S$ attains the minimum
objective correction on $B_T$, both bounds coincide. This includes
unchanged objectives throughout the range. The statement follows by
equality in the last display. The implementation still verifies the
recommended target with an admissible run.

**Regret.** Intersect all evidence by maximizing floors and minimizing
ceilings. For verified best $g$ including zero, and unresolved set $P$,

$$
0\le G^*-g\le \max(\{0\}\cup\{U_T-g:T\in P\}).
$$

Every verified value is at most $g$, and each remaining value is bounded
by its own ceiling. This proves the screen $U_T\le g$ and includes
failures in $P$. Unknown ceilings count as infinity. Reports are numerical
certificates conditional on solver evidence, tolerances and the finite
menu. A zero bound does not certify decisions outside the menu.

## Which auxiliary solves to buy

Build the largest level of each structural cell seen in an affordable
portfolio. Buy this joint model only if compatible, outside the menu
and permitted by the auxiliary budget. Retain integrality and baseline
costs. Generate additional models by lowering one cell to each weaker
level or deleting it. Check conflicts again since a lower level can
have a different business exclusion. Exclude empty and implementable
groups. Skip a restriction if the joint optimizer still fits, since the
same objective is then optimal there in exact arithmetic. If the joint
levels conflict, use the compatible groups from [multi](multi.md).

Let $P_{\rm live}$ contain unresolved targets with structural edits
whose ceilings exceed the highest known floor, including zero and the
verified best. For each candidate auxiliary model $S$ replace the coverage
test by $C_S=\{T\in P_{\rm live}:T\preceq S\}$. Keep the existing
budgeted maximum coverage rule. Each added group contributes the number
of targets it covers outside the current union. That marginal can only
decrease as more groups are chosen. Thus the existing exact enumeration
or greedy $1-(1-1/q)^q$ guarantee for $q>0$ applies to **coverage**
of the frozen target sets. It gives no guarantee that an individual
bound will improve. The remaining query budget uses the original
[conditional interval guarantee](portfolio.md). All new attempts count.
Cached and auxiliary runs can supply both kinds of evidence. Only
verified menu runs can win. Inspect `structural_tiers` for the ordered
MILP levels, and `floor_run_id`, `upper_run_id` and `relaxation_batch`
for the evidence. Levels implied by a solve never become extra purchases.

**Strict separation of the policies.** Maximize binary $x$ with
$x\le1/4$. Offer $n\ge2$ distinct free upper limits strictly between
$1/4$ and 1 on the same row. All integer gains are zero. The joint
maximum level is itself on the menu and there are no outside groups.
Both policies buy baseline LP pricing, yielding positive ceilings
equal to the edited limits. Both test the largest limit first. With
`multi` each subsequent distinct level still lacks a covering source,
so certification takes $n+1$ calls. With `tiered` the first integer
bound of zero covers all smaller limits. It takes two calls. This
compares these policies only. Rounding the row by inspection also
solves this family.

## Reproduction

From an installed checkout, run the following commands.

~~~bash
python -m unittest discover -s tests -v
python -m optilens.tier_benchmarks > audit.json
~~~

For the example above, use the following Python code.

~~~python
from dataclasses import replace
from optilens import ExperimentHistory, plan_portfolio
from optilens.benchmarks import capacitated_facility
from optilens.planning_benchmarks import _alternatives

m, _ = capacitated_facility()
full = [e for e, _ in _alternatives(m)]
edits = full + [replace(e, value=e.value + 2, cost=0.5)
                for e in full if e.kind == "coefficient"]
with ExperimentHistory(":memory:") as h:
    base = h.run(m)
    p = plan_portfolio(h, base["run_id"], edits, implementation_budget=2,
                       budget=4, max_size=2, strategy="tiered")
    print(p["structural_tiers"], p["relaxation_batch"])
    print(p["calls"], p["best_indices"], p["best_net_gain"], p["regret_bound"])
~~~

The CLI accepts `--strategy tiered` and an optional `--max-auxiliary`
on `history ... portfolio`. The strategy and cap persist on resume.

## Results

The [audit](../benchmarks/tiers.json) uses fresh histories for every
policy and budget. The six original models reproduce the call counts
and outcomes of the [December 31 planner](https://github.com/Rohitd922/Optilens/tree/d47e44eda010700821ad023b490652afe262f592).
The later [transfer and multi implementation](https://github.com/Rohitd922/Optilens/tree/b68413a5cf9e6850d8ef18c6bc74f72247f39bb0)
already achieved 11 calls on these models. With one level per cell,
tiered and multi make the same decisions on this suite.

| Original six | Calls at cap 4 | Hits | Certificates | Calls at cap 500 | Seconds at cap 500 |
|---|---:|---:|---:|---:|---:|
| Interval | 15 | 5 | 3 | 137 | 4.582 |
| Reuse | 15 | 6 | 4 | 62 | 2.296 |
| Transfer | 11 | 6 | 6 | 11 | 0.356 |
| Multi | 11 | 6 | 6 | 11 | 0.350 |
| Tiered | 11 | 6 | 6 | 11 | 0.347 |
| Integrated MILP | 6 | 6 | 6 | 6 | 0.112 |

Full certification of the two capacitated models took 28 and 100 calls
with interval, 13 and 42 with reuse, and two each with transfer, multi
or tiered. On [stress seeds 71–75](multi.md) with unequal fees and
exclusions, multi and tiered certified five in 13 calls at cap four.
Transfer certified four in 13 calls, missing seed 74 by 12.5.

The second table uses the four-site model and ten 5-site, 12-customer
models with seeds 96–105. Each site has a two-unit option at 0.5, a
four-unit option at 1, and a 50% opening discount at 1. Expansion levels
on the same cell conflict. The fee and size caps are two.

| Eleven two-level menus | Calls at cap 4 | Hits | Certificates | Calls at cap 500 | Seconds at cap 500 |
|---|---:|---:|---:|---:|---:|
| Interval | 44 | 8 | 0 | 980 | 14.957 |
| Reuse | 44 | 8 | 0 | 567 | 10.717 |
| Transfer | 44 | 8 | 0 | 567 | 10.783 |
| Multi | 44 | 8 | 0 | 178 | 3.878 |
| Tiered | 41 | 10 | 6 | 58 | 1.305 |
| Integrated MILP | 11 | 11 | 11 | 11 | 0.282 |

At cap 500 every method certified every case. Tiered spent 22 of 58
calls on auxiliary models. Its only miss at cap four was seed 104.
Two partial models covered all 20 live structural targets, yet both
improved the auxiliary operating bound from 371 to only 372. After
verification the planner had gain 37.5 and regret bound 10. One more
call on resume verified two discounts at gain 47.5, closing the gap.
This also shows why an attainable floor cannot replace the verified best.

The independent oracle runs last. It rebuilds arrays and checks intervals,
screens, chosen values, regret, and call counts on 656 original, 195
stress and 1,224 two-level admissible portfolios. Its 2,155 calls include
80 excluded stress combinations. The [joint MILP](transfer.md) uses one
binary flag per option and an exclusion for each pair of levels on the
same cell. It verifies the joint solution and its projection. One joint
run per case serves both budget columns. The joint formulation
supports these benchmark families only.

Times are single local observations without time limits. Planner times
include history and bound propagation after baseline. Joint times include
model building and projection without history. Both exclude the oracle.
These synthetic tests favor the integrated MILP for a one-off decision.
Call counts matter separately when an application exposes only individual
operating solves, or when a persistent audit of the alternatives is needed.

## Research position

[Schrage and Wolsey (1985)](https://doi.org/10.1287/opre.33.5.1008)
studied bounds after changes in integer program data. The more recent
[Mixed-Integer Program Sensitivity Analysis via Branch-and-Bound Trees](https://arxiv.org/abs/2611.04415)
describes bounded Lagrangian evaluation under simultaneous changes
and reuse of node information. [SCIP reoptimization](https://optimization-online.org/wp-content/uploads/2016/03/5360.pdf)
also exploits shrinking feasible regions and changing objective functions.
[Tuy (2000)](https://doi.org/10.1137/S1052623499359828) developed
monotonic optimization, and [Kothari and Luedtke](https://arxiv.org/abs/2411.09091)
reuse dual solutions across Benders replications.

The evidence supports an engineering contribution. OptiLens orders
mutually exclusive levels for bounding, checks a shared solution against
each target, and selects additional operating models under a call limit.
It needs only ordinary solver results and LP prices. It does not require
access to a branch-and-bound tree. Priority for this combination remains
open. An algorithmic novelty claim would need a closer comparison with
solver-native reuse, and evidence on public instances under equal time
budgets, including repeated changes to fees and exclusions.
