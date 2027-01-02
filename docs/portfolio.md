# Which interventions should we implement, and which should we solve?

A site can buy extra capacity and negotiate an opening discount. The two
decisions affect different coefficients. The planner can now evaluate them
together, with a separate limit on the money spent and the solves used to
choose. The original [single-edit planner](planning.md) remains available.

The default strategy here is `interval`. See [cross-portfolio bounds](transfer.md)
for the opt-in `reuse` and `transfer` strategies, proofs, a direct MILP
comparison and the new audit. The original benchmark below is retained
as the reference. See [multiple relaxations](multi.md) and
[ordered capacity levels](tiers.md) for further opt-in strategies.

## Reproduce the small facility example

```python
from optilens import ExperimentHistory, Intervention, plan_portfolio, resume_plan
from optilens.benchmarks import capacitated_facility

model, _ = capacitated_facility()
choices = [
    Intervention("coefficient", "capacity_3", -16, cost=1, variable="open_3"),
    Intervention("objective", "open_3", 9.5, cost=1),
]
with ExperimentHistory(":memory:") as history:
    base = history.run(model)
    plan = plan_portfolio(history, base["run_id"], choices,
                          implementation_budget=2, max_size=2, budget=4)
    print(plan["best_indices"], plan["best_objective"], plan["best_net_gain"])
    print(history.get(plan["best_run_id"])["changes"])
    again = resume_plan(history, plan["plan_id"], budget=0)
    assert again["calls"] == 0
```

The capacity constraint changes from $q_3 \le 12 y_3$ to $q_3 \le 16 y_3$.
A closed site still ships zero. The fixed cost changes from 19 to 9.5.
The saved objective excludes the implementation fees.

| Implemented | Operating objective | Fees | Total cost | Net gain |
|---|---:|---:|---:|---:|
| Neither | 87 | 0 | 87 | 0 |
| Capacity | 75 | 1 | 76 | 11 |
| Discount | 77.5 | 1 | 78.5 | 8.5 |
| Both | 65.5 | 2 | 67.5 | 19.5 |

## Two separate optimization problems

Let $E$ index the supplied edits, $C$ the incompatible pairs, $k_i$ the
nonnegative fees, $B$ the implementation budget and $p$ the size cap.
The implementable portfolios are

$$
\mathcal F=\{S\subseteq E : |S|\le p,\quad k(S)=\sum_{i\in S}k_i\le B,
\quad \{i,j\}\not\subseteq S\ \forall\{i,j\}\in C\}.
$$

Write $z(S)$ for the reoptimized objective in its original units, $s=1$ for
minimization and $s=-1$ for maximization. The decision problem is

$$
\max_{S\in\mathcal F} G(S),\qquad
G(S)=s[z(\varnothing)-z(S)]-k(S).
$$

Doing nothing gives zero. The same fees govern affordability and reduce
benefit once. A search can test several mutually exclusive portfolios because
only the final recommendation would be implemented. For the experiment
problem, a query solves **one entire portfolio**. The call limit $K$ covers
all new solver invocations after the baseline, including failed attempts
and LP pricing. It does not limit time, memory or the number of edited cells.

The planner enumerates admissible subsets, pruning over-budget and conflicting
prefixes. With $n$ edits there can be $N=\sum_{j=1}^{\min(p,n)}\binom nj$
nonempty portfolios. Ranking costs $O(N\log N)$ after scoring, and the audit
stores all rows. Small $p$ is important even under a tiny solve budget.
For larger pools, an integrated MILP is a useful comparator. With bounded
variables, binary edit flags can multiply a continuous or integer variable
through an exact binary-product linearization. One such solve could be
expensive. Counting calls alone only makes sense for a fixed model-query API.

### Compatibility and evidence

- Supply [permitted edits](planning.md#allowed-edits) in a fixed order. Indices
  are zero-based. Use `conflicts=[(0, 1)]` for business exclusions, or repeat
  `--conflict I J` on the CLI. Other combinations are assumed permitted.
- Two assignments to one mathematical cell conflict. An exact duplicate is an
  input error, even at a different price. A coefficient change conflicts with
  lowering the same variable's lower bound below zero. These checks ensure
  order independence and preserve the original feasible decision.
- Every solve starts from the original snapshot. Reuse requires the same parent,
  child model and configuration, with optimal status and verification evidence.
  Fee changes are repriced. Reusing a discounted run does not apply a second discount.
- `resume-plan` appends another report with the same pool, exclusions and business
  limits. Its call budget is additional. A fresh larger budget can choose a
  different batch and even return a worse realized value. Resuming retains
  previous evidence. `best_indices=[]` and a null winning run mean no action.
- A limit, nonzero unresolved gap, unbounded result or failed verification cannot
  win. Such a candidate remains in the reported uncertainty. A null upper bound
  represents infinity. Inspect the linked run before implementing anything.

## Why the gain intervals are valid

Let $x_0$ be the saved optimum and $c_S$ the changed objective vector. The
feasibility-preserving restrictions give the lower bound

$$
L_S=-s(c_S-c_0)^\top x_0-k(S)\le G(S).
$$

For the upper bound, take baseline LP row prices $y$ in minimization orientation.
With $m(a,l,u)=\inf_{l\le t\le u}at$, the joint model has lower bound

$$
D_S=so+\sum_i m(y_i,\ell_{Si},u_{Si})+
\sum_j m((s c_S-A_S^\top y)_j,l_{Sj},h_{Sj}).
$$

Here $o$ is the offset, the first intervals are row bounds and the second
are variable bounds. Split the objective into $y^\top A_S x$ and a residual
linear form, then minimize each term separately over its interval. This
relaxation contains every integer solution too. Thus $U_S=s z(\varnothing)-D_S-k(S)$
is a valid ceiling. The [single-edit derivation](planning.md) also gives the
objective-only MILP bound. Its extension sums box contributions over changed
objective coordinates and includes the baseline gap **once**.

The implementation groups all effects on a column before taking its interval
minimum, using rational arithmetic on stored float coefficients. For example,
maximize $x$ over $[0,1]$. Doubling the price gains 1 and raising the cap to
4 gains 3. Doing both gains 7. Summing the two tight singleton bounds would
incorrectly exclude a real opportunity.

A MILP with pending structural changes uses a cached LP relaxation if available,
or spends one call to obtain prices when at least two calls are available.
An LP uses its own certificate. Objective-only pools require no extra solve.
The choice to buy prices is a heuristic.

## A selection guarantee for a limited number of solves

After pricing, let $b$ be the highest verified gain including zero and
$P$ the remaining portfolios. Each has an interval $[L_i,U_i]$. Consider
the information model where any combination of values in these intervals
is possible. Each successful query reveals the exact value of one portfolio.
Only a verified portfolio or the baseline may be recommended.

**Proposition.** For $q=\min(|P|,K-\text{pricing calls})$ unit-cost queries,
the minimax regret among deterministic policies is the smaller risk of two
batches. Take the $q$ largest ceilings, or take one largest floor and the
$q-1$ largest other ceilings. At $q=0$ use the empty batch. For any batch $Q$,

$$
R(Q)=\left[\max_{i\in P\setminus Q} U_i -
\max\left(b,\max_{i\in Q} L_i\right)\right]_+ .
$$

An empty outside set gives zero risk. If a ceiling is unknown and left outside,
risk is infinite. In ties the planner favors a floor that improves on $b$.

**Proof.** Put queried values at their floors and one unqueried value at
its ceiling. This realizes the expression, which also bounds every other
realization. For infinite endpoints take a supremum. Sort ceilings in
descending order. Any size-$q$ batch other than the first $q$ leaves a
ceiling at least $U_{(q)}$ outside. The second proposed batch leaves at most
$U_{(q)}$ outside and attains the largest possible queried floor. It therefore
weakly dominates every such alternative. When all floors are at most $b$,
the first batch suffices. For any deterministic adaptive policy, answer every
query with its floor. The resulting queried set leaves the same adversarial
completion available. Fewer queries cannot lower the minimax risk. This proves
the claim for adaptive policies as well.

For example, with $b=0$, one call and intervals $[0,10]$ and $[8,9]$,
testing the first risks 9. Testing the second risks only 2. With $[0,30]$
and $[8,9]$ the choice reverses. A fixed preference for high floors can fail.

**Scope.** `interval_minimax_regret` is the pre-solve risk assuming successful
queries after pricing. It is conditional on the intervals and verification
rule. Shared model structure can make some interval combinations impossible.
The result does not claim an optimal pricing policy, a randomized lower bound,
or minimax optimality with additional structural information.

**After execution**, let $b'$ be the realized best and $P'$ all portfolios
without verified optima, including screened, deferred and failed candidates.
The planner reports

$$
0\le G^*-b'\le \max(\{0\}\cup\{U_i-b':i\in P'\}).
$$

This follows by splitting verified and outstanding candidates. It needs
no independence or diminishing returns. Screening $U_i\le b'$ is safe and
frees a call for the next row. With successful solves the bound is at most
the planned risk. With failures use the final `regret_bound` even when planned
risk was zero. A zero bound certifies optimality within the supplied finite
menu subject to solver status, primal checks, LP verification, MILP bounds and
floating-point tolerances. These are numerical certificates.

## Interactions, greedy selection and counterexamples

Define the discrete cross-difference on every compatible background $T$ as

$$
I_{ij}(T)=G(T+i+j)-G(T+i)-G(T+j)+G(T),
$$

where $T+i$ denotes adding $i$. Fees cancel. Positive values indicate
complementarity, negative values substitution, and zero additivity at that
background. Submodularity requires nonpositive values throughout the relevant
domain. A single positive value disproves it. Zero interactions at the empty
set cannot prove it for larger portfolios.

In the small capacitated instance, the 28 pairs give 26 zeros, one positive
and one negative. Expanding site 1 and discounting site 0 each return $-1$
alone and $-1$ together, so $I=1$. Expanding site 3 and discounting site 1
give 11 and 7 separately and 10 together, so $I=-8$. The winning site 3
pair has $I=0$. Complementarity alone need not imply a profitable pair.

**Greedy can be arbitrarily poor even for a monotone LP.** Maximize
$M x+y$ with $x,y\ge0$, $x\le a$, $x\le b$, $y\le c$. Each edit raises
one zero right-hand side to one at no fee. With two slots, greedy first
chooses $c$ and finishes at 1. Choosing $a,b$ gives $M$, so the ratio tends
to zero. With three serial bounds on $x$, all singleton and pair effects on
$x$ vanish while the triple unlocks $M$. In the other direction, parallel
sources with unit demand yield $\min(1,a+b)$ and diminishing returns.

**When greedy is justified.** With independent customers and outside service,
enabling sites with savings $w_{ij}\ge0$ yields
$F(S)=\sum_j\max(\{0\}\cup\{w_{ij}:i\in S\})$.
Each new site's incremental saving decreases as the current best improves.
Subtracting modular fees preserves submodularity but can destroy monotonicity.
Reoptimizing capacitated facilities or discounting opening costs changes this
model. Under a pure cardinality cap $p\ge1$, normalized monotone submodular
net gain, and complete marginal scans, greedy gets at least
$1-(1-1/p)^p\ge 1-1/e$ of optimum. Indeed, adding an optimum to the current
set can close the gap using at most $p$ marginals, each no larger than the best
current one. Each round shrinks the remaining gap by a factor at most $1-1/p$.
This argument does not cover a truncated scan, arbitrary costs or conflicts.

More generally, if $I_{ij}(T)\le\epsilon$ for **all** needed backgrounds
through the union of a greedy set and an optimum, with $\epsilon\ge0$ and
monotonicity retained, the same proof gives the lower bound
$[1-(1-1/p)^p][G^*-\binom p2\epsilon]$.
The $j$th added marginal can exceed its current value by at most
$(j-1)\epsilon$. Sum and iterate the resulting gap recurrence. This is a
conditional bound. The empty-background pair audit alone cannot justify it.

## Supply-chain audit

Run the following after installation.

```bash
optilens portfolio-benchmark --budget 4
optilens portfolio-benchmark --budget 500
python -m unittest discover -s tests -p 'test_portfolio.py' -v
```

The six cases use the existing +4 supply/capacity and 50% setup/opening
discount menus. Every edit costs 1, $B=2$, $p=2$. Each case starts with a
fresh history and a separate baseline. The oracle rebuilds model arrays
independently and solves 63 singles and 593 pairs after the planner finishes.
The tests also enumerate the 4,096 assignments for all 37 operating scenarios
of the small capacitated model, and compare the interval rule to every query
batch and endpoint combination on small generated intervals.

[Four-call audit](../benchmarks/portfolio-results.json). Gains are net.
The last column gives the planner's remaining numerical bound.

| Model | Oracle | Planner | Calls | Capped greedy | Shuffled greedy mean | Bound |
|---|---:|---:|---:|---:|---:|---:|
| Transportation | 2 | 2 | 1 | 2 | 2 | 0 |
| Facility | 3 | 2.5 | 4 | 3 | 3 | 1 |
| Capacitated facility | 19.5 | 19.5 | 4 | 11 | 9.263 | 14.031 |
| Lot sizing | 3 | 3 | 1 | 1.5 | 1.5 | 0 |
| Seeded transportation | 22 | 22 | 1 | 0 | 6.696 | 0 |
| Seeded facility | 49.5 | 49.5 | 4 | 11 | 17.896 | 33.613 |

The planner used 15 calls, including two relaxation solves. It matched five
optima and certified three. Greedy matched two. On the missed facility case
the planner tested four alternatives with high ceilings, leaving the winning
single discount untested. The actual loss of 0.5 lies within the bound of 1.

Greedy scans every feasible addition to the current selection and takes the
largest positive marginal. A partial round returns the best portfolio seen
so far. The comparator replays oracle values, charging one simulated solve
per requested value. It cannot see future values. The default scans in input
order, the shuffled comparator averages 1,000 seeded permutations per case.
Four calls cannot finish even the singletons for three cases. This comparison
measures early stopping as much as marginal selection.

[Large-budget audit](../benchmarks/portfolio-full.json). With a cap of 500
per case, the planner certified all six in 137 calls versus 656 exhaustive
queries. Uncapped greedy found all six optima in 120 simulated calls and has
no general optimality certificate. The two capacitated models consumed 28
and 100 planner calls, respectively. Tightening those ceilings is a practical
priority. The benchmarks are synthetic and report call counts, with no
claim about wall time or performance on unseen data.

## Research positioning

The building blocks have clear precedents.

- [Demgensky, Noltemeier and Wirth (2004)](https://doi.org/10.1016/j.jda.2004.04.003)
  study joint cost and capacity upgrades in networks under an investment budget.
- [Murota and Shioura (2005)](https://doi.org/10.1016/j.disopt.2005.04.002)
  analyze substitutes and complements in network flows.
  [Nemhauser, Wolsey and Fisher (1978)](https://doi.org/10.1007/BF01588971)
  establish the classical cardinality guarantee.
- [Kurtz, Birbil and den Hertog (2026)](https://doi.org/10.1016/j.ejor.2025.06.016)
  formalize counterfactual explanations in linear optimization. OptiLens
  ranks a user-authorized menu by net operating improvement.
- [Viappiani and Boutilier (2009)](https://www.cs.toronto.edu/~cebly/Papers/Viappiani_Boutilier_recsys09.pdf)
  study setwise minimax regret. The batch objective above is a special case
  with rectangular uncertainty and a fallback option.
  [The robust selection problem with information discovery](https://arxiv.org/abs/2501.02510)
  also studies selecting queries before choosing an item, with budgeted uncertainty.

These precedents make a broad novelty claim premature. The contribution here
is a reproducible implementation linking joint LP/MILP bounds, interval-based
query allocation and saved evidence. The two-batch proof specializes a known
objective. Priority for that specialization has not been established.

A stronger research question is whether the shared feasible decisions and
dual information across portfolios can reduce the calls needed to certify
a prescribed gap. Compare against the independent-interval rule, complete
marginal scans and an integrated MILP under matched time limits. Hold out
instances, vary fees and conflicts, and report both time to first good
decision and time to certificate.
