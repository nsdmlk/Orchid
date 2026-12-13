# 04A — Where clipped TD changes the Cliff-Trap decision

For this four-state corridor, the expected-return start switches at
**p = 0.0090943838**. The ideal sampled Huber backup with cutoff 1 switches at
**p = 0.1186296934**. Between those probabilities it prefers advance even
though safe gives higher expected discounted return. At p = 0.020 the ideal
start switches from advance to safe as the cutoff passes **6.5952471206**.
Huber 20 and MSE have the same ideal start boundary in this game.

## Derivation and numerical check

Freeze the next values and set the action value to a root of
$\mathbb E[\operatorname{clip}(Y-q,-d,d)\mid s,a]=0$, with
$Y=r+\gamma(1-\mathrm{terminal})\max Q(s')$. Torch Huber has this sample
score, up to the sign convention for differentiation with respect to $q$.
MSE instead sets $q=\mathbb E[Y\mid s,a]$. Clipping the *conditional mean*
error preserves its zero. Clipping rewards changes $r$ directly. Global
gradient norm clipping rescales the assembled gradient. Orchid also selects
the next action with the online network and evaluates it with a lagged target
network. Shared parameters, frozen priors, masks, Adam, and finite updates
matter for the fitted values.

At a start tie, safe resets to the start and therefore
$S=0.2+\gamma S=0.2/(1-\gamma)$. At this same reset value, taking $j>0$
steps and then choosing safe yields $\gamma^j S<S$. Only completing the
corridor can tie safe. The first three advances are deterministic with zero
reward, so the final risky value needed to tie is $z=S/\gamma^3$. Success
gives $1+\gamma S$ because it resets. Catastrophe gives $-10$ with zero
continuation. The success and catastrophe residuals at $z$ are $A$ and $-B$,
with $A=1+\gamma S-z=0.1345968800$ and $B=10+z=14.6654031200$.

The resulting score at the tie is $(1-p)\min(A,d)-p\min(B,d)$. A positive
score places the final-action root above $z$, and a negative score places it
below. To see why this also determines the fixed-point start, hold the reset
value at any $x$, solve the final risky backup, and work backwards. The
resulting scalar start update is monotone and $\gamma$-Lipschitz. The root
statistic is monotone under componentwise target changes and shifts by the
same amount under a common translation, so changes in continuation targets
bound changes in its root. These facts also make the full ideal Bellman
operator a sup-norm contraction under the midpoint convention. When the
score at $x=S$ is negative, safe fixes $S$ and strictly wins at the start.
When it is positive, the scalar update takes $S$ above itself, so its fixed
point exceeds $S$. At that fixed point the safe value $0.2+\gamma x$ is
strictly below $x$. A zero score with a unique root gives a start tie.

The probability switch is $p_*(d)=\min(A,d)/[\min(A,d)+\min(B,d)]$. For
$d\le A$ it is $1/2$, for $A<d<B$ it is $A/(A+d)$, and for $d\ge B$ it
saturates at the MSE switch $p_M=A/(A+B)$. Inverting gives
$d_*=(1-p)A/p$ only for $p_M<p<1/2$. Below $p_M$ advance always wins.
At $p_M$ cutoffs below $B$ favor advance and those at or above $B$ tie.
Above $1/2$ safe always wins. For an equally weighted two-point target
with separation exceeding $2d$, every point in the interval between the two
inner clipping edges is a root. The solver brackets both edges and uses their
midpoint. At $p=1/2$ and $d\le A$, zero tie score means $z$ is an admissible
root. The selected fixed-point decision can depend on the root convention.
The calculated boundaries apply to constant catastrophe size and the proved
residual ordering $0<A<B$. Contraction is a property of the selected ideal
backup and gives no finite neural-training convergence guarantee.

Independent float64 bracketing and iteration agreed on **2,889** grid
solutions over 321 probabilities from 0 to .16. Across the grid, the maximum
Bellman residual was $9.54\times10^{-12}$ and the largest clipped-score
residual was $9.51\times10^{-12}$. Independent numerical switches were within
$3.51\times10^{-11}$ of the formula. Enumerating all 16 policies gave Q values
within $1.77\times10^{-9}$ of the repository's expected-return oracle.
[Switch checks](switches.csv) · [Probability grid](probability_grid.csv) ·
[Cutoff curve](cutoff_curve.csv) · [Plot](boundary_curves.png) · [Audit and tolerances](audit.json)

## Fixed replay and online evidence

All 24 regenerated datasets and schedules matched their hashes. Every pooled
dataset and every masked head covered all eight active state-action pairs.
Pooled versus masked ideal-start agreement with fitted DQN on the 20 natural
datasets was **20 vs 20** for Huber 1 and **17 vs 19** for both MSE and
Huber 20. The dataset mean absolute difference between masked and fitted
start gaps averaged 0.00698 for Huber 1, 0.03435 for MSE, and 0.03486 for
Huber 20. The corresponding per-head action matches were 192/200, 149/200,
and 147/200. The heads within a dataset share evidence. Each of the 12
constructed predictions contributes once to agreement. The two true scoring
games per prediction give 24 constructed scoring rows.

At constructed 8/800, pooled MSE favored safe with start gap −0.011492.
Masked MSE also favored safe by mean Q (−0.013085), despite six heads
voting for advance. Fitted MSE advanced (+0.005496) with seven advance
votes. The sole natural masked MSE mismatch had two catastrophes in 800
visits at true p = .005. All ten ideal heads advanced, with a mean gap of
+0.022365. The trained ensemble chose safe with gap −0.013637 and three advance
votes. Every head's masked replay frequency in that run was below the MSE
boundary. Final gaps and replay totals leave the influence of order, finite
updates, target lag, and network generalization unresolved. Population
probability is used for sampling reconstruction and true-game scoring.
The predictors use pooled or masked unique event rates, and the tables
separately record the frequencies of repeated replay draws.
[Dataset and schedule hashes](fixed_datasets.csv) · [Head counts](fixed_head_support.csv) ·
[Head comparisons](fixed_head_comparisons.csv) · [Start comparisons](fixed_start_comparisons.csv) ·
[True-game scores](fixed_true_game_scores.csv)

The online audit verified 260 runs, 1,560 distinct checkpoint decisions, and
3,120 weighted metric rows. It recomputed the 100 fresh finals and independently
scored all 260 final policies. At episode 1,000, all start changes in the fresh
Huber 1 minus MSE comparison were from MSE safe to Huber 1 advance.

| True p | Huber 1 / MSE correct starts | Directional switches | Mean Huber 1 − MSE policy loss |
| --- | --- | --- | --- |
| .005 | 10/10 / 6/10 | 4/10 | −0.109628 |
| .008 | 10/10 / 3/10 | 7/10 | −0.050626 |
| .010 | 0/10 / 5/10 | 5/10 | +0.029673 |
| .020 | 0/10 / 10/10 | 10/10 | +0.685798 |

At .020, Huber 1 made 10 errors in 10 starts with at least nine votes,
including seven errors in seven unanimous starts. Each comparator made zero
errors in eight starts with at least nine votes, including zero errors in six
unanimous starts. All ten observed primary loss differences are identical.
Every frozen bootstrap resample has the same mean, giving the point interval
[+0.685798, +0.685798]. The exact two-sided 95% Clopper–Pearson interval for
the directional switch probability is **[0.6915, 1.0000]** over independent
seed pairs. Each learner collected its own experience.
[Fresh finals](online_fresh_final.csv) · [Vote thresholds](online_fresh_cells.csv) ·
[Fresh contrasts](online_fresh_paired_contrasts.csv) · [Original contrasts and cohorts](online_original_paired_contrasts.csv) ·
[Ten raw primary pairs](online_primary_pairs.csv) · [Bootstrap and switch intervals](online_primary_summary.csv)

The exploratory counting reference knows the dynamics and mean penalty.
On the original full grid it covered 128/160 histories and got 128/128 right
against 85/128 for the corresponding learners (101/160 on all histories).
On the fresh panel it covered 100/100 and got 89/100 right against 63/100.
Zero exposure is an abstention. The shorter pilot is a separate archive.
[Exploratory counting episodes](online_counting_final.csv) · [Exploratory summary](online_counting_summary.csv)

## Relation to prior work and 04B

- Patterson, Liao and White distinguish applying Huber to each sampled TD error
  before averaging from applying Huber to the Bellman residual after averaging.
  These calculations concern the former with fixed next values. [§3.2](https://arxiv.org/pdf/2205.08464v1#page=3)
- Taggart's symmetric Huber functional is the set of roots of the capped
  identification score. Proposition 3.4 describes the interval case, and
  §4.1 connects the roots to expected Huber loss. [§§3–4](https://arxiv.org/html/2108.12426v2)
- The equation has the form of Shen et al.'s nonlinear utility of a sampled
  TD error with zero acceptance level. Their stated convergence theorem
  requires a strictly increasing utility with a positive lower slope bound.
  The clipped score has flat tails. [§3, equations 13–14 and Theorem 3.2](https://arxiv.org/html/1311.2097v3)

Whether a prior paper already gives this particular reset-corridor boundary,
or uses a comparable masked fixed-replay test of the reversal, remains open.
04B can sweep cutoffs on either side of 6.595247 at p = .020 and sweep p
across .009094384 and .118629693. On controlled finite samples it can compare
the signed fitted mean-Q gaps against pooled and masked predictions, while
tracking individual votes and actual clipped residuals. Those tests assess how
closely finite ensembles follow the reference, including the two disagreements
above.

## Reproduce

Run from the repository root with the existing requirements installed and a
fresh output path.

```bash
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary --output results/cliff_trap_boundary/04A_v1
```
