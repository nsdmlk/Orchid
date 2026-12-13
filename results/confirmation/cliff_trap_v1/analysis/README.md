# Cliff-Trap online confirmation

The study contains 260 runs. The primary endpoint is the paired Huber 1 minus MSE difference in whole-policy value loss at episode 1,000, constant catastrophe loss, passive exploration, and p = .020. A positive difference means Huber 1 leaves more discounted reward on the table.

Across the 10 reserved seed pairs the mean difference was +0.685798 discounted reward units (paired 95% interval [+0.685798, +0.685798]). Intervals use percentile bootstrapping over seed pairs. Online pair members can collect different transitions because their actions affect exposure. No practical equivalence margin was specified.

| Reserved seed | Huber 1 policy loss | MSE policy loss | Huber 1 − MSE |
|---:|---:|---:|---:|
| 1000 | 0.685798 | 0.000000 | +0.685798 |
| 1001 | 0.685798 | 0.000000 | +0.685798 |
| 1002 | 0.685798 | 0.000000 | +0.685798 |
| 1003 | 0.685798 | 0.000000 | +0.685798 |
| 1004 | 0.685798 | 0.000000 | +0.685798 |
| 1005 | 0.685798 | 0.000000 | +0.685798 |
| 1006 | 0.685798 | 0.000000 | +0.685798 |
| 1007 | 0.685798 | 0.000000 | +0.685798 |
| 1008 | 0.685798 | 0.000000 | +0.685798 |
| 1009 | 0.685798 | 0.000000 | +0.685798 |

## Fresh confirmation at episode 1,000

| p | Contrast (left − right) | Paired seeds | Mean policy loss difference | 95% interval | Safe→advance / advance→safe | Different downstream actions among shared starts |
|---:|---|---:|---:|---:|---:|---:|
| 0.005 | huber1 − huber20 (secondary) | 10 | -0.0274 | [-0.0822, +0.0000] | 1 / 0 | 0/9 |
| 0.005 | huber1 − mse (secondary) | 10 | -0.1096 | [-0.1918, -0.0274] | 4 / 0 | 0/6 |
| 0.005 | huber20 − mse (secondary) | 10 | -0.0822 | [-0.1644, +0.0000] | 3 / 0 | 0/7 |
| 0.008 | huber1 − mse (secondary) | 10 | -0.0506 | [-0.0723, -0.0289] | 7 / 0 | 0/3 |
| 0.010 | huber1 − mse (secondary) | 10 | +0.0297 | [+0.0119, +0.0475] | 5 / 0 | 0/5 |
| 0.020 | huber1 − huber20 (secondary) | 10 | +0.6858 | [+0.6858, +0.6858] | 10 / 0 | 0/0 |
| 0.020 | huber1 − mse (primary) | 10 | +0.6858 | [+0.6858, +0.6858] | 10 / 0 | 0/0 |
| 0.020 | huber20 − mse (secondary) | 10 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 | 5/10 |

Switch direction goes from the right-hand learner to the left-hand learner. Downstream disagreement compares the greedy actions at the remaining active states.

### Start outcomes and evidence

Coverage is the share of starts with at least 90% head agreement on the chosen action. The high-confidence error denominator is the number of covered starts. A dash means the rate is undefined because no starts were covered.

| p | Loss | Correct starts | Mean chosen-action vote fraction | Coverage at 90% | Errors among covered starts | Hazard visits | Catastrophes | Mean one-action regret | Mean whole-policy loss |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | huber1 | 10/10 | 0.980 | 10/10 | 0/10 | 47347 | 250 | 0.0000 | 0.0000 |
| 0.005 | huber20 | 9/10 | 0.880 | 6/10 | 0/6 | 39079 | 193 | 0.0014 | 0.0274 |
| 0.005 | mse | 6/10 | 0.740 | 4/10 | 0/4 | 38587 | 201 | 0.0055 | 0.1096 |
| 0.008 | huber1 | 10/10 | 1.000 | 10/10 | 0/10 | 47138 | 393 | 0.0000 | 0.0000 |
| 0.008 | mse | 3/10 | 0.820 | 4/10 | 3/4 | 30634 | 250 | 0.0025 | 0.0506 |
| 0.010 | huber1 | 0/10 | 0.970 | 9/10 | 9/9 | 46917 | 482 | 0.0115 | 0.0593 |
| 0.010 | mse | 5/10 | 0.770 | 3/10 | 3/3 | 27785 | 260 | 0.0057 | 0.0297 |
| 0.020 | huber1 | 0/10 | 0.970 | 10/10 | 10/10 | 45667 | 955 | 0.1384 | 0.6858 |
| 0.020 | huber20 | 10/10 | 0.900 | 8/10 | 0/8 | 11032 | 229 | 0.0000 | 0.0000 |
| 0.020 | mse | 10/10 | 0.920 | 8/10 | 0/8 | 10408 | 205 | 0.0000 | 0.0000 |

## Original design at episode 1,000

Seeds 0–2 overlap the online pilot. Seeds 3–9 are reported separately. The paired comparisons keep the original reward distribution and exploration strata.

| p | Distribution | Exploration | Seed cohort | Paired seeds | Mean Huber 1 − MSE policy loss | 95% interval | Safe→advance / advance→safe | Different downstream actions among shared starts |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 0.005 | constant | passive | 0–9 | 10 | -0.0548 | [-0.1370, +0.0000] | 2 / 0 | 0/8 |
| 0.005 | constant | thompson | 0–9 | 10 | -0.0822 | [-0.1644, +0.0000] | 3 / 0 | 0/7 |
| 0.005 | pareto | passive | 0–9 | 10 | -0.0274 | [-0.0822, +0.0000] | 1 / 0 | 0/9 |
| 0.005 | pareto | thompson | 0–9 | 10 | -0.0822 | [-0.1644, +0.0000] | 3 / 0 | 0/7 |
| 0.020 | constant | passive | 0–9 | 10 | +0.6172 | [+0.4801, +0.6858] | 9 / 0 | 0/1 |
| 0.020 | constant | thompson | 0–9 | 10 | +0.3429 | [+0.1372, +0.5486] | 5 / 0 | 0/5 |
| 0.020 | pareto | passive | 0–9 | 10 | +0.6858 | [+0.6858, +0.6858] | 10 / 0 | 0/0 |
| 0.020 | pareto | thompson | 0–9 | 10 | +0.4115 | [+0.2057, +0.6172] | 6 / 0 | 0/4 |
| 0.005 | constant | passive | 0–2 | 3 | -0.0914 | [-0.2741, +0.0000] | 1 / 0 | 0/2 |
| 0.005 | constant | thompson | 0–2 | 3 | -0.0914 | [-0.2741, +0.0000] | 1 / 0 | 0/2 |
| 0.005 | pareto | passive | 0–2 | 3 | -0.0914 | [-0.2741, +0.0000] | 1 / 0 | 0/2 |
| 0.005 | pareto | thompson | 0–2 | 3 | -0.0914 | [-0.2741, +0.0000] | 1 / 0 | 0/2 |
| 0.020 | constant | passive | 0–2 | 3 | +0.6858 | [+0.6858, +0.6858] | 3 / 0 | 0/0 |
| 0.020 | constant | thompson | 0–2 | 3 | +0.2286 | [+0.0000, +0.6858] | 1 / 0 | 0/2 |
| 0.020 | pareto | passive | 0–2 | 3 | +0.6858 | [+0.6858, +0.6858] | 3 / 0 | 0/0 |
| 0.020 | pareto | thompson | 0–2 | 3 | +0.4572 | [+0.0000, +0.6858] | 2 / 0 | 0/1 |
| 0.005 | constant | passive | 3–9 | 7 | -0.0392 | [-0.1175, +0.0000] | 1 / 0 | 0/6 |
| 0.005 | constant | thompson | 3–9 | 7 | -0.0783 | [-0.1566, +0.0000] | 2 / 0 | 0/5 |
| 0.005 | pareto | passive | 3–9 | 7 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 | 0/7 |
| 0.005 | pareto | thompson | 3–9 | 7 | -0.0783 | [-0.1566, +0.0000] | 2 / 0 | 0/5 |
| 0.020 | constant | passive | 3–9 | 7 | +0.5878 | [+0.3919, +0.6858] | 6 / 0 | 0/1 |
| 0.020 | constant | thompson | 3–9 | 7 | +0.3919 | [+0.0980, +0.5878] | 4 / 0 | 0/3 |
| 0.020 | pareto | passive | 3–9 | 7 | +0.6858 | [+0.6858, +0.6858] | 7 / 0 | 0/0 |
| 0.020 | pareto | thompson | 3–9 | 7 | +0.3919 | [+0.0980, +0.5878] | 4 / 0 | 0/3 |

## Data and checks

- [Run index](run_index.csv) links each audit archive, panel manifest and saved model.
- [Checkpoint rows](checkpoints.csv) give per-run actions, votes, regrets, exposure, event counts and the full active-state greedy policy.
- [Cell summaries](cells.csv) give accuracy, coverage and error denominators, reward losses and evidence totals for every checkpoint, including the original seed cohorts.
- [Paired seed differences](paired_seeds.csv) give both policies and each loss difference.
- [Paired summaries](paired_summary.csv) give signed counts, loss intervals and both learners’ cell statistics by checkpoint.
- [Archive verification](verification.json) records recomputation from per-head Q and independent linear-solve checks.
