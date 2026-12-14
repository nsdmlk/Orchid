# Orchid 04C | Research handoff for Erik and Ilya

**Yes, in this study.** At .020, N=3200 and 3,000 updates, 20/20 datasets had ten supported empirical MSE heads choosing safe and ten ideal Huber 1 heads choosing advance under the same masks. Fitted Huber 1 was unanimously wrong in 11/20 of those cases. Safe is optimal for expected discounted return in the .020 game. All 20 Huber 1 DQNs advanced with mean policy value loss 0.685798. Huber 20 and MSE chose safe in all 20 and lost zero. Every head in every primary dataset retained and trained on at least one unique catastrophe.

Huber 1 and Huber 20 DQN had 11/20 and 0/20 wrong-unanimous starts. The paired difference was +55.0%, 95% whole-block interval [+0.350, +0.750]. The exact marginal intervals were [+0.315, +0.769] and [+0.000, +0.168]. Paired counts (both, Huber 1 only, Huber 20 only, neither) were 0, 11, 0, 9.

## Data size and training budget

| DQN cell at 3,000 updates | N=200 | N=800 | N=3200 |
| --- | ---: | ---: | ---: |
| p=0.020, huber1 wrong unanimous | 7/20 | 8/20 | 11/20 |
| p=0.020, huber20 wrong unanimous | 0/20 | 0/20 | 0/20 |
| p=0.020, mse wrong unanimous | 0/20 | 0/20 | 0/20 |
| p=0.005, huber1 wrong unanimous | 0/10 | 0/10 | 0/10 |
| p=0.005, huber20 wrong unanimous | 1/10 | 0/10 | 0/10 |
| p=0.005, mse wrong unanimous | 0/10 | 0/10 | 0/10 |

The 200-to-3200 DQN Huber 1 change at .020 was +20.0%, 95% [-0.050, +0.450].

| .020 DQN Huber 1, first ten blocks | N=200 | N=800 | N=3200 |
| --- | ---: | ---: | ---: |
| Fixed N, 3,000 | 3/10 | 4/10 | 4/10 |
| Fixed N, 12,000 | 7/10 | 7/10 | 3/10 |
| Equal expected draws per row | 3/10 | 4/10 | 3/10 |

At N=3200 in the same ten high-risk continuation blocks, the Huber 1 sampled table went from 0/10 wrong-unanimous starts at 3,000 updates to 10/10 at 12,000. Its mean gap moved from −0.08995 to +0.02688 and its mean absolute per-head gap error fell from 0.14187 to 0.00078. Mean maximum empirical backup residual fell from 0.67104 to 0.00673. DQN had 4/10 then 3/10 wrong unanimity in those blocks (paired change −10 pp, 95% interval −40 to +20).

The equal-draw comparison uses about 87.27 expected draws per row. It links different budgets and sample sizes. The finite-table fits measure sampled optimization at those budgets. The exact empirical tables describe the loss-specific fixed point. The tested budgets do not identify the long-run fitted behavior.

## Signed gap, action and return

Hazard effects below compare the genuinely paired .020 and .005 datasets at N=3200 and 3,000 updates. Negative means the high-risk gap is lower. The whole grid, including 12,000-update pairs, is in the CSV.

| Learner | Loss | Negative gap changes | Low advance/high safe | Mean fitted change | Mean empirical masked change |
| --- | --- | ---: | ---: | ---: | ---: |
| dqn | huber1 | 7/10 | 0/10 | -0.004427 | -0.003498 |
| dqn | huber20 | 10/10 | 8/10 | -0.114517 | -0.147186 |
| dqn | mse | 10/10 | 8/10 | -0.114110 | -0.147186 |
| table | huber1 | 10/10 | 0/10 | -0.002267 | -0.003498 |
| table | huber20 | 10/10 | 0/10 | -0.042799 | -0.147186 |
| table | mse | 10/10 | 0/10 | -0.042798 | -0.147186 |

The population ideal changes are −0.003555 for Huber 1 and −0.152086 for Huber 20 and MSE. Keeping the signed gap distinct from mean-Q action, ten-head vote share and true-game policy loss makes it possible to see correct ordering even when the action stays the same.

## Evidence and ideal predictions

| .020 at 3,000 | Both ideal decisions in all heads | Same event and Huber 1 wrong unanimity | Every head used an event |
| --- | ---: | ---: | ---: |
| N=200 | 6/20 | 3/20 | 8/20 |
| N=800 | 16/20 | 7/20 | 20/20 |
| N=3200 | 20/20 | 11/20 | 20/20 |

The independent binomial calculation gives joint ideal probabilities of 0.41901, 0.76870 and 0.99744. At fixed empirical hazard frequency .020 the simulated mask-specific median switches were about 5.206, 5.857 and 6.206. The theory tables give the central 90% ranges and censoring counts. With finitely many heads, independent Bernoulli retention and support growing at every pair, retained rates concentrate at .020 away from both decision ties. This explains the ideal limit.

## Verification and reproduction

Local revision `ae90493c3890feadf95a45d16f5d7f1efb9e646a` with hashed working-tree sources. Protocol SHA-256 `d04c57a07c978fe2186d4c030364a3bc2a6440355e9cdbcefa35fe8b06190bfe`. The run validated 540 fits and 1,980 fitted endpoints in 33 minutes 8 seconds with 16 workers. Every distinct fitted or forecast policy encountered was checked against an independent active-state linear solve.

Prior 04B2 remains exploratory. Its 20 controlled DQN changes averaged -0.002080 with 95% block interval [-0.003853, -0.000366]. The mean deviation from the ideal was +0.000202 with interval [-0.001571, +0.001916].

- [Frozen protocol](PROTOCOL.md) · [Seed index](seed_index.csv) · [Run index](run_index.csv) · [Analysis provenance](AMENDMENTS.json)
- [Primary blocks](analysis/primary_blocks.csv) · [Budget contrasts](analysis/budget_contrasts.csv) · [Hazard pairs](analysis/hazard_pairs.csv) · [Fitted confidence and return](analysis/fitted_cells.csv)
- [Evidence rows](analysis/evidence_endpoints.csv) · [Head start gaps](analysis/per_head_start.csv) · [Exact ideal probabilities](theory_probabilities.csv) · [Simulated switches](theory_switches.csv)

Use a fresh output path from the matching checkout. Run on CPU with NumPy and PyTorch versions in the protocol.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary_c dry-run
out=results/cliff_trap_boundary/04C_v2
python -m scripts.run_cliff_trap_boundary_c freeze --output "$out"
python -m src.cliff_trap_boundary_c_report --output "$out"
python -m scripts.run_cliff_trap_boundary_c theory --output "$out"
python -m scripts.run_cliff_trap_boundary_c train --output "$out" --workers 16
python -m scripts.run_cliff_trap_boundary_c analyze --output "$out"
python -m scripts.package_cliff_trap_boundary_c --results "$out" \
  --review results/cliff_trap_boundary/04C_review_v2 --verify-suite
```
