# 04B2 | Exploratory archive audit

The fitted DQN showed no detectable advantage from using a block’s own mask forecast over a common shift. The controlled cutoff increase lowered fitted gaps on average, including cases that kept the same action. Changing the mask design gave a different result.

## Which action did the fitted learner choose?

Each column uses 120 fitted decisions, with six cutoffs per block. Positive paired contrasts favor masks.

| Learner | Pooled misses | Own-mask misses | Common cutoff | Always safe | Always advance |
| --- | ---: | ---: | ---: | ---: | ---: |
| DQN | 55 | 44 | 41 | 43 | 77 |
| Direct table | 80 | 49 | 40 | 0 | 120 |

The frozen DQN contrast was +9.17 percentage points for masking over pooled (95% block interval [-1.67, +19.17]). At cutoffs 6 and 6.5 pooled says advance and common says safe. The total error difference on those 40 rows is 14, implying 27 fitted safe choices and 13 advances. The rows show 12/8 safe/advance at 6 and 15/5 at 6.5. Totals alone leave those splits and the specific blocks unknown. Masks won 21 and lost 10 against pooled on the 31 disagreements, and won 4 and lost 7 against common on the 11 disagreements. The mask improvement over common was -2.50 pp (95% [-8.33, +4.17]).

Actual versus off-diagonal pairing missed 36.67% versus 36.32%. The pairing gain was -0.351 pp. The lower-tail permutation p-value was 0.663 over 50,000 draws (20,590 lower, 12,558 tied, plus one). The test assumes the complete six-cutoff profiles are exchangeable under the null of no association. The common design and distinct recorded seeds support one stratum. The direct table always chose safe, so each forecast’s advance count exactly equals its miss count and re-pairing gains zero. [Randomized permutation convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)

## Did the signed gap move?

With controlled masks the ideal change from cutoff 6.5 to 6.7 was -0.00228214. Intervals below resample whole blocks. Endpoint errors are mean absolute fitted-minus-ideal gaps.

| Learner | Mean change [95% interval] | Median | Blocks down | Down with same action | Endpoint errors at 6.5 / 6.7 | Paired error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | -0.002080 [-0.003853, -0.000366] | -0.001601 | 13/20 | 10/17 | 0.0525 / 0.0536 | 0.003310 |
| Direct table | -0.001594 [-0.001859, -0.001333] | -0.001616 | 20/20 | 20/20 | 0.1213 / 0.1206 | 0.000800 |

DQN switched advance to safe in 3/20 blocks. The other direction and both table switch counts were zero. Taking the difference cancelled 96.9% of the DQN absolute endpoint-error sum and 99.7% for the table.

At cutoffs 6, 6.5 and 6.7, controlled minus ordinary predicted mean gap increases of 0.00320, 0.00637 and 0.00653. The fitted mean changes were small and negative for both architectures, with every interval including zero. Regenerated pairs verified that only hazard masks changed. At 12,000 updates, mean absolute gap error and mean maximum backup residual decreased in all four architecture/design groups. The extensions cover three selected blocks per design at cutoff 6.5 only, which gives a single point on each putative long-run curve.

## Handoff to 04C

The anchor cells below use 3,000 updates. Each cell has ten blocks. Wrong unanimity means all ten heads backed an action with positive true-game regret. Gap error is the signed fitted-minus-masked ideal gap.

| Learner | Loss | Advance .005 / .020 | Wrong unanimous .005 / .020 | Policy loss .005 / .020 | Mean gap error .005 / .020 |
| --- | --- | ---: | ---: | ---: | ---: |
| DQN | Huber 1 | 10 / 10 | 0 / 6 | 0.00000 / 0.68580 | +0.00394 / +0.00751 |
| DQN | Huber 20 | 8 / 4 | 0 / 0 | 0.05481 / 0.27432 | +0.00233 / +0.03443 |
| DQN | MSE | 8 / 4 | 0 / 0 | 0.05481 / 0.27432 | +0.00237 / +0.03332 |
| Direct table | Huber 1 | 0 / 0 | 2 / 0 | 0.27407 / 0.00000 | -0.12084 / -0.11973 |
| Direct table | Huber 20 | 0 / 0 | 2 / 0 | 0.27407 / 0.00000 | -0.12393 / -0.04824 |
| Direct table | MSE | 0 / 0 | 2 / 0 | 0.27407 / 0.00000 | -0.12393 / -0.04824 |

The fitted table’s gap was lower at .020 in 10/10 paired blocks for each loss. Its greedy action stayed safe at both hazards. Keep confidence, the signed gap and the chosen action as separate 04C outcomes. Freeze its initial forecasts using development archives before inspecting any fresh 04C outcomes.

Historical MSE DQN advanced in 4/5 replay orders on constructed 8/800, with the half rotation alone changing the original action. On the natural .005 replicate, DQN advanced in 3/5 orders, with the half rotation and both permutations changing the original safe action. The fitted table stayed safe throughout both final-500-update diagnostics.

## Checks and reproduction

The audit reconciled 1,020 fits, 2,052 endpoints, and 1,800 independent exact natural scores. It verified both source hashes for the historical check by reconstructing the original two-line assertion in memory. The old 1e-7 absolute tolerance applied only to each historical tail’s final gap versus its archived endpoint. The revised tolerance is 2 × heads × float32 epsilon × max(1, max absolute start Q). 8/20 comparisons exceeded the old tolerance. The maximum difference was 9.54e-7. Every saved tail value and classification reproduced. The frozen primary estimates, intervals and actions reproduced exactly.

- [Input hashes](inputs_sha256.csv) · [Audit summary](audit.json) · [Historical tolerance rows](historical_tail_tolerance.csv) · [Near-zero gaps](precision_near_zero.csv)
- [Block forecast scores](pairing_blocks.csv) · [Cutoff counts](pairing_by_cutoff.csv) · [Mismatch matrix](pairing_mismatch_matrix.csv)
- [Controlled cutoff pairs](controlled_cutoff_response_blocks.csv) · [Controlled minus ordinary pairs](controlled_minus_ordinary_blocks.csv) · [Continuations](continuation_response_blocks.csv)
- [Full natural policy scoring](natural_policy_scores.csv) · [Paired natural anchors](natural_anchor_block_pairs.csv) · [Historical orders](historical_order_runs.csv)

Run from the repository root with a fresh output path.

```sh
python -m scripts.run_cliff_trap_boundary_b2 --archive results/cliff_trap_boundary/04B_v1 --output results/cliff_trap_boundary/04B2_v1
```
