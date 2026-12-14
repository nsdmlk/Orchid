# Online Cliff-Trap confirmation protocol

The protocol was frozen on 2026-12-12 at 18:24:03 Asia/Shanghai, before full
training. [protocol.json](protocol.json) records the exact job IDs, both seed
streams, the resolved settings, and SHA-256 digests of the training sources and
configs. The full study has 260 runs and 3,120 metric rows. Each of six
checkpoints has one row for each of two weightings.

| Panel | Probability | Catastrophe sizes | Exploration | Losses | Seeds | Runs |
| --- | --- | --- | --- | --- | --- | ---: |
| Original | .005, .020 | Constant, Pareto | Passive, Thompson | Huber cutoff 1, MSE | 0–9 | 160 |
| Fresh confirmation | .005, .008, .010, .020 | Constant | Passive | Huber cutoff 1, MSE | 1000–1009 | 80 |
| Fresh cutoff comparison | .005, .020 | Constant | Passive | Huber cutoff 20 | 1000–1009 | 20 |

The original config keeps 1,000 episodes of at most 30 steps and checkpoints
at 50, 100, 200, 400, 600 and 1,000. The confirmation panels match this training
budget. The original seeds 0–2 overlap the archived pilot. Report 3–9 separately.
The passive epsilon schedules decay across the specified budget, so the pilot's
200-episode schedule differs from the first 200 episodes of the full study. The
fresh seed block was absent from the local Cliff-Trap configs and archives.
For each seed the loss variants share the agent and environment seeds. The
sampled paths and observations can diverge after their policies diverge.

## Analysis rules

- The primary endpoint is the fresh confirmation at p = .020 and episode
  1,000. For each seed, subtract the MSE whole-policy value loss from the Huber
  cutoff 1 loss. Positive differences mean Huber cutoff 1 loses more reward.
- Report the mean difference and a paired 95% percentile interval from 20,000
  resamples of the paired seeds. Use NumPy's default generator with seed 12345
  and linear .025 and .975 quantiles. At both anchors report Huber 1 minus Huber
  20 and Huber 20 minus MSE as secondary contrasts. Summarize the original
  grid within each probability, reward law and exploration mode. The two
  intermediate probabilities and earlier checkpoints are descriptive.
- The start action is the first-index argmax of the mean head Q values. Its
  confidence is the vote fraction for that action. Count switches in both
  directions, and check for vote and downstream policy differences when starts
  match. A vote fraction of at least .90 is covered. Use all starts as the
  coverage denominator and covered starts for high-confidence error. Keep
  undefined rates when the error denominator is zero. Report hazard visits and
  catastrophes as cumulative environment counts.
- Whole-policy loss is the difference in true-game discounted start value
  between the optimal policy and the entire mean-Q greedy policy. Huber
  cutoffs 1 and 20 share the same quadratic coefficient. MSE has twice that
  coefficient. The paired Huber comparison isolates the cutoff choice in the
  training rule. Its online effect includes the experience generated in response
  to that choice. No practical-equivalence margin was set.
- Task 05 reserves seed 1000 at both anchors for all three losses. Save its
  final online network including frozen priors, the matching settings, and
  training-time measurements. Model selection is fixed by the seed and panel,
  regardless of the resulting policies.

## Execution

Install `requirements.txt` and run from the repository root. The full-study
entry point checks the frozen source and config hashes before training. It
stores runs in separate panel directories and keeps each completed shard with
its resolved job and artifact hashes. Rerun the same command to reuse verified
shards and complete missing runs. Run IDs follow the legacy format inside a
panel. Across panels use panel, run ID, loss variant, and cutoff.

```bash
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap --config configs/cliff_trap.yaml --dry-run
python -m scripts.run_cliff_trap --config configs/cliff_trap_confirmation_grid.yaml --dry-run
python -m scripts.run_cliff_trap --config configs/cliff_trap_confirmation_anchors.yaml --dry-run

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.run_cliff_trap_confirmation --root results/confirmation/cliff_trap_v1 --dry-run
python -m scripts.run_cliff_trap_confirmation --root results/confirmation/cliff_trap_v1 --smoke --workers 6
python -m scripts.run_cliff_trap_confirmation --root results/confirmation/cliff_trap_v1 --workers 16
python -m scripts.analyze_cliff_trap_confirmation --results results/confirmation/cliff_trap_v1
python -m scripts.verify_cliff_trap_inference --protocol results/confirmation/cliff_trap_v1/protocol.json --benchmark
```

The smoke command writes to the sibling `cliff_trap_v1_smoke` directory.
The archived [pilot](../../cliff_trap_pilot/) and
[paired fixed replay](../../fixed_replay/cliff_trap_v1/) provide context.
