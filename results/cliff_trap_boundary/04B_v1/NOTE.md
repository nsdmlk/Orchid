# 04B | Which switch does Bootstrapped DQN follow?

Individual masks reduced DQN disagreement with the pooled ideal. The paired interval included zero, and the simulated common cutoff missed fewer starts. Fitted gap errors were too large to locate the ideal switch.

The signed start gap is $G=\overline Q(0,\mathrm{advance})-\overline Q(0,\mathrm{safe})$. The pooled forecast solves the empirical game using all 800 hazard rows. The mask-specific forecast solves ten empirical games using retained unique rows and chooses by the mean Q table. Votes count heads that individually support that action. The finite direct table uses the DQN's initial Q and frozen prior on every state and the same sampled Double-DQN updates with Adam.

## Design checks

At 16/800, the pooled ideal cutoff is 6.595247. The archived mask ensemble crossed at 5.441173. In 100,000 simulated ensembles, the median crossing was 5.864436 and 5,019 crossed in [6.5, 6.7]. Every simulated head had hazard exposure. The fast Q calculation agreed with the independent 04A solver to $1.90\times10^{-10}$ over 210 checks. Historical MSE starts matched the pooled forecast in 17/20 natural datasets and the mask-specific forecast in 19/20. These development results were separate from the new training.

## Primary comparison at 3,000 updates

The six cutoffs share 20 independent blocks. Positive values favor masks. Intervals resample whole blocks.

| Fitted learner | Pooled misses | Mask-specific misses | Common-cutoff misses | Pooled minus masked, percentage points (95% interval) | Common minus masked, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DQN | 55/120 | 44/120 | 41/120 | +9.17 [−1.67, +19.17] | −2.50 [−8.33, +4.17] |
| Direct table | 80/120 | 49/120 | 40/120 | +25.83 [+20.00, +30.83] | −7.50 [−13.33, −2.50] |

The pooled and mask-specific forecasts differed on 31/120 fits. DQN followed the masks on 21 of those 31. It followed the masks on 4 of the 11 fits where the mask-specific and common forecasts differed. The direct table chose safe at all 120 endpoints, so its relative match rates reflect how often each forecast selects safe. DQN gave seven ordinary advance-to-safe brackets and no reversals or exact ties on the six-cutoff grid. Thirteen blocks supplied no strict bracket.

## Equal-rate masks and fitting error

Each controlled head retained 8/400 and shared the pooled ideal cutoff. Retained rows and replay timing could still differ across heads. At cutoffs 6, 6.5 and 6.7, ordinary DQN chose advance in 8, 5 and 5 of 20 blocks. The controlled numbers were 8, 7 and 4. Equalizing rates changed two safe decisions to advance at 6.5 and one advance decision to safe at 6.7.

Across 6.5 to 6.7, the ideal gap moved from +0.000449 to −0.001833. The ordinary DQN gap fell by 0.001961 on average with zero action changes. The controlled DQN gap fell by 0.002080 with three advance-to-safe changes. Its median absolute fitted gap errors were 0.0436 and 0.0420 at the two cutoffs. Each fitted table chose safe, and controlled median errors were 0.1125 and 0.1123.

At 12,000 updates, all six selected table fits moved closer to their ideal masked gaps, with absolute errors falling from 0.0488–0.1427 to 0.00056–0.00811. Four of the six selected DQNs moved closer. At 6.5, DQN chose advance in two of three blocks in each design at 12,000 updates. All three ordinary forecasts were safe and all three controlled forecasts were advance.

## Event-count and replay-order diagnostics

The pooled MSE and Huber 20 gaps changed sign between 7/800 and 8/800. Huber 1 crossed between 94/800 and 95/800. The masked forecasts chose advance in 1/10 then 0/10 blocks at the wide-loss pair and in 2/10 then 1/10 at the Huber 1 pair. DQN chose advance in 2/10 at both adjacent wide-loss counts and 3/10 at both adjacent Huber 1 counts. No DQN block changed its start at either pooled crossing pair. The full count grids show one reverse DQN crossing for Huber 20 and two for Huber 1. The direct table chose safe in all 170 event-count fits at 3,000 updates. Forced counts describe the supplied evidence.

Both historical original-schedule MSE DQNs reproduced every archived head value bit for bit. At constructed 8/800, the ideal masked gap is −0.01308 and the original DQN advances at +0.00550. The half rotation produces the sole safe endpoint among the five orders. At natural p=.005 in replicate 4, the masked gap is +0.02236 and the original DQN chooses safe at −0.01364. The half rotation and both permutations advance. Across orders, the positive-gap fraction of the last 500 DQN updates ranged from 41.8% to 44.4% on the first dataset and 72.4% to 82.8% on the second. Both direct tables chose safe throughout those windows for all orders. Order sensitivity can move an endpoint across zero, and these two datasets cannot identify the source of the fitting error.

## True-game outcomes on natural histories

At p=.005 and .008, Huber 1 DQN chose the true optimal start in 10/10 blocks at each level, with zero whole-policy loss. At .010 and .020 it chose advance in all ten blocks at both levels. Mean one-action regrets were 0.01149 and 0.13838. Mean whole-policy losses were 0.05935 and 0.68580. Huber 20 and MSE each got 5/10 and 6/10 starts correct at those two levels, with mean whole-policy losses of 0.02967 and 0.27432. At .100, .120 and .140, Huber 1 DQN got 5/10, 6/10 and 6/10 starts right with mean whole-policy losses of 2.16059, 1.98747 and 2.21829. At .140 the pooled and masked Huber forecasts scored 8/10 and 9/10. These scores use the generating probabilities. Forecast agreement uses only the empirical evidence.

## Reproduction and artifacts

The pre-training [protocol](PROTOCOL.md) records the source and archive hashes, seed streams, forecasts and tie rules. The [run index](run_index.csv) points to every validated shard. [Endpoint metrics](analysis/endpoints.csv) and [head arrays](analysis/endpoint_predictions.npz) include 2,052 checkpoints. The [primary block scores](analysis/ordinary_k16_primary_blocks.csv), [crossing brackets](analysis/crossing_brackets.csv), [unresolved-group table](analysis/crossing_groups.csv) and [natural scores](analysis/natural_scores.csv) retain the individual comparisons. Thirty [standard replay bundles](inputs_04E/) contain the 8/800 and 16/800 inputs for 04E.

The production grid ran 3,168,000 updates in 24 minutes 53 seconds with 16 workers. The [verification record](verification.json) covers all 54 tests, the smoke and resume checks and 1,800 independently checked natural scores. The [analysis provenance](analysis_provenance.json) records the float32 tolerance correction for checking historical tails against saved endpoints.

From the repository root with Python 3.14.4, NumPy 2.5.5 and CPU PyTorch 2.15.0, use a fresh output path for a new execution. The train stage can also resume an existing frozen directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary_b dry-run
python -m scripts.run_cliff_trap_boundary_b freeze --smoke --output /tmp/orchid-04b-smoke
python -m scripts.run_cliff_trap_boundary_b train --output /tmp/orchid-04b-smoke --workers 4

out=results/cliff_trap_boundary/04B_v2
python -m scripts.run_cliff_trap_boundary_b freeze --output "$out"
python -m scripts.run_cliff_trap_boundary_b train --output "$out" --workers 16
python -m scripts.run_cliff_trap_boundary_b analyze --output "$out"
```
