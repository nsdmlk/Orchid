# Fixed-replay Cliff-Trap results

Erik and Ilya, the training rule changed the start decision even when experience
was identical. Huber with cutoff 1 chose advance on all 20 natural datasets. MSE
chose safe on 11 of those same datasets. Advance was optimal in three of the
disagreements and safe was optimal in eight. Huber with cutoff 20 matched MSE's
start action and whole-policy loss on every natural dataset.

## Natural datasets

Each cell has five independent datasets. Huber and MSE shared the data, initial
weights and priors, per-head masks, and minibatches. Both probabilities produced
a zero-event dataset at 200 visits. All three learners advanced unanimously on
both, which was correct at p=.005 and costly at p=.02.

Differences are paired means for Huber with cutoff 1 minus MSE. Positive
confidence differences mean more head agreement with the rule's chosen action.
Positive regret or policy-loss differences mean lower expected return.

| True p | Unique hazard visits | Correct Huber 1 / MSE | Different actions | Δ vote confidence | Δ one-action regret | Δ whole-policy loss |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| .005 | 200 | 5/5 vs 4/5 | 1/5 | +14 pp | −0.00274 | −0.05481 |
| .005 | 800 | 5/5 vs 3/5 | 2/5 | +14 pp | −0.00548 | −0.10963 |
| .02 | 200 | 0/5 vs 3/5 | 3/5 | +20 pp | +0.08303 | +0.41148 |
| .02 | 800 | 0/5 vs 5/5 | 5/5 | +18 pp | +0.13838 | +0.68580 |

The cutoff-20 differences from MSE were zero for action, correctness, regret,
and policy loss in every pair. The mean vote-confidence differences in table
order were +2, −2, 0, and 0 percentage points. The full replicate-level
differences are in [paired_differences.csv](paired_differences.csv).

## Constructed datasets

Only the prescribed hazard outcomes changed. Parentheses show votes for the
chosen action out of 10.

| Catastrophes / 800 | Huber 1 | MSE | Huber 20 | Huber 1 residuals in linear region |
| ---: | :--- | :--- | :--- | ---: |
| 0 | Advance (10) | Advance (10) | Advance (10) | 0.22% |
| 4 | Advance (10) | Advance (5) | Advance (5) | 0.71% |
| 8 | Advance (10) | Advance (7) | Advance (7) | 1.15% |
| 16 | Advance (10) | Safe (9) | Safe (9) | 2.36% |

Huber 20 had zero final-risky-action residuals in its linear region. Across the
natural datasets, 61,366 of 4,694,650 masked-in final-risky-action residuals
(1.31%) were in Huber 1's linear region. These counts include repeated replay
draws and count each contributing head separately.

## Interpretation

The directional action changes on identical data and their disappearance with
the wider, scale-matched Huber cutoff support the loss-bias hypothesis. At
16 constructed catastrophes, both quadratic variants switched to safe while
Huber 1 stayed unanimous for advance. At 8, MSE and Huber 20 still advanced,
with mean start Q gaps below 0.006. The shared mistakes on the zero-event
dataset at p=.02 show a second mechanism in this experiment. Even MSE inferred
that advance was better when the dataset contained no observed catastrophes.
At p=.005, the Huber 1 preference for advance improved decisions in this sample.

There were five natural replicates per setting and one shared model and replay
seed in the constructed diagnostic. The 800-visit setting also sampled hazard
rows more often in replay because coverage of the other seven state-action pairs
was held at 200 each. Estimates of correctness apply to this protocol and the
specified games.

## Reproduce and verify

Run from the repository root with the dependencies in `requirements.txt`.
Use a new output directory when reproducing the saved experiment.

```bash
python -m scripts.run_cliff_trap_fixed_replay --workers 8 --output results/fixed_replay/reproduction
python -m unittest discover -s tests -v
```

The 18 tests passed, including the test that records each learner's actual
training batches. An independent Bellman linear solve reproduced the recorded
policy loss of 0.6857981094871941 for `natural_p0.02_n200_r0_huber` within `1e-14`.

- [Resolved settings, seeds, coverage, and hashes](manifest.json)
- [One row per trained learner](runs.csv)
- [True-game evaluations](evaluations.csv)
- [Per-head Q predictions and evaluation arrays](predictions.npz)
