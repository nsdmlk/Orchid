# 04D3 decision note for Erik and Ilya

**The fresh blocks reproduced stronger agreement around the wrong action.**
At true hazard .020 after 3,000 updates, Huber 1 was unanimously wrong on
23/40 blocks with the acting network and 40/40 with the hypothetical target
policy. The paired increase was **42.5 percentage points** with a 95%
whole-block interval of **[27.5, 57.5] pp**. The two-sided exact McNemar p-value
was **0.00001526**. Both networks were unanimously wrong on 23 blocks, the
target alone on 17, the online network alone on zero, and neither on zero.
The exact marginal 95% intervals were [40.9%, 73.0%] online and [91.2%, 100%]
target. This is the prospective 04D3 comparison. The 04D2 blocks informed
the design and contribute no observations to its intervals.

Online chose the wrong start on 39/40 blocks and target on 40/40. On block 33,
online chose safe with eight votes and target chose advance with ten. Mean
whole-policy loss rose from .668653 to .685798 reward units. Mean absolute
head-gap error against the masked Huber 1 solutions fell from .02482 to
.00453. Across those 400 heads, each had actually trained on 16–49 distinct
catastrophe rows and 1,512–1,670 distinct hazard rows. Agreement counts heads
supporting the chosen action. It has no probability-calibration interpretation
here.

## Agreement and accuracy

| Standard fit and true hazard | Wrong starts online → target | Wrong unanimity | Correct unanimity | Wrong among starts with ≥9 votes |
|---|---:|---:|---:|---:|
| Huber 1, .020 | 39/40 → 40/40 | 23/40 → 40/40 | 0/40 → 0/40 | 28/28 → 40/40 |
| Huber 20, .020 | 0/40 → 1/40 | 0/40 → 0/40 | 18/40 → 35/40 | 0/26 → 0/39 |
| Huber 1, .005 | 0/10 → 0/10 | 0/10 → 0/10 | 8/10 → 10/10 | 0/10 → 0/10 |
| Huber 20, .005 | 2/10 → 3/10 | 0/10 → 0/10 | 3/10 → 2/10 | 0/3 → 0/5 |

Unanimity rates use all blocks. At .020 Huber 1's errors among unanimous
starts were 23/23 online and 40/40 target. The Huber 20 target's one high-risk
error had six votes and increased mean loss from approximately zero to
.017145. Total unanimity increased by 42.5 pp for both losses at high risk.
The paired difference of their increases was 0 pp [−22.5, +22.5]. Both gained
on eight blocks, only Huber 1 on nine, only Huber 20 on ten, and neither on
13. Huber 20 lost unanimity on one block. This interval leaves substantial
differences between the loss-specific gains possible.

Across the ten hazard pairs at 3,000 updates, Huber 1 chose advance at both
hazards in all ten pairs for both networks. Huber 20's advance-minus-safe gap
fell at .020 relative to .005 in all ten pairs. Its choice switched from
advance to safe in eight online pairs and seven target pairs. These starts
were correct in both games. The other Huber 20 pairs chose safe in both.

## The final training window

On the same 40 high-risk Huber 1 blocks, target was unanimously wrong at
every step from 2,501 through 3,000. Online was unanimously wrong in 48.0%
of each block's steps on average, compared with 57.5% at the endpoint. The
window contrast was +52.0 pp [+50.8, +53.3] by resampling blocks. Online was
wrong on 94.6% of steps and flipped its start on 3.87% of adjacent updates.
Target had no start flips. The average of online outputs with weight .05
on the newest output matched target's wrong unanimity throughout this window.
The 19-step-old online readout was unanimously wrong on 48.3% of steps on
average. Target and output averaging had similar continuous errors and
different numerical values. The comparison shows what those readouts did on
the saved trajectories. It leaves the effect of changing the training target
update rate open. For Huber 20 at high risk, correct unanimity also rose over
the window, from 42.1% online to 76.5% target on average.

## Direct labels and the next decision

On the first 20 high-risk Huber 1 blocks, the same optimizer directly fit
the supported empirical labels by 3,000 updates. Online mean absolute
head-gap error was .027214 for standard TD and 1.95e−7 for direct labels.
All-active Q error was .030460 and 1.44e−7. Direct-label wrong unanimity was
20/20 versus 12/20 for standard TD, with the same wrong start and .685798
reward loss on every paired block. Averaged over the final 500 steps,
wrong unanimity was 100% versus 46.9%. Accurate fit to these Huber labels
preserves their bias with respect to expected return. Direct supervision
changes the labels, their variability and the effective objective together.

**Skip 04D3B for now.** The direct-label result answers the finite-budget
fitting question, and passive output averaging already reproduces the main
agreement result on the saved Huber 1 trajectories. A follow-up would add
value if a controlled intervention on the variability or motion of the training
labels could change the interpretation of the remaining TD fitting error.
The [reuse manifest](analysis/reuse_manifest.json) retains the 20 A/D pairs,
frozen seeds, input hashes, labels and trajectories for that decision.

The run used 12 single-thread CPU workers and finished all 120 fits and
360,000 optimizer steps in about 326 seconds. All 50 datasets and all
planned fits were retained. The 500-step readouts are repeated observations.
The analysis uses independent replay blocks for uncertainty.

[Endpoint figure](analysis/figure_endpoints.pdf) ·
[Training-window figure](analysis/figure_training_window.pdf) ·
[40 primary pairs](analysis/primary_pairs.csv) ·
[Paired statistics](analysis/statistics.json) ·
[Frozen protocol](protocol.json) ·
[Tests](TESTS.json) · [Reproduction](REPRODUCTION.json)
