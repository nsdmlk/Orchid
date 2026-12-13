# 04D2 decision note for Erik and Ilya

**Stronger agreement concealed the same wrong decision.** At true hazard .020,
3,200 unique hazard rows and 3,000 updates, the Huber 1 online and target
readouts were both wrong on 20/20 and
20/20 starts. Mean whole-policy loss was
0.685798 for each, with equal loss on 20/20
blocks. Wrong unanimity rose from 11/20 to
20/20, a paired +45 pp
change with a 95% interval of [+25, +65] pp. The pairs split into
11 both, 9 target only,
0 online only and 0 neither.
Advance head votes rose from 172 to
200 out of 200. Wrong starts with at least nine votes rose from
13/20 to 20/20
(+35 pp with a 95% interval of [+15, +55] pp). Agreement counts heads supporting
the selected action. It does not estimate the probability that the action is correct.

The policy selects actions with the online network. During Double DQN training
the online heads also select the next actions, and the linked target heads estimate
their values. After each Adam step, the target trainable parameters take a 5%
step toward the updated online parameters. The prior stays fixed. The target
policy here is hypothetical. Its Q values need not equal an average of past
online Q values, and the saved checkpoints cannot tell us what happened between them.

## Agreement rose on correct starts too

At the same high hazard, correct unanimity rose from 5/20
to 14/20 for Huber 20 and from
5/20 to 14/20 for MSE.
At .005, advance is optimal. At the same size and budget Huber 1 chose advance
on 10/10 online and
10/10 target starts. Across the archive,
all ten Huber 1 DQN target heads advanced at 360/360
saved checkpoints, including 120/120
at low risk. Those are repeated readouts of 90 datasets
in 20 base blocks. The continuation tables match
the same ten high-risk or five low-risk blocks. MSE has no continuation beyond 3,000.
At high risk and N=3,200 the same ten Huber 1 blocks in the long cohort had
4/10 then 3/10 wrong unanimous
online readouts and 10/10 then 10/10 target
readouts at 3,000 and 12,000 updates.

## Closer to the empirical Huber target

Mean absolute head gap error fell from 0.021790 to
0.004711 and was lower in 20/20
blocks. Across primary blocks, the mean head-gap standard deviation changed from
0.019562 to 0.004033.
Mean squared head-gap error separates exactly into a squared common error and
a centered error variance. Their block means changed from
0.000397 and
0.00042 online to
1.93e-05 and
1.85e-05 target.
Replacing only the online gap mean with the target mean gave
9/20 unanimous arithmetic readouts. Replacing only
the centered gaps gave 16/20. These substitutions
diagnose the observed geometry without identifying the effect of changing the
target update rule.

The batch-normalized catastrophe rates ranged from 1.166%
to 2.909%; 200/200
were strictly between the MSE and Huber 1 population switches (.00909438 and
.11862969). Unique retained
rows, distinct used rows, replay draws and batch-normalized weights have different
denominators. The last measure weights each active head-row by the reciprocal
of its batch's global active mask count plus the original epsilon. Even this rate
omits evolving TD targets, residual-dependent Huber clipping, the later global
gradient norm clip and Adam's moment history. The archive records 0 globally
gradient-clipped updates across the primary fits. Between 1.7% and
2.6% of the sampled hazard head-row residuals reached the Huber
linear region across fits.

The original one-hot ReLU model represented the supported masked empirical tables
for 270 forecast entries with maximum active forward error
4.7e-07. The construction held the frozen priors fixed and
matched all 270 defined ensemble starts.
This rules out insufficient capacity to represent these tables. It leaves
open how the original optimizer and bootstrapped targets produce the fitted weights.

On the ordinary 04B k=16 grid, pooled, own-mask and common-cutoff misses were
55/44/41 online and 49/44/47 target out of 120
linked cutoff observations in 20 independent blocks. Masked
mean absolute head gap error changed from
0.06298 to
0.01871, with the same number
of own-mask decision misses. The separate outcome-balanced mask comparison is in
the [04B tables](b_readout_primary.csv).

## Decision

The primary 04D result remains the +55 pp Huber 1
minus Huber 20 contrast on the **online network**. The +45 pp
exploratory contrast compares two linked readouts of **Huber 1**. Its resampling uses
20,000 complete sorted blocks. Collapsed binary intervals are shown with the
original conservative discordance bounds. Nothing was trained for this audit.

A strong alternative explanation is that a lagged readout has smaller head-to-head
error around an already biased positive gap at these saved endpoints. That would
raise agreement while preserving the wrong choice, without a general benefit of
smoothing or any change in true policy loss. The 04C table construction excludes
one simple capacity explanation. It cannot isolate representation, optimization,
moving targets and phase within the update sequence. A fresh 04D3 is worth the
cost only if separating those mechanisms will change the research decision.
A small preregistered comparison could hold data, masks and initialization fixed,
directly fit the solved head tables, and save dense paired readouts alongside the
usual TD fit. This stage stops at the archive audit.

[Primary pairs](primary_pairs.csv) · [Intervals](primary_intervals.csv) ·
[All cells](cell_summaries.csv) · [Figure data map](panel_sources.csv) ·
[Verification](verification.json)
