# 04E decision for Erik and Ilya

**The penalty distribution can reverse the ideal clipped decision at a fixed mean. Stop after theory and simulation.** At p=.010 and Huber 14, the population gap changes from −0.005845 for a constant penalty of 10 to +0.000812 for a type-I Pareto penalty with mean 10. Expected return prefers safe under both laws. The original constant −10 experiment remains primary. [Derivation](DERIVATION.md) · [Population table](population.csv) · [All true policy values](true_policy_values.csv)

## Population, eight observations, and overlapping masks

| Evidence at p=.010 and Huber 14 | Constant penalty | Pareto result |
| --- | --- | --- |
| Population | Switch probability .00952251. Safe at .010. | Switch probability .01027474. Advance at .010. |
| Eight forced events, pooled over 800 hazard rows | Safe in all ten blocks. | 169,206/200,000 safe-to-advance switches (84.6030%, Monte Carlo SE 0.0807 percentage points). |
| The same eight events across ten overlapping heads per block | Safe in all ten blocks. | 13,531/200,000 safe-to-advance switches (6.7655%, Monte Carlo SE 0.0385 percentage points). |

Both empirical denominators are also the eligible constant-safe denominators. There were no constant-advance cases at this setting, so the conditional reverse rates are undefined. At the fixed masks, the mean Pareto minus constant gap was **+0.0061393** (Monte Carlo SE 0.00000446). It was positive on 199,948 lists, tied on 52 and negative on zero at the reporting tolerance. The pooled mean change was +0.0064889. Leaving out one masked block gave rates of 0.694%–7.517% and mean changes of +0.005989 to +0.006255. The expected-return whole-policy loss was about 0.004015 for the masked Pareto policies and 0.050208 for the pooled Pareto policies, with both corresponding constant means effectively zero. [Simulation plan](SIMULATION.md) · [Matched block estimates](reference_blocks.csv) · [Monte Carlo summaries](reference_summary.json)

## The switch endpoint has little resolution

| 04B block | Gap under constant 10 | Highest possible gap | Observed switches / 20,000 |
| --- | ---: | ---: | ---: |
| b00 | −0.012969 | +0.000804 | 0 |
| b01 | −0.016889 | −0.002020 | 0, impossible |
| b02 | −0.019488 | −0.004418 | 0, impossible |
| b03 | −0.010495 | +0.003217 | 141 |
| b04 | −0.008700 | +0.004612 | 1,080 |
| b05 | −0.004661 | +0.006619 | 12,281 |
| b06 | −0.018551 | −0.000438 | 0, impossible |
| b07 | −0.012784 | +0.003441 | 29 |
| b08 | −0.013487 | +0.000858 | 0 |
| b09 | −0.012835 | +0.001113 | 0 |

The bound uses every event at the Pareto minimum. Each of b00, b08 and b09 has a positive bound and zero simulated switches. The one-sided 95% upper rate for each is 0.01498%, or 0.02649% with simultaneous coverage over the ten prelisted blocks. Block b05 accounts for 90.76% of plug-in expected switches. For one independent list per archived block, the ideal probabilities of zero, one and two or more switches are 0.36201, 0.59972 and 0.03827. The corresponding simultaneous Monte Carlo ranges are [0.34993, 0.37367], [0.58942, 0.60983] and [0.03373, 0.04397]. The probability mass sums to one and the expected count is 0.67655. [Figure](decision_resolution.png) · [Figure data](decision_resolution.csv) · [Block intervals and bounds](reference_blocks.csv)

## The signed gap resolves more than the action

In the masked reference, changing only the retained head means contributed +0.0027379 on average, and allowing variation at those means contributed +0.0034014. At the reporting tolerance, the first term was positive on 185,882 lists and zero on 14,118. The second was positive on 195,773 and zero on 4,227. Neither was negative in this cell beyond roundoff. The head-specific mean replacement is a solver diagnostic. In 122,582 lists the realized eight-event mean was below 10, and in 77,418 it was above. In the MSE controls the variation term vanished to numerical precision, and gap changes tracked the realized means with both signs. The Huber 20 population backup still clips the Pareto tail. Finite Huber 20 and MSE controls show switches in both directions in some designs. Huber 1 gave identical law-specific ideal gaps at the studied hazards and masks, and predicted advance under both population laws at p=.010 and p=.020. [Reference decomposition](reference_blocks.csv) · [Archived ideal controls](archived_ideal_summary.csv) · [Random design controls](random_designs.csv)

Casting the sampled rewards to replay float32 changed neither reference decision nor raw gap sign, and produced zero nonfinite values. The largest masked gap difference from reward representation was about 1.01e−8. Also casting head Q and averaging in float32 changed one masked action and 19 pooled actions among 200,000 paired list calculations each, with 1 and 22 raw sign changes respectively. The latter calculation diagnoses readout precision. It is an ideal solution with rounded values. [Precision by block](reference_blocks.csv) · [Solver validation](solver_validation.json)

## Mask and count sensitivity

| Masked Huber 14 design | Mean ΔG | Safe → advance, all | Safe → advance, eligible | Advance → safe, all | Advance → safe, eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| k=8, fixed severity lists and new masks | +0.007414 | 4,078/40,960 | 4,078/39,658 | 0/40,960 | 0/1,302 |
| k=8, new severity lists and masks | +0.006737 | 3,409/40,960 | 3,409/39,641 | 0/40,960 | 0/1,319 |
| Natural Binomial(800,.010) count, new lists and masks | +0.006932 | 3,035/40,960 | 3,035/28,487 | 0/40,960 | 0/12,473 |
| k=16, fixed severity lists and new masks | +0.017363 | 0/40,960 | 0/40,960 | 0/40,960 | Undefined |
| k=16, new severity lists and masks | +0.016948 | 0/40,960 | 0/40,960 | 0/40,960 | Undefined |

The Huber 14 masked paired mean ΔG never reversed sign in the ten-block draws in these designs. The sign of the mean gap itself reversed in 105/4,096 natural-count replicates and in zero of the respective fixed-count replicates. Within-stratum simulation errors in the tables quantify numerical precision of each estimate. For the fixed severity lists and new masks, the spread across the chosen lists describes between-list sensitivity. For the natural-count benchmark the variability includes random exposure as well as new masks and severities. [Design summaries](random_designs.csv) · [Strata and simulation errors](random_blocks.csv)

## Earlier archives and decision

04D4 changed mean penalty from 10 to 40 at p=.005 on different blocks. Its ten Huber 1 pairs shared updates. Recomputing the 19,091 active terminal records gives a minimum `q+10−1` of 8.810626. On those measured common paths the real-arithmetic sufficient severity was 1.189374, and the minimum margin at 20/3 was 5.477292. Any prescribed finite severity at least 20/3 retains the same positive saturation on those paths under the fixed-data and update assumptions. The 04D4 calculation is conditional and provides no numerical Pareto run or guarantee for the 04B masks or another cutoff. [Trace audit](saturation_04d4.csv) · [Archive and scope](INPUT_AUDIT.md)

The 120 constant 04B controls checked settings, scales and archive reuse. At k=8, online DQN mean absolute gap errors were 0.01845 for Huber 1, 0.05963 for Huber 20 and 0.05940 for MSE. The corresponding table errors were 0.10370, 0.10187 and 0.10187. The online network is the acting policy and target results are hypothetical. These absolute errors and the ideal variability do not identify uncertainty in a fitted paired Huber 14 change. [Original controls](fitted_controls.csv) · [Scale summaries](input_audit.json)

**Discrete switch experiment.** Do not run it to decide whether the reward distribution matters. Under the ideal model, zero or one switch occurs in about 96% of ten-block experiments. Zero fitted switches would leave open an effect on the estimates. A switch concentrated in a single block would give little evidence about other masks.

**Paired signed-gap experiment.** Stop unless the remaining question is how much of the solved within-block ideal change survives 3,000 updates in the current DQN and table. If that question is selected later, use all ten pairs, both architectures, and the reserved streams. Interpret weak, null and contrary fitted changes against the solved ideals from the exact same realized lists and against paired uncertainty. A stable action is compatible with a change in the estimate. [Portable handoff](HANDOFF.md)
