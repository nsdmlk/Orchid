# 04D4 decision note for Erik and Ilya

The original constant −10 comparison remains primary. This secondary mechanism check pairs −10 and −40 at true hazard .005 on the ten reused 04D3 low-hazard Arm A blocks. The optimal start is advance at −10 and safe at −40. The online network is the acting policy.

## Did the penalties change the updates?

Huber 1 met the frozen exact-update criterion on **10/10** completed pairs with measured active events, out of 10 planned blocks. The completed-pair bitwise equality counts for active derivatives, raw gradients, post-clip gradients, Adam, online predictions and target predictions were 10, 10, 10, 10, 10, 10 of 10 in that order. Archival Huber 1 parity held on 10/10 baselines across all three online and target snapshots and both final 500-step start readouts.

The comparison observed 19,091 active catastrophe head-row exposures at Huber 1. The minimum C=10 saturation margin was 8.810626, and the common sufficient penalty bound on the observed path was 1.189374. The C=20/3 margin was 5.477292 as a solver-only diagnostic. The bound includes equality at the positive kink and is conditional on the observed common path, fixed inputs and arithmetic. It provides no floating-point guarantee for arbitrarily large draws or different 04B datasets. [Proof](../PROOF.md) · [Exposure](head_exposure.csv) · [Step comparisons](step_comparisons.csv) · [First discrepancies](first_mismatches.csv) · [Archive parity](archival_parity.csv)

Huber 64 showed different first active event derivatives on 10 blocks, different raw gradients on 10, post-clip gradients on 10, and Adam states or counters on 10. Across recorded active residuals, 1.000000 at −10 and 1.000000 at −40 were at or inside the quadratic boundary. Maximum residual magnitudes were 15.328831 and 45.182804. Global norm clipping rescaled gradients on 0 and 0 recorded updates. The control table links each first active target and derivative to the batch norm and first downstream difference. [Control evidence](control.csv)

## Did the decisions and reward lost change?

Huber 1 had 0 advance-to-safe and 0 safe-to-advance switches among 10 paired endpoints. Advancing starts were 10/10 at −10 and 10/10 at −40, with 10 and 0 correct starts. The mean paired ΔG was 0.000000. Mean whole-policy loss was 0.000000 and 0.404355 reward units in the respective games.

Huber 64 had 7 advance-to-safe and 0 safe-to-advance switches among 10 paired endpoints. Advancing starts were 8/10 at −10 and 1/10 at −40, with 8 and 9 correct starts. The mean paired ΔG was -0.132000. Mean whole-policy loss was 0.054814 and 0.040435 reward units in the respective games.

Revaluing the archived −10 acting Huber 1 policies in the −40 game gave mean whole-policy loss 0.404355 across 10 policies. Whole-policy loss for a fixed always-advance policy in the −40 game is 0.404355. The cross-scores hold the policies fixed and the paired endpoints score each actual learned policy in its own game. Target policies are hypothetical. [Fixed-policy cross-scores](fixed_policy_cross_scores.csv) · [All fitted policies](case_policies.csv)

## Paired acting policies at the endpoint

G is the float32 advance-minus-safe mean Q gap. The action cells give the start and the number of heads supporting it. Ten votes indicate unanimity. An asterisk marks an incorrect start. The loss columns score all four actions of each policy in its own true game. A dash marks unavailable evidence.

| Cutoff | Block | G at −10 | G at −40 | ΔG | Start at −10 | Start at −40 | Loss at −10 | Loss at −40 |
|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | 0 | 0.032235 | 0.032235 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 0 | 0.055279 | -0.038734 | -0.094013 | advance (8) | safe (5) | 0.000000 | 0.000000 |
| 1 | 1 | 0.032238 | 0.032238 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 1 | 0.027946 | -0.120551 | -0.148496 | advance (7) | safe (9) | 0.000000 | 0.000000 |
| 1 | 2 | 0.046093 | 0.046093 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 2 | -0.062108 | -0.251293 | -0.189185 | safe (8)\* | safe (10) | 0.274069 | 0.000000 |
| 1 | 3 | 0.033389 | 0.033389 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 3 | 0.070303 | -0.001565 | -0.071868 | advance (10) | safe (5) | 0.000000 | 0.000000 |
| 1 | 4 | 0.037778 | 0.037778 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 4 | 0.061449 | -0.083656 | -0.145105 | advance (8) | safe (7) | 0.000000 | 0.000000 |
| 1 | 5 | 0.030235 | 0.030235 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 5 | 0.020082 | 0.037522 | 0.017440 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 1 | 6 | 0.059851 | 0.059851 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 6 | 0.008843 | -0.307619 | -0.316462 | advance (5) | safe (10) | 0.000000 | 0.000000 |
| 1 | 7 | 0.019981 | 0.019981 | 0.000000 | advance (9) | advance (9)\* | 0.000000 | 0.404355 |
| 64 | 7 | 0.083597 | -0.080267 | -0.163865 | advance (10) | safe (8) | 0.000000 | 0.000000 |
| 1 | 8 | 0.038093 | 0.038093 | 0.000000 | advance (10) | advance (10)\* | 0.000000 | 0.404355 |
| 64 | 8 | 0.013317 | -0.024719 | -0.038037 | advance (7) | safe (7) | 0.000000 | 0.000000 |
| 1 | 9 | 0.020950 | 0.020950 | 0.000000 | advance (9) | advance (9)\* | 0.000000 | 0.404355 |
| 64 | 9 | -0.028648 | -0.199057 | -0.170409 | safe (7)\* | safe (9) | 0.274069 | 0.000000 |

[Paired table source](paired_online.csv) · [Pair completion and exposure](pair_status.csv)

## Masked ideals and what identical outputs imply

At Huber 1, masked advancing starts on blocks with fitted endpoints were 10 at −10 and 10 at −40. The fitted minus masked start gaps had mean absolute values 0.008944 and 0.008944.

At Huber 64, masked advancing starts on blocks with fitted endpoints were 9 at −10 and 0 at −40. The fitted minus masked start gaps had mean absolute values 0.033280 and 0.062661.

Huber 20 is an analytic control. It can clip the larger penalty. Frozen ideal decisions average masked Q values and use the archived absolute tie tolerance of 1e−10. Fitted decisions use the first argmax of the float32 mean, so exact fitted ties choose safe. [Masked ensemble ideals](../masked_ideal_ensembles.csv) · [Population ideals](../population_ideal.csv) · [Linear policy values](../oracle_policies.csv)

For a pair with identical outputs and opposite optimal starts, a rule seeing only those outputs and using the same mapping in both games must assign the same action and acceptance decision. At equal game weights, a common action is wrong in exactly one game because the optimal starts differ. Any nonempty subset of such pairs accepted symmetrically still has one wrong start out of two accepted games per pair. A randomized rule with the same output-conditioned distribution and no information about game identity has the same 50% expected error among accepted games under this equal weighting. Abstaining from both games reduces coverage. With zero coverage, conditional error is undefined. A rule that sees raw rewards or environment identity can distinguish the interventions.

The ten blocks are reused comparisons. Heads and updates are repeated observations. Vote counts report support for the selected action. Results concern the measured finite training paths. [Source hashes and regeneration](summary.json)
