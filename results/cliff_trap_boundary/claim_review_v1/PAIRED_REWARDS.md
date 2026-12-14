# 04D4 paired reward intervention

At a true hazard of .005, changing terminal reward from −10 to −40 reversed the optimal first action. Across ten fixed replay pairs with Huber cutoff 1, the changed reward left every archived prediction array identical, and the runtime checks recorded bitwise equality at every paired update. The same replay intervention at cutoff 64 produced different event derivatives and learner states in all ten pairs. This is evidence that clipping erased the reward difference from the updates along these paths. The ten reused 04D3 low-hazard Arm A blocks make 04D4 a secondary intervention. Constant −10 remains the primary comparison. [Frozen protocol](../04D4_v1/PROTOCOL.md) · [Original proof](../04D4_v1/PROOF.md)

## Provenance and evidence

The production freeze is `86a800de84a9f881e748fb22b66ae0ff6af9cfe1`. The results commit `bc10f81215905e83e41d01101256c5de3a7b97ec` directly descends from it. The committed amendment record describes replacing the local freeze after an intervening CI commit, reports zero production updates before the publishable freeze, and lists no scientific or implementation amendments after it. The pinned Git objects authenticate content and ordering in the retained history. Commit dates and the recorded production sequence are repository evidence. External timing, when available, needs separate host records. [Amendment record](../04D4_v1/AMENDMENTS.json) · [Revision receipt](../04D4_v1/PRE_TRAINING_REVISION.json)

| Evidence | Directly checked in this review | Scope |
|---|---|---|
| Protocol and model inputs | Compared freeze and results anchors, frozen hashes, replay dataset/mask/draw hashes, pair and job keys, trace and metadata receipts, and initial prediction digests. Reconstructed batches deterministically without fitting. | The original unit has 3,200 hazard rows and 800 rows at each other active state-action pair. Each learner had 3,000 updates. |
| Actual saved prediction values | Bitwise equality for online and target predictions at updates 750, 1,000 and 3,000 over all five states and the two actions. Bitwise equality for all 500 saved start readouts per block for both networks. Huber 1 at −10 also matched the same arrays from the pinned 04D3 baselines where archived, joined by job ID. | 10 blocks. The fifth state is terminal. Whole-policy scores use the four active states. Target decisions are hypothetical. |
| Actual saved derivative and loss values | Verified selected Q, terminal target, pre-reduction derivative, its sign, and the derivative after mask and reduction at every active catastrophe occurrence. Recomputed event indices, scalar-loss contrasts, and gradient norm and clipping diagnostics from saved arrays. | Event derivatives are with respect to selected Q. Norms are scalar summaries of parameter gradients. |
| In-memory comparisons recorded at each step | Checked flags, maximum absolute differences, signed-zero counts, first mismatch records and mutually consistent analysis rows. The instrumentation watches named tensors in the original update and compares finite dtype, shape and contiguous bytes. | Full pre-clip and post-clip parameter gradients, trainable online and target parameter tensors, Adam tensors and step counters, frozen prior parameters, active derivatives on other entries, and all-state Q outside saved snapshots were compared at runtime. The archive retains the comparison flags and summaries, plus first differences where applicable. It lacks the full gradient and state tensors needed to replay those comparisons independently. |

The instrumentation calls the original Huber operator and global gradient clipping, captures the weighted derivative via a hook on Q, and isolates the unit-upstream entrywise derivative through the same Huber backward operator. It copies pre-clip and post-clip gradients and compares named state values during training. The saved arrays permit independent arithmetic and readout checks. The bitwise state conclusion also relies on this comparison implementation and its recorded flags. [Comparison instrumentation](../../../src/cliff_trap_boundary_d4_trace.py) · [Update reduction](../../../src/agents/bootstrapped_dqn.py) · [Recorded comparisons](../04D4_v1/analysis/step_comparisons.csv)

## Why the scalar loss changes

Write the prediction-oriented residual as $r=q-y$. The implemented loss multiplies each unreduced Huber term by its binary head mask and divides the sum by $M+10^{-8}$, where $M$ counts all active entries across heads and batch positions. The configured TD weighting coefficient is zero. A terminal event has zero bootstrap continuation, so its targets are −10 and −40. In the positive linear branch at cutoff 1, $\rho_1(r)=r-\tfrac12$ and $\rho_1'(r)=1$, including the derivative at the kink. On the common trajectory, decreasing $y$ by 30 raises the loss term by 30, with the same derivative. All other terms are common. For $e$ active event entries the exact-real contrast is

$$
L_{40}-L_{10}=\frac{30e}{M+10^{-8}}.
$$

The audit rebuilt each active index by update, head, batch position and row from the frozen minibatches, masks and termination flags. The Huber 1 pairs contained **178 distinct terminal rows**, all sampled and active at least once, **887 distinct head-row combinations**, **19,091 active head-row uses** and **3,596 affected paired updates**. These counts pool tallies within this intervention and distinguish unique rows within a block from repeated uses. Repeated entries share observations.

The largest absolute scalar-loss deviation was $3.484949056\times10^{-7}$, in block 9 at update 2,484. The check accounts for the float32 reduction without relying on a particular CPU summation order. For unit roundoff $u=2^{-24}$, it allows up to $M-1$ nontrivial additions of nonnegative active terms plus float32 residual, kernel and division roundings. The bound scales with the sum of the two measured losses and includes the tiny difference between division by $M$ in float32 for $M>0$ and division by $M+10^{-8}$ in real arithmetic. At the largest deviation the bound was $4.338014570\times10^{-5}$. When $M=0$, both numerators and $e$ are zero. The minimum observed $q+10-1$ was 8.810625672, giving an inclusive sufficient real penalty bound of 1.189374328 for this path. Replacing 10 with $20/3$ in the margin calculation gives 5.477292339. That is an arithmetic diagnostic on the same path. [Per-head exposure](../04D4_v1/analysis/head_exposure.csv) · [Pair summaries](../04D4_v1/analysis/pair_status.csv)

The induction starts with equal online, target, prior and Adam states in separate storage. With common ordered batches, head masks, current states and parameter order, unchanged rewards and shared Double DQN targets give common unaffected derivatives. The active changed entries give the same saturated derivative and normalization. The common prediction Jacobian therefore gives equal raw gradients, and deterministic global clipping gives equal optimizer inputs. Common Adam moments, counters and hyperparameters produce equal next online states. The same soft target update and fixed priors give equal next target states and permit the next induction step. Finite deterministic operations, including the same parameter ordering and masking, are needed for the bitwise form. Reward-dependent sampling, normalization, weighting, scheduling, adaptation or stopping could break the induction. In particular, using the scalar loss to make a training decision could separate the two runs even when its gradient agrees.

At cutoff 64 the first active catastrophe changes the archived derivative in every block and coincides with the first recorded differences in raw gradient, post-clip gradient, Adam, and trainable and predicted states. Both runs had all recorded active residuals at or inside the quadratic boundary. The maxima were 15.328831 and 45.182804 and there were zero global-norm rescalings. The wider cutoff is a positive control for reward sensitivity in this intervention. [Wide-cutoff diagnostics](../04D4_v1/analysis/control.csv)

## Decisions and agreement

The action is the first argmax of the float32 head mean, so an exact tie chooses safe. Support counts heads whose own first argmax agrees with that action. A wrong start is scored against the true-game optimal start. Whole-policy loss evaluates all four greedy actions in the appropriate game. The table shows independent recomputation of both endpoints and the last 500 readouts. The latter are repeated measures nested within ten blocks.

| Cutoff | Network | Reward | Wrong starts / 10 endpoints | Wrong unanimity / 10 endpoints | Unanimity coverage / 10 endpoints | Wrong given unanimity | Wrong starts / 5,000 readouts | Wrong unanimity / 5,000 readouts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Online | −10 | 0 | 0 | 8 | 0/8 | 24 | 0 |
| 1 | Online | −40 | 10 | 8 | 8 | 8/8 | 4,976 | 3,789 |
| 1 | Target | −10 | 0 | 0 | 10 | 0/10 | 0 | 0 |
| 1 | Target | −40 | 10 | 10 | 10 | 10/10 | 5,000 | 5,000 |
| 64 | Online | −10 | 2 | 0 | 3 | 0/3 | 1,818 | 121 |
| 64 | Online | −40 | 1 | 1 | 3 | 1/3 | 969 | 179 |
| 64 | Target | −10 | 3 | 0 | 2 | 0/2 | 950 | 78 |
| 64 | Target | −40 | 1 | 1 | 5 | 1/5 | 369 | 65 |

Huber 1 online endpoint policies all advanced along the whole corridor in both games. Online −40 errors were unanimous in eight blocks, and the other starts had nine supporting heads. The archived window also contains 24 online safe starts, so an assertion that the acting ensemble always advanced would be false. The target readout was unanimous advance in every saved window observation in both games.

Seven wide-cutoff acting endpoints switched from advance to safe and two stayed safe. Block 5 was the only endpoint still advancing at −40 and did so unanimously. Its fitted −40 start gap was +.037522 versus its masked-ideal gap of −.022217. The block contained 11 terminal rows among 3,200 hazard rows, with 3–7 retained events per head. It showed 238 wrong starts and 77 wrong unanimous starts in its 500 saved online readouts at −40. The full set of blocks shows the control can expose severity to the learner while leaving a finite fitted error. The gap to the masked ideal and variation in the readouts make finite fitting a live explanation for the exception. The paired counts are descriptive and use no test selected after inspecting block 5. [Original paired endpoints](../04D4_v1/analysis/paired_online.csv) · [Masked reference](../04D4_v1/masked_ideal_ensembles.csv) · [Recomputed evidence](numbers/paired_rewards.json)

## What the outputs allow

Let $O$ be any permitted collection of identical learned outputs for a matched block, including all heads and any available online or target readouts. Consider an action or abstention rule based on $O$ and independent randomization. It has no game ID, raw severity, scalar losses, other side channels, or across-episode feedback. The block mix is common in the two games. Acceptance and the distribution of actions among accepted outputs are consequently symmetric between games. Let $a$ be the common acceptance probability and let $\alpha$ be the probability of choosing advance conditional on acceptance, averaged over accepted outputs and randomization.

Because advance is uniquely optimal at −10 and safe is uniquely optimal at −40, for $a>0$ and prior weight $w$ on −40 the conditional start error is

$$
\frac{a[(1-w)(1-\alpha)+w\alpha]}{a}
=(1-w)(1-\alpha)+w\alpha\ \geq\ \min(w,1-w).
$$

At equal weights it is exactly $1/2$ for every rule with positive symmetric acceptance. For $w=0$ or $1$ the sole game's action attains zero error. For $a=0$ conditional error is undefined. The bound uses equal observable input distributions in the two games. Its application would fail if a rule could distinguish game identity through the supplied inputs. This is a two-action decision consequence of matched observables. The archive establishes matched learning outputs in this intervention.

## Value when a policy must act without game information throughout

The first action and the whole episode impose distinct constraints. For the latter, every common deterministic stationary policy has the same active-state transition matrix $P_\pi$ at both costs. Its reward vector $R_\pi(C)$ is affine in $C$. Therefore

$$
(1-w)V_\pi(10)+wV_\pi(40)
=(I-.95P_\pi)^{-1}R_\pi(10+30w)=V_\pi(10+30w).
$$

The checker independently solves all 16 linear systems for each comparison and checks the archived tie and additional costs on both sides. The always-advance value is $.95^3[(1-p)-pC]/[1-.95^4(1-p)]$. Policies that start safe obtain 4. A first safe reset after $j>0$ advances gives $.95^j(.2)/(1-.95^{j+1})<4$. Thus the expected-return switch is at $C\approx22.1193760023$, giving $w\approx.4039792001$ for the best shared policy. The population clipped score is a distinct comparison. At the start tie its 04D4 score is positive for cutoff 20 at −40 because the terminal branch still clips. The population cutoff switch at −40 is about 26.7847791223. [Original oracle table](../04D4_v1/oracle_policies.csv) · [Population clipped backups](../04D4_v1/population_ideal.csv)

At equal weights the weighted oracle with game access earns 4.1370345234. The best common policy starts safe for value 4 and loses **.1370345234**. The measured Huber 1 online policies advance throughout and lose **.2021773057** at equal weights, averaging zero at −10 with .4043546115 at −40. Starting with the same action but allowing informed optimal continuation is weaker. Choosing safe first in both games then informing the continuation costs only **.0068517262** at equal weights. This uses first-action regret of .0137034523 for choosing safe at −10 then continuing optimally. Choosing advance at −40 similarly has first-action regret .0766520. These discounted value losses and regrets differ from the $1/2$ first-action classification error.

A common random mixture of stationary policies averages their values. More generally, before termination all observed history has the same distribution in the two games under any common randomized history-dependent rule. Couple both runs with the same hazard and policy randomness. The action sequence, exposure and termination time agree, and the only changed return term is the cost paid at termination. The mixed return equals that of the effective-cost MDP even for this class of rules. In that MDP a deterministic stationary optimal policy attains the optimum, bounding what common randomized rules can gain. Earlier terminal outcomes in other episodes would be additional information and are excluded. The policy value bound follows from this game structure once the observation restriction is given. [Recomputed 16-policy values and weighted comparisons](numbers/paired_rewards.json)
