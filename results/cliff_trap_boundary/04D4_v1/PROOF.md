# Cliff-Trap penalty pair

## Expected return

The start is state 0. Safe pays .2 and resets to 0 from any active state.
The first three advances have zero reward and no chance of termination.
The final advance pays 1 and resets with probability \(1-p\), or pays \(-C\)
and terminates with probability \(p\). State 4 is the terminal trap, with
zero continuation. These paths are checked against the transition model
and the sampler with both hazard outcomes forced.

Write \(g=.95\), \(S=.2/(1-g)\), \(z=S/g^3\), and \(A=1+gS-z\). At a start
tie the reset value is \(S\). Any advance that ends in a safe reset before
the final hazard discounts \(S\) by at least one additional step. The
only way to tie by advancing is to reach the final hazard, where the
required value is \(z\). The excess of its expected backup over \(z\) at
the tie is

\[
(1-p)(1+gS)+p(-C)-z=(1-p)A-p(C+z).
\]

The value from always advancing is the geometric cycle value

\[
V_{1111}(0)=\frac{g^3[(1-p)-p C]}{1-g^4(1-p)}.
\]

If a start policy takes safe immediately it earns \(S\). If its first
safe is at active state \(j>0\), its start value is
\(g^j\,.2/(1-g^{j+1})<S\). Thus the sign of the tie excess determines the
optimal start and the switch cost is

\[
C_* = \frac{(1-p)A}{p}-z.
\]

At \(p=.005\), \(C_*=22.1193760023\). The always-advance checks are
4.2740690468 at \(C=10\) and 3.5956453885 at \(C=40\), with safe worth
4 in both games. The numerical audit solves \((I-gP_\pi)V_\pi=R_\pi\) on
active states for all 16 deterministic policies at each cost and at
\(C_*-.01\), \(C_*\), and \(C_*+.01\). It independently checks every
value via a forward-corridor and reset recurrence. The resulting scoring
oracles are outside the training update.

## Clipped-backup reference

At the same candidate tie the success and catastrophe targets have
target-minus-Q residuals \(A\) and \(-(C+z)\). The population Huber
tie score at cutoff \(d\), in target-minus-Q orientation, is

\[
(1-p)\min(A,d)-p\min(C+z,d).
\]

The location of the final hazard backup is a root of the conditional
mean clipped score. It is monotone in each target and shifts with a common
target translation. Consequently a change by at most \(g\) times the
maximum change in continuation values moves the backup by at most the
same amount. Taking the exact maximum across actions preserves this
bound. This gives a unique full fixed point for the scalar backup with
the chosen midpoint convention. At \(S\) every delayed safe alternative
strictly loses to immediate safe. With a unique hazard root, a positive
tie score gives a root above \(z\), and the monotone start backup has a
fixed point above \(S\). A negative tie score gives a root below \(z\), so
the fixed point stays at \(S\) and safe strictly wins. At a zero score
with a root interval, \(z\) is admissible and the selected midpoint
determines the preference.

At \(C=40\) the population switch lies in the regime
\(A<d<C+z\). The resulting cutoff is \((1-p)A/p=26.7847791223\).
The analytic cutoff 20 can still clip the larger penalty. The reference
at 64 and the mean are evaluated separately.

The numerical check calculates all eight active Q entries. For each
reset value \(x\), the final targets are \(1+gx\) and \(-C\). The closed
form is the mean location when both residuals are in range. When the
minority target clips, it offsets the majority target by the cutoff
times the minority-to-majority weight ratio toward the minority. With two
equal weights, the mean is the midpoint of any root interval. The closed
form solves the corresponding safe or all-advance start cycle and works
backward through exact action maximization at the intermediate states.
The independent 04A routine iterates the full backup using bracketed
score roots, with both edges bracketed for a flat root interval.

The same comparisons use every head's catastrophe frequency among
its unique retained hazard rows. The clipped-score residual is also
checked directly on the retained transitions, including the original
float32 representation of .2. A head missing any active pair has an
undefined full label set. An ensemble forecast requires a complete set of
heads and uses the action values averaged across heads. Ideal Q is
float64, with reported greedy ties going to safe when an advance gap is
at most the 04D3 tolerance of \(10^{-10}\). Fitted readouts use the
float32 head mean followed by first argmax.

## Finite-step paired prediction

Consider two separate agents in the standard Arm A Double DQN path.
Assume common initial online, target and frozen-prior tensors and Adam
state, common ordered parameter lists, fixed masks and ordered batches,
and finite arithmetic. The retained pair differs only in the terminal
catastrophe rewards. The replay sampler and masks are independent of the
rewards, the update uses rewards without normalization, and the scalar
loss is logged without controlling steps, scheduling or stopping. The
sample-weight coefficient is zero, so the active weights are precisely
the fixed masks. In the induction, the parameters and optimizer state
are shared in value at the start of a step and each run uses its own
storage.

1. The same online and target functions give the same pre-update
   predictions, next actions and continuation values. For terminal
   catastrophes the continuation coefficient is zero, so the target is
   \(-C\). Every unaffected target is common.
2. For a total online prediction \(q\), including its frozen prior, the
   derivative of torch Huber with respect to \(q\) before reduction is
   \(\operatorname{clamp}(q+C,-d,d)\) on the terminal example. Assume the
   two magnitudes give equal derivatives at every affected active entry
   on the common path. This holds in particular when \(q+C\ge d\) for
   both, including equality at the kink. A masked-out entry gives zero
   mathematical contribution. Each active contribution has the same
   weight and denominator \(\sum m+10^{-8}\), including a zero-active
   batch. Scalar loss values may differ.
3. The common predictions have the same Jacobian in the common
   parameter order. Equal weighted derivatives therefore give the same
   raw parameter gradients. Their global norm and the deterministic
   clipping rule give the same post-clip gradients.
4. Adam receives the same post-clip gradients and starts from the same
   moments, counters and hyperparameters, so it gives the same next
   online parameters and Adam state. The same target update with
   \(\tau=.05\) gives the same next target parameters. Priors stay
   fixed. This is the induction hypothesis for the next step.

For the path at \(C=10\), record the minimum of \(q+10-d\) across active
catastrophe entries. If that margin is nonnegative at every step, a
common sufficient bound on positive penalty magnitudes along this
measured path in real arithmetic is
\(\max(0,\max_{\mathrm{active\ events}}(d-q))\). At the bound the derivative
still agrees. With an empty set of active events the bound is zero by
convention and the minimum margin is undefined. This is a vacuous
saturation check without exposure. Evaluating \(q+20/3-d\) on the same
entries is a solver-only diagnostic of a proposed lower support. The
conditional result concerns this finite trajectory and these inputs.
Other replay datasets, draws and floating-point ranges require their own
checks.

The induction gives mathematical equality under its conditions.
Numerical equality in the recorded dtype compares finite values
exactly, with positive and negative zero equal. Bitwise equality also
checks the signs of zero and the bytes of named tensors, with shapes and
dtypes part of the comparison. Separate measurements of derivatives,
gradients, Adam state, parameters and predictions are needed for the
bitwise conclusion. This finite-step property gives no convergence
guarantee for DQN.
