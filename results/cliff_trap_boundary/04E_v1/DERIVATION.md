# 04E | Same mean penalty, different clipped backup

## Common dynamics and expected return

The four active states have discount \(g=.95\). Safe pays .2 and resets to state 0. The first three advance actions pay zero and move one state forward. The final advance resets with reward 1 with probability \(1-p\), or terminates with reward \(-C\) with probability \(p\). Terminal continuation is zero.

The constant law sets \(C=10\). The type-I Pareto law has shape 3 and minimum \(c=20/3\). Its survival is \((c/x)^3\) for \(x\ge c\), with survival 1 below \(c\). Thus \(E[C]=3c/2=10\) and \(\operatorname{Var}(C)=3c^2/4=100/3\). The constant variance is zero. Severity has bounded support under the constant law and an unbounded polynomial tail under the Pareto law. The final-advance reward variance is \(121p(1-p)+p\operatorname{Var}(C)\), with the second term present for Pareto.

Both laws yield the same transitions, terminal and initial states, and mean reward vector. The final advance has mean reward \(1-p-10p\), and other action rewards are deterministic. For a fixed policy \(\pi\), the linear system \((I-gP_\pi)V_\pi=R_\pi\) on active states has a unique solution. The two inputs are identical for each of the 16 policies. Each policy is evaluated using its own game's model. The exported policy values agree at all four active states for every policy.

Going safe immediately gives \(S=.2/(1-g)=4\) at the start. A policy whose first safe action is at state \(j>0\) gives \(g^j(.2)/(1-g^{j+1})<S\). Always advancing gives

\[
V_{1111}(0)=\frac{g^3[(1-p)-10p]}{1-g^4(1-p)}.
\]

The expected-return start boundary is \(p\simeq .0090943838\). At \(p=.010\) the expected-return start is safe. The all-advance policy gives 3.94065498, losing .05934502 at the start in either game.

## Candidate tie and population fixed point

At the start tie the reset value is \(S\). Advancing and then taking safe discounts the same safe backup by at least one step. To tie, advance must reach the hazard with value \(z=S/g^3\). The success residual in target-minus-Q orientation is \(A=1+gS-z\simeq .13459688>0\). The terminal residual is \(-(C+z)\). For cutoff \(d>0\) the score there is

\[
F(z)=(1-p)\min(A,d)-p\,E[\min(C+z,d)].
\]

A general final-advance value \(q\) implies \(V=\max(S,g^3q)\) and the common safe backup \(B=.2+gV\). Indeed, \(V=\max(B,g^3q)\) follows from working backwards through the three deterministic steps, since any later safe choice discounts positive \(B\). Substituting \(B=.2+gV\) gives \(V=\max(S,g^3q)\). The full final-advance score is

\[
F(q)=(1-p)\operatorname{clip}(1+gV-q,-d,d)
      +p\,E[\operatorname{clip}(-C-q,-d,d)].
\]

It is continuous and nonincreasing because \(1+gV-q\) is strictly decreasing, with slopes \(-1\) and \(-(1-g^4)\), and the terminal residual decreases. A positive score at \(z\) places its root above \(z\) and favors advance. A negative score places it below \(z\) and favors safe. The sign statements assume the specified positive safe reset, the deterministic corridor and terminal continuation described above, and a root selected from the signed-score zeros. At zero score a unique root gives a tie. The midpoint convention takes the midpoint of the conditional score interval holding the reset value fixed, then solves for reset consistency. With a root interval, \(z\) is one admissible root and the selected fixed point can determine a different action. At the reported ties the success residual is interior to the cutoff and the success weight is positive, so the root is unique. At the operational readout the 04B tolerance assigns safe to raw gaps up to \(10^{-10}\).

The capped expectation identity gives

\[
E[\min(X,d)]=E[X]-E[(X-d)_+].
\]

For \(X=C+z\), the cap is \(d\) for \(d\le c+z\). For \(d>c+z\), the excess is the integral of the survival from \(d-z\) to infinity. This yields

\[
E[(C+z-d)_+]=\int_{d-z}^{\infty}(c/x)^3\,dx=\frac{c^3}{2(d-z)^2},
\qquad
E[\min(C+z,d)]=z+10-\frac{c^3}{2(d-z)^2}.
\]

Above the join the cap approaches the mean from below. A finite cutoff of 20 retains nonzero clipping in the Pareto law. At the tie, the size of the deducted excess at 20 is about .6300 and the clipping probability is \((c/(20-z))^3\). When \(d=\infty\) both laws have the same mean backup.

An independent integration uses \(U=c/C\), whose density is \(3u^2\) on \([0,1]\). Split the integral at any cap kink, using \(u=c/(d-q)\) or \(u=c/(-d-q)\) when the split lies inside the interval. After multiplying by \(3u^2\), the cap is piecewise polynomial of degree at most two. Two-node Gauss–Legendre quadrature on each component has zero truncation error in exact arithmetic. The numerical comparison to the cap identity allows \(2\times10^{-12}\) absolute float64 error. A second routine holds the continuation values fixed, brackets each hazard score root using the transformed integral, and iterates all eight Bellman entries. It terminates when the maximum successive difference is at most \(10^{-12}\). It checks the corridor solution to \(3\times10^{-10}\) across all eight entries. Tests bracket both boundary probabilities and cover the join, \(p=0\), large cutoffs and the MSE limit.

The map \(x\mapsto\min(x,d)\) is concave. At a fixed mean, Jensen gives \(E[\min(C+z,d)]\le\min(10+z,d)\), so subtracting the terminal term increases the tie score for \(p>0\) whenever this inequality is strict. The inequality is strict when both \(C+z<d\) and \(C+z>d\) have positive probability. Equality holds when the cap is affine over the support, including at the join and in the mean-square limit. A zero catastrophe probability removes the contribution completely. For Pareto and finite \(d>c+z\), the strict case applies. The zero-score boundary is \(\min(A,d)/(\min(A,d)+E[\min(C+z,d)])\). Under root uniqueness, a larger switch probability extends the range of hazards favoring advance.

At \(p=.010\), \(d=14\), the constant and Pareto boundaries are .0095225128 and .0102747435. The corresponding start gaps \(G=Q(0,\mathrm{advance})-Q(0,\mathrm{safe})\) are −.0058449495 and +.0008121069. Huber 1 predicts advance under both laws, with \(G\simeq+.02877176\) and a common switch probability .1186296934. The boundary effect follows from comparing a cap at equal population means. Finite draws have their own means, and fitted gaps have additional sources of variation.

## Finite retained rewards

Use one distinct severity for each canonical catastrophe row. Its copies across heads and repeated replay uses have the same severity. The ideal empirical score assigns each retained row one contribution per head, regardless of its replay multiplicity. Batch replays are used to audit exposure and define a possible later fit.

A head has \(M\) retained successes and terminal severities \(C_i\). If the success residual is inside \([-d,d]\) and all terminal residuals are nonpositive, the signed-score equation becomes

\[
M(1+gV-q)=\sum_i\min(C_i+q,d),\qquad V=\max(S,g^3q).
\]

For a proposed uncapped set \(U\), define \(D_U=\sum_{i\in U}C_i+(k-|U|)d\), where \(k\) is the head's retained event count. The candidate root when \(V=S\) is \((M(1+gS)-D_U)/(M+|U|)\). When \(V=g^3q\), it is \((M-D_U)/(M(1-g^4)+|U|)\). The solver starts from a lower bound obtained by capping costs at the largest possible \(q\). It updates the uncapped set at the current \(q\), solves the linear regime with its appropriate reset branch, and checks the resulting score and signs. The quadratic-success score is decreasing and convex, so the root of a supporting tangent from below cannot exceed the true root. A full signed solver covers cases at or outside the clipping edges, including flat root intervals and all-event heads. That solver enumerates the piecewise-linear score knots and interpolates a root or returns the midpoint of the root interval. Representative and extreme lists are checked before the production simulation. MSE uses the actual retained reward mean, giving an affine root on each reset branch.

Deterministic backups give the start gap

\[
G=\max(gB,g^3q)-B,\qquad B=.2+gV.
\]

For \(q\le z\) this is \(\max(gS,g^3q)-S\), which is nondecreasing. For \(q>z\) it is \((1-g)g^3q-.2\), which is strictly increasing. At \(k=8,d=14\), each archived head retains at least 353 successes and at most 7 events. Its unnormalized score at \(q=0\) is at least \(4.8M-14k_{\rm head}>0\). The score is nonpositive at \(q=1/(1-g^4)\), where the success residual is zero. Between these bounds the success residual lies in \([0,4.8]\) and the terminal residuals are negative. This verifies the quadratic success regime and strict score decrease for all severity lists on the specified support. Increasing any severity decreases the score at each \(q\), so the unique root can only decrease. Consequently every head gap, and their average, is maximized by putting all severities at the lower support \(c\). The ensemble uses both mean Q entries and then their gap. A largest gap at or below \(10^{-10}\) rules out an ideal advance decision for all allowed severity lists for that mask. Zero observed switches with a larger upper gap only constrain the probability. A strictly positive margin at the all-minimum configuration also implies a positive switch probability for Pareto, by continuity of the selected solutions there and the positive density immediately above \(c\).

For the head-mean diagnostic, compute the empirical backup after replacing each retained event in that head by the same retained mean. Subtract the constant gap from this head-mean diagnostic gap to obtain the realized-mean contribution. Subtract the diagnostic gap from the original Pareto gap to obtain the remaining variation contribution. The sum is the total change. The diagnostic can assign conflicting values to one shared event across heads. When the terminal residuals at the diagnostic root are nonpositive, the same cap concavity applies at that root and makes the variation component nonnegative. Numerical near-zero differences are recorded at their available precision. MSE uses only the retained means and counts, so its variation component is zero up to numerical error. A head with no events and positive success support is valid. Missing active-pair support or nonfinite retained rewards invalidate the head and its ensemble.

## Connection to 04D4

04D4 varied the mean from 10 to 40 at \(p=.005\) on its own paths. In those ten Huber 1 runs the common active terminal derivative was on the positive saturation side. In target-residual notation above this is the negative clipped residual. In prediction-gradient orientation it equals \(\operatorname{clip}(q+C,-1,1)=1\). The 19,091 saved active terminal predictions give \(m=\min(q+10-1)=8.810625672340393\). Replacing 10 by the lower support \(20/3\) reduces this minimum to \(m-10/3=5.47729233900706\). [Input audit](INPUT_AUDIT.md)

With the same starting parameter, prior, target and optimizer states, ordered batches and masks, each prescribed finite sequence with severities at least \(20/3\) has the same terminal derivative at every active position of this measured path in exact arithmetic. Other samples have common rewards and targets. With the same reductions and denominators and deterministic optimizer and target updates, induction preserves all parameter and optimizer states. This assumes rewards enter only the terminal target, masks and order are reward-independent, and scalar losses do not control steps or stopping. The calculation uses the archived constant-loss paths. A numerical run with Pareto replay would also test finite-precision and overflow behavior. The 04E masks and the Huber 14 cutoff have their own scores.
