# 04E | The reward law changes the clipped ideal

At hazard probability .010 and cutoff 14, changing the severity law at mean 10 flips the **population signed-score decision** in this corridor. The expected-return optimum starts safe under both laws. 04E adds zero fits and uses the same ten previously studied 04B blocks for the fixed-mask reference. The constant −10 fits remain primary. The checker uses the 04B protocol at producer revision `9e3e1a78384f08b372331e6ba40b8e29d7b14e7a` and the numerical exports published in `30cd1274676445ffe5a2c76fd730b3704210ce5b`. It reconstructs the original deterministic inputs and schedule fingerprints, re-solves the score and policy values, and aggregates archived simulation counts and moments. The severity lists were sampled in 04E. This review draws no severity lists and leaves the reserved generator unused.

## Population decision

Safe resets with reward .2, so $S=.2/(1-g)=4$ for $g=.95$. The candidate tie has final advance Q of $z=S/g^3=4.66540312$ and a success residual $A=1+gS-z=.13459688$. The final-advance score in target-minus-prediction orientation at the tie is $(1-p)\min(A,d)-p\,E[\min(C+z,d)]$. The Pareto law has survival $(c/x)^3$ above $c=20/3$. Integrating that survival above $d-z$ gives a capped mean of $10+z-c^3/[2(d-z)^2]$ when $d>c+z$, and $d$ below the join. The success score and terminal score are nonincreasing in final advance Q after substituting the reset value $\max(S,g^3q)$. The positive success mass has an interior residual at the checked roots, giving strict crossing. The checker brackets the score and works backward to the full Q table independently of the 04E solver.

| $p=.010$, $d=14$ | Score at tie | Raw start gap | Hazard switch boundary | Ideal policy | True start value |
| --- | ---: | ---: | ---: | --- | ---: |
| Constant 10 | −.0067490888 | −.0058449495 | .0095225128 | 0111 | 4.00000000 |
| Pareto, shape 3 | +.0035990789 | +.0008121069 | .0102747435 | 1111 | 3.94065498 |

The expected-return boundary is .0090943838. All 16 policies have identical expected-return values across the two laws because their mean reward and transition matrices coincide. The safe action is uniquely optimal at the start, and all-advance loses .05934502. The ideal Pareto start differs from that oracle. The concavity of the cap strictly raises the tie score relative to the equal-mean constant when severity-plus-Q spans the cap. Huber 20 clips the Pareto terminal term with conditional probability .08216921 at the candidate tie and removes .63001589 from its uncapped magnitude in expectation.

For $p=.010$, set $K=(1-p)A/p$. Above the success and minimum-severity joins, the constant crosses at $d=K$ and the Pareto crosses at $d=z+\sqrt{c^3/[2(10+z-K)]}$. The strict opposite-action interval is **(13.32509112115, 15.17885087346)**. At the lower endpoint constant ties and Pareto advances. At the upper endpoint constant is safe and Pareto ties. Both advance .001 below the lower endpoint, and both are safe .001 above the upper one. Applying the original 04B safe rule $G\le 10^{-10}$ yields the half-open safe-versus-advance readout interval $[13.32509107832,15.17885069863)$. It differs from the mathematical strict-sign interval because the tolerance applies to the raw start gap.

## Fixed masks and switch resolution

Each of the ten original $k=8$ blocks has 800 distinct hazard rows, including eight forced events. Each event has one severity shared by all retaining heads. Ideal actions use the mean of float64 Q entries and the original 04B safe-at-tolerance rule. The reference rates aggregate 20,000 paired severity lists per block, for 200,000 ideal comparisons per estimator. The equal weights are across these specific masks.

| Estimator | Constant mean gap | Mean change (Monte Carlo SE) | Pareto mean gap | Safe → advance (Monte Carlo SE) |
| --- | ---: | ---: | ---: | ---: |
| Pooled | −.00584495 | +.00648892 (.00000257) | +.00064397 | 169,206/200,000 = 84.603% (.0807 pp) |
| Masked | −.01308597 | +.00613929 (.00000446) | −.00694669 | 13,531/200,000 = 6.766% (.0385 pp) |

The starting masked gap was .00724102 lower and the difference in movement was .00034963. All constant cases started safe. Hence all-list and eligible safe-to-advance denominators coincide, and the conditional reverse rate is undefined. Block b05 contributed 12,281/13,531 masked switches (90.762% of the plug-in expected count). The rate falls to 0.694% without b05. Using all severities at their lower support independently rules out switches in b01, b02 and b06. In b00, b08 and b09 the positive attainable maximum implies a positive switch probability despite zero recorded switches. Each such zero has a one-sided 95% Monte Carlo upper bound of .01498% (.02649% with Bonferroni coverage over ten blocks).

For one independent list per block, convolving the ten observed masked Bernoulli rates gives $P(0)=.36200901$, $P(1)=.59971998$, and $P(\le1)=.96172899$. The expected count is .67655. Using the archived simultaneous rate intervals gives a Monte Carlo range of [.95603, .96627] for $P(\le1)$. These are conditional ideal probabilities. The separate natural-count design redraws masks and severities, varies exposure with Binomial(800,.010), and evaluates at the same true hazard .010. There, 3,035/40,960 is the all-list switch rate, 3,035/28,487 is the eligible rate, and 0/12,473 is the eligible reverse rate. The mean masked change is +.00693200. The overall start-gap sign switches in 105/4,096 ten-stratum replicates, a different unit from individual action switches. Eleven natural-count lists contain no severity observations.

Equal population means allow eight-event realized means on either side of 10. In the fixed reference there were 122,582 below and 77,418 above. The masked decomposition into +.00273789 from moving to each head's retained mean and +.00340140 from within-head variation is a solver diagnostic. Different heads may assign different means to the same shared row in the diagnostic. The 04E report's precision comparisons distinguish float32 rewards from a separate float32 head-Q readout, which changed one masked and 19 pooled action comparisons among 200,000 each. The original 04B constant controls bound neither the uncertainty nor the size of a fitted Huber 14 effect.

## Technical appendix | Suggestions made after 04E

### a. Gap branches and the retained-rate comparison

The checker reconstructs each original event order from the 04B outcome permutation, inverts the separate shuffle, and verifies the terminal indices, replay fingerprints and event-incidence hashes before counting masks. `numbers/distribution.json` contains all 100 head counts and the ten 10-by-8 incidence arrays in original event order. For a head retaining $h$ events and $m$ successes, write $x=g^3(1+gS-14h/m)-S$. The constant final-advance value is $q_h=1+gS-14h/m$ on the safe branch, and $q_h=(1-14h/m)/(1-g^4)$ on the advance branch. Substituting gives $f(x)=\min(x,x(1-g)/(1-g^4))$. The code checks that every support count is positive, constant terminal magnitudes are at least 14, success residuals are in $[0,14)$, and $g^3q_h>gS$, which excludes the early safe fallback in the start gap.

The decomposition is $[\overline{f(x)}-f(\bar x)]+[f(\bar x)-G_{\rm pooled}]$. Because $f$ is concave with two distinct slopes and every block has head solutions on both sides of zero, the first term is strictly negative in every block. The second term depends on the mean retained $h/m$ relative to pooled $8/792$. Its sign varies.

| Block | Concavity term | Retained-rate term |
| --- | ---: | ---: |
| b00 | −.014682 | +.007558 |
| b01 | −.011491 | +.000446 |
| b02 | −.011477 | −.002166 |
| b03 | −.011022 | +.006372 |
| b04 | −.011904 | +.009049 |
| b05 | −.007012 | +.008196 |
| b06 | −.007080 | −.005626 |
| b07 | −.013157 | +.006218 |
| b08 | −.008447 | +.000805 |
| b09 | −.006945 | −.000045 |

This is an algebraic accounting of a constant-law gap difference at the archived masks. Generalization errors, target dynamics, replay multiplicity and fitted switch behavior are outside that accounting.

### b. Exact no-shift probability under shared severities

At the archived constant root each terminal term already contributes $-14$. Any finite positive replacement severity contributes a score at least $-14$, and one replacement with $C_i+q_h<14$ raises that head's score strictly. With the positive success mass, the root is unique and moves upward if and only if any retained replacement uncaps at the old root. The possible higher roots stay between the old root and $1/(1-g^4)$, where the success residual lies in the quadratic region. The early safe fallback stays excluded and the head gap strictly increases with the root in both branches. Thus a masked gap decrease is impossible under the verified assumptions. Replacing every event by a large enough finite value yields exactly the original gap.

For each original event $i$, use $t_i=\max_{h\,\mathrm{retains}\,i}(14-q_h)$, taking zero when no head retains the event. No head moves exactly when each independent event obeys $C_i\ge t_i$. Its probability is the product over eight event-level survival probabilities, with factor 1 for $t_i\le20/3$ and $((20/3)/t_i)^3$ otherwise. This accounts for overlapping masks through the maximum over retaining heads. Independence applies across severities assigned to distinct events. The product predicts 60.91 exact ties across ten blocks at 20,000 lists per block, with count SD 7.80. The archived 52 tolerance ties and zero negative changes are consistent with that calculation. Numerical tolerance can count a small positive shift as a tie, and the stored aggregates cannot identify which individual lists were mathematical ties.

### c. Bounded equal-moment challenge

Both laws use the support $(53,71,89,107)/8$ and weights with denominator eight. Rational arithmetic gives mean 10 and variance $81/16$ for both sets of weights. The table gives the independently solved population and pooled eight-event comparison at $p=.010,d=14$.

| Counts | Score at tie | Raw start gap | Ideal policy | True start value |
| --- | ---: | ---: | --- | ---: |
| (1,4,1,2) | −.0010641083 | −.0009157740 | 0111 | 4.00000000 |
| (2,1,4,1) | +.0005993995 | +.0001371240 | 1111 | 3.94065498 |

Each true game has the same expected-return policy values and a uniquely optimal safe start. The cap depends on distributional shape beyond these two moments. The bounded example shows that an unbounded tail and a variance difference are unnecessary for the reversal. It makes no predictions about how particular mask assignments or trained networks would respond.
