# Research Log — Action Confidence Calibration in Value-Based RL

**Date:** 2026-12-01
**Stage:** Stage 1 Complete (10-Seed Audit, Huber vs. MSE Ablation, Scale-Normalized Regret, RiverSwim N=12)

---

## 1. Objective

Evaluate whether action confidence estimates from uncertainty-aware RL agents are trustworthy when audited against exact optimal values $Q^*(s, a)$:

1. When an agent reports high confidence ($\ge 90\%$), is its chosen action genuinely optimal?
2. How much expected reward is lost on overconfident errors (*High-Confidence Regret*)?
3. How do horizon length ($\gamma$), reward noise shape (Gaussian vs. heavy-tailed outliers), loss function (`Huber` vs. `MSE`), and exploration strategy affect calibration?

---

## 2. What Was Built

### Core Modules

* **`src/oracle.py`** — Exact tabular MDP solver and confidence audit suite:
  * Value Iteration solver (`tol=1e-10`) returning $Q^*$, $V^*$, optimal action masks (`tie_tol=1e-8`), and true action gaps.
  * Exact discounted state occupancy measure $d_\pi(s)$ for policy-weighted evaluation alongside uniform state weighting.
  * Action confidence extraction (`vote`, `pairwise_mc`) and normalized top-1/top-2 gap (`margin_z`).
  * Metrics: `Action Accuracy`, `Expected Regret`, scale-normalized regret (`(1 - gamma) * Regret` and `Q*-range` normalized regret), `Action-ECE`, `Brier Score`, `cov@τ`, `OER@τ` (Overconfident Error Rate), `HC-Regret@τ`, and tie-safe `AURC`.
* **`src/envs/tabular_mdps.py`** — Parameterized benchmark environments:
  * `Garnet(S=50, A=4, b=3)` with configurable $\gamma$ and zero-mean reward noise (`gaussian` and asymmetric heavy-tailed `outlier` constructed with $\mathbb{E}[\xi]=0$ so ground-truth $Q^*$ remains identical across noise types).
  * `RiverSwim(N=12)` for testing exploration-driven epistemic uncertainty and state-occupancy echo chambers.
* **`src/agents/bootstrapped_dqn.py`** — Vectorized `BatchedEnsembleMLP` ($M=10$ heads) with frozen Randomized Prior Functions, masked replay buffer (`mask_prob=0.5`), per-head Double-DQN targets, configurable `Huber` / `MSE` loss, and support for `passive` ($\varepsilon$-greedy), `thompson`, `ucb`, and uncertainty-weighted TD updates.
* **`src/train_loop.py` & `scripts/run_stage1.py`** — Multi-checkpoint training and evaluation loop (`50, 100, 200, 400, 600, 1000` episodes; `update_every=4`), parallelized across CPU cores via `ProcessPoolExecutor` with `torch.set_num_threads(1)`.
* **`scripts/plot_figures.py`** — Automated plotting of mean $\pm$ std trajectories across seeds with `[0, 1]` clipping for bounded probability metrics (`results/figures/`).

---

## 3. Stage 1 Results (10 Seeds)

**Setup:** 100 runs total (10 seeds: `0..9`; 1,000 episodes; checkpoints at `50, 100, 200, 400, 600, 1000`; `noise_scale=0.5` on Garnet; `max_steps=30` on Garnet, `max_steps=50` and `eps_start=0.2` on `RiverSwim(N=12)`).

### Endpoint Summary (Episode 1000, Uniform State Weighting, Mean over 10 Seeds)

| Environment              | $\gamma$ | Noise        | Loss      | Mode         |   Action Acc   |   Action-ECE   |     OER@0.9     | Norm HC-Regret@0.9 |
| :----------------------- | :--------: | :----------- | :-------- | :----------- | :-------------: | :-------------: | :-------------: | :----------------: |
| `Garnet(S=50,A=4,b=3)` |    0.00    | `gaussian` | `huber` | `passive`  |      0.862      |      0.102      |      0.053      |      0.00295      |
| `Garnet(S=50,A=4,b=3)` |    0.00    | `gaussian` | `mse`   | `passive`  |      0.860      |      0.093      |      0.046      |      0.00244      |
| `Garnet(S=50,A=4,b=3)` |    0.00    | `outlier`  | `huber` | `passive`  | **0.910** | **0.069** | **0.020** | **0.00029** |
| `Garnet(S=50,A=4,b=3)` |    0.00    | `outlier`  | `mse`   | `passive`  |      0.720      |      0.121      |      0.076      |      0.00529      |
| `Garnet(S=50,A=4,b=3)` |    0.95    | `gaussian` | `huber` | `passive`  |      0.836      |      0.124      |      0.069      |      0.00085      |
| `Garnet(S=50,A=4,b=3)` |    0.95    | `gaussian` | `mse`   | `passive`  | **0.882** | **0.080** | **0.017** | **0.00014** |
| `Garnet(S=50,A=4,b=3)` |    0.95    | `outlier`  | `huber` | `passive`  |      0.860      |      0.102      |      0.064      |      0.00065      |
| `Garnet(S=50,A=4,b=3)` |    0.95    | `outlier`  | `mse`   | `passive`  |      0.752      |      0.134      |      0.066      |      0.00044      |
| `RiverSwim(N=12)`      |    0.95    | `none`     | `huber` | `passive`  |      0.675      |      0.279      |      0.513      |      0.00489      |
| `RiverSwim(N=12)`      |    0.95    | `none`     | `huber` | `thompson` | **0.833** | **0.127** | **0.167** | **0.00321** |

### Key Findings

1. **Accuracy Improves While Calibration Plateaus Under TD Bootstrapping (Garnet, 10 Seeds):**Across 10 seeds, the apparent late-stage `OER@0.9` rebound seen in the 3-seed pilot resolves into a **persistent calibration plateau**: after episode 200, `Action Accuracy` continues rising steadily ($\sim 0.70\text{--}0.75 \to 0.84\text{--}0.86$), yet `Action-ECE` ($\sim 0.10\text{--}0.13$) and `OER@0.9` ($\sim 0.064\text{--}0.069$) fail to improve further. Moreover, under heavy-tailed outlier noise, moving from $\gamma=0.0$ to $\gamma=0.95$ increases `OER@0.9` by **3.2×** (`0.020` $\to$ `0.064`) and `Action-ECE` from `0.069` to `0.102`.
2. **Huber vs. MSE Loss Dilemma at Long Horizons:**Neither standard regression loss handles long-horizon heavy-tailed noise cleanly:
   * Under `Gaussian` noise at $\gamma=0.95$, `MSE` outperforms `Huber` by **4×** on `OER@0.9` (`0.017` vs. `0.069`) and **6×** on normalized `HC-Regret` (`0.00014` vs. `0.00085`), because Huber's fixed threshold ($\delta=1.0$) clips large discounted TD targets and induces systematic value bias.
   * Under `Outlier` noise at $\gamma=0.95$, `MSE` degrades in policy accuracy (`0.752` vs. `0.860` for `Huber`) due to outlier gradient variance, whereas `Huber` preserves accuracy at the cost of elevated overconfident errors (`0.064`).
3. **Exploration Echo Chambers on RiverSwim(N=12):**Scaling RiverSwim to `N=12` cleanly separates passive and uncertainty-driven exploration. Under policy-visited state weighting (`occupancy_pi`), passive $\varepsilon$-greedy remains trapped on the left side of the river for all 1,000 episodes with flat `Action Accuracy = 0.40`, `Action-ECE = 0.60`, and **`OER@0.9 = 0.60`** (confident in suboptimal actions 60% of the time). Thompson Sampling breaks out of this echo chamber, boosting uniform accuracy to `0.833` (`0.800` under `occupancy_pi`) and cutting `OER@0.9` by **3×** (`0.513` $\to$ `0.167`).
4. **Scale-Normalized Regret Verification:**
   Multiplying regret by $(1 - \gamma)$ removes the $\frac{1}{1-\gamma}$ value-scale inflation across discount factors, confirming that the raw regret jump at $\gamma=0.95$ was a horizon-scaling artifact while `OER@0.9` and `Action-ECE` capture true calibration degradation.

---

## 4. Next Steps (Stage 2)

1. **Asymmetric Risk Benchmark (`Cliff-Trap`):** Add an environment where heavy-tailed negative outliers occur *only* on risky actions while safe actions are near-deterministic, isolating aleatoric risk from epistemic uncertainty.
2. **Additional Uncertainty Baselines:** Implement under the unified `predict_q_samples` interface:
   * `Ensemble QR-DQN` (to test whether distributional quantile critics resolve the `Huber` vs. `MSE` trade-off under long-horizon outliers).
   * `MC Dropout DQN` (cheap single-network baseline).
   * Tabular `Bayesian Q-learning` (Posterior Sampling reference).
3. **Post-Hoc Confidence Calibration (`src/calibration.py`):** Evaluate lightweight calibration adjustments (e.g., gap-normalized conformal / temperature scaling using `margin_z`) to reduce `OER@0.9` and `HC-Regret` without sacrificing coverage.

---

## 5. Stage 2 — Cliff-Trap implementation (2026-12-09)

The first Stage 2 item is implemented. Bayesian/Dropout/QR-DQN baselines and
post-hoc calibration remain pending.

* **Environment:** four active corridor states, a safe reset action (reward 0.2),
  and a risky route ending in reward 1 or a terminal catastrophe. Intermediate
  advance actions yield zero reward. Catastrophe loss has mean 10.
* **Controls:** catastrophe probability 0.005 versus 0.02; conditional loss is
  either constant or type-I Pareto with alpha=3. At gamma=0.95 the optimal start
  action is risky for p=0.005 and safe for p=0.02. Constant/Pareto share P, R_mean
  and Q*, but not variance; this is not a variance-matched tail-shape comparison.
* **Audit:** preserve Q samples, per-state action/confidence/correctness, training
  visitation, hazard exposures, catastrophe counts, and first-catastrophe step.
  Greedy policy value loss is computed directly by a linear solve. Terminal states
  are excluded from confidence metrics, and active-state occupancy is explicitly
  labeled `occupancy_greedy_active`.
* **Runner:** `python -m scripts.run_cliff_trap`; 160 full-grid runs, with separate
  smoke and 48-run pilot budgets. Completed results and audit arrays are saved
  incrementally, with resolved configurations and source/version metadata.
* **Validation:** automated tests compare the oracle to exhaustive deterministic
  policy evaluation, verify transition/reward sampling, terminal semantics,
  optimal-action reversal, event counters, and recomputation from saved arrays.

See `docs/cliff_trap.md` for the exact specification and commands. This extension
does not validate the earlier Stage 1 causal interpretations: bounded two-point
noise is not a heavy tail; Huber acts on residuals rather than clipping targets;
and multiplying action regret by (1-gamma) does not prove horizon invariance.

### Cliff-Trap pilot (completed 2026-12-09)

Command: `python -m scripts.run_cliff_trap --pilot --workers 2 --output results/cliff_trap_pilot`.
Completed 48 runs (3 seeds × 16 conditions), 200 episodes per run, 283,992 total
environment steps. Saved 288 metric rows and 48 NPZ audit archives. Every saved
metric row was recomputed from its archived Q samples; the source hash matches.
The full 160-run/1,000-episode protocol has not been run.

Endpoint examples below use passive exploration, p=0.02 and means over three
seeds. Start accuracy measures the initial decision; uniform accuracy averages
all four active states, including states the greedy safe policy does not visit.

| Loss distribution | TD loss | Start accuracy | Uniform accuracy | Greedy policy value loss | Catastrophes observed |
|---|---|---:|---:|---:|---:|
| Constant | Huber | 0.000 | 0.750 | 0.68580 | 13.33 |
| Constant | MSE | 1.000 | 0.833 | 0.00000 | 2.67 |
| Pareto | Huber | 0.000 | 0.750 | 0.68580 | 16.00 |
| Pareto | MSE | 1.000 | 0.417 | 0.00000 | 2.33 |

In these pilot runs, Huber's wrong start decision persists despite observed
catastrophes. This motivates studying loss-induced bias as well as failure to
observe rare events. MSE's correct start decision can coexist with poor uniform
accuracy on downstream states. These are descriptive observations, not a claim
of statistical superiority or an isolated tail-shape effect. The pilot uses only
three seeds, and policy-dependent exposure differs considerably between agents.
