
# Research Log — Action Confidence Calibration in Value-Based RL

**Date:** 2026-12-01
**Stage:** Pilot Study Complete (Oracle + Bootstrapped DQN on Garnet & RiverSwim)

---

## 1. Objective

Evaluate whether action confidence estimates from uncertainty-aware RL agents are trustworthy when audited against exact optimal values $Q^*(s, a)$:

1. When an agent reports high confidence ($\ge 90\%$), is its chosen action actually optimal?
2. How much expected reward is lost on overconfident errors (*High-Confidence Regret*)?
3. How do horizon length ($\gamma$), reward noise shape (Gaussian vs. heavy-tailed outliers), and exploration mode affect calibration?

---

## 2. What Was Built

### Repository Architecture

* **`src/oracle.py`** — Exact tabular MDP solver and confidence audit suite:
  * Value Iteration solver (`tol=1e-10`) returning $Q^*$, $V^*$, optimal action masks (with `tie_tol=1e-8`), and true action gaps.
  * Exact discounted state occupancy measure $d_\pi(s)$ for policy-weighted evaluation alongside uniform state weighting.
  * Action confidence extraction (`vote`, `pairwise_mc`) and normalized top-1/top-2 gap (`margin_z`).
  * Metrics: `Action Accuracy`, `Expected Regret`, `Action-ECE`, `Brier Score`, `cov@τ`, `OER@τ` (Overconfident Error Rate), `HC-Regret@τ` (High-Confidence Regret), and tie-safe `AURC` (Area Under Risk-Coverage Curve).
* **`src/envs/tabular_mdps.py`** — Parameterized benchmark environments:
  * `Garnet(S=50, A=4, b=3)` with configurable $\gamma$ and zero-mean reward noise (`gaussian` and asymmetric heavy-tailed `outlier` constructed with $\mathbb{E}[\xi]=0$ so ground-truth $Q^*$ remains identical across noise types).
  * `RiverSwim(N=6)` for testing exploration-driven epistemic uncertainty.
* **`src/agents/bootstrapped_dqn.py`** — Vectorized `BatchedEnsembleMLP` ($M=10$ heads) with frozen Randomized Prior Functions, masked replay buffer (`mask_prob=0.5`), per-head Double-DQN targets, Huber loss (`smooth_l1_loss`), and support for `passive` ($\varepsilon$-greedy), `thompson`, `ucb`, and uncertainty-weighted TD updates.
* **`src/train_loop.py` & `scripts/run_pilot.py`** — Multi-checkpoint training and evaluation loop (`50, 200, 1000` episodes; `max_steps=30`; `update_every=4`), parallelized across CPU cores via `ProcessPoolExecutor` with `torch.set_num_threads(1)`.
* **`scripts/plot_figures.py`** — Automated plotting of mean $\pm$ std trajectories across seeds (`results/figures/garnet_horizon_noise.png` and `riverswim_exploration.png`).

### Engineering Note (Compute)

Running sequential small-network updates (`50 → 64 → 64 → 4`) on T4 GPU was overhead-bound (>40 min due to CPU↔GPU transfers and micro-kernel launches). Switching to single-threaded PyTorch workers parallelized with `ProcessPoolExecutor` across 8 CPU cores + `update_every=4` reduced the full 18-run pilot to **164.2 seconds**.

---

## 3. Pilot Results

**Setup:** 18 runs total (3 seeds: `0, 1, 2`; 1,000 episodes × 30 steps; `noise_scale=0.5` on Garnet).

### Endpoint Summary (Episode 1000, Uniform State Weighting)

| Environment              | $\gamma$ | Noise        | Mode         | Action Acc | Action-ECE |     OER@0.9     |  HC-Regret@0.9  |
| :----------------------- | :--------: | :----------- | :----------- | :--------: | :--------: | :-------------: | :--------------: |
| `Garnet(S=50,A=4,b=3)` |    0.00    | `gaussian` | `passive`  |   0.840   |   0.137   |      0.065      |      0.0024      |
| `Garnet(S=50,A=4,b=3)` |    0.00    | `outlier`  | `passive`  |   0.900   |   0.054   |      0.018      |      0.0001      |
| `Garnet(S=50,A=4,b=3)` |    0.95    | `gaussian` | `passive`  |   0.840   |   0.122   |      0.068      |      0.0119      |
| `Garnet(S=50,A=4,b=3)` |    0.95    | `outlier`  | `passive`  |   0.833   |   0.118   | **0.089** | **0.0135** |
| `RiverSwim(N=6)`       |    0.95    | `none`     | `passive`  |   1.000   |   0.000   |      0.000      |      0.0000      |
| `RiverSwim(N=6)`       |    0.95    | `none`     | `thompson` |   1.000   |   0.000   |      0.000      |      0.0000      |

### Key Findings from Learning Curves

1. **Early-stage TD overconfidence (Garnet, Episode 50):**Moving from the bandit regime ($\gamma=0.0$) to long-horizon bootstrapping ($\gamma=0.95$) nearly doubles early `Action-ECE` ($\sim 0.13\text{--}0.16 \to \sim 0.24\text{--}0.29$) and drives `OER@0.9` to **0.33–0.41** (over one-third of $\ge 90\%$ confident decisions are wrong).
2. **Late-stage overconfidence rebound under TD + heavy-tailed noise (Main Finding):**On `Garnet (γ=0.95, outlier)`, between episodes 200 and 1000, `Action Accuracy` continues to improve ($\sim 0.78 \to 0.833$), **yet calibration degrades**: `Action-ECE` rises ($\sim 0.10 \to 0.118$), `OER@0.9` more than doubles ($\sim 0.04 \to 0.089$), and `HC-Regret@0.9` increases ($\sim 0.002 \to 0.0135$). Under $\gamma=0.0$ with the exact same zero-mean outlier noise, all calibration metrics decrease monotonically.*Working hypothesis:* Huber loss clips rare asymmetric outlier gradients; at $\gamma=0$ this bias cancels across actions, whereas at $\gamma=0.95$ the Bellman $\max_a$ operator propagates uneven value bias across states, causing ensemble heads to converge to shared biased estimates with high agreement.
3. **Calibration plateau:**After episode 200 on Garnet, `Action-ECE` plateaus around `0.12–0.14` for Gaussian noise and `γ=0.95` outliers despite ongoing accuracy gains.
4. **RiverSwim (N=6) diagnostics:**
   `N=6` with `eps_start=0.5` is too small to separate exploration strategies (`passive` solves all 3 seeds by episode 50). `thompson` had 1/3 seeds temporarily stuck in the left-bank local optimum through episode 200 (`acc=0.667`, `OER@0.9=0.333`) before recovering by episode 1000.

---

## 4. Planned Fixes & Next Steps

1. **Scale-normalized regret:** Add $(1-\gamma)\cdot \text{Regret}$ (and range-normalized regret) in `src/oracle.py` so `HC-Regret` is directly comparable across different $\gamma$ values.
2. **Harder exploration benchmark & denser checkpoints:** Scale `RiverSwim` to `N=12` (or `N=15`), reduce `eps_start` to `0.2`, increase seeds from `3` to `10`, and log checkpoints at `(50, 100, 200, 400, 600, 1000)`.
3. **Plotting fix:** Clip upper `mean + std` shading to `1.0` for bounded probability metrics (`action_accuracy`, `action_ece`, `oer@0.9`) in `scripts/plot_figures.py`.
4. **Asymmetric risk environment:** Add `Cliff-Trap` where heavy-tailed negative outliers apply only to risky actions (isolating aleatoric vs. epistemic uncertainty).
5. **Additional agents:** Implement `MC Dropout DQN`, `Ensemble QR-DQN` (to test whether distributional quantile critics remove the Huber + TD overconfidence rebound), and a tabular Bayesian Q-learning reference.
