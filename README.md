# Orchid: Conformalized & Robust Value-Based Reinforcement Learning

> **Status:** Early Brainstorming & Architecture Design
> **Core Theme:** Replacing heuristic uncertainty and manual tuning knobs in modern RL with non-exchangeable conformal calibration and robust Bellman estimation.

---

## 1. Core Motivation

Modern value-based and actor-critic RL algorithms still rely on brittle heuristics to handle estimation variance, overestimation bias, and reward noise:

- **Manual truncation/pessimism knobs:** e.g., fixed dropped quantile count $d$ in TQC or fixed expectile $\tau$ in IQL, which vary drastically across environments.
- **Unverified uncertainty:** Distributional heads (C51, QR-DQN) and weight noise (NoisyNets) lack finite-sample coverage guarantees and break down under small sample budgets.
- **Sensitivity to corruption:** Squared Bellman errors and standard Prioritized Experience Replay (PER) amplify heavy-tailed reward outliers and corrupted transitions, especially at high replay ratios.

**Orchid** replaces these heuristics with a unified statistical mechanism: **Conformalized Quantile Value Estimation** adapted for non-exchangeable RL data, paired with **corruption-robust Bellman backups**.

---

## 2. Candidate Base Architectures (Choose 1 Flagship Track)

Before writing the full codebase, the team should run a fast MVP to lock in one primary donor architecture:

### Track A: `Orchid-TQC` (Online Continuous Control — *Recommended for Online RL*)

- **Donor:** Truncated Quantile Critics (TQC, ICML 2020).
- **Bottleneck Solved:** Eliminates the manual per-environment hyperparameter $d$ (number of dropped top quantile atoms).
- **Orchid Mechanism:** Compute online non-exchangeable conformal intervals over the critic's quantile mixture and dynamically set the upper-tail truncation level as a function of calibrated risk $\alpha_t$ and interval width.
- **Primary Benchmarks:** MuJoCo, DeepMind Control Suite (DMC), Safety-Gymnasium.

### Track B: `Orchid-IQL` (Offline & Small-Data RL — *Strongest Link to SmallData-Trilemma*)

- **Donor:** Implicit Q-Learning (IQL, ICLR 2022).
- **Bottleneck Solved:** Eliminates manual expectile tuning $\tau$ and vulnerability to noisy/corrupted offline telemetry.
- **Orchid Mechanism:** Replace fixed expectile pessimism with **locally weighted conformal lower bounds** in state-action embedding space (wider intervals and stronger pessimism far from dataset support), combined with Huber/median robust target aggregation.
- **Primary Benchmarks:** Minari, D4RL, corrupted offline logs (0%, 5%, 10%, 20% heavy-tailed noise).

### Track C: `Orchid-BBF` (Discrete Low-Sample RL — *Modern Successor to Rainbow*)

- **Donor:** Bigger, Better, Faster (BBF / SR-SPR, ICML 2023).
- **Bottleneck Solved:** Fixes noise amplification under high replay ratios and replaces blind periodic weight resets with principled triggers.
- **Orchid Mechanism:** Conformalized Quantile Q-head (replacing C51), robust clipped PER priorities, and **uncertainty-triggered plasticity resets** whenever empirical conformal coverage drops below threshold.
- **Primary Benchmarks:** MinAtar (fast iteration), Atari-100k subset, risk-sensitive discrete traps.

---

## 3. Mathematical Sketch (Non-Exchangeable Conformal RL)

Because online RL violates data exchangeability (policies drift and TD targets move), Orchid calibrates **multi-step Bellman targets** $y_t = \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n \hat{V}_{\bar{\theta}}(s_{t+n})$ over a sliding calibration window rather than assuming stationary $Q^*$:

1. **Quantile Backbone:** The critic outputs conditional quantile estimates $\hat{q}_{\alpha/2}(s,a)$ and $\hat{q}_{1-\alpha/2}(s,a)$ trained via pinball loss (or robust Huber-quantile loss).
2. **CQR Nonconformity Score:** On a recent calibration buffer of transitions, compute:
   $$
   E_i = \max\left(\hat{q}_{\alpha/2}(s_i, a_i) - y_i,\; y_i - \hat{q}_{1-\alpha/2}(s_i, a_i)\right)
   $$
3. **Handling Distribution Shift (Weighted ACI):**
   - Apply exponentially decaying weights $w_i = \rho^{t - i}$ with $\rho \in (0, 1)$ to prioritize recent policy transitions.
   - Update the adaptive miscoverage level $\alpha_t$ via Adaptive Conformal Inference (ACI):
     $$
     \alpha_{t+1} = \alpha_t + \gamma_{\mathrm{aci}}\left(\alpha - \mathbf{1}\{y_t \notin [L_t, U_t]\}\right)
     $$
4. **Calibrated Q-Interval:** Let $\hat{\eta}_t$ be the weighted $(1 - \alpha_t)$-quantile of $\{E_i\}$. The calibrated value interval is:
   $$
   L_t(s, a) = \hat{q}_{\alpha_t/2}(s, a) - \hat{\eta}_t, \qquad U_t(s, a) = \hat{q}_{1-\alpha_t/2}(s, a) + \hat{\eta}_t
   $$
5. **Unified Control Principle:**
   - *Conformal Optimism (Exploration):* Act or guide exploration using $U_t(s, a)$.
   - *Conformal Pessimism (Safe / Offline / Anti-Overestimation):* Target backups or conservative action selection using $L_t(s, a)$.

---

## 4. Theoretical Agenda (For Theory Proof Track)

To clear IEEE TNNLS / TPAMI standards, the math section should aim for two clean, empirically verifiable theorems:

- **Theorem 1 (Non-Exchangeable Bellman Coverage):** Bound the finite-sample coverage gap of $[L_t, U_t]$ in terms of the weighted total variation (TV) distance between past and current state-action visitation distributions, alongside long-run average coverage guarantees from ACI.
- **Theorem 2 (Overestimation & Corruption Control):** Prove an upper bound on expected overestimation bias $\mathbb{E}[\max_a \hat{Q}(s,a) - Q^*(s,a)]$ under conformal truncation/pessimism and establish finite-sample breakdown resistance under $\epsilon$-fraction heavy-tailed reward corruption.

---

## 5. Experimental & Ablation Matrix

- **Core Baselines:**
  - *Continuous:* TQC, SAC, TD3, Bootstrapped Ensemble SAC.
  - *Offline:* IQL, CQL, TD3+BC, EDAC.
  - *Discrete:* Rainbow (historical reference), QR-DQN / IQN, BBF / DrQ, Bootstrapped DQN.
- **Stress Tests (Signature Diagnostics):**
  1. **Zero-tuning stability:** Single fixed $\alpha$ across all environments vs. tuned donor hyperparameters.
  2. **Heavy-tailed reward corruption:** Additive Cauchy/outlier noise at 0%, 5%, 10%, 20% transition corruption.
  3. **Calibration diagnostics:** Empirical Bellman coverage vs. target $1-\alpha$, interval width evolution, and subgroup coverage in high-noise / risky states.
- **Component Ablations:** Remove one module at a time (`w/o ACI`, `w/o exp-weights`, `w/o robust backup`, `w/o conformal truncation`) to isolate each contribution.
