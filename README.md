# Orchid

**Orchid** is a research benchmark for auditing **action confidence calibration** in value-based reinforcement learning. Using small tabular MDPs where the exact optimal value function  is computed via Value Iteration, we measure whether an agent's reported confidence in its chosen action actually reflects optimality—and how much expected reward is lost on overconfident mistakes.

## Research Questions

1. **Trustworthiness:** When an uncertainty-aware RL agent reports high confidence ($\ge 90\%$), is its selected action genuinely optimal?
2. **Failure Modes:** How do long horizons ($\gamma$), TD-bootstrapping, and heavy-tailed reward noise affect calibration and *High-Confidence Regret*?
3. **Utility vs. Calibration:** Does using uncertainty for exploration (Thompson Sampling / UCB) or TD-target weighting improve learning, and does it help or hurt confidence calibration?

## Core Methodology

* **Exact Oracle Evaluation:** Every environment exposes its transition kernel $P$ and true expected reward $R$, allowing exact $Q^*$ computation (`tol=1e-10`) and policy-weighted occupancy evaluation $d_\pi(s)$.
* **Metrics:**
  * `Action-ECE` & `Brier Score` — probabilistic calibration of action optimality.
  * `OER@τ` (*Overconfident Error Rate*) — error rate conditioned on reported confidence $\ge \tau$.
  * `HC-Regret@τ` (*High-Confidence Regret*) — expected suboptimality $V^*(s) - Q^*(s, \hat{a})$ on high-confidence errors.
  * `AURC` — tie-safe Area Under the Risk-Coverage Curve.
* **Unified Agent Interface:** All agents implement `predict_q_samples(states) -> (M, N_states, N_actions)`, enabling identical evaluation across ensembles, dropout, distributional critics, and Bayesian baselines.

## Repository Structure

```text
orchid/
├── configs/                      # Experiment grids (gamma, noise, episode budgets)
├── src/
│   ├── envs/
│   │   ├── tabular_mdps.py       # Garnet, RiverSwim, and Cliff-Trap
│   │   └── reward_noise.py       # Constant/Pareto catastrophe losses with known means
│   ├── oracle.py                 # Value Iteration, occupancy measure, ECE/OER/Regret/AURC
│   ├── agents/
│   │   ├── bootstrapped_dqn.py   # Vectorized Bootstrapped DQN + Randomized Prior Functions
│   │   ├── mc_dropout_dqn.py     # MC Dropout DQN (planned)
│   │   ├── ensemble_qrdqn.py     # Ensemble QR-DQN (planned)
│   │   └── bayes_tabular.py      # Tabular Bayesian Q-learning reference (planned)
│   ├── calibration.py            # Post-hoc & gap-normalized conformal calibration (planned)
│   └── train_loop.py             # Passive (ε-greedy), Thompson, UCB, and TD-weighted loops
├── scripts/
│   ├── sanity_check_oracle.py    # Fast oracle & metric verification without training
│   ├── run_pilot.py              # Parallel CPU pilot runner (Garnet & RiverSwim)
│   ├── run_cliff_trap.py         # Stage 2 grid, manifests, and per-state audit snapshots
│   └── plot_figures.py           # Learning curve & calibration plots
├── RESEARCH_LOG.md               # Ongoing experiment log and pilot findings
├── requirements.txt
└── README.md
```

## Stage 2: Cliff-Trap

Cliff-Trap offers a deterministic safe action and a multi-step risky route with
rare terminal losses. Constant and Pareto catastrophe losses share the same mean
and oracle Q*, while two event probabilities reverse the optimal start action.
The protocol records state-action visits, observed catastrophes, Q samples and
exact greedy policy value loss alongside confidence metrics.

See [the environment and experiment protocol](docs/cliff_trap.md) for definitions,
limitations and saved-data formats. Run from the repository root:

```bash
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap --pilot --output results/cliff_trap_pilot_new
```

The pilot has 48 runs (3 seeds, 200 episodes). Omit `--pilot` for the 160-run,
10-seed protocol. Output directories must be new; existing results are preserved.
