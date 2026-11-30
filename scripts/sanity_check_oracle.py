# scripts/sanity_check_oracle.py
import numpy as np
from src.envs.tabular_mdps import make_garnet_mdp
from src.oracle import solve_mdp_value_iteration, compute_occupancy_measure, evaluate_action_confidence

rng = np.random.default_rng(42)
mdp = make_garnet_mdp(n_states=50, n_actions=4, branching=3, gamma=0.95, seed=0)
oracle = solve_mdp_value_iteration(mdp.P, mdp.R_mean, gamma=mdp.gamma)

# Дисконтированная посещаемость оптимальной политики
opt_policy = oracle.opt_action_mask / oracle.opt_action_mask.sum(axis=1, keepdims=True)
d_star = compute_occupancy_measure(mdp.P, opt_policy, mdp.init_dist, mdp.gamma)

M = 10
# 1) Самоуверенный ансамбль: общее смещение (bias) велико, а разброс между головами мал
shared_bias = rng.normal(0.0, 0.35, size=oracle.q_star.shape)
q_overconf = oracle.q_star[None, :, :] + shared_bias[None, :, :] + rng.normal(0.0, 0.03, size=(M, *oracle.q_star.shape))

# 2) Разнообразный ансамбль: ошибки независимы по головам
q_diverse = oracle.q_star[None, :, :] + rng.normal(0.0, 0.35, size=(M, *oracle.q_star.shape))

for label, q_s in [("Overconfident (shared bias)", q_overconf), ("Diverse heads", q_diverse)]:
    res = evaluate_action_confidence(q_s, oracle, state_weights=d_star, thresholds=(0.8, 0.9))
    print(f"\n=== {label} ===")
    for k in ["action_accuracy", "expected_regret", "action_ece", "brier_score",
              "cov@0.9", "oer@0.9", "hc_regret@0.9", "aurc_regret"]:
        print(f"  {k:16s}: {res[k]:.4f}")