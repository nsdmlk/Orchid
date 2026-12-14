from __future__ import annotations

from time import perf_counter
from typing import Callable, Dict, Iterable, List, Optional
import numpy as np

from src.envs.tabular_mdps import TabularMDP
from src.oracle import (
    OracleSolution,
    compute_occupancy_measure,
    evaluate_action_confidence,
    solve_mdp_value_iteration,
)
from src.agents.bootstrapped_dqn import BootstrappedDQNAgent, BootstrappedDQNConfig


def _greedy_policy_probs(q_samples: np.ndarray) -> np.ndarray:
    """Детерминированная жадная политика по среднему Q: (S, A)."""
    q_mean = q_samples.mean(axis=0)
    S, A = q_mean.shape
    probs = np.zeros((S, A), dtype=np.float64)
    probs[np.arange(S), np.argmax(q_mean, axis=1)] = 1.0
    return probs


def run_experiment(
    mdp: TabularMDP,
    mode: str = "passive",
    n_episodes: int = 1000,
    max_steps: int = 30,
    eval_checkpoints: Iterable[int] = (50, 200, 500, 1000),
    update_every: int = 4,
    updates_per_step: int = 1,
    eps_start: float = 0.5,
    eps_end: float = 0.05,
    agent_cfg: Optional[BootstrappedDQNConfig] = None,
    seed: int = 0,
    oracle: Optional[OracleSolution] = None,
    device: str = "cpu",
    environment_seed: Optional[int] = None,
    checkpoint_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    final_model_callback: Optional[Callable[[BootstrappedDQNAgent, float], None]] = None,
) -> List[Dict[str, object]]:
    """
    Обучает BootstrappedDQN на TabularMDP и возвращает список строк-метрик на чекпоинтах.
    """
    S, A, _ = mdp.P.shape
    if oracle is None:
        oracle = solve_mdp_value_iteration(
            mdp.P, mdp.R_mean, gamma=mdp.gamma, terminal_mask=mdp.terminal_mask
        )

    rng = np.random.default_rng(seed if environment_seed is None else environment_seed)
    agent = BootstrappedDQNAgent(
        n_states=S, n_actions=A, gamma=mdp.gamma, cfg=agent_cfg, seed=seed, device=device
    )

    checkpoints = set(eval_checkpoints)
    all_states = np.arange(S, dtype=np.int64)
    records: List[Dict[str, object]] = []
    total_steps = 0
    visit_counts = np.zeros((S, A), dtype=np.int64)
    catastrophe_counts = np.zeros((S, A), dtype=np.int64)
    hazard_exposures = np.zeros((S, A), dtype=np.int64)
    first_catastrophe_step = -1
    online_training_wall_seconds = 0.0
    training_started = perf_counter() if final_model_callback is not None else None

    for ep in range(1, n_episodes + 1):
        agent.start_episode()
        s = int(rng.choice(S, p=mdp.init_dist))
        # Линейное затухание epsilon для passive-режима
        frac = min(1.0, (ep - 1) / max(1, n_episodes - 1))
        epsilon = eps_start + frac * (eps_end - eps_start)

        for _ in range(max_steps):
            a = agent.select_action(s, mode=mode, epsilon=epsilon)
            s_next, r, terminated, info = mdp.sample_step_with_info(s, a, rng)
            agent.store_transition(s, a, r, s_next, terminated)
            total_steps += 1
            visit_counts[s, a] += 1
            hazard_exposures[s, a] += int(info.get("hazard_exposure", False))
            if info.get("catastrophe", False):
                catastrophe_counts[s, a] += 1
                if first_catastrophe_step < 0:
                    first_catastrophe_step = total_steps

            if total_steps % update_every == 0:
                for _ in range(updates_per_step):
                    agent.update()

            s = s_next
            if terminated:
                break

        if ep in checkpoints:
            if training_started is not None:
                online_training_wall_seconds += perf_counter() - training_started
            q_samples = agent.predict_q_samples(all_states)
            pi_probs = _greedy_policy_probs(q_samples)
            d_pi = compute_occupancy_measure(
                mdp.P, pi_probs, mdp.init_dist, mdp.gamma, terminal_mask=mdp.terminal_mask
            )

            for weight_name, w in (("uniform", None), ("occupancy_pi", d_pi)):
                m = evaluate_action_confidence(
                    q_samples,
                    oracle,
                    state_weights=w,
                    thresholds=(0.8, 0.9, 0.95),
                    gamma=mdp.gamma,
                )
                records.append(
                    {
                        "env": mdp.name,
                        "gamma": mdp.gamma,
                        "noise_type": mdp.noise_type,
                        "noise_scale": mdp.noise_scale,
                        "mode": mode,
                        "loss_type": agent.cfg.loss_type,
                        "td_weight_beta": agent.cfg.td_weight_beta,
                        "seed": seed,
                        "episode": ep,
                        "total_steps": total_steps,
                        "weighting": weight_name,
                        "action_accuracy": m["action_accuracy"],
                        "expected_regret": m["expected_regret"],
                        "norm_expected_regret": m["norm_expected_regret"],
                        "range_norm_expected_regret": m["range_norm_expected_regret"],
                        "action_ece": m["action_ece"],
                        "brier_score": m["brier_score"],
                        "cov@0.9": m["cov@0.9"],
                        "oer@0.9": m["oer@0.9"],
                        "hc_regret@0.9": m["hc_regret@0.9"],
                        "norm_hc_regret@0.9": m["norm_hc_regret@0.9"],
                        "range_norm_hc_regret@0.9": m["range_norm_hc_regret@0.9"],
                        "aurc_regret": m["aurc_regret"],
                    }
                )

            if checkpoint_callback is not None:
                checkpoint_callback({
                    "episode": ep,
                    "total_steps": total_steps,
                    "q_samples": q_samples.copy(),
                    "occupancy_greedy": d_pi.copy(),
                    "visit_counts": visit_counts.copy(),
                    "catastrophe_counts": catastrophe_counts.copy(),
                    "hazard_exposures": hazard_exposures.copy(),
                    "first_catastrophe_step": first_catastrophe_step,
                })
            if training_started is not None:
                training_started = perf_counter()

    if final_model_callback is not None:
        if n_episodes not in checkpoints and training_started is not None:
            online_training_wall_seconds += perf_counter() - training_started
        final_model_callback(agent, online_training_wall_seconds)
    return records
