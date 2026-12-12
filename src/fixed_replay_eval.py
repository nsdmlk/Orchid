"""Evaluate fixed-replay learners in the specified Cliff-Trap game."""
from __future__ import annotations

from itertools import product

import numpy as np

from src.envs.tabular_mdps import CliffTrapMDP
from src.oracle import extract_action_confidence, solve_mdp_value_iteration


def cliff_trap_policy_values(mdp: CliffTrapMDP, actions: np.ndarray) -> np.ndarray:
    """Compute exact values from each state by working back from the end of the corridor."""
    rewards = np.zeros(mdp.P.shape[0])
    reset_weights = np.zeros_like(rewards)
    for state in reversed(range(mdp.corridor_length)):
        action = actions[state]
        # Until the next reset or trap, a policy can only move forward.
        advance_weight = mdp.gamma * mdp.P[state, action, state + 1]
        rewards[state] = mdp.R_mean[state, action] + advance_weight * rewards[state + 1]
        reset_weights[state] = (
            mdp.gamma * mdp.P[state, action, 0]
            + advance_weight * reset_weights[state + 1]
        )
    start_value = rewards[0] / (1.0 - reset_weights[0])
    return rewards + reset_weights * start_value


def evaluate_policy(
    q_samples: np.ndarray, mdp: CliffTrapMDP
) -> tuple[dict[str, int | float | bool], dict[str, np.ndarray]]:
    """Score the mean-Q greedy policy and its per-head votes, using the game only here."""
    oracle = solve_mdp_value_iteration(mdp.P, mdp.R_mean, mdp.gamma, mdp.terminal_mask)
    # Use value iteration to identify an optimal policy, then evaluate its cycle exactly.
    optimal_value = cliff_trap_policy_values(mdp, oracle.q_star.argmax(axis=1))
    optimal_q = mdp.R_mean + mdp.gamma * (mdp.P @ optimal_value)
    actions, confidences, margin_z = extract_action_confidence(q_samples)
    head_actions = np.argmax(q_samples, axis=2)
    value = cliff_trap_policy_values(mdp, actions)
    states = np.arange(len(actions))
    correct = oracle.opt_action_mask[states, actions]
    regret = np.maximum(0.0, optimal_value - optimal_q[states, actions])
    metrics = {
        "start_action": int(actions[0]),
        "start_confidence": float(confidences[0]),
        "start_correct": bool(correct[0]),
        "start_action_regret": float(regret[0]),
        "policy_value_loss": max(0.0, float(mdp.init_dist @ (optimal_value - value))),
        "start_safe_votes": int(np.count_nonzero(head_actions[:, 0] == 0)),
        "start_advance_votes": int(np.count_nonzero(head_actions[:, 0] == 1)),
        "greedy_start_value": float(value[0]),
    }
    audit = {
        "q_samples": q_samples,
        "chosen_actions": actions,
        "head_actions": head_actions,
        "confidences": confidences,
        "margin_z": margin_z,
        "v_greedy": value,
        "correct": correct,
        "action_regrets": regret,
        "q_star": optimal_q,
        "v_star": optimal_value,
        "opt_action_mask": oracle.opt_action_mask,
        "terminal_mask": mdp.terminal_mask,
    }
    return metrics, audit


def verify_policy_loss(
    mdp: CliffTrapMDP, chosen_actions: np.ndarray, expected_loss: float
) -> float:
    """Independently solve the Bellman equations for the greedy and optimal policies."""
    active = np.flatnonzero(~mdp.terminal_mask)
    identity = np.eye(active.size)
    start_weights = mdp.init_dist[active]

    def start_value(actions: np.ndarray) -> float:
        transition = mdp.P[active, actions][:, active]
        reward = mdp.R_mean[active, actions]
        return float(start_weights @ np.linalg.solve(identity - mdp.gamma * transition, reward))

    # There are only 16 deterministic policies in the four-state experiment.
    optimal = max(
        start_value(np.asarray(actions))
        for actions in product(range(mdp.P.shape[1]), repeat=active.size)
    )
    loss = optimal - start_value(chosen_actions[active])
    np.testing.assert_allclose(expected_loss, loss, rtol=0.0, atol=1e-8)
    return loss
