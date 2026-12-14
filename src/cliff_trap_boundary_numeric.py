"""Independent numerical backups and expected-return policy solves for Cliff-Trap."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from src.envs.tabular_mdps import CliffTrapMDP, make_cliff_trap


BACKUP_TOLERANCE = 1e-11
ROOT_TOLERANCE = 1e-13
GREEDY_TIE_TOLERANCE = 1e-10


@dataclass(frozen=True)
class BackupSolution:
    q: np.ndarray
    values: np.ndarray
    policy: np.ndarray
    bellman_residual: float
    score_residual: float
    iterations: int

    @property
    def start_gap(self) -> float:
        return float(self.q[0, 1] - self.q[0, 0])


def _clipped_score(
    location: float, first: float, second: float, first_weight: float, cutoff: float
) -> float:
    first_error = max(-cutoff, min(cutoff, first - location))
    second_error = max(-cutoff, min(cutoff, second - location))
    return first_weight * first_error + (1.0 - first_weight) * second_error


def _bisect_score(
    lo: float, hi: float, weight: float, cutoff: float, zero_to_lower: bool | None
) -> float:
    lower, upper = lo, hi
    while upper - lower > ROOT_TOLERANCE:
        midpoint = lower + (upper - lower) / 2.0
        if midpoint == lower or midpoint == upper:
            break
        score = _clipped_score(midpoint, lo, hi, weight, cutoff)
        if score == 0.0 and zero_to_lower is None:
            return midpoint
        if score > 0.0 or (score == 0.0 and zero_to_lower):
            lower = midpoint
        else:
            upper = midpoint
    return lower + (upper - lower) / 2.0


def _clipped_location(first: float, second: float, weight: float, cutoff: float) -> float:
    if weight == 1.0:
        return first
    if weight == 0.0:
        return second
    if first > second:
        first, second, weight = second, first, 1.0 - weight
    if weight == 0.5 and second - first > 2.0 * cutoff:
        # Equal masses can leave a flat zero-score interval. Bracket each edge.
        lower = _bisect_score(first, second, weight, cutoff, zero_to_lower=False)
        upper = _bisect_score(first, second, weight, cutoff, zero_to_lower=True)
        return lower + (upper - lower) / 2.0
    return _bisect_score(first, second, weight, cutoff, zero_to_lower=None)


def solve_backup(
    p: float, delta: float | None, *, game: CliffTrapMDP | None = None
) -> BackupSolution:
    """Iterate the float64 clipped-score Bellman operator for a constant-loss game.

    None is the MSE limit, with no clipping. Ties in reported greedy actions
    choose safe within the absolute tolerance; start_gap retains the raw gap.
    """
    if not np.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("probability must be finite and in [0, 1]")
    if delta is not None and (not np.isfinite(delta) or delta <= 0.0):
        raise ValueError("cutoff must be finite and positive, or None for MSE")
    if game is None:
        game = make_cliff_trap(catastrophe_prob=p, loss_distribution="constant")
    if game.catastrophe_prob != p or game.catastrophe_loss.distribution != "constant":
        raise ValueError("the game must have the requested probability and a constant loss")

    final = game.corridor_length - 1
    gamma = game.gamma
    cutoff = float("inf") if delta is None else float(delta)
    success_probability = float(game.P[final, 1, 0])
    next_states = game.P[:final + 1].argmax(axis=-1)
    rewards = game.R_mean[:final + 1]
    action_values = np.zeros_like(game.R_mean, dtype=np.float64)
    target_values = action_values.max(axis=1)
    catastrophe = -float(game.catastrophe_loss.mean)

    def backup(values: np.ndarray) -> tuple[np.ndarray, float]:
        active = rewards + gamma * values[next_states]
        success = float(game.success_reward + gamma * values[0])
        if delta is None:
            active[final, 1] = rewards[final, 1] + gamma * success_probability * values[0]
        else:
            active[final, 1] = _clipped_location(success, catastrophe, success_probability, cutoff)
        return active, success

    for iterations in range(1, 100_001):
        updated, _ = backup(target_values)
        difference = np.max(np.abs(updated - action_values[:final + 1]))
        action_values[:final + 1] = updated
        target_values = action_values.max(axis=1)
        if difference <= BACKUP_TOLERANCE:
            break
    else:
        raise RuntimeError("the clipped-score backup failed to converge")

    fixed, success = backup(target_values)
    deterministic_scores = np.clip(
        fixed - action_values[:final + 1], -cutoff, cutoff
    )
    deterministic_scores[final, 1] = _clipped_score(
        float(action_values[final, 1]), success, catastrophe, success_probability, cutoff,
    )
    return BackupSolution(
        q=action_values,
        values=target_values,
        policy=(action_values[:, 1] - action_values[:, 0] > GREEDY_TIE_TOLERANCE).astype(int),
        bellman_residual=float(np.max(np.abs(fixed - action_values[:final + 1]))),
        score_residual=float(np.max(np.abs(deterministic_scores))),
        iterations=iterations,
    )


def linear_policy_values(game: CliffTrapMDP, actions: np.ndarray) -> np.ndarray:
    """Compute exact expected-return values by solving the active Bellman system."""
    active = np.flatnonzero(~game.terminal_mask)
    chosen = np.asarray(actions)
    if chosen.shape == game.terminal_mask.shape:
        chosen = chosen[active]
    if (chosen.shape != active.shape or not np.issubdtype(chosen.dtype, np.integer)
            or np.any(chosen < 0) or np.any(chosen >= game.P.shape[1])):
        raise ValueError("policy must specify one valid integer action per active state")
    transition = game.P[active, chosen][:, active]
    rewards = game.R_mean[active, chosen]
    values = np.zeros(game.P.shape[0], dtype=np.float64)
    values[active] = np.linalg.solve(np.eye(active.size) - game.gamma * transition, rewards)
    return values


def enumerate_expected_return(game: CliffTrapMDP) -> tuple[np.ndarray, np.ndarray]:
    """Return (Q*, V*) by evaluating every deterministic stationary policy."""
    n_active = np.count_nonzero(~game.terminal_mask)
    values = np.stack([
        linear_policy_values(game, np.asarray(actions))
        for actions in product(range(game.P.shape[1]), repeat=n_active)
    ]).max(axis=0)
    q = game.R_mean + game.gamma * (game.P @ values)
    q[game.terminal_mask] = 0.0
    return q, values
