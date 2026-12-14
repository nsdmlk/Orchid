"""A risk-neutral counting reference for the known Cliff-Trap mechanics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np

from src.envs.tabular_mdps import CliffTrapMDP, make_cliff_trap
from src.fixed_replay_eval import cliff_trap_policy_values


TIE_TOLERANCE = 1e-8  # Absolute tolerance in discounted reward units.


@dataclass(frozen=True)
class CliffTrapMechanics:
    corridor_length: int = 4
    gamma: float = 0.95
    safe_reward: float = 0.2
    success_reward: float = 1.0
    catastrophe_mean: float = 10.0

    def make_game(self, probability: float) -> CliffTrapMDP:
        # Expected rewards depend on the conditional mean. The reference has
        # no information about the shape of the catastrophe-loss distribution.
        return make_cliff_trap(**asdict(self), catastrophe_prob=probability, loss_distribution="constant")


@dataclass(frozen=True)
class CountingPrediction:
    p_hat: float | None
    policy: tuple[int, ...] | None

    @property
    def start_action(self) -> int | None:
        return None if self.policy is None else self.policy[0]

    @property
    def abstained(self) -> bool:
        return self.policy is None


@dataclass(frozen=True)
class CountingScore:
    start_correct: bool
    start_action_regret: float
    policy_value_loss: float
    policy_start_value: float


def _optimal_action_values(game: CliffTrapMDP) -> np.ndarray:
    """Solve the corridor Bellman equations over active states."""
    length = game.corridor_length
    gamma = game.gamma
    final = length - 1

    # A stationary policy's cycle from the start either resets at its first
    # safe action or attempts the final risky action.
    payout_discounts = gamma ** np.arange(length)
    continuation_discounts = gamma * payout_discounts
    safe_reset_values = payout_discounts * game.safe_reward / (1 - continuation_discounts)
    risky_cycle_value = (
        payout_discounts[final] * game.R_mean[final, 1]
        / (1 - continuation_discounts[final] * game.P[final, 1, 0])
    )
    start_value = max(float(safe_reset_values.max()), float(risky_cycle_value))

    # Given the optimal value after a reset, compute Q* backwards, including
    # states that are unreachable under the optimal start action.
    q = np.empty((length, 2))
    q[:, 0] = game.safe_reward + gamma * start_value
    q[final, 1] = game.R_mean[final, 1] + gamma * game.P[final, 1, 0] * start_value
    for state in range(final - 1, -1, -1):
        q[state, 1] = gamma * q[state + 1].max()
    return q


def predict(k: int, N: int, mechanics: CliffTrapMechanics) -> CountingPrediction:
    """Choose the empirical-game policy using only unique event and exposure counts."""
    if any(isinstance(count, bool) or not isinstance(count, Integral) for count in (k, N)):
        raise ValueError("counts must be integers")
    if not 0 <= k <= N:
        raise ValueError("counts must satisfy 0 <= k <= N")
    if N == 0:
        return CountingPrediction(p_hat=None, policy=None)

    probability = int(k) / int(N)
    q = _optimal_action_values(mechanics.make_game(probability))
    policy = tuple(int(gap > TIE_TOLERANCE) for gap in q[:, 1] - q[:, 0])
    return CountingPrediction(p_hat=probability, policy=policy)


def score(
    prediction: CountingPrediction, probability: float, mechanics: CliffTrapMechanics
) -> CountingScore | None:
    """Evaluate the held-fixed policy in a designated game."""
    if prediction.policy is None:
        return None

    game = mechanics.make_game(probability)
    true_start_q = _optimal_action_values(game)[0]
    oracle_value = float(true_start_q.max())
    action_regret = max(0.0, oracle_value - float(true_start_q[prediction.policy[0]]))
    policy_value = float(cliff_trap_policy_values(game, np.asarray(prediction.policy))[0])
    return CountingScore(
        start_correct=action_regret <= TIE_TOLERANCE,
        start_action_regret=action_regret,
        policy_value_loss=max(0.0, oracle_value - policy_value),
        policy_start_value=policy_value,
    )


def start_switch(mechanics: CliffTrapMechanics) -> float | None:
    """Return the exact safe-versus-advance boundary if it lies within [0, 1]."""
    game = mechanics.make_game(0.0)
    length = game.corridor_length
    gamma = game.gamma
    if length > 1 and game.safe_reward < 0:
        # Delaying a negative reset reward always beats immediately staying safe.
        return None

    safe_value = game.safe_reward / (1 - gamma)
    payout_discount = gamma ** (length - 1)
    cycle_discount = gamma ** length
    # Equate the value of always resetting at the start to the value of
    # completing the corridor, then solve the linear equation in p.
    numerator = payout_discount * game.success_reward - safe_value * (1 - cycle_discount)
    denominator = (
        payout_discount * (game.success_reward + game.catastrophe_loss.mean)
        + safe_value * cycle_discount
    )
    if denominator == 0.0:
        return None
    probability = numerator / denominator
    return probability if 0.0 <= probability <= 1.0 else None
