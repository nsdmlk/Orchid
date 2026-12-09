# src/envs/tabular_mdps.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.envs.reward_noise import CatastropheLoss


@dataclass
class TabularMDP:
    name: str
    P: np.ndarray              # (S, A, S)
    R_mean: np.ndarray         # (S, A) истинное среднее награды для оракула
    init_dist: np.ndarray      # (S,)
    terminal_mask: np.ndarray  # (S,)
    gamma: float
    noise_type: str = "gaussian"  # "none", "gaussian", "outlier"
    noise_scale: float = 0.0
    outlier_prob: float = 0.05
    outlier_mag: float = 10.0

    def sample_step(self, s: int, a: int, rng: np.random.Generator):
        s_next = int(rng.choice(self.P.shape[0], p=self.P[s, a]))
        r = float(self.R_mean[s, a])

        if self.noise_type == "gaussian" and self.noise_scale > 0.0:
            r += float(rng.normal(0.0, self.noise_scale))
        elif self.noise_type == "outlier" and self.noise_scale > 0.0:
            # Нулевое среднее, тяжелый асимметричный хвост (не меняет истинный Q*!)
            if rng.random() < self.outlier_prob:
                r -= self.outlier_mag * self.noise_scale * (1.0 - self.outlier_prob)
            else:
                r += self.outlier_mag * self.noise_scale * self.outlier_prob

        done = bool(self.terminal_mask[s_next])
        return s_next, r, done

    def sample_step_with_info(self, s: int, a: int, rng: np.random.Generator):
        """Optional event metadata; keeps existing samplers and RNG draws intact."""
        s_next, r, done = self.sample_step(s, a, rng)
        return s_next, r, done, {}


def make_garnet_mdp(
    n_states: int = 50,
    n_actions: int = 4,
    branching: int = 3,
    gamma: float = 0.95,
    seed: int = 0,
    noise_type: str = "gaussian",
    noise_scale: float = 0.5,
) -> TabularMDP:
    rng = np.random.default_rng(seed)
    P = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
    for s in range(n_states):
        for a in range(n_actions):
            next_states = rng.choice(n_states, size=branching, replace=False)
            probs = rng.dirichlet(np.ones(branching))
            P[s, a, next_states] = probs

    # Разреженные награды + легкий фон, чтобы возникали разные action gaps
    R_mean = rng.normal(0.0, 0.2, size=(n_states, n_actions))
    goal_states = rng.choice(n_states, size=max(1, n_states // 10), replace=False)
    R_mean[goal_states, :] += rng.uniform(0.5, 1.5, size=(len(goal_states), n_actions))

    init_dist = np.ones(n_states, dtype=np.float64) / n_states
    terminal_mask = np.zeros(n_states, dtype=bool)
    return TabularMDP(
        name=f"Garnet(S={n_states},A={n_actions},b={branching})",
        P=P,
        R_mean=R_mean,
        init_dist=init_dist,
        terminal_mask=terminal_mask,
        gamma=gamma,
        noise_type=noise_type,
        noise_scale=noise_scale,
    )


def make_riverswim(n_states: int = 6, gamma: float = 0.95) -> TabularMDP:
    """Классическая среда RiverSwim (0 = левый берег, n_states-1 = правый)."""
    A = 2  # 0: left, 1: right
    P = np.zeros((n_states, A, n_states), dtype=np.float64)
    R = np.zeros((n_states, A), dtype=np.float64)

    for s in range(n_states):
        # Действие 0 (влево): детерминированно сносит влево
        P[s, 0, max(0, s - 1)] = 1.0
        # Действие 1 (вправо): плыть против течения
        if s == 0:
            P[s, 1, 0] = 0.4
            P[s, 1, 1] = 0.6
        elif s == n_states - 1:
            P[s, 1, s] = 0.6
            P[s, 1, s - 1] = 0.4
        else:
            P[s, 1, s - 1] = 0.05
            P[s, 1, s] = 0.60
            P[s, 1, s + 1] = 0.35

    R[0, 0] = 0.005
    R[n_states - 1, 1] = 1.0

    init_dist = np.zeros(n_states, dtype=np.float64)
    init_dist[0] = 1.0
    return TabularMDP(
        name=f"RiverSwim(N={n_states})",
        P=P,
        R_mean=R,
        init_dist=init_dist,
        terminal_mask=np.zeros(n_states, dtype=bool),
        gamma=gamma,
    )


@dataclass
class CliffTrapMDP(TabularMDP):
    """A safe reset action versus a delayed, potentially catastrophic payout.

    States 0..L-1 form a corridor, state L is an absorbing terminal trap.
    Action 0 earns safe_reward and returns to 0 from every active state.
    Action 1 advances for zero reward; at L-1 it pays success_reward and
    returns to 0, or pays -loss and terminates. Only this final action is noisy.
    P and R_mean describe the very same joint transition/reward distribution.
    """

    corridor_length: int = 4
    catastrophe_prob: float = 0.02
    safe_reward: float = 0.2
    success_reward: float = 1.0
    catastrophe_loss: CatastropheLoss = CatastropheLoss()

    def sample_step(self, s: int, a: int, rng: np.random.Generator):
        s_next, reward, done, _ = self.sample_step_with_info(s, a, rng)
        return s_next, reward, done

    def sample_step_with_info(self, s: int, a: int, rng: np.random.Generator):
        if not isinstance(s, (int, np.integer)) or not 0 <= s <= self.corridor_length:
            raise ValueError("state is outside Cliff-Trap")
        if a not in (0, 1):
            raise ValueError("action must be 0 (safe) or 1 (advance)")
        info = {"catastrophe": False, "hazard_exposure": False}
        if s == self.corridor_length:
            return s, 0.0, True, info
        if a == 0:
            return 0, self.safe_reward, False, info
        if s < self.corridor_length - 1:
            return s + 1, 0.0, False, info
        info["hazard_exposure"] = True
        if rng.random() < self.catastrophe_prob:
            info["catastrophe"] = True
            return self.corridor_length, -self.catastrophe_loss.sample(rng), True, info
        return 0, self.success_reward, False, info


def make_cliff_trap(
    corridor_length: int = 4,
    gamma: float = 0.95,
    catastrophe_prob: float = 0.02,
    safe_reward: float = 0.2,
    success_reward: float = 1.0,
    catastrophe_mean: float = 10.0,
    loss_distribution: str = "pareto",
    pareto_alpha: float = 3.0,
) -> CliffTrapMDP:
    """Build the risk-neutral oracle model and its matching reward sampler.

    With defaults except p, p=.005 makes advancing optimal at the start;
    p=.02 makes staying safe optimal there. Constant/Pareto losses with the
    same mean share P, R_mean and Q*. They do NOT have matched variance.
    """
    if (isinstance(corridor_length, bool)
            or not isinstance(corridor_length, (int, np.integer))
            or corridor_length < 1):
        raise ValueError("corridor_length must be a positive integer")
    if not np.isfinite(gamma) or not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if not np.isfinite(catastrophe_prob) or not 0 <= catastrophe_prob <= 1:
        raise ValueError("catastrophe_prob must be in [0, 1]")
    if not np.isfinite(safe_reward) or not np.isfinite(success_reward):
        raise ValueError("rewards must be finite")
    loss = CatastropheLoss(catastrophe_mean, loss_distribution, pareto_alpha)
    L = int(corridor_length)
    P = np.zeros((L + 1, 2, L + 1), dtype=np.float64)
    R = np.zeros((L + 1, 2), dtype=np.float64)
    P[:L, 0, 0] = 1.0
    R[:L, 0] = safe_reward
    for s in range(L - 1):
        P[s, 1, s + 1] = 1.0
    P[L - 1, 1, 0] = 1.0 - catastrophe_prob
    P[L - 1, 1, L] = catastrophe_prob
    R[L - 1, 1] = (1.0 - catastrophe_prob) * success_reward - catastrophe_prob * loss.mean
    P[L, :, L] = 1.0
    init = np.zeros(L + 1)
    init[0] = 1.0
    terminal = np.zeros(L + 1, dtype=bool)
    terminal[L] = True
    return CliffTrapMDP(
        name=f"CliffTrap(L={L},p={catastrophe_prob:g},{loss_distribution})",
        P=P, R_mean=R, init_dist=init, terminal_mask=terminal, gamma=gamma,
        noise_type=f"catastrophe_{loss_distribution}",
        corridor_length=L, catastrophe_prob=catastrophe_prob,
        safe_reward=safe_reward, success_reward=success_reward, catastrophe_loss=loss,
    )
