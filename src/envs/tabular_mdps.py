# src/envs/tabular_mdps.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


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