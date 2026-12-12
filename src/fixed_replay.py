"""Policy-independent Cliff-Trap datasets and fixed bootstrap replay schedules."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from src.envs.tabular_mdps import make_cliff_trap


def _sha256(*arrays: np.ndarray) -> str:
    """Hash the ordered array shapes, dtypes and row-major bytes."""
    digest = hashlib.sha256()
    for array in arrays:
        dtype = array.dtype.newbyteorder("<")
        digest.update(f"{dtype.str}:{array.shape}\n".encode("ascii"))
        digest.update(np.ascontiguousarray(array, dtype=dtype))
    return digest.hexdigest()


@dataclass(frozen=True)
class FixedReplayDataset:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray
    corridor_length: int

    def __post_init__(self) -> None:
        for column in self.transitions:
            column.setflags(write=False)

    @property
    def transitions(self) -> tuple[np.ndarray, ...]:
        return self.states, self.actions, self.rewards, self.next_states, self.terminated

    @property
    def size(self) -> int:
        return len(self.states)

    @property
    def coverage(self) -> np.ndarray:
        counts = np.bincount(self.states * 2 + self.actions, minlength=self.corridor_length * 2)
        return counts.reshape(self.corridor_length, 2)

    @property
    def hazard_mask(self) -> np.ndarray:
        return (self.states == self.corridor_length - 1) & (self.actions == 1)

    @property
    def catastrophe_mask(self) -> np.ndarray:
        return self.terminated.astype(bool)

    @property
    def sha256(self) -> str:
        return _sha256(*self.transitions)


@dataclass(frozen=True)
class FixedReplaySchedule:
    masks: np.ndarray
    minibatch_indices: np.ndarray

    def __post_init__(self) -> None:
        self.masks.setflags(write=False)
        self.minibatch_indices.setflags(write=False)

    @property
    def sha256(self) -> str:
        return _sha256(self.masks, self.minibatch_indices)


def generate_cliff_trap_dataset(
    environment: dict,
    *,
    hazard_visits: int,
    other_visits: int,
    data_seed: int,
    catastrophe_count: int | None = None,
) -> FixedReplayDataset:
    """Sample each active state-action pair the specified number of times.

    Passing a catastrophe count constructs a dataset with exactly that many
    events. Given the same data seed, constructed datasets share the row order
    and place events in nested subsets of the hazard rows.
    """
    if hazard_visits < 1 or other_visits < 1:
        raise ValueError("each active state-action pair must have positive coverage")
    if catastrophe_count is not None and not 0 <= catastrophe_count <= hazard_visits:
        raise ValueError("constructed catastrophe count must be in [0, hazard_visits]")

    env_settings = {"loss_distribution": "constant", **environment}
    outcome_seed, order_seed = np.random.SeedSequence(data_seed).spawn(2)
    outcome_rng = np.random.default_rng(outcome_seed)
    order_rng = np.random.default_rng(order_seed)

    if catastrophe_count is None:
        env = make_cliff_trap(**env_settings)
        catastrophe_env = env
    else:
        if env_settings["loss_distribution"] != "constant":
            raise ValueError("constructed datasets require a constant catastrophe loss")
        env = make_cliff_trap(**{**env_settings, "catastrophe_prob": 0.0})
        catastrophe_env = make_cliff_trap(**{**env_settings, "catastrophe_prob": 1.0})

    hazard_pair = env.corridor_length - 1, 1
    pairs = [(state, action) for state in range(env.corridor_length) for action in (0, 1)]
    visits = [hazard_visits if pair == hazard_pair else other_visits for pair in pairs]
    states, actions = np.repeat(np.asarray(pairs, dtype=np.int64), visits, axis=0).T

    forced_catastrophes = np.zeros(states.size, dtype=bool)
    if catastrophe_count is not None:
        hazard_rows = np.flatnonzero((states == hazard_pair[0]) & (actions == hazard_pair[1]))
        event_rows = outcome_rng.permutation(hazard_rows)[:catastrophe_count]
        forced_catastrophes[event_rows] = True

    next_states = np.empty(states.size, dtype=np.int64)
    rewards = np.empty(states.size, dtype=np.float32)
    terminated = np.empty(states.size, dtype=np.float32)
    for row, (state, action) in enumerate(zip(states, actions)):
        sampler = catastrophe_env if forced_catastrophes[row] else env
        next_states[row], rewards[row], terminated[row] = sampler.sample_step(state, action, outcome_rng)

    order = order_rng.permutation(states.size)
    return FixedReplayDataset(
        states[order], actions[order], rewards[order], next_states[order], terminated[order],
        env.corridor_length,
    )


def make_replay_schedule(
    dataset_size: int,
    *,
    replay_seed: int,
    n_heads: int,
    mask_prob: float,
    batch_size: int,
    updates: int,
) -> FixedReplaySchedule:
    """Freeze one Bernoulli mask per row/head and draw uniform batches with replacement."""
    if min(dataset_size, n_heads, batch_size, updates) < 1:
        raise ValueError("replay dimensions must be positive")
    if not 0 <= mask_prob <= 1:
        raise ValueError("mask_prob must be in [0, 1]")
    rng = np.random.default_rng(replay_seed)
    masks = (rng.random((dataset_size, n_heads)) < mask_prob).astype(np.float32)
    indices = rng.integers(dataset_size, size=(updates, batch_size), dtype=np.int64)
    return FixedReplaySchedule(masks, indices)
