"""Fit paired MLP and direct-table learners on one fixed replay schedule."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.agents.bootstrapped_dqn import BootstrappedDQNAgent, BootstrappedDQNConfig, MaskedReplayBuffer
from src.fixed_replay import FixedReplayDataset, FixedReplaySchedule


@dataclass(frozen=True)
class TrainCondition:
    condition_id: str
    architecture: str
    loss_type: str
    huber_delta: float
    checkpoint_updates: tuple[int, ...]
    tail_updates: int = 0


@dataclass(frozen=True)
class TrainingSnapshot:
    q_samples: np.ndarray
    target_q_samples: np.ndarray
    prefix_sha256: str
    tracked_residuals: int | None
    linear_residuals: int | None
    gradient_clip_updates: int
    gradient_norm_max: float
    replay: dict


@dataclass(frozen=True)
class TrainingResult:
    prior_q_samples: np.ndarray
    initial_trainable_q_samples: np.ndarray
    initial_q_samples: np.ndarray
    initial_target_q_samples: np.ndarray
    start_gap_updates: np.ndarray
    start_gaps: np.ndarray
    checkpoints: dict[int, TrainingSnapshot]


@dataclass(frozen=True)
class TrainingGroup:
    results: dict[str, TrainingResult]
    elapsed_seconds: float


class _DirectEntries(nn.Module):
    def __init__(self, grid: torch.Tensor):
        super().__init__()
        self.entries = nn.Parameter(grid.clone())

    def forward(self) -> torch.Tensor:
        return self.entries


class _TabularQNet(nn.Module):
    """Learn independent state-action entries and retain the DQN's prior contribution."""

    def __init__(self, trainable: torch.Tensor, prior: torch.Tensor):
        super().__init__()
        self.trainable = _DirectEntries(trainable)
        self.register_buffer("prior", prior)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return (self.trainable() + self.prior).index_select(1, states)


class _OptimizerClip:
    """Capture the existing gradient clip's pre-clip norm in a single-thread worker."""

    def __init__(self):
        self.clip_grad_norm = torch.nn.utils.clip_grad_norm_
        self.clipped = 0
        self.maximum = 0.0

    def clip(self, parameters, max_norm, *args, **kwargs):
        norm = self.clip_grad_norm(parameters, max_norm, *args, **kwargs)
        value = float(norm)
        if not np.isfinite(value):
            raise ValueError("nonfinite gradient norm in fixed replay")
        self.clipped += int(value > max_norm)
        self.maximum = max(self.maximum, value)
        return norm


def _array(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().numpy().copy()


def _build_agent(
    n_states: int, gamma: float, config: BootstrappedDQNConfig, condition: TrainCondition, seed: int,
) -> tuple[BootstrappedDQNAgent, dict]:
    cfg = replace(config, loss_type=condition.loss_type, huber_delta=condition.huber_delta)
    agent = BootstrappedDQNAgent(n_states, 2, gamma, cfg, seed=seed, device="cpu")
    original_online, original_target = agent.online, agent.target
    one_hot = torch.eye(n_states)
    state_ids = torch.arange(n_states)
    with torch.no_grad():
        initial_dqn_online = original_online(state_ids)
        initial_dqn_target = original_target(state_ids)
        online_trainable = original_online.trainable(one_hot)
        target_trainable = original_target.trainable(one_hot)
        prior = cfg.prior_scale * original_online.prior(one_hot)
        target_prior = cfg.prior_scale * original_target.prior(one_hot)
        torch.testing.assert_close(target_prior, prior, atol=0, rtol=0)
        torch.testing.assert_close(initial_dqn_online, initial_dqn_target, atol=0, rtol=0)

    if condition.architecture == "table":
        agent.online = _TabularQNet(online_trainable, prior)
        agent.target = _TabularQNet(target_trainable, target_prior)
        agent.optimizer = torch.optim.Adam(agent.online.trainable.parameters(), lr=cfg.lr)

    with torch.no_grad():
        initial_online, initial_target = agent.online(state_ids), agent.target(state_ids)
        torch.testing.assert_close(initial_online, initial_dqn_online, atol=0, rtol=0)
        torch.testing.assert_close(initial_target, initial_dqn_target, atol=0, rtol=0)
    return agent, {
        "prior_q_samples": _array(prior),
        "initial_trainable_q_samples": _array(online_trainable),
        "initial_q_samples": _array(initial_online),
        "initial_target_q_samples": _array(initial_target),
    }


def _replay_buffer(dataset: FixedReplayDataset, schedule: FixedReplaySchedule) -> MaskedReplayBuffer:
    replay = MaskedReplayBuffer(dataset.size, schedule.masks.shape[1])
    for stored, source in zip(
        (replay.s, replay.a, replay.r, replay.s_next, replay.terminated, replay.masks),
        (*dataset.transitions, schedule.masks),
    ):
        stored[:] = source
    return replay


def _consume(digest, indices: np.ndarray, batch: tuple[torch.Tensor, ...]) -> None:
    """Hash each row index followed by the transition columns and actual head masks."""
    digest.update(np.ascontiguousarray(indices, dtype="<i8"))
    for tensor in batch:
        values = tensor.numpy()
        digest.update(np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<")))


def _replay_counts(dataset: FixedReplayDataset, schedule: FixedReplaySchedule, updates: int) -> dict:
    draws = schedule.minibatch_indices[:updates]
    hazard = dataset.hazard_mask[draws]
    catastrophe = dataset.catastrophe_mask[draws]
    return {
        "replay_draws": draws.size,
        "hazard_replay_draws": int(hazard.sum()),
        "catastrophe_replay_draws": int(catastrophe.sum()),
        "replay_head_draws": schedule.masks[draws.ravel()].sum(axis=0, dtype=np.int64),
        "hazard_head_draws": schedule.masks[draws[hazard]].sum(axis=0, dtype=np.int64),
        "catastrophe_head_draws": schedule.masks[draws[catastrophe]].sum(axis=0, dtype=np.int64),
    }


def verify_paired_training(first: TrainingResult, second: TrainingResult) -> None:
    """Reject different initial values, frozen priors, or consumed replay prefixes."""
    for field in (
        "prior_q_samples", "initial_trainable_q_samples", "initial_q_samples", "initial_target_q_samples",
    ):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field), err_msg=field)
    shared = first.checkpoints.keys() & second.checkpoints.keys()
    if not shared:
        raise ValueError("paired fits have no shared checkpoint")
    for update in sorted(shared):
        if first.checkpoints[update].prefix_sha256 != second.checkpoints[update].prefix_sha256:
            raise ValueError(f"paired fits consumed different replay prefixes at update {update}")


def train_replay_group(
    dataset: FixedReplayDataset,
    schedule: FixedReplaySchedule,
    config: BootstrappedDQNConfig,
    *,
    gamma: float,
    model_seed: int,
    conditions: list[TrainCondition],
) -> TrainingGroup:
    """Run independently initialized variants on the same frozen replay prefixes."""
    if not conditions or len({condition.condition_id for condition in conditions}) != len(conditions):
        raise ValueError("conditions must be nonempty and have distinct IDs")
    longest = schedule.minibatch_indices.shape[0]
    for condition in conditions:
        checkpoints = condition.checkpoint_updates
        if condition.architecture not in {"dqn", "table"} or condition.loss_type not in {"huber", "mse"}:
            raise ValueError(f"unsupported architecture or loss: {condition}")
        if (
            not checkpoints or tuple(sorted(set(checkpoints))) != checkpoints
            or not 0 < checkpoints[0] <= checkpoints[-1] <= longest
            or not 0 <= condition.tail_updates <= checkpoints[-1]
        ):
            raise ValueError(f"invalid replay checkpoints: {condition}")
    if schedule.masks.shape != (dataset.size, config.n_heads) or schedule.minibatch_indices.shape[1] != config.batch_size:
        raise ValueError("replay dimensions differ from learner configuration")

    started = perf_counter()
    device = torch.device("cpu")
    n_states = dataset.corridor_length + 1
    state_ids = torch.arange(n_states)
    start_id = torch.zeros(1, dtype=torch.long)
    replay = _replay_buffer(dataset, schedule)
    checkpoint_counts = {
        update: _replay_counts(dataset, schedule, update)
        for update in {update for condition in conditions for update in condition.checkpoint_updates}
    }
    results = {}
    for condition in conditions:
        agent, initial = _build_agent(n_states, gamma, config, condition, model_seed)
        checkpoints = {}
        digest = hashlib.sha256(b"orchid replay indices, transitions and head masks v1\n")
        clips = _OptimizerClip()
        tracked_residuals = linear_residuals = 0
        last = condition.checkpoint_updates[-1]
        tail_start = last + 1 - condition.tail_updates
        start_gap_updates = np.arange(tail_start, last + 1, dtype=np.int64)
        start_gaps = np.empty(start_gap_updates.size, dtype=np.float32)
        with patch.object(torch.nn.utils, "clip_grad_norm_", new=clips.clip):
            for update, indices in enumerate(schedule.minibatch_indices[:last], start=1):
                batch = replay.batch(indices, device)
                _consume(digest, indices, batch)
                result = agent.update_batch(batch, track_state_action=(dataset.corridor_length - 1, 1))
                if result.tracked_residuals is not None:
                    tracked_residuals += result.tracked_residuals
                    linear_residuals += result.linear_residuals
                if update >= tail_start:
                    with torch.no_grad():
                        means = agent.online(start_id)[:, 0].mean(dim=0)
                        start_gaps[update - tail_start] = float(means[1] - means[0])
                if update in condition.checkpoint_updates:
                    with torch.no_grad():
                        checkpoints[update] = TrainingSnapshot(
                            _array(agent.online(state_ids)), _array(agent.target(state_ids)), digest.hexdigest(),
                            tracked_residuals if condition.loss_type == "huber" else None,
                            linear_residuals if condition.loss_type == "huber" else None,
                            clips.clipped, clips.maximum, checkpoint_counts[update],
                        )
        for net in (agent.online, agent.target):
            with torch.no_grad():
                prior = net.prior if condition.architecture == "table" else config.prior_scale * net.prior(torch.eye(n_states))
            np.testing.assert_array_equal(_array(prior), initial["prior_q_samples"])
        training = TrainingResult(
            **initial, checkpoints=checkpoints, start_gap_updates=start_gap_updates, start_gaps=start_gaps,
        )
        for other in results.values():
            verify_paired_training(other, training)
        results[condition.condition_id] = training
    return TrainingGroup(results, perf_counter() - started)
