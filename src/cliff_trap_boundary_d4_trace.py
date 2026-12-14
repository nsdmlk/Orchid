"""Read-only training observations for the paired Cliff-Trap penalty experiment."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.cliff_trap_boundary_b_train import TrainCondition, _build_agent, _consume, _replay_buffer
from src.cliff_trap_boundary_c_inputs import BASE_CONFIG, ENVIRONMENT, CReplay
from src.fixed_replay import _sha256


COSTS = (10, 40)
FULL_CONSUMPTION_HEADER = b"orchid replay indices, transitions and head masks v1\n"
INDEPENDENT_CONSUMPTION_HEADER = b"orchid replay indices, transitions and head masks excluding rewards v1\n"
COMPONENTS = (
    "active_derivative", "active_weighted_derivative", "raw_gradient", "post_clip_gradient",
    "online_parameters", "adam", "target_parameters", "frozen_parameters",
    "online_prediction", "target_prediction",
)
EVENT_DTYPE = np.dtype([
    ("step", "<i4"), ("head", "<i2"), ("batch_position", "<i2"),
    ("row_id", "<i8"), ("dataset_index", "<i8"),
    ("q10", "<f4"), ("q40", "<f4"), ("target10", "<f4"), ("target40", "<f4"),
    ("derivative10", "<f4"), ("derivative40", "<f4"), ("sign10", "i1"), ("sign40", "i1"),
    ("weighted10", "<f4"), ("weighted40", "<f4"),
])


class NonfiniteTrace(ValueError):
    """The strict comparison cannot accept a nonfinite state."""


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().numpy()


def _finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        coordinate = tuple(map(int, np.argwhere(~np.isfinite(values))[0]))
        raise NonfiniteTrace(f"{name} contains a nonfinite value at {coordinate}")


def _same_bytes(first: np.ndarray, second: np.ndarray) -> bool:
    return (first.dtype == second.dtype and first.shape == second.shape
            and first.tobytes(order="C") == second.tobytes(order="C"))


@dataclass
class Comparison:
    bitwise: bool = True
    numerical: bool = True
    max_abs: float = 0.0
    signed_zeros: int = 0
    first: dict | None = None


def compare_named(left: dict, right: dict, *, locate: bool = True) -> Comparison:
    """Compare ordered names, dtype, shape and representation without rounding."""
    if tuple(left) != tuple(right):
        raise ValueError("comparison states have different tensor names or order")
    comparison = Comparison()
    for name, first in left.items():
        second = right[name]
        if first.dtype != second.dtype or first.shape != second.shape:
            raise ValueError(f"comparison states have different shape or dtype for {name}")
        _finite(f"{name} at C=10", first)
        if _same_bytes(first, second):
            continue
        _finite(f"{name} at C=40", second)
        comparison.bitwise = False
        different = first != second
        if np.any(different):
            comparison.numerical = False
            comparison.max_abs = max(comparison.max_abs, float(
                np.abs(first.astype(np.float64) - second.astype(np.float64)).max(initial=0.0),
            ))
        signed_zeros = ((first == 0) & (second == 0) & (np.signbit(first) != np.signbit(second)))
        comparison.signed_zeros += int(np.count_nonzero(signed_zeros))
        if locate and comparison.first is None:
            coordinate = tuple(map(int, np.argwhere(different | signed_zeros)[0]))
            comparison.first = {
                "tensor": name, "coordinate": list(coordinate),
                "shape": list(first.shape), "dtype": first.dtype.str,
                "value10": first[coordinate].item(), "value40": second[coordinate].item(),
                "signed_zero": bool(signed_zeros[coordinate]),
            }
    return comparison


@dataclass
class UpdateObservation:
    q: np.ndarray | None = None
    target: np.ndarray | None = None
    derivative: np.ndarray | None = None
    weighted_derivative: np.ndarray | None = None
    raw_gradient: dict | None = None
    post_clip_gradient: dict | None = None
    gradient_norm: float | None = None
    clip_coefficient: float | None = None
    loss: float | None = None


class UpdateProbe:
    """Observe the exact original update in a process-local, sequential scope."""

    def __init__(self) -> None:
        self._huber = F.huber_loss
        self._clip = torch.nn.utils.clip_grad_norm_
        self._observed = None
        self._parameters = None

    @contextmanager
    def installed(self):
        with (patch.object(F, "huber_loss", new=self.huber_loss),
              patch.object(torch.nn.utils, "clip_grad_norm_", new=self.clip)):
            yield self

    def run(self, agent, batch: tuple[torch.Tensor, ...]) -> UpdateObservation:
        if self._observed is not None:
            raise ValueError("the training observer cannot observe concurrent updates")
        observation = UpdateObservation()
        self._observed = observation
        self._parameters = dict(agent.online.trainable.named_parameters())
        try:
            result = agent.update_batch(batch, track_state_action=(agent.n_states - 2, 1))
            observation.loss = result.loss
            if any(value is None for value in vars(observation).values()):
                raise ValueError("an original-update observation hook was missed")
            if not math.isfinite(observation.loss):
                raise NonfiniteTrace("training loss is nonfinite")
            mask = _numpy(batch[-1])
            _finite("weighted loss derivative", observation.weighted_derivative)
            normalization = _numpy((batch[-1].sum() + 1e-8).reciprocal())
            expected = observation.derivative * (mask * normalization)
            if not np.array_equal(observation.weighted_derivative, expected):
                raise ValueError("actual prediction gradient differs from the globally normalized masked derivative")
            return observation
        finally:
            self._observed = self._parameters = None

    def huber_loss(self, q, target, *, reduction, delta):
        observed = self._observed
        if observed is None or observed.q is not None or reduction != "none":
            raise ValueError("unexpected Huber call during the observed update")
        loss = self._huber(q, target, reduction=reduction, delta=delta)
        observed.q, observed.target = _numpy(q), _numpy(target)
        _finite("selected q", observed.q)
        _finite("TD target", observed.target)
        with torch.no_grad():
            # The unit upstream gradient isolates the Torch Huber kernel's entrywise derivative.
            derivative = torch.ops.aten.huber_loss_backward(torch.ones_like(q), q, target, 0, delta)
            if not torch.equal(derivative, torch.clamp(q - target, -delta, delta)):
                raise ValueError("observed Huber kernel derivative differs from the residual clamp")
            observed.derivative = _numpy(derivative)

        def save_weighted(gradient):
            observed.weighted_derivative = _numpy(gradient).copy()

        q.register_hook(save_weighted)
        return loss

    def clip(self, parameters, max_norm, *args, **kwargs):
        original = tuple(parameters)
        observed = self._observed
        if (observed is None or observed.raw_gradient is not None
                or tuple(map(id, original)) != tuple(map(id, self._parameters.values()))):
            raise ValueError("unexpected parameters or order in original global clip")
        gradients = {name: _numpy(param.grad) for name, param in self._parameters.items()}
        for name, gradient in gradients.items():
            _finite(f"raw gradient {name}", gradient)
        observed.raw_gradient = {name: value.copy() for name, value in gradients.items()}
        norm = self._clip(original, max_norm, *args, **kwargs)
        observed.gradient_norm = float(norm)
        if not math.isfinite(observed.gradient_norm):
            raise NonfiniteTrace("global gradient norm is nonfinite")
        observed.clip_coefficient = float(torch.clamp(max_norm / (norm + 1e-6), max=1.0))
        observed.post_clip_gradient = {name: value.copy() for name, value in gradients.items()}
        return norm


def _adam(agent, expected_step: int) -> dict:
    fields = {}
    for name, parameter in agent.online.trainable.named_parameters():
        state = agent.optimizer.state.get(parameter, {})
        if expected_step and (not {"step", "exp_avg", "exp_avg_sq"} <= state.keys()
                              or state["step"].item() != expected_step):
            raise ValueError(f"expected Adam step {expected_step} for {name}")
        for key, value in sorted(state.items()):
            fields[f"{name}.{key}"] = _numpy(value) if isinstance(value, torch.Tensor) else np.asarray(value)
    return fields


def _parameters(module) -> dict:
    return {name: _numpy(parameter) for name, parameter in module.named_parameters()}


def _frozen(agent) -> dict:
    return {f"{label}.{name}": value for label, model in (("online", agent.online), ("target", agent.target))
            for name, value in _parameters(model.prior).items()}


def _check_optimizer_isolation(agents) -> None:
    pointers = [value.data_ptr() for agent in agents for state in agent.optimizer.state.values()
                for value in state.values() if isinstance(value, torch.Tensor)]
    if len(pointers) != len(set(pointers)):
        raise ValueError("paired Adam tensor storage aliases")
    for agent in agents:
        if any(parameter.grad is not None for module in (agent.online.prior, agent.target)
               for parameter in module.parameters()):
            raise ValueError("a target or prior received an optimizer gradient")


def _optimizer_settings(agent) -> str:
    return json.dumps([{name: value for name, value in group.items() if name != "params"}
                       for group in agent.optimizer.param_groups], sort_keys=True)


def _check_initial_state(agents, initial: tuple[dict, dict]) -> tuple[str, dict]:
    pointers = []
    for agent in agents:
        pointers.extend(p.data_ptr() for model in (agent.online, agent.target) for p in model.parameters())
        trainable = tuple(agent.online.trainable.parameters())
        optimizer = tuple(p for group in agent.optimizer.param_groups for p in group["params"])
        if tuple(map(id, trainable)) != tuple(map(id, optimizer)) or agent.optimizer.state:
            raise ValueError("the two optimizers must start empty and own their online parameters")
    if len(pointers) != len(set(pointers)) or agents[0].optimizer is agents[1].optimizer:
        raise ValueError("paired agent state aliases")
    parameters = [{f"{mode}.{name}": value
                   for mode, model in (("online", agent.online), ("target", agent.target))
                   for name, value in _parameters(model).items()} for agent in agents]
    for left, right in (initial, parameters):
        if not compare_named(left, right).bitwise:
            raise ValueError("initial state differs at the two costs")
    return _sha256(*parameters[0].values()), {k: value.copy() for k, value in _frozen(agents[0]).items()}


def _check_sources(first: CReplay, second: CReplay) -> None:
    ds, twin = first.dataset, second.dataset
    pairs = (
        (first.row_ids, second.row_ids), (first.schedule.masks, second.schedule.masks),
        (first.schedule.minibatch_indices, second.schedule.minibatch_indices),
        (ds.states, twin.states), (ds.actions, twin.actions), (ds.next_states, twin.next_states),
        (ds.terminated, twin.terminated),
    )
    event = ds.catastrophe_mask
    if (ds.corridor_length != twin.corridor_length or not all(_same_bytes(a, b) for a, b in pairs)
            or ds.rewards.dtype != twin.rewards.dtype or np.any(event & ~ds.hazard_mask)
            or not _same_bytes(ds.rewards[~event], twin.rewards[~event])
            or np.any(ds.rewards[event] != -COSTS[0]) or np.any(twin.rewards[event] != -COSTS[1])):
        raise ValueError("paired datasets differ outside the designated catastrophe reward substitution")


def _rng_states(agents, replays) -> tuple:
    return (bytes(torch.get_rng_state().numpy()), *(json.dumps(owner.rng.bit_generator.state, sort_keys=True)
             for owner in (*agents, *(agent.buffer for agent in agents), *replays)))


def _components(agent, observation, active, prediction, step, frozen_initial) -> tuple[dict, ...]:
    frozen = _frozen(agent)
    if not all(_same_bytes(value, frozen_initial[name]) for name, value in frozen.items()):
        raise ValueError("a prior changed during training")
    return (
        {"head_batch": observation.derivative[active]},
        {"head_batch": observation.weighted_derivative[active]},
        observation.raw_gradient, observation.post_clip_gradient,
        _parameters(agent.online.trainable), _adam(agent, step), _parameters(agent.target.trainable),
        frozen, {"head_state_action": prediction[0]}, {"head_state_action": prediction[1]},
    )


def _event_rows(step, active_event, indices, row_ids, observations) -> np.ndarray:
    heads, positions = np.nonzero(active_event)
    events = np.empty(len(heads), dtype=EVENT_DTYPE)
    events["step"], events["head"], events["batch_position"] = step, heads, positions
    events["dataset_index"], events["row_id"] = indices[positions], row_ids[indices[positions]]
    for cost, observation in zip(COSTS, observations, strict=True):
        for name, values in (("q", observation.q), ("target", observation.target),
                             ("derivative", observation.derivative), ("weighted", observation.weighted_derivative)):
            events[f"{name}{cost}"] = values[active_event]
        if np.any(events[f"target{cost}"] != -cost):
            raise ValueError("masked-in catastrophe target is not the terminal reward")
        events[f"sign{cost}"] = np.sign(events[f"derivative{cost}"])
    return events


def _event_coordinate(event) -> dict:
    return {name: int(event[name]) for name in ("step", "head", "batch_position", "row_id", "dataset_index")}


def _head_exposure(events: np.ndarray, n_heads: int, cutoff: float) -> list[dict]:
    output = []
    for head in range(n_heads):
        retained = events[events["head"] == head]
        q = retained["q10"].astype(np.float64)
        margin = q + 10 - cutoff
        violated = retained[margin < 0]
        first = _event_coordinate(retained[0]) if retained.size else None
        output.append({
            "head": head, "active_entries": int(retained.size),
            "distinct_trained_event_rows": int(np.unique(retained["row_id"]).size),
            "first_active_step": first["step"] if first else None,
            "first_active_batch_position": first["batch_position"] if first else None,
            "first_active_row_id": first["row_id"] if first else None,
            "min_margin_c10": float(margin.min()) if retained.size else None,
            "sufficient_penalty_lower_bound": max(0.0, float((cutoff - q).max(initial=0.0))),
            "min_margin_c20_over_3": float((q + 20 / 3 - cutoff).min()) if retained.size else None,
            "positive_kink_entries": int(np.count_nonzero(margin == 0)),
            "first_saturation_violation": {**_event_coordinate(violated[0]), "margin": float(margin[margin < 0][0])}
            if violated.size else None,
        })
    return output


def train_pair(
    source10: CReplay, source40: CReplay, model_seed: int, cutoff: float, *,
    checkpoints=(750, 1000, 3000), trace_start=2501, config=BASE_CONFIG,
) -> tuple[dict, dict]:
    """Run both rewards in lockstep and retain compact strict comparison evidence."""
    _check_sources(source10, source40)
    if (cutoff not in (1, 64) or not checkpoints or tuple(sorted(set(checkpoints))) != checkpoints
            or not 0 < checkpoints[0] <= checkpoints[-1] <= len(source10.schedule.minibatch_indices)
            or not 0 < trace_start <= checkpoints[-1] or config.td_weight_beta != 0):
        raise ValueError("unexpected paired study configuration, cutoff, or trace window")
    sources = (source10, source40)
    n_states = source10.dataset.corridor_length + 1
    condition = TrainCondition("penalty-pair", "dqn", "huber", cutoff, checkpoints)
    agents, initial = zip(*(_build_agent(n_states, ENVIRONMENT["gamma"], config, condition, model_seed)
                            for _ in COSTS), strict=True)
    initial_param_digest, frozen = _check_initial_state(agents, initial)
    settings = _optimizer_settings(agents[0])
    if settings != _optimizer_settings(agents[1]):
        raise ValueError("paired Adam settings differ at initialization")
    replays = [_replay_buffer(s.dataset, s.schedule) for s in sources]
    state_ids = torch.arange(n_states, dtype=torch.long)
    rng_before = _rng_states(agents, replays)
    full = [hashlib.sha256(FULL_CONSUMPTION_HEADER) for _ in COSTS]
    independent = [hashlib.sha256(INDEPENDENT_CONSUMPTION_HEADER) for _ in COSTS]
    consumed = {str(cost): {} for cost in COSTS}
    consumed_independent = {str(cost): {} for cost in COSTS}
    first_mismatch, event_parts, snapshots, tail, completed = {}, [], [], [], []
    bitwise, numerical, differences, signed_zeros = [], [], [], []
    active_entries, active_events, catastrophe_rows = [], [], []
    quadratic, max_residual, norms, losses, clip_coefficients = [], [], [], [], []
    failure = None
    with UpdateProbe().installed() as probe:
        for step, indices in enumerate(source10.schedule.minibatch_indices[:checkpoints[-1]], start=1):
            batches, observations, predictions = [], [], []
            cost_in_progress = None
            try:
                for i, (cost, agent, replay) in enumerate(zip(COSTS, agents, replays, strict=True)):
                    cost_in_progress = cost
                    batch = replay.batch(indices, agent.device)
                    batches.append(batch)
                    _consume(full[i], indices, batch)
                    _consume(independent[i], indices, (*batch[:2], *batch[3:]))
                    observations.append(probe.run(agent, batch))
                    with torch.no_grad():
                        predictions.append(tuple(_numpy(model(state_ids)) for model in (agent.online, agent.target)))
                cost_in_progress = None
                if any(not _same_bytes(_numpy(left), _numpy(right))
                       for field, (left, right) in enumerate(zip(*batches, strict=True)) if field != 2):
                    raise ValueError("actual training batches differ beyond the reward column")
                if step == 1:
                    _check_optimizer_isolation(agents)
                active = batch[-1].numpy().astype(bool)
                catastrophe = batch[-2].numpy().astype(bool)
                active_event = active & catastrophe
                events = _event_rows(step, active_event, indices, source10.row_ids, observations)
                states = [_components(agent, observation, active, prediction, step, frozen) for agent, observation,
                          prediction in zip(agents, observations, predictions, strict=True)]
                checks = [compare_named(left, right, locate=(name not in first_mismatch))
                          for name, left, right in zip(COMPONENTS, *states, strict=True)]
                residuals = [np.abs(observation.q[active] - observation.target[active]) for observation in observations]
                for cost, residual in zip(COSTS, residuals, strict=True):
                    _finite(f"active residuals at C={cost}", residual)
            except NonfiniteTrace as exc:
                failure = {"step": step, "cost": cost_in_progress, "reason": str(exc)}
                break
            completed.append(step)
            if events.size:
                event_parts.append(events)
            active_entries.append(int(np.count_nonzero(active)))
            active_events.append(int(events.size))
            catastrophe_rows.append(int(np.count_nonzero(catastrophe)))
            quadratic.append([int(np.count_nonzero(residual <= cutoff)) for residual in residuals])
            max_residual.append([float(residual.max(initial=0.0)) for residual in residuals])
            norms.append([item.gradient_norm for item in observations])
            losses.append([item.loss for item in observations])
            clip_coefficients.append([item.clip_coefficient for item in observations])
            bitwise.append([comparison.bitwise for comparison in checks])
            numerical.append([comparison.numerical for comparison in checks])
            differences.append([comparison.max_abs for comparison in checks])
            signed_zeros.append([comparison.signed_zeros for comparison in checks])
            for name, result in zip(COMPONENTS, checks, strict=True):
                if result.first is not None:
                    coordinate = result.first["coordinate"]
                    if name in COMPONENTS[:2]:
                        head, position = np.argwhere(active)[coordinate[0]]
                        result.first["coordinate"] = [int(head), int(position)]
                        result.first["shape"] = list(active.shape)
                        result.first["row_id"] = int(source10.row_ids[indices[position]])
                    first_mismatch[name] = {"step": step, **result.first}
            if step >= trace_start:
                tail.append(np.array(predictions)[:, :, :, 0, :])
            if step in checkpoints:
                snapshots.append(np.array(predictions))
                for i, cost in enumerate(COSTS):
                    consumed[str(cost)][str(step)] = full[i].hexdigest()
                    consumed_independent[str(cost)][str(step)] = independent[i].hexdigest()
    rng_unchanged = rng_before == _rng_states(agents, replays)
    if not rng_unchanged:
        raise ValueError("fixed replay unexpectedly consumed RNG state")
    if any(_optimizer_settings(agent) != settings for agent in agents):
        raise ValueError("fixed-replay Adam settings changed during training")
    events = np.concatenate(event_parts) if event_parts else np.empty(0, dtype=EVENT_DTYPE)
    completed_checkpoints = [step for step in checkpoints if step in completed]
    snapshot_q = np.asarray(snapshots, dtype=np.float32).reshape(-1, 2, 2, config.n_heads, n_states, 2)
    tail_q = np.asarray(tail, dtype=np.float32).reshape(-1, 2, 2, config.n_heads, 2)
    coefficients = np.asarray(clip_coefficients, dtype=np.float32).reshape(-1, 2)
    arrays = {
        **initial[0], "costs": np.asarray(COSTS), "cutoff": np.asarray(cutoff),
        "checkpoint_updates": np.asarray(completed_checkpoints, dtype=np.int64),
        "online_q": snapshot_q[:, :, 0].swapaxes(0, 1), "target_q": snapshot_q[:, :, 1].swapaxes(0, 1),
        "trace_updates": np.asarray(completed[trace_start - 1:], dtype=np.int64),
        "online_start_q": tail_q[:, :, 0].swapaxes(0, 1), "target_start_q": tail_q[:, :, 1].swapaxes(0, 1),
        "step_updates": np.asarray(completed, dtype=np.int64), "comparison_components": np.asarray(COMPONENTS),
        "step_bitwise_equal": np.asarray(bitwise, dtype=np.bool_).reshape(-1, len(COMPONENTS)),
        "step_numerically_equal": np.asarray(numerical, dtype=np.bool_).reshape(-1, len(COMPONENTS)),
        "step_max_abs_diff": np.asarray(differences, dtype=np.float64).reshape(-1, len(COMPONENTS)),
        "step_signed_zero_differences": np.asarray(signed_zeros, dtype=np.int64).reshape(-1, len(COMPONENTS)),
        "step_active_entries": np.asarray(active_entries, dtype=np.int64),
        "step_active_catastrophes": np.asarray(active_events, dtype=np.int64),
        "step_catastrophe_rows": np.asarray(catastrophe_rows, dtype=np.int64),
        "step_in_quadratic": np.asarray(quadratic, dtype=np.int64).reshape(-1, 2),
        "step_max_active_residual": np.asarray(max_residual, dtype=np.float32).reshape(-1, 2),
        "step_gradient_norm": np.asarray(norms, dtype=np.float64).reshape(-1, 2),
        "step_gradient_clipped": coefficients < 1,
        "step_clip_coefficient": coefficients,
        "step_loss": np.asarray(losses, dtype=np.float64).reshape(-1, 2),
        "events": events,
    }
    return arrays, {
        "status": "partial_failure" if failure else "completed", "optimizer_steps": len(completed),
        "failure": failure, "first_mismatch": first_mismatch, "rng_unchanged": rng_unchanged,
        "optimizer_settings": json.loads(settings),
        "initial_parameter_sha256": initial_param_digest,
        "initial_sha256": {k: _sha256(value) for k, value in initial[0].items()},
        "observed_prefix_sha256": consumed, "observed_reward_independent_sha256": consumed_independent,
        "head_exposure": _head_exposure(events, config.n_heads, cutoff),
    }


def compare_archive(arrays: dict, archive: dict) -> dict:
    """Check exact C=10 archival reproduction without changing the paired criterion."""
    arrays["old_online_q"] = archive["q_samples"][-1].copy()
    arrays["old_target_q"] = archive["target_q_samples"][-1].copy()
    n_active = arrays["old_online_q"].shape[1]
    fields = {name: (arrays[name], archive[name]) for name in (
        "prior_q_samples", "initial_trainable_q_samples", "initial_q_samples", "initial_target_q_samples",
    )}
    fields.update({
        "updates": (arrays["checkpoint_updates"], archive["updates"]),
        "trace_updates": (arrays["trace_updates"], archive["trace_updates"]),
        "q_samples": (arrays["online_q"][0, :, :, :n_active], archive["q_samples"]),
        "target_q_samples": (arrays["target_q"][0, :, :, :n_active], archive["target_q_samples"]),
        "online_start_q": (arrays["online_start_q"][0], archive["online_start_q"]),
        "target_start_q": (arrays["target_start_q"][0], archive["target_start_q"]),
    })
    report = {}
    for name, (actual, archived) in fields.items():
        if actual.shape != archived.shape or actual.dtype != archived.dtype:
            report[name] = {"bitwise": False, "numerical": False, "actual_shape": list(actual.shape),
                            "archived_shape": list(archived.shape), "actual_dtype": actual.dtype.str,
                            "archived_dtype": archived.dtype.str}
        else:
            report[name] = vars(compare_named({name: actual}, {name: archived}))
    matched_checkpoints = [int(step) for k, step in enumerate(arrays["checkpoint_updates"])
                           if k < len(archive["updates"]) and step == archive["updates"][k]
                           and all(_same_bytes(array[k], previous[k]) for array, previous in (
                               fields["q_samples"], fields["target_q_samples"],
                           ))]
    return {"bitwise_equal": all(value["bitwise"] for value in report.values()),
            "matched_checkpoints": matched_checkpoints, "fields": report}
