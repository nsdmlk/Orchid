"""Fit fixed 04D3 schedules and record predictions after completed updates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np
import torch
from torch.nn import functional as F

from scripts.run_cliff_trap_boundary_b import _worker_init, file_sha256, write_json, write_npz
from src.cliff_trap_boundary_b_train import (
    TrainCondition, _OptimizerClip, _array, _build_agent, _consume, _replay_buffer, _replay_counts,
)
from src.cliff_trap_boundary_c_inputs import BASE_CONFIG, ENVIRONMENT
from src.cliff_trap_boundary_d3_design import LABEL_SCORE_ATOL, labels, replay
from src.fixed_replay import _sha256


INITIAL = ("prior_q_samples", "initial_trainable_q_samples", "initial_q_samples", "initial_target_q_samples")
TRACE_NAMES = ("online_start_q", "target_start_q", "ema_start_q", "lag_start_q")
LAG_UPDATES = 19


def worker_init() -> None:
    _worker_init()


def _start_readouts(agent, state_ids, n_active):
    # Include the terminal input in the forward pass to preserve 04C arithmetic.
    with torch.no_grad():
        return tuple(_array(network(state_ids))[:, :n_active] for network in (agent.online, agent.target))


class StartTrace:
    """Track diagnostics independently of the parameters and gradients."""

    def __init__(self, initial: np.ndarray, trace_start: int, last: int, tau: float):
        self.next_step = 1
        self.trace_start = trace_start
        self.tau = np.float32(tau)
        self.old_weight = np.float32(1.0 - tau)
        self.ema = initial.copy()
        self.ring = np.empty((LAG_UPDATES + 1, *initial.shape), np.float32)
        self.ring[0] = initial
        self.values = {key: np.empty((last + 1 - trace_start, *initial.shape), np.float32)
                       for key in TRACE_NAMES}

    def record(self, step: int, online: np.ndarray, target: np.ndarray) -> None:
        if step != self.next_step:
            raise ValueError("trace must follow each completed optimizer step in order")
        self.next_step += 1
        self.ring[step % len(self.ring)] = online
        self.ema = self.old_weight * self.ema + self.tau * online
        if step >= self.trace_start:
            lag = self.ring[(step - LAG_UPDATES) % len(self.ring)]
            for key, value in zip(TRACE_NAMES, (online, target, self.ema, lag), strict=True):
                self.values[key][step - self.trace_start] = value


def label_scores(source, labels: np.ndarray, supported: np.ndarray, gamma: float) -> np.ndarray:
    """Evaluate each clipped score from actual retained rows, independently of the solver."""
    ds, masks = source.dataset, source.schedule.masks
    n_active = ds.corridor_length
    scores = np.full(labels.shape, np.nan, dtype=np.float64)
    continuation = gamma * (1.0 - ds.terminated.astype(np.float64))
    for head, has_support in enumerate(supported):
        if not has_support:
            continue
        future = np.append(labels[head].max(axis=-1), 0.0)
        actual_y = ds.rewards.astype(np.float64) + continuation * future[ds.next_states]
        for state, action in np.ndindex(n_active, 2):
            keep = (ds.states == state) & (ds.actions == action) & masks[:, head].astype(bool)
            if not keep.any():
                raise ValueError(f"missing retained rows for head {head}, state {state}, action {action}")
            scores[head, state, action] = np.clip(actual_y[keep] - labels[head, state, action], -1, 1).mean()
    if np.any(np.abs(scores[supported]) > LABEL_SCORE_ATOL):
        raise ValueError("independent direct-label score exceeds tolerance")
    return scores


def _direct_update(agent, batch: tuple[torch.Tensor, ...], labels: torch.Tensor) -> None:
    """Use fixed empirical labels with the original global masked Huber reduction."""
    state, action, _, _, _, masks = batch
    if labels.requires_grad or labels.grad_fn is not None:
        raise ValueError("direct labels must be detached")
    heads = agent.cfg.n_heads
    index = action.view(1, -1, 1).expand(heads, -1, 1)
    online = agent.online(state).gather(2, index).squeeze(-1)
    fixed = labels[:, state, action]
    error = F.huber_loss(online, fixed, reduction="none", delta=agent.cfg.huber_delta)
    loss = (error * masks).sum() / (masks.sum() + 1e-8)
    agent.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.online.trainable.parameters(), agent.cfg.grad_clip)
    agent.optimizer.step()
    tau = agent.cfg.target_tau
    with torch.no_grad():
        for target, online in zip(agent.target.trainable.parameters(), agent.online.trainable.parameters(), strict=True):
            target.data.mul_(1.0 - tau).add_(tau * online.data)


def _assert_gradient_ownership(agent) -> None:
    trainable = set(agent.online.trainable.parameters())
    owners = {p for group in agent.optimizer.param_groups for p in group["params"]}
    if owners != trainable or any(p.grad is None or not torch.isfinite(p.grad).all() for p in trainable):
        raise ValueError("optimizer gradients differ from online trainable parameters")
    if any(p.grad is not None for p in (*agent.online.prior.parameters(), *agent.target.parameters())):
        raise ValueError("frozen prior or target received gradients")


def _counts(source, steps: int) -> dict:
    ds, schedule = source.dataset, source.schedule
    unique = np.unique(schedule.minibatch_indices[:steps])
    replay_counts = _replay_counts(ds, schedule, steps)
    return {
        "head_unique_hazard_trained": schedule.masks[unique[ds.hazard_mask[unique]]].sum(axis=0, dtype=np.int64),
        "head_unique_event_trained": schedule.masks[unique[ds.catastrophe_mask[unique]]].sum(axis=0, dtype=np.int64),
        "head_hazard_replay_count": replay_counts["hazard_head_draws"],
        "head_event_replay_count": replay_counts["catastrophe_head_draws"],
        "head_replay_count": replay_counts["replay_head_draws"],
    }


def fit_arrays(source, job: dict, model_seed: int, labels: np.ndarray, supported: np.ndarray,
               *, trace: bool = True, verify_rng: bool = False) -> tuple[dict, dict]:
    """Run one fit. Standard repeats the original update verbatim."""
    checkpoints = tuple(job["checkpoints"])
    if not checkpoints:
        raise ValueError("fit needs at least one checkpoint")
    trace_start = job["trace_start"]
    last = checkpoints[-1]
    ds, schedule = source.dataset, source.schedule
    n_active = ds.corridor_length
    direct = job["arm"] == "D"
    if job["arm"] not in {"A", "D"} or job["variant"] not in {"huber1", "huber20"}:
        raise ValueError("unknown 04D3 arm or variant")
    if direct and job["variant"] != "huber1":
        raise ValueError("the direct comparison only uses Huber 1")
    if (tuple(sorted(set(checkpoints))) != checkpoints or checkpoints[0] < 1
            or last > schedule.minibatch_indices.shape[0]
            or (trace and not LAG_UPDATES <= trace_start <= last)):
        raise ValueError("invalid checkpoint or trace window")
    if (labels.shape != (BASE_CONFIG.n_heads, n_active, 2) or labels.dtype != np.float64
            or supported.shape != (BASE_CONFIG.n_heads,) or supported.dtype != np.bool_
            or not np.array_equal(np.isfinite(labels).all(axis=(1, 2)), supported)
            or not np.isnan(labels[~supported]).all()):
        raise ValueError("label shape, dtype or support is invalid")
    mask = schedule.masks
    head_support = np.asarray([[mask[(ds.states == s) & (ds.actions == a)].sum(axis=0, dtype=np.int64)
                                for a in range(2)] for s in range(n_active)])
    np.testing.assert_array_equal(supported, (head_support > 0).all(axis=(0, 1)))
    arrays = {"label_q": labels, "label_supported": supported, "head_pair_support": head_support,
              "head_hazard_count": mask[ds.hazard_mask].sum(axis=0, dtype=np.int64),
              "head_event_count": mask[ds.catastrophe_mask].sum(axis=0, dtype=np.int64)}
    gamma = ENVIRONMENT["gamma"]
    if direct:
        arrays["label_score_residual"] = label_scores(source, labels, supported, gamma)
        if not supported.all():
            return arrays, {"status": "unsupported", "optimizer_steps": 0, "observed_prefix_sha256": {}}

    cutoff = 1.0 if job["variant"] == "huber1" else 20.0
    condition = TrainCondition(job["job_id"], "dqn", "huber", cutoff, checkpoints)
    agent, initial = _build_agent(n_active + 1, gamma, BASE_CONFIG, condition, model_seed)
    initial_prior = tuple(p.detach().clone() for net in (agent.online, agent.target) for p in net.prior.parameters())
    fixed = torch.as_tensor(labels.copy(), dtype=torch.float32).detach() if direct else None
    rng_before = torch.get_rng_state() if verify_rng else None
    agent_rng_before = json.dumps(agent.rng.bit_generator.state) if verify_rng else None
    buffer_rng_before = json.dumps(agent.buffer.rng.bit_generator.state) if verify_rng else None
    replay = _replay_buffer(ds, schedule)
    state_ids = torch.arange(n_active + 1)
    logger = StartTrace(initial["initial_q_samples"][:, 0], trace_start, last, agent.cfg.target_tau) if trace else None
    observed, saves = {}, []
    digest = hashlib.sha256(b"orchid replay indices, transitions and head masks v1\n")
    clips = _OptimizerClip()
    tracked_residuals = linear_residuals = 0
    with patch.object(torch.nn.utils, "clip_grad_norm_", new=clips.clip):
        for step, indices in enumerate(schedule.minibatch_indices[:last], start=1):
            batch = replay.batch(indices, agent.device)
            _consume(digest, indices, batch)
            if direct:
                _direct_update(agent, batch, fixed)
            else:
                result = agent.update_batch(batch, track_state_action=(n_active - 1, 1))
                tracked_residuals += result.tracked_residuals
                linear_residuals += result.linear_residuals
            if trace or step in checkpoints:
                online, target = _start_readouts(agent, state_ids, n_active)
            if logger is not None:
                logger.record(step, online[:, 0], target[:, 0])
            if step in checkpoints:
                observed[str(step)] = digest.hexdigest()
                saves.append({
                    "q_samples": online, "target_q_samples": target,
                    "gradient_clipped_count": clips.clipped, "gradient_norm_max": clips.maximum,
                    "residual_total_count": -1 if direct else tracked_residuals,
                    "residual_linear_count": -1 if direct else linear_residuals,
                    **_counts(source, step),
                })
    _assert_gradient_ownership(agent)
    for current, before in zip((p for net in (agent.online, agent.target) for p in net.prior.parameters()),
                               initial_prior, strict=True):
        torch.testing.assert_close(current, before, atol=0, rtol=0)
    if verify_rng:
        torch.testing.assert_close(rng_before, torch.get_rng_state(), atol=0, rtol=0)
        if (agent_rng_before != json.dumps(agent.rng.bit_generator.state)
                or buffer_rng_before != json.dumps(agent.buffer.rng.bit_generator.state)):
            raise ValueError("fixed replay consumed an agent or replay RNG stream")
    arrays.update(initial)
    arrays.update({key: np.stack([point[key] for point in saves]) for key in saves[0]})
    arrays["updates"] = np.asarray(checkpoints, dtype=np.int64)
    if logger is not None:
        arrays.update(logger.values)
        arrays["trace_updates"] = np.arange(trace_start, last + 1, dtype=np.int64)
        np.testing.assert_array_equal(arrays["online_start_q"][-1], arrays["q_samples"][-1, :, 0])
        np.testing.assert_array_equal(arrays["target_start_q"][-1], arrays["target_q_samples"][-1, :, 0])
    return arrays, {"status": "completed", "optimizer_steps": last, "observed_prefix_sha256": observed,
                    "initial_sha256": {k: _sha256(arrays[k]) for k in INITIAL}}


def files(root: Path, job: dict) -> tuple[Path, Path]:
    path = root / "shards" / f"{job['job_id']}.npz"
    return path, path.with_suffix(".json")


def _identities(job: dict, dataset: dict, digest: str) -> dict:
    return {"job_id": job["job_id"], "dataset_id": job["dataset_id"], "arm": job["arm"],
            "variant": job["variant"], "protocol_sha256": digest, "dataset_sha256": dataset["dataset_sha256"],
            "schedule_sha256": dataset["replay_sha256"], "model_seed": dataset["model_seed"]}


def _matched_source(source, dataset: dict) -> None:
    from src.cliff_trap_boundary_c_inputs import describe

    if any(dataset[key] != value for key, value in describe(source).items()):
        raise ValueError(f"regenerated design inputs differ for {dataset['dataset_id']}")


def fit(root: Path, job: dict, dataset: dict, digest: str) -> dict:
    """Fit the frozen input and place the checksum marker only after the numeric shard."""
    path, sidecar = files(root, job)
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"shard already exists for {job['job_id']}")
    start = perf_counter()
    source = replay(dataset)
    _matched_source(source, dataset)
    ideal, supported = labels(source, job["variant"])
    arrays, metadata = fit_arrays(source, job, dataset["model_seed"], ideal, supported)
    if metadata["status"] == "completed":
        expected = {str(k): dataset["consumed_prefix_sha256"][str(k)] for k in job["checkpoints"]}
        if metadata["observed_prefix_sha256"] != expected or metadata["initial_sha256"] != dataset["initial_sha256"]:
            raise ValueError(f"original replay or initialization did not match {job['job_id']}")
    write_npz(path, **arrays)
    record = {**_identities(job, dataset, digest), **metadata, "result_sha256": file_sha256(path),
              "runtime_seconds": perf_counter() - start}
    write_json(sidecar, record)
    return record


def _validate_payload(arrays, job: dict, dataset: dict, meta: dict) -> None:
    label, support = arrays["label_q"], arrays["label_supported"]
    n_heads, n_active = BASE_CONFIG.n_heads, ENVIRONMENT["corridor_length"]
    if support.dtype != np.bool_ or support.shape != (n_heads,) or label.shape != (n_heads, n_active, 2):
        raise ValueError("invalid label dimensions or support")
    support_expected = (np.asarray(dataset["head_support"]) > 0).all(axis=(0, 1))
    np.testing.assert_array_equal(arrays["head_pair_support"], dataset["head_support"])
    np.testing.assert_array_equal(arrays["head_hazard_count"], dataset["head_hazard_count"])
    np.testing.assert_array_equal(arrays["head_event_count"], dataset["head_event_count"])
    np.testing.assert_array_equal(support, support_expected)
    np.testing.assert_array_equal(np.isfinite(label).all(axis=(1, 2)), support)
    if label.dtype != np.float64 or not np.isnan(label[~support]).all():
        raise ValueError("invalid label precision or unsupported entries")
    if job["arm"] == "D":
        scores = arrays["label_score_residual"]
        if (scores.shape != label.shape or not np.isfinite(scores[support]).all()
                or np.any(np.abs(scores[support]) > LABEL_SCORE_ATOL) or not np.isnan(scores[~support]).all()):
            raise ValueError("invalid independent direct-label score")
        if not support.all():
            if meta["status"] != "unsupported" or meta["optimizer_steps"] != 0 or "q_samples" in arrays:
                raise ValueError("unsupported D fit cannot contain trained predictions")
            return
    checkpoints = job["checkpoints"]
    last = checkpoints[-1]
    if meta["status"] != "completed" or meta["optimizer_steps"] != last:
        raise ValueError("incorrect fit status or optimizer step count")
    actual_init = {key: _sha256(arrays[key]) for key in INITIAL}
    expected = {str(k): dataset["consumed_prefix_sha256"][str(k)] for k in checkpoints}
    if (meta["initial_sha256"] != actual_init or actual_init != dataset["initial_sha256"]
            or meta["observed_prefix_sha256"] != expected):
        raise ValueError("fit consumed a different initialization or schedule")
    np.testing.assert_array_equal(arrays["updates"], checkpoints)
    np.testing.assert_array_equal(arrays["trace_updates"], np.arange(job["trace_start"], last + 1))
    predicted_shapes = {key: (len(checkpoints), n_heads, n_active, 2) for key in ("q_samples", "target_q_samples")}
    predicted_shapes.update({key: (last + 1 - job["trace_start"], n_heads, 2) for key in TRACE_NAMES})
    for key, shape in predicted_shapes.items():
        if arrays[key].shape != shape or arrays[key].dtype != np.float32 or not np.isfinite(arrays[key]).all():
            raise ValueError(f"invalid prediction array {key}")
    np.testing.assert_array_equal(arrays["online_start_q"][-1], arrays["q_samples"][-1, :, 0])
    np.testing.assert_array_equal(arrays["target_start_q"][-1], arrays["target_q_samples"][-1, :, 0])
    start = job["trace_start"]
    np.testing.assert_array_equal(arrays["lag_start_q"][LAG_UPDATES:], arrays["online_start_q"][:-LAG_UPDATES])
    ema, online = arrays["ema_start_q"], arrays["online_start_q"]
    weight, previous_weight = np.float32(BASE_CONFIG.target_tau), np.float32(1.0 - BASE_CONFIG.target_tau)
    np.testing.assert_array_equal(ema[1:], previous_weight * ema[:-1] + weight * online[1:])
    for saved, trace in (("q_samples", "online_start_q"), ("target_q_samples", "target_start_q")):
        for step, sample in zip(checkpoints, arrays[saved], strict=True):
            if step >= start:
                np.testing.assert_array_equal(arrays[trace][step - start], sample[:, 0])


def inspect(root: Path, job: dict, dataset: dict, digest: str) -> dict | None:
    """Validate a finished fit before reuse. Missing markers signal unfinished writes."""
    path, sidecar = files(root, job)
    if not sidecar.exists():
        return None
    try:
        meta = json.loads(sidecar.read_text())
        if (any(meta[k] != v for k, v in _identities(job, dataset, digest).items())
                or meta["result_sha256"] != file_sha256(path)
                or not np.isfinite(meta["runtime_seconds"]) or meta["runtime_seconds"] < 0):
            raise ValueError("completion marker disagrees with frozen identifiers or payload")
        with np.load(path, allow_pickle=False) as arrays:
            _validate_payload(arrays, job, dataset, meta)
    except (AssertionError, BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"invalid shard for {job['job_id']}: {error}") from error
    return meta


def historical_parity(archive: Path) -> dict:
    """Validate traced standard training against an undisrupted 04C short fit."""
    import platform

    worker_init()
    protocol_path = archive / "protocol.json"
    archive_digest = file_sha256(protocol_path)
    if (archive / "protocol.sha256").read_text().split() != [archive_digest, "protocol.json"]:
        raise ValueError("04C protocol checksum does not match")
    protocol = json.loads(protocol_path.read_text())
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}
    if versions != protocol["versions"]:
        raise ValueError(f"04C parity needs archived versions {protocol['versions']}; current {versions}")
    job_id = "b10-p0.020-n3200__huber1__dqn"
    archived = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
    record = next(d for d in protocol["datasets"] if d["dataset_id"] == archived["dataset_id"])
    source = replay(record)
    _matched_source(source, record)
    saved_path, saved_sidecar = files(archive, archived)
    saved = json.loads(saved_sidecar.read_text())
    if saved["protocol_sha256"] != archive_digest or saved["result_sha256"] != file_sha256(saved_path):
        raise ValueError(f"04C shard hash mismatch: {job_id}")
    ideal, supported = labels(source, archived["variant"])
    job = {**archived, "arm": "A", "trace_start": 2501}
    logger, meta = fit_arrays(source, job, record["model_seed"], ideal, supported, verify_rng=True)
    if meta["observed_prefix_sha256"] != saved["observed_prefix_sha256"] or meta["initial_sha256"] != saved["initial_sha256"]:
        raise ValueError("traced replay did not match archived consumption or initialization")
    keys = (*INITIAL, "updates", "q_samples", "target_q_samples", "head_unique_hazard_trained",
            "head_unique_event_trained", "head_hazard_replay_count", "head_event_replay_count",
            "head_replay_count", "head_pair_support", "head_hazard_count", "head_event_count",
            "residual_total_count", "residual_linear_count", "gradient_clipped_count", "gradient_norm_max")
    with np.load(saved_path, allow_pickle=False) as previous:
        for key in keys:
            expected = previous[key]
            if key in {"q_samples", "target_q_samples"}:
                expected = expected[:, :, :source.dataset.corridor_length]
            np.testing.assert_array_equal(expected, logger[key], err_msg=key)
    return {"job_id": job_id, "archive_result_sha256": saved["result_sha256"],
            "archive_protocol_sha256": archive_digest, "verified_arrays": list(keys),
            "matched_updates": archived["checkpoints"], "max_active_q_difference": 0.0,
            "logged_updates": len(logger["trace_updates"]), "rng_invariant": True, "versions": versions}
