"""Frozen fixed-replay inputs for the 04B Cliff-Trap study."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.run_cliff_trap_fixed_replay import ENVIRONMENT, OTHER_VISITS, UPDATES
from src.agents.bootstrapped_dqn import BootstrappedDQNConfig
from src.fixed_replay import (
    FixedReplayDataset,
    FixedReplaySchedule,
    _sha256,
    generate_cliff_trap_dataset,
    make_replay_schedule,
)


HAZARD_VISITS = 800
PRIMARY = (5.0, 5.5, 6.0, 6.5, 6.7, 7.0)
CONTROLLED = (6.0, 6.5, 6.7)
COUNTS = {1.0: (8, 16, 80, 90, 94, 95, 112), 20.0: (4, 6, 7, 8, 16),
          None: (4, 6, 7, 8, 16)}
NATURAL = {1.0: (.005, .008, .010, .020, .100, .120, .140),
           20.0: (.005, .008, .010, .020), None: (.005, .008, .010, .020)}
HISTORICAL = ("constructed_n800_k8", "natural_p0.005_n800_r4")
ORDERS = ("original", "reverse", "half", "perm1", "perm2")
EXPECTED_COUNTS = {"primary": 120, "controlled": 60, "event_count": 170,
                   "natural": 150, "order": 10}
STREAMS = {"development": 2026121204, "bootstrap": 2026121205,
           "constructed": 2026121206, "natural": 2026121207,
           "order": 2026121208, "smoke": 2026121209}
LONG_UPDATES = 12000
IDEAL_TIE_ATOL = 1e-10
BASE_CONFIG = BootstrappedDQNConfig()


@dataclass(frozen=True)
class ReplayInput:
    dataset: FixedReplayDataset
    schedule: FixedReplaySchedule


def input_plan(fixed_archive: Path, *, smoke: bool = False) -> list[dict]:
    archive = json.loads((fixed_archive / "manifest.json").read_text())
    historical = {row["dataset_id"]: row for row in archive["completed_datasets"]}
    jobs = []
    seed_names = ("data_seed", "replay_seed", "model_seed")

    def block_seeds(stream, size):
        children = np.random.SeedSequence(STREAMS[stream]).spawn(size)
        return [dict(zip(seed_names, map(int, child.generate_state(3)))) for child in children]

    def add(arm, block, design, cutoff, seeds, count=None, p=None, order=None, historical_row=None):
        loss_type = "mse" if cutoff is None else "huber"
        loss_id = "mse" if cutoff is None else f"h{cutoff:g}"
        dataset_id = (
            historical_row["dataset_id"] if historical_row else
            f"natural-b{block:02d}-p{p:g}" if p is not None else f"constructed-b{block:02d}-k{count}"
        )
        endpoint = LONG_UPDATES if arm in ("primary", "controlled") and block < 3 and cutoff == 6.5 else UPDATES
        checkpoints = (1000, UPDATES, LONG_UPDATES) if endpoint == LONG_UPDATES else (1000, UPDATES)
        if smoke:
            endpoint, checkpoints = 300, (100, 300)
        for architecture in ("dqn", "table"):
            job_id = f"{arm}__{dataset_id}__{design}__{loss_id}__{order or 'fixed'}__{architecture}"
            jobs.append({
                "job_id": job_id, "arm": arm, "block": block, "architecture": architecture,
                "mask_design": design, "loss_type": loss_type, "huber_delta": cutoff,
                "generating_p": p, "requested_count": count, "order": order, "dataset_id": dataset_id,
                "evaluation_probability": p, "checkpoints": list(checkpoints), "max_updates": endpoint,
                **seeds, "historical_row": historical_row,
            })

    if smoke:
        constructed, natural = block_seeds("smoke", 2)
        for arm, design in (("primary", "ordinary"), ("controlled", "controlled")):
            add(arm, 0, design, 6.5, constructed, count=16)
        add("natural", 0, "ordinary", None, natural, p=.02)
    else:
        # The two original-schedule historical DQNs are executed and verified first.
        order_seeds = block_seeds("order", len(HISTORICAL) * 2)
        for order in ORDERS:
            for block, dataset_id in enumerate(HISTORICAL):
                row = historical[dataset_id]
                permutation_seed = (order_seeds[block * 2 + int(order[-1]) - 1]["data_seed"]
                                    if order.startswith("perm") else None)
                add("order", block, "ordinary", None,
                    {**{name: row[name] for name in seed_names}, "permutation_seed": permutation_seed},
                    order=order, historical_row=row)
        for block, seeds in enumerate(block_seeds("constructed", 20)):
            for cutoff in PRIMARY:
                add("primary", block, "ordinary", cutoff, seeds, count=16)
            for cutoff in CONTROLLED:
                add("controlled", block, "controlled", cutoff, seeds, count=16)
            if block < 10:
                for cutoff, counts in COUNTS.items():
                    for count in counts:
                        add("event_count", block, "ordinary", cutoff, seeds, count=count)
        for block, seeds in enumerate(block_seeds("natural", 10)):
            for cutoff, probabilities in NATURAL.items():
                for probability in probabilities:
                    add("natural", block, "ordinary", cutoff, seeds, p=probability)
        for architecture in ("dqn", "table"):
            actual = {arm: sum(job["arm"] == arm and job["architecture"] == architecture for job in jobs)
                      for arm in EXPECTED_COUNTS}
            if actual != EXPECTED_COUNTS:
                raise ValueError(f"unexpected grid for {architecture}: {actual}")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate job IDs")
    return jobs


def generate_input(
    job: dict,
    datasets: dict[str, FixedReplayDataset] | None = None,
    schedules: dict[tuple[int, int, str], FixedReplaySchedule] | None = None,
) -> ReplayInput:
    """Generate the original row order, then modify hazard masks or whole batch order only."""
    datasets = {} if datasets is None else datasets
    schedules = {} if schedules is None else schedules
    row = job["historical_row"]
    dataset_id = job["dataset_id"]
    if dataset_id not in datasets:
        p = job["generating_p"] if row is None else row["true_probability"]
        count = job["requested_count"] if row is None else row["constructed_catastrophes"]
        datasets[dataset_id] = generate_cliff_trap_dataset(
            ENVIRONMENT if p is None else {**ENVIRONMENT, "catastrophe_prob": p},
            hazard_visits=HAZARD_VISITS, other_visits=OTHER_VISITS,
            data_seed=job["data_seed"], catastrophe_count=count,
        )
    dataset = datasets[dataset_id]
    updates = job["max_updates"]
    order = job["order"]
    key = (job["replay_seed"], updates)
    ordinary_key = (*key, "ordinary")
    if ordinary_key not in schedules:
        schedules[ordinary_key] = make_replay_schedule(
            dataset.size, replay_seed=job["replay_seed"], n_heads=BASE_CONFIG.n_heads,
            mask_prob=BASE_CONFIG.mask_prob, batch_size=BASE_CONFIG.batch_size, updates=updates,
        )
    ordinary = schedules[ordinary_key]
    if row is not None:
        if dataset.sha256 != row["dataset_sha256"] or ordinary.sha256 != row["schedule_sha256"]:
            raise ValueError(f"archived dataset/schedule hash mismatch for {dataset_id}")
        if order != "original":
            permutation = order_permutation(updates, order, job.get("permutation_seed"))
            return ReplayInput(dataset, FixedReplaySchedule(ordinary.masks, ordinary.minibatch_indices[permutation]))
    if job["mask_design"] == "controlled":
        controlled_key = (*key, "controlled")
        if controlled_key not in schedules:
            draws = np.random.default_rng(job["replay_seed"]).random(ordinary.masks.shape)
            np.testing.assert_array_equal(draws < BASE_CONFIG.mask_prob, ordinary.masks)
            masks = ordinary.masks.copy()
            hazard, catastrophe = dataset.hazard_mask, dataset.catastrophe_mask
            for rows, keep in ((np.flatnonzero(catastrophe), 8),
                               (np.flatnonzero(hazard & ~catastrophe), 392)):
                masks[rows] = 0
                selected = rows[np.argsort(draws[rows], axis=0, kind="stable")[:keep]]
                masks[selected, np.arange(BASE_CONFIG.n_heads)] = 1
            np.testing.assert_array_equal(masks[~hazard], ordinary.masks[~hazard])
            np.testing.assert_array_equal(masks[catastrophe].sum(axis=0), 8)
            np.testing.assert_array_equal(masks[hazard].sum(axis=0), 400)
            schedules[controlled_key] = FixedReplaySchedule(masks, ordinary.minibatch_indices)
        return ReplayInput(dataset, schedules[controlled_key])
    return ReplayInput(dataset, ordinary)


def order_permutation(updates: int, order: str, seed: int | None) -> np.ndarray:
    base = np.arange(updates)
    if order == "reverse":
        return base[::-1]
    if order == "half":
        return np.roll(base, -updates // 2)
    if order in ("perm1", "perm2") and seed is not None:
        return np.random.default_rng(seed).permutation(base)
    raise ValueError(f"unrecognized batch order {order!r}")


def describe_input(source: ReplayInput, checkpoints: list[int]) -> dict:
    dataset, schedule = source.dataset, source.schedule
    hazard, catastrophe = dataset.hazard_mask, dataset.catastrophe_mask
    head_support = [
        [schedule.masks[(dataset.states == s) & (dataset.actions == a)].sum(axis=0, dtype=int)
         for a in range(2)]
        for s in range(dataset.corridor_length)
    ]
    return {
        "event_count": int(catastrophe.sum()), "hazard_count": int(hazard.sum()),
        "coverage": dataset.coverage.tolist(), "head_support": np.asarray(head_support).tolist(),
        "head_hazard_count": schedule.masks[hazard].sum(axis=0, dtype=int).tolist(),
        "head_event_count": schedule.masks[catastrophe].sum(axis=0, dtype=int).tolist(),
        "dataset_sha256": dataset.sha256, "mask_sha256": _sha256(schedule.masks),
        "nonhazard_mask_sha256": _sha256(schedule.masks[~hazard]), "schedule_sha256": schedule.sha256,
        "batch_prefix_sha256": {
            str(n): _sha256(schedule.minibatch_indices[:n]) for n in checkpoints},
        "replay_prefix_sha256": {
            str(n): _sha256(schedule.masks, schedule.minibatch_indices[:n]) for n in checkpoints},
        "row_key_sha256": _sha256(dataset.states, dataset.actions),
    }


def assert_coupling(jobs: list[dict], datasets: dict[str, FixedReplayDataset]) -> dict:
    """Verify every intended equality and nesting in the frozen job records."""
    groups = {}
    for job in jobs:
        if job["arm"] == "order":
            continue
        groups.setdefault((job["arm"] == "natural", job["block"]), []).append(job)
    for (natural, _), group in groups.items():
        reference = group[0]
        prefixes = {}
        for job in group:
            for key in ("data_seed", "model_seed", "row_key_sha256",
                        "nonhazard_mask_sha256", "replay_seed"):
                if job[key] != reference[key]:
                    raise ValueError(f"broken {key} coupling for {job['job_id']}")
            for endpoint, digest in job["batch_prefix_sha256"].items():
                if digest != prefixes.setdefault(endpoint, digest):
                    raise ValueError(f"broken schedule prefix for {job['job_id']}")
        for design in {job["mask_design"] for job in group}:
            if len({job["mask_sha256"] for job in group if job["mask_design"] == design}) != 1:
                raise ValueError(f"broken {design} mask coupling")
        ordered = sorted({job["dataset_id"]: (job["generating_p"] if natural else job["requested_count"])
                          for job in group}.items(), key=lambda item: item[1])
        for (lower, _), (upper, _) in zip(ordered, ordered[1:]):
            if np.any(datasets[lower].catastrophe_mask & ~datasets[upper].catastrophe_mask):
                raise ValueError(f"event rows are not nested: {lower}, {upper}")
    data_streams = {
        study: {job[field] for job in jobs if study == (
            "order" if job["arm"] == "order" else "natural" if job["arm"] == "natural" else "constructed")
                for field in ("data_seed", "replay_seed", "model_seed")}
        for study in ("order", "natural", "constructed")
    }
    if sum(map(len, data_streams.values())) != len(set().union(*data_streams.values())):
        raise ValueError("seed streams overlap")
    for block in {job["block"] for job in jobs if job["arm"] == "order"}:
        orders = {job["order"]: job for job in jobs if job["arm"] == "order" and job["block"] == block}
        if set(orders) != set(ORDERS) or len({job["schedule_sha256"] for job in orders.values()}) != len(ORDERS):
            raise ValueError("permuted whole-batch schedules are incomplete or duplicate")
        for name, job in orders.items():
            if name != "original":
                permutation = order_permutation(job["max_updates"], name, job.get("permutation_seed"))
                np.testing.assert_array_equal(np.sort(permutation), np.arange(job["max_updates"]))
    return {"constructed_blocks": sum(not natural for natural, _ in groups),
            "natural_blocks": sum(natural for natural, _ in groups),
            "nested_event_positions": True, "paired_batch_prefixes": True, "paired_nuisance_inputs": True,
            "distinct_seed_streams": True, "historical_whole_batch_permutations": True}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
