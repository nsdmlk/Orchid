"""Nested fixed-replay design for Cliff-Trap 04C."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scripts.run_cliff_trap_fixed_replay import ENVIRONMENT
from src.agents.bootstrapped_dqn import BootstrappedDQNConfig
from src.fixed_replay import (
    FixedReplayDataset, FixedReplaySchedule, _sha256, generate_cliff_trap_dataset,
    make_replay_schedule,
)


BASE_CONFIG = BootstrappedDQNConfig()
VARIANTS = {"huber1": 1.0, "huber20": 20.0, "mse": None}
ARCHITECTURES = ("dqn", "table")
SIZES = (200, 800, 3200)
P_LOW, P_HIGH = .005, .020
STREAMS = {"production": 2026121401, "smoke": 2026121402, "theory": 2026121403, "bootstrap": 2026121404}
SEED_FIELDS = ("data_seed", "mask_seed", "model_seed", "row_order_seed", "replay_seed")
PRIMARY_CHECKPOINTS = (750, 1000, 3000)
EXTENDED_CHECKPOINTS = (*PRIMARY_CHECKPOINTS, 6000, 12000)


@dataclass(frozen=True)
class CReplay:
    dataset: FixedReplayDataset
    schedule: FixedReplaySchedule
    row_ids: np.ndarray


def plan(smoke: bool = False) -> tuple[list[dict], list[dict]]:
    datasets, jobs = [], []
    children = np.random.SeedSequence(STREAMS["smoke" if smoke else "production"]).spawn(1 if smoke else 20)
    for block, child in enumerate(children):
        shared, *size_streams = child.spawn(1 + len(SIZES))
        data, mask, model = map(int, shared.generate_state(3))
        for n, size_stream in zip(SIZES, size_streams, strict=True):
            row_seed, replay_seed = map(int, size_stream.generate_state(2))
            for p in ((P_HIGH, P_LOW) if block < 10 else (P_HIGH,)):
                long = block < (10 if p == P_HIGH else 5)
                dataset_id = f"b{block:02d}-p{p:.3f}-n{n}"
                datasets.append({
                    "dataset_id": dataset_id, "base_block": block, "p": p, "N": n,
                    "pair_id": f"cross-b{block:02d}-n{n}" if block < 10 else None,
                    "data_seed": data, "mask_seed": mask, "model_seed": model,
                    "row_order_seed": row_seed, "replay_seed": replay_seed,
                    "max_updates": (100 if smoke else (12000 if block < 10 else 3000)),
                })
                for variant in VARIANTS:
                    extended = long and variant != "mse"
                    checkpoints = EXTENDED_CHECKPOINTS if extended else PRIMARY_CHECKPOINTS
                    if smoke:
                        checkpoints = (15, 30, 60, 100) if extended else (15, 30, 60)
                    for arch in ARCHITECTURES:
                        jobs.append({
                            "job_id": f"{dataset_id}__{variant}__{arch}", "dataset_id": dataset_id,
                            "architecture": arch, "variant": variant, "checkpoints": list(checkpoints),
                        })
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate planned fits")
    if not smoke:
        for architecture in ARCHITECTURES:
            group = [job for job in jobs if job["architecture"] == architecture]
            counts = (len(datasets), len(group), sum(job["checkpoints"][-1] == 12000 for job in group),
                      sum(job["checkpoints"][-1] for job in group))
            if counts != (90, 270, 90, 1_620_000):
                raise ValueError(f"{architecture} design cardinality differs: {counts}")
    return datasets, jobs


@lru_cache(maxsize=4)
def _canonical_dataset(seed: int, p: float) -> FixedReplayDataset:
    largest = SIZES[-1]
    generated = generate_cliff_trap_dataset(
        {**ENVIRONMENT, "catastrophe_prob": p},
        hazard_visits=largest, other_visits=largest // 4, data_seed=seed,
    )
    _, order = np.random.SeedSequence(seed).spawn(2)
    inverse = np.argsort(np.random.default_rng(order).permutation(generated.size))
    return FixedReplayDataset(*(column[inverse] for column in generated.transitions), generated.corridor_length)


@lru_cache(maxsize=4)
def _canonical_masks(seed: int, rows: int) -> np.ndarray:
    return (np.random.default_rng(seed).random((rows, BASE_CONFIG.n_heads)) < BASE_CONFIG.mask_prob).astype(np.float32)


def replay(record: dict) -> CReplay:
    n = record["N"]
    parent = _canonical_dataset(record["data_seed"], record["p"])
    canonical = []
    for s in range(parent.corridor_length):
        for a in range(2):
            same = np.flatnonzero((parent.states == s) & (parent.actions == a))
            canonical.extend(same[:(n if (s, a) == (3, 1) else n // 4)])
    ids = np.asarray(canonical)[np.random.default_rng(record["row_order_seed"]).permutation(len(canonical))]
    sub = FixedReplayDataset(*(column[ids] for column in parent.transitions), parent.corridor_length)
    masks = _canonical_masks(record["mask_seed"], parent.size)[ids]
    schedule = make_replay_schedule(
        sub.size, replay_seed=record["replay_seed"], n_heads=BASE_CONFIG.n_heads,
        mask_prob=BASE_CONFIG.mask_prob, batch_size=BASE_CONFIG.batch_size, updates=record["max_updates"],
    )
    return CReplay(sub, FixedReplaySchedule(masks, schedule.minibatch_indices), ids)


def describe(source: CReplay) -> dict:
    ds, schedule = source.dataset, source.schedule
    h, c = ds.hazard_mask, ds.catastrophe_mask
    mask = schedule.masks
    support = [[mask[(ds.states == s) & (ds.actions == a)].sum(axis=0, dtype=int)
                for a in range(2)] for s in range(ds.corridor_length)]
    return {
        "dataset_sha256": ds.sha256, "mask_sha256": _sha256(mask),
        "row_order_sha256": _sha256(source.row_ids), "replay_sha256": schedule.sha256,
        "batch_indices_sha256": _sha256(schedule.minibatch_indices),
        "row_count": ds.size, "hazard_count": int(h.sum()), "event_count": int(c.sum()),
        "coverage": ds.coverage.tolist(), "head_support": np.asarray(support).tolist(),
        "head_hazard_count": mask[h].sum(axis=0, dtype=int).tolist(),
        "head_event_count": mask[c].sum(axis=0, dtype=int).tolist(),
    }


def verify_design(records: list[dict]) -> dict:
    """Verify per-pair prefix, cross-hazard, and support invariants on actual arrays."""
    by_block = {(r["base_block"], r["p"], r["N"]): r for r in records}
    if len(by_block) != len(records):
        raise ValueError("duplicate dataset key")
    cross_pairs, nested_sizes, equal, zero, unsupported = 0, 0, 0, 0, 0
    for (block, p, n), record in by_block.items():
        source = replay(record)
        ds = source.dataset
        np.testing.assert_array_equal(ds.coverage, [[n//4, n//4]] * 3 + [[n//4, n]])
        if ds.size * 4 != n * 11 or int(ds.hazard_mask.sum()) != n:
            raise ValueError("wrong dataset size or hazard share")
        zero += not ds.catastrophe_mask.any()
        unsupported += sum(not np.all(head) for head in np.moveaxis(np.asarray(describe(source)["head_support"]), -1, 0))
        if n != SIZES[-1]:
            parent = replay(by_block[block, p, SIZES[-1]])
            parent_index = {row: i for i, row in enumerate(parent.row_ids)}
            indices = [parent_index[row] for row in source.row_ids]
            for column, parent_column in zip(ds.transitions, parent.dataset.transitions, strict=True):
                np.testing.assert_array_equal(column, parent_column[indices])
            np.testing.assert_array_equal(source.schedule.masks, parent.schedule.masks[indices])
            nested_sizes += 1
        if p == P_LOW:
            other_record = by_block[block, P_HIGH, n]
            high = replay(other_record)
            if record["pair_id"] != other_record["pair_id"] or not record["pair_id"]:
                raise ValueError("cross-hazard comparison lacks a pair identifier")
            for name in SEED_FIELDS:
                if record[name] != other_record[name]:
                    raise ValueError(f"cross-hazard {name} differs")
            np.testing.assert_array_equal(source.row_ids, high.row_ids)
            np.testing.assert_array_equal(source.schedule.masks, high.schedule.masks)
            np.testing.assert_array_equal(source.schedule.minibatch_indices, high.schedule.minibatch_indices)
            for column in (0, 1):
                np.testing.assert_array_equal(ds.transitions[column], high.dataset.transitions[column])
            if np.any(ds.catastrophe_mask & ~high.dataset.catastrophe_mask):
                raise ValueError("hazard outcome nesting failed")
            unchanged = ds.catastrophe_mask == high.dataset.catastrophe_mask
            if np.any(~unchanged & ~ds.hazard_mask):
                raise ValueError("nonhazard outcomes changed in pair")
            for before, after in zip(ds.transitions[2:], high.dataset.transitions[2:], strict=True):
                np.testing.assert_array_equal(before[unchanged], after[unchanged])
                if not np.all(before[~unchanged] != after[~unchanged]):
                    raise ValueError("a changed hazard outcome lacks a consistent transition triple")
            cross_pairs += 1
            equal += ds.sha256 == high.dataset.sha256
    return {"nested_dataset_comparisons": nested_sizes, "cross_hazard_pairs": cross_pairs,
            "equal_realized_cross_hazard_pairs": int(equal), "zero_event_datasets": int(zero),
            "unsupported_heads": int(unsupported), "sizes": [550, 2200, 8800], "hazard_share": 4/11}
