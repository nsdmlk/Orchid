"""Rebuild the fixed 04B inputs and verify their archived constant controls."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from src.cliff_trap_boundary_b2_archive import (
    _check_endpoint,
    _read_npz,
    _verify_shard,
    read_csv,
    read_json,
    require_equal,
    require_keys,
    sha256,
    start_decision,
    unique_index,
)
from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay import _sha256
from src.fixed_replay_eval import cliff_trap_policy_values


ARCHIVE_B = "results/cliff_trap_boundary/04B_v1"
ARCHIVE_D4 = "results/cliff_trap_boundary/04D4_v1"
PROTOCOL_B_SHA256 = "96fb8ca3936adcebd01828d81e8ea894d821aa4b9d32e020a31072c8e360a961"
PROTOCOL_D4_SHA256 = "ec80eed91321955b5cf8fba5313106bee7080bdd44b45acbdc9c9109a8d796e1"
PRODUCER_B = "9e3e1a78384f08b372331e6ba40b8e29d7b14e7a"
FREEZE_D4 = "86a800de84a9f881e748fb22b66ae0ff6af9cfe1"
UPDATES = 3000
TRANSITIONS = ("states", "actions", "rewards", "next_states", "terminated")
COUNTS = (8, 16)
HAZARDS = 800
OTHER_PAIR_ROWS = 200
N_ROWS = 7 * OTHER_PAIR_ROWS + HAZARDS
N_HEADS = 10
CONTROLS = (("huber", 1.0), ("huber", 20.0), ("mse", None))

# Executed with the pinned producer on sys.path and its checkout as cwd.
# Only original replay input generation and integrity checks are called.
REBUILD = """
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from scripts.run_cliff_trap_boundary_b import check_protocol, _expected_consumption
from src.cliff_trap_boundary_b_inputs import describe_input, file_sha256, generate_input, input_plan

archive = Path(sys.argv[1])
assert file_sha256(archive / 'protocol.json') == sys.argv[2]
protocol = check_protocol(archive, verify_sources=True)
provenance = json.loads((archive / 'analysis_provenance.json').read_text())
source = provenance['source']
assert protocol['source_sha256'][source] == provenance['sha256_at_freeze']
assert file_sha256(Path(source)) == provenance['sha256_executed']
output = Path(sys.argv[3])
job_index = {job['job_id']: job for job in protocol['jobs']}
seeded = {job['job_id']: job for job in input_plan(Path(protocol['fixed_archive']))}
datasets, schedules = {}, {}
for job_ids in json.loads(sys.argv[4]):
    jobs = [job_index[key] for key in job_ids]
    reference = jobs[0]
    replay = generate_input(reference, datasets, schedules)
    fingerprint = describe_input(replay, reference['checkpoints'])
    fingerprint['consumed_prefix_sha256'] = _expected_consumption(replay, reference['checkpoints'])
    for job in jobs:
        for field, expected in [*seeded[job['job_id']].items(), *fingerprint.items()]:
            if job[field] != expected:
                raise ValueError(f"Original job {job['job_id']} differs at {field}")
    np.savez(output / (reference['dataset_id'] + '.npz'), masks=replay.schedule.masks,
             minibatch_indices=replay.schedule.minibatch_indices, **dict(zip(
                 ('states', 'actions', 'rewards', 'next_states', 'terminated'),
                 replay.dataset.transitions, strict=True)))
"""


@dataclass(frozen=True)
class ArchivedBlock:
    block: int
    k: int
    p: float
    event_mask: np.ndarray
    successes: np.ndarray
    supported: np.ndarray
    event_positions: np.ndarray
    hazard_counts: np.ndarray


def _matches(row: dict) -> bool:
    """Accept ordinary constructed event-count controls with no order intervention."""
    return (
        row["arm"] == "event_count" and row["mask_design"] == "ordinary"
        and row["order"] in (None, "") and int(row["block"]) in range(10)
        and int(row["requested_count"]) in COUNTS
    )


def canonical_event_rows(data_seed: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return outcome-stream positions, inverse-shuffled positions and row order."""
    if not 0 <= k <= HAZARDS:
        raise ValueError("forced event count is outside the hazard rows")
    outcome_seed, order_seed = np.random.SeedSequence(data_seed).spawn(2)
    hazard_rows = np.arange(N_ROWS - HAZARDS, N_ROWS, dtype=np.int64)
    events = np.random.default_rng(outcome_seed).permutation(hazard_rows)[:k]
    order = np.random.default_rng(order_seed).permutation(N_ROWS)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(N_ROWS)
    return events, inverse[events], order


def _protocol(root: Path, archive: str, expected: str) -> dict:
    directory = root / archive
    path = directory / "protocol.json"
    require_equal(sha256(path), expected, f"{archive} protocol content hash")
    require_equal((directory / "protocol.sha256").read_text().split()[0], expected, f"{archive} protocol receipt")
    return read_json(path)


def _extract_producer(root: Path, protocol: dict, producer: Path, temp: Path) -> None:
    paths = sorted({"scripts", "src", "pyproject.toml", "docs/cliff_trap.md", *protocol["archive_sha256"],
                    *(f"{ARCHIVE_B}/{name}" for name in (*protocol["fixed_artifact_sha256"],
                      "protocol.json", "protocol.sha256", "analysis_provenance.json"))})
    snapshot = temp / "producer.tar"
    subprocess.run(["git", "archive", f"--output={snapshot}", PRODUCER_B, "--", *paths], cwd=root, check=True)
    producer.mkdir()
    with tarfile.open(snapshot) as tar:
        tar.extractall(producer, filter="data")


def _regenerate(root: Path, pinned_root: Path | None, protocol: dict, groups: dict, temp: Path) -> Path:
    if pinned_root is None:
        pinned_root = temp / "producer"
        _extract_producer(root, protocol, pinned_root, temp)
    else:
        pin = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pinned_root, text=True).strip()
        require_equal(pin, PRODUCER_B, "supplied producer revision")
    location = temp / "rebuilt"
    location.mkdir()
    keys = [[job["job_id"] for job in jobs] for jobs in groups.values()]
    subprocess.run([sys.executable, "-I", "-B", "-c", REBUILD, ARCHIVE_B, PROTOCOL_B_SHA256,
                    str(location), json.dumps(keys)], cwd=pinned_root, check=True)
    return location


def _consumed_counts(arrays: dict, indices: np.ndarray) -> dict:
    visits = np.bincount(indices.ravel(), minlength=N_ROWS)
    hazard = 2 * arrays["states"] + arrays["actions"] == 7
    event = arrays["terminated"].astype(bool)
    masks = arrays["masks"].astype(np.int64)
    return {
        "head_hazard_replay_count": visits[hazard] @ masks[hazard],
        "head_event_replay_count": visits[event] @ masks[event],
        "head_replay_count": visits @ masks,
        "hazard_replay_count": visits[hazard].sum(),
        "event_replay_count": visits[event].sum(),
        "replay_count": visits.sum(),
    }


def _dataset(archive: Path, standard: dict, job: dict, arrays: dict) -> tuple[ArchivedBlock, dict]:
    dataset_id = job["dataset_id"]
    block, k = job["block"], job["requested_count"]
    outcomes, positions, order = canonical_event_rows(job["data_seed"], k)
    pair_keys = 2 * arrays["states"] + arrays["actions"]
    hazard = pair_keys == 7
    event = arrays["terminated"].astype(bool)
    masks = arrays["masks"]
    batches = arrays["minibatch_indices"]
    relative = f"inputs_04E/{dataset_id}.npz"
    expected_standard = {
        "path": relative, "dataset_sha256": job["dataset_sha256"], "schedule_sha256": job["schedule_sha256"],
        **{name: job[name] for name in ("data_seed", "replay_seed", "model_seed", "hazard_count", "event_count")},
    }
    for name, value in expected_standard.items():
        require_equal(standard[name], value, f"{dataset_id} standard {name}")
    require_equal(masks.shape, (N_ROWS, N_HEADS), f"{dataset_id} mask dimensions")
    require_equal(batches.shape, (UPDATES, 64), f"{dataset_id} batch dimensions")
    np.testing.assert_array_equal(pair_keys, np.repeat(np.arange(8), [200] * 7 + [800])[order])
    np.testing.assert_array_equal(np.sort(positions), np.flatnonzero(event))
    np.testing.assert_array_equal(arrays["rewards"][positions], np.float32(-10.0))
    np.testing.assert_array_equal(arrays["next_states"][positions], 4)
    np.testing.assert_array_equal(arrays["rewards"][hazard & ~event], np.float32(1.0))
    np.testing.assert_array_equal(arrays["next_states"][hazard & ~event], 0)
    event_mask = masks[positions].T.astype(bool)
    hazard_counts = masks[hazard].sum(axis=0, dtype=np.int64)
    event_counts = event_mask.sum(axis=1)
    support = np.stack([masks[pair_keys == i].sum(axis=0, dtype=np.int64) for i in range(8)]).reshape(4, 2, -1)
    np.testing.assert_array_equal(hazard_counts, job["head_hazard_count"])
    np.testing.assert_array_equal(event_counts, job["head_event_count"])
    np.testing.assert_array_equal(support, job["head_support"])
    replay_counts = _consumed_counts(arrays, batches)
    result = ArchivedBlock(block, k, k / HAZARDS, event_mask, hazard_counts - event_counts,
                           np.all(support > 0, axis=(0, 1)), positions, hazard_counts)
    cache = archive / relative
    if cache.is_file():
        require_equal(sha256(cache), standard["file_sha256"], f"{dataset_id} original cache container")
        original = _read_npz(cache)
        require_keys(original, arrays, f"{dataset_id} original cache entries")
        for key, expected in arrays.items():
            require_equal(_sha256(original[key]), _sha256(expected), f"{dataset_id} cache content {key}")
    return result, {
        "dataset_id": dataset_id, "block": block, "k": k, "evaluation_p": result.p,
        "standard_input": expected_standard, "archive_container_sha256": standard["file_sha256"],
        "transition_content_sha256": {name: _sha256(arrays[name]) for name in TRANSITIONS},
        "mask_content_sha256": _sha256(masks), "row_order_content_sha256": _sha256(order),
        "ordered_events_outcome_stream_positions": outcomes.tolist(),
        "ordered_events_shuffled_positions": positions.tolist(),
        "outcome_positions_content_sha256": _sha256(outcomes),
        "shuffled_event_positions_content_sha256": _sha256(positions),
        "event_mask_content_sha256": _sha256(event_mask),
        "row_key_content_sha256": job["row_key_sha256"],
        "batch_prefix_content_sha256": job["batch_prefix_sha256"],
        "replay_prefix_content_sha256": job["replay_prefix_sha256"],
        "consumed_prefix_sha256": job["consumed_prefix_sha256"],
        "head_event_count": event_counts.tolist(), "head_hazard_count": hazard_counts.tolist(),
        "head_support": support.tolist(), "head_event_count_content_sha256": _sha256(event_counts),
        "head_hazard_count_content_sha256": _sha256(hazard_counts),
        "head_support_content_sha256": _sha256(support),
        "head_event_replays_at_3000": replay_counts["head_event_replay_count"].tolist(),
        "head_hazard_replays_at_3000": replay_counts["head_hazard_replay_count"].tolist(),
    }


def _policy_scores(p: float) -> dict:
    """Score all policies once using each count cell's expected-return game."""
    game = make_cliff_trap(catastrophe_prob=p, loss_distribution="constant")
    values = {}
    max_error = 0.0
    for policy in product((0, 1), repeat=4):
        actions = np.array((*policy, 0))
        value = cliff_trap_policy_values(game, actions)
        transition = game.P[np.arange(4), actions[:4], :4]
        reward = game.R_mean[np.arange(4), actions[:4]]
        alternate = np.linalg.solve(np.eye(4) - game.gamma * transition, reward)
        error = float(np.max(np.abs(alternate - value[:4])))
        max_error = max(max_error, error)
        values[policy] = value
    v = np.maximum.reduce(list(values.values()))
    np.testing.assert_allclose(max_error, 0, atol=1e-12, rtol=0)
    q = game.R_mean + game.gamma * (game.P @ v)
    np.testing.assert_allclose(v, q.max(axis=1), atol=1e-12, rtol=0)
    return {
        "values": {policy: float(value[0]) for policy, value in values.items()},
        "one_action_regrets": np.maximum(0.0, v[0] - q[0]), "best_value": float(v[0]),
        "max_solver_difference": max_error,
    }


def _control_scores(job: dict, report: dict, raw: dict, game: dict) -> dict:
    row = {key: job[key] for key in ("job_id", "dataset_id", "architecture", "block", "loss_type", "huber_delta",
                                    "data_seed", "model_seed", "replay_seed")}
    k = job["requested_count"]
    row.update(k=k, evaluation_p=k / HAZARDS, updates=UPDATES,
               masked_gap=report["masked_gap"], masked_action=report["masked_action"],
               pooled_gap=report["pooled_gap"], pooled_action=report["pooled_action"],
               empirical_backup_residual_max=report["empirical_backup_residual_max"],
               empirical_score_residual_max=report["empirical_score_residual_max"],
               consumed_sha256_at_3000=job["consumed_prefix_sha256"][str(UPDATES)])
    for name, array in (("online", "q_samples"), ("target", "target_q_samples")):
        heads = raw[array][-1]
        require_equal(heads.dtype, np.dtype(np.float32), f"{job['job_id']} {name} dtype")
        policy = tuple(int(a) for a in heads.mean(axis=0)[:4].argmax(axis=1))
        decision = start_decision(heads, 0.0)
        require_equal(policy[0], decision["action"], f"{job['job_id']} {name} action")
        policy_value = game["values"][policy]
        error = decision["gap"] - report["masked_gap"]
        row.update({f"{name}_{key}": value for key, value in {
            "policy": "".join(map(str, policy)), "gap": decision["gap"], "action": decision["action"],
            "advance_votes": decision["advance_votes"], "minus_masked_gap": error,
            "absolute_gap_error": abs(error), "start_action_regret": float(game["one_action_regrets"][policy[0]]),
            "policy_start_value": policy_value, "whole_policy_loss": game["best_value"] - policy_value,
        }.items()})
    require_equal(row["online_gap"], report["fitted_gap"], f"{job['job_id']} saved acting gap")
    return row


def _summarize_controls(controls: list[dict]) -> list[dict]:
    result = []
    for arch, k, (loss, d) in product(("dqn", "table"), COUNTS, CONTROLS):
        rows = [r for r in controls if (r["architecture"], r["k"], r["loss_type"], r["huber_delta"])
                == (arch, k, loss, d)]
        require_equal(len(rows), 10, "archived controls per cell")
        row = {"architecture": arch, "k": k, "loss_type": loss, "huber_delta": d, "controls": len(rows)}
        for role in ("online", "target"):
            row.update({f"{role}_advances": sum(r[f"{role}_action"] for r in rows),
                        f"{role}_mean_absolute_gap_error": float(np.mean([r[f"{role}_absolute_gap_error"] for r in rows])),
                        f"{role}_mean_whole_policy_loss": float(np.mean([r[f"{role}_whole_policy_loss"] for r in rows]))})
        result.append(row)
    return result


def _check_nested(low: dict, high: dict, first: ArchivedBlock, second: ArchivedBlock) -> None:
    new = second.event_positions[first.k:]
    np.testing.assert_array_equal(first.event_positions, second.event_positions[:first.k])
    np.testing.assert_array_equal(first.event_mask, second.event_mask[:, :first.k])
    for field in ("states", "actions", "masks", "minibatch_indices"):
        np.testing.assert_array_equal(low[field], high[field], err_msg=f"nested block {first.block} {field}")
    for field in ("next_states", "rewards", "terminated"):
        np.testing.assert_array_equal(np.flatnonzero(low[field] != high[field]), np.sort(new),
                                      err_msg=f"nested block {first.block} {field}")


def audit_inputs(root: Path, pinned_root: Path | None = None) -> tuple[dict, dict]:
    """Return the 20 verified archived mask designs and keyed 04B control evidence."""
    archive = root / ARCHIVE_B
    protocol = _protocol(root, ARCHIVE_B, PROTOCOL_B_SHA256)
    all_jobs = unique_index(protocol["jobs"], lambda r: r["job_id"], "04B protocol jobs")
    all_runs = unique_index(read_csv(archive / "run_index.csv"), lambda r: r["job_id"], "04B run index")
    require_keys(all_runs, all_jobs, "04B run index and protocol")
    jobs = {key: job for key, job in all_jobs.items() if _matches(job)}
    require_keys(jobs, (key for key, row in all_runs.items() if _matches(row)), "selected jobs and run index")
    require_equal(Counter(job["architecture"] for job in jobs.values()), {"dqn": 60, "table": 60}, "control coverage")
    selected = unique_index(jobs.values(), lambda j: (j["block"], j["requested_count"], j["architecture"],
                                                       j["loss_type"], j["huber_delta"]), "04E control keys")
    require_keys(selected, ((b, k, a, loss, d) for b, k, a, (loss, d)
                            in product(range(10), COUNTS, ("dqn", "table"), CONTROLS)), "04E control design")
    groups = {(b, k): [selected[b, k, a, loss, d] for a, (loss, d) in product(("dqn", "table"), CONTROLS)]
              for b, k in product(range(10), COUNTS)}
    arrays = _read_npz(archive / "analysis/endpoint_predictions.npz")
    metrics = unique_index(read_csv(archive / "analysis/endpoints.csv"),
                           lambda r: (r["job_id"], int(r["updates"])), "published 04B endpoints")
    ids = unique_index(range(len(arrays["job_id"])), lambda i: (str(arrays["job_id"][i]), int(arrays["updates"][i])),
                       "04B endpoint arrays")
    initial, shard_hashes, blocks, datasets, controls = {}, {}, {}, [], []
    scoring = {k: _policy_scores(k / HAZARDS) for k in COUNTS}
    with TemporaryDirectory(prefix="orchid-04e-") as scratch:
        regenerated = _regenerate(root, pinned_root, protocol, groups, Path(scratch))
        for key, group in groups.items():
            b, k = key
            dataset_id = f"constructed-b{b:02d}-k{k}"
            replay = _read_npz(regenerated / f"{dataset_id}.npz")
            blocks[key], description = _dataset(archive, protocol["standard_inputs_04E"][dataset_id], group[0], replay)
            datasets.append(description)
            checkpoints = group[0]["checkpoints"]
            consumption = [_consumed_counts(replay, replay["minibatch_indices"][:n]) for n in checkpoints]
            for job in group:
                job_id = job["job_id"]
                require_equal(job["dataset_id"], dataset_id, "control dataset identity")
                require_equal(job["checkpoints"], checkpoints, "paired control checkpoints")
                endpoint_ids = [ids[job_id, n] for n in checkpoints]
                raw = _verify_shard(archive, job, all_runs[job_id], arrays, endpoint_ids, PROTOCOL_B_SHA256,
                                    initial, shard_hashes)
                for field in consumption[0]:
                    np.testing.assert_array_equal(raw[field], [c[field] for c in consumption], err_msg=f"{job_id} {field}")
                report = _check_endpoint(job, UPDATES, endpoint_ids[-1], arrays, metrics[job_id, UPDATES],
                                         protocol["analysis"]["ideal_tie_atol"])
                control = _control_scores(job, report, raw, scoring[k])
                control["shard_container_sha256"] = all_runs[job_id]["result_sha256"]
                control["shard_receipt_sha256"] = shard_hashes[str(archive / f"shards/{job_id}.json")]
                control["initial_q_content_sha256"] = all_runs[job_id]["initial_q_sha256"]
                control["initial_prior_content_sha256"] = all_runs[job_id]["initial_prior_sha256"]
                control["online_q_content_sha256"] = _sha256(raw["q_samples"][-1])
                control["target_q_content_sha256"] = _sha256(raw["target_q_samples"][-1])
                controls.append(control)
            if k == 16:
                lower = _read_npz(regenerated / f"constructed-b{b:02d}-k8.npz")
                _check_nested(lower, replay, blocks[b, 8], blocks[key])
    return blocks, {
        "provenance": {
            "protocol_sha256": PROTOCOL_B_SHA256, "producer_git_revision": PRODUCER_B,
            "protocol_recorded_base_revision": protocol["git_head"], "archive_versions": protocol["versions"],
            "source_sha256_at_freeze": protocol["source_sha256"],
            "analysis_amendment": read_json(archive / "analysis_provenance.json"),
            "pinned_archive_sha256": protocol["archive_sha256"], "run_index_sha256": sha256(archive / "run_index.csv"),
            "dataset_count": len(blocks), "protocol_standard_input_count": len(protocol["standard_inputs_04E"]),
            "controls_verified": len(controls), "controls_per_architecture": dict(Counter(c["architecture"] for c in controls)),
            "blocks_verified_nested": len(groups) // 2,
            "policy_linear_solve_max_difference": {str(k): scoring[k]["max_solver_difference"] for k in COUNTS},
        },
        "datasets": datasets, "controls": controls, "control_summary": _summarize_controls(controls),
    }


def audit_saturation(root: Path) -> dict:
    """Recompute 04D4's Huber-1 saturation bound from the active trace entries."""
    archive = root / ARCHIVE_D4
    protocol = _protocol(root, ARCHIVE_D4, PROTOCOL_D4_SHA256)
    plans = sorted((p for p in protocol["pairs"] if p["cutoff"] == 1), key=lambda p: p["base_block"])
    require_equal([p["base_block"] for p in plans], list(range(10)), "04D4 Huber 1 blocks")
    published = read_json(archive / "analysis/summary.json")
    receipts = published["inputs"]["pair_receipts_sha256"]
    rows = []
    for plan in plans:
        directory = archive / "pairs" / plan["pair_id"]
        receipt_path = directory / "receipt.json"
        receipt = read_json(receipt_path)
        expect = {"protocol_sha256": PROTOCOL_D4_SHA256, "freeze_commit": FREEZE_D4, "pair_id": plan["pair_id"],
                  "trace_sha256": sha256(directory / "trace.npz"), "metadata_sha256": sha256(directory / "metadata.json")}
        for name, value in expect.items():
            require_equal(receipt[name], value, f"04D4 {plan['pair_id']} {name}")
        require_equal(sha256(receipt_path), receipts[plan["pair_id"]], "published 04D4 receipt")
        meta = read_json(directory / "metadata.json")
        raw = _read_npz(directory / "trace.npz")
        events = raw["events"]
        require_equal(meta["status"], "completed", "04D4 pair status")
        np.testing.assert_array_equal(raw["step_updates"], np.arange(1, UPDATES + 1))
        np.testing.assert_array_equal(np.bincount(events["step"], minlength=UPDATES + 1)[1:], raw["step_active_catastrophes"])
        np.testing.assert_array_equal(raw["step_bitwise_equal"], True)
        np.testing.assert_array_equal(events["q10"], events["q40"])
        for cost in (10, 40):
            np.testing.assert_array_equal(events[f"target{cost}"], -cost)
            np.testing.assert_array_equal(events[f"derivative{cost}"], 1.0)
        q = events["q10"].astype(np.float64)
        if not q.size or not np.isfinite(q).all():
            raise ValueError("04D4 pair lacks finite active catastrophe exposures")
        margin_10 = q + 10 - 1
        for head in meta["head_exposure"]:
            selected = events["head"] == head["head"]
            values = margin_10[selected]
            require_equal(head["active_entries"], int(selected.sum()), "04D4 head active entries")
            require_equal(head["min_margin_c10"], float(values.min()) if values.size else None,
                          "04D4 head minimum margin")
        worst = int(np.argmin(margin_10))
        rows.append({"block": plan["base_block"], "pair_id": plan["pair_id"], "active_entries": len(events),
                     "min_margin_c10": float(margin_10[worst]), "min_margin_c20_over_3": float(q[worst] + 20 / 3 - 1),
                     "sufficient_severity": max(0.0, float(1 - q[worst])),
                     "minimum_coordinate": {key: int(events[worst][key]) for key in
                                            ("step", "head", "batch_position", "dataset_index", "row_id")},
                     "event_content_sha256": _sha256(events), "receipt_sha256": sha256(receipt_path), **expect})
    return {"probability": .005, "cutoff": 1, "pairs": len(rows), "active_entries": sum(r["active_entries"] for r in rows),
            "min_margin_c10": min(r["min_margin_c10"] for r in rows),
            "min_margin_c20_over_3": min(r["min_margin_c20_over_3"] for r in rows),
            "sufficient_severity": max(r["sufficient_severity"] for r in rows), "blocks": rows}
