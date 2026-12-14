"""Independently audit the saved 04D4 reward-pair traces without fitting."""

from __future__ import annotations

import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np

from src.cliff_trap_boundary_c_inputs import describe, replay
from src.fixed_replay import _sha256


STAGE = Path("results/cliff_trap_boundary/04D4_v1")
FREEZE = "86a800de84a9f881e748fb22b66ae0ff6af9cfe1"
RESULT = "bc10f81215905e83e41d01101256c5de3a7b97ec"
ARCHIVE = "b70b9da1338792179b0c50fa1878df5393774c85"
PROTOCOL_SHA = "ec80eed91321955b5cf8fba5313106bee7080bdd44b45acbdc9c9109a8d796e1"
GAMMA, HAZARD = .95, .005
COSTS = (10, 40)
CUTS = (1, 64)
STEPS, HEADS, BATCH = 3000, 10, 64
CHECKPOINTS = (750, 1000, 3000)
COMPONENTS = (
    "active_derivative", "active_weighted_derivative", "raw_gradient", "post_clip_gradient",
    "online_parameters", "adam", "target_parameters", "frozen_parameters",
    "online_prediction", "target_prediction",
)
INITIAL = ("prior_q_samples", "initial_trainable_q_samples", "initial_q_samples", "initial_target_q_samples")
EVENT_COORDINATES = ("step", "head", "batch_position", "row_id", "dataset_index")
EVENT_DTYPE = np.dtype([
    *zip(EVENT_COORDINATES, ("<i4", "<i2", "<i2", "<i8", "<i8"), strict=True),
    *((name + str(cost), "i1" if name == "sign" else "<f4")
      for name in ("q", "target", "derivative", "sign", "weighted") for cost in COSTS),
])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pinned(repo, revision, path):
    with subprocess.Popen(
        ["git", "show", f"{revision}:{path.as_posix()}"], cwd=repo, stdout=subprocess.PIPE,
    ) as process:
        digest = hashlib.file_digest(process.stdout, "sha256").hexdigest()
        require(process.wait() == 0, f"missing pinned file {path}")
    require(sha(repo / path) == digest, f"changed pinned file {path}")
    return digest


def rows(path, key):
    with path.open(encoding="utf-8", newline="") as handle:
        contents = list(csv.DictReader(handle))
    indexed = {key(row): row for row in contents}
    require(len(indexed) == len(contents), f"duplicate keys in {path.name}")
    return indexed


def bitwise(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def checked(array, shape, dtype, name):
    require(array.shape == shape and array.dtype == np.dtype(dtype), f"unexpected array shape or dtype for {name}")
    require(np.isfinite(array).all(), f"nonfinite array {name}")
    return array


def policy_values(cost):
    """Solve (I - gamma P) V = R for every deterministic stationary policy."""
    values = {}
    for policy in product((0, 1), repeat=4):
        transitions, rewards = np.zeros((4, 4)), np.zeros(4)
        for state, advance in enumerate(policy):
            if not advance:
                transitions[state, 0], rewards[state] = 1.0, .2
            elif state < 3:
                transitions[state, state + 1] = 1.0
            else:
                transitions[state, 0] = 1 - HAZARD
                rewards[state] = (1 - HAZARD) - HAZARD * cost
        values["".join(map(str, policy))] = np.linalg.solve(np.eye(4) - GAMMA * transitions, rewards)
    return values


def policy_analysis(root):
    switch_cost = ((1 - HAZARD) * (1 + GAMMA * 4 - 4 / GAMMA**3) / HAZARD - 4 / GAMMA**3)
    archive = rows(root / "oracle_policies.csv", lambda r: (float(r["cost"]), r["policy"]))
    require(len(archive) == 80, "incomplete policy oracle archive")
    recomputed = {}
    for cost in sorted({cost for cost, _ in archive}):
        values = policy_values(cost)
        for policy, vector in values.items():
            row = archive[cost, policy]
            for state, value in enumerate(vector):
                require(abs(value - float(row[f"linear_value_state{state}"])) <= 1e-12,
                        f"policy oracle disagreement at {cost}, {policy}, state {state}")
        recomputed[cost] = values
    near = [rows for cost, rows in sorted(recomputed.items()) if cost not in COSTS]
    require(len(near) == 3, "incomplete switch oracle cases")
    signs = [float(values["1111"][0] - values["0000"][0]) for values in near]
    require(signs[0] > 1e-10 and abs(signs[1]) <= 1e-10 and signs[2] < -1e-10, "oracle tie check")
    values10, values40 = (recomputed[cost] for cost in COSTS)
    optimal = {cost: np.max(list(recomputed[cost].values()), axis=0) for cost in COSTS}
    starts = {cost: np.array([.2 + GAMMA * vector[0], GAMMA * vector[1]]) for cost, vector in optimal.items()}
    require(tuple(int(value.argmax()) for value in starts.values()) == (1, 0), "optimal starts did not reverse")
    start_regrets = {cost: float(optimal[cost][0]) - q for cost, q in starts.items()}
    switch_weight = (switch_cost - 10) / 30
    mixtures = []
    for weight in (0.0, .25, switch_weight, .5, .75, 1.0):
        shared_cost = 10 + 30 * weight
        mixed = policy_values(shared_cost)
        max_affinity_error = max(
            float(np.max(np.abs(mixed[policy] - ((1 - weight) * values10[policy] + weight * values40[policy]))))
            for policy in mixed
        )
        require(max_affinity_error <= 1e-12, "shared-policy affinity disagreement")
        best = max(float(v[0]) for v in mixed.values())
        weighted_oracle = float((1 - weight) * optimal[10][0] + weight * optimal[40][0])
        first_action = (1 - weight) * start_regrets[10] + weight * start_regrets[40]
        mixtures.append({
            "high_cost_weight": weight, "effective_cost": shared_cost,
            "shared_optimal_policies_from_start": [p for p in mixed if abs(mixed[p][0] - best) <= 1e-10],
            "weighted_value_of_best_shared_policy": best, "game_informed_weighted_oracle": weighted_oracle,
            "minimum_shared_policy_loss": weighted_oracle - best,
            "minimum_first_action_regret_with_informed_continuation": float(first_action.min()),
            "minimum_conditional_start_error_if_accepting": min(weight, 1 - weight),
            "max_fixed_policy_affinity_error": max_affinity_error,
        })
    archive_clipped = rows(root / "population_ideal.csv", lambda r: (float(r["cost"]), r["cutoff"]))
    z = 4 / GAMMA**3
    success_at_tie = 1 + GAMMA * 4 - z
    clipped_tie = []
    for cost in COSTS:
        for cutoff in (1, 20, 64):
            score = (1 - HAZARD) * min(success_at_tie, cutoff) - HAZARD * min(cost + z, cutoff)
            row = archive_clipped[cost, str(cutoff)]
            require(abs(score - float(row["tie_score"])) <= 1e-12
                    and int(row["start_action"]) == (score > 0), "population clipped tie disagreement")
            clipped_tie.append({"cost": cost, "cutoff": cutoff, "score": score,
                                "success_clips": success_at_tie > cutoff,
                                "catastrophe_clips": cost + z > cutoff})
    output = {
        "clipped_population_checks": clipped_tie,
        "high_cost_population_huber_switch_cutoff": (1 - HAZARD) * success_at_tie / HAZARD,
        "true_switch_cost": switch_cost, "switch_weight": switch_weight,
        "safe_q_and_advance_q_by_cost": {str(c): v.tolist() for c, v in starts.items()},
        "linear_solve_start_values_near_switch": signs,
        "stationary_policies": {p: {"cost10": v.tolist(), "cost40": values40[p].tolist()}
                                for p, v in values10.items()},
        "weight_grid": mixtures,
    }
    return output, recomputed, optimal, start_regrets


def event_loss_error(loss, active, event_count):
    """Check the exact-real scalar contrast against a float32 forward-error bound."""
    expected = (30 * event_count) / (active + 1e-8)
    error = np.abs(loss[:, 1] - loss[:, 0] - expected)
    # At most M-1 nontrivial additions of nonnegative terms, at most four
    # more float32 roundings per term/reduced value, then the rounded sum
    # divided by the exactly represented integer M when M > 0.
    unit = np.finfo(np.float32).eps / 2
    rounds = active + 5
    bound = (unit * rounds / (1 - 2 * unit * rounds)) * loss.sum(axis=1)
    bound += abs((30 * event_count) / np.maximum(active, 1) - expected)
    bound += 8 * np.finfo(np.float32).tiny
    require(np.all(error <= bound), "Huber 1 scalar loss contrast exceeds float32 forward-error bound")
    worst = int(error.argmax())
    return {"maximum_deviation": float(error[worst]), "step_at_maximum": worst + 1,
            "bound_at_maximum": float(bound[worst]), "maximum_bound": float(bound.max())}


def check_events(source, arrays, cutoff):
    dataset, schedule = source.dataset, source.schedule
    draws = schedule.minibatch_indices
    active = schedule.masks[draws].transpose(0, 2, 1).astype(bool)
    terminal = dataset.terminated[draws].astype(bool)
    require(np.array_equal(dataset.terminated.astype(bool), dataset.catastrophe_mask), "unexpected terminal rows")
    event_mask = active & terminal[:, None, :]
    step, head, pos = np.nonzero(event_mask)
    index = draws[step, pos]
    events = arrays["events"]
    checked(events["q10"], (len(step),), "float32", "event predictions")
    require(events.dtype == EVENT_DTYPE, "unexpected event dtype")
    for field, expected in zip(EVENT_COORDINATES, (step + 1, head, pos, source.row_ids[index], index), strict=True):
        require(np.array_equal(events[field], expected), f"incorrect event coordinate {field}")
    active_count = active.sum(axis=(1, 2))
    expected_counts = {
        "step_active_entries": active_count, "step_active_catastrophes": event_mask.sum(axis=(1, 2)),
        "step_catastrophe_rows": terminal.sum(axis=1),
    }
    for key, expected in expected_counts.items():
        require(np.array_equal(checked(arrays[key], (STEPS,), "int64", key), expected), f"incorrect {key}")
    for cost in COSTS:
        q, target, derivative, weighted, sign = (
            events[name + str(cost)] for name in ("q", "target", "derivative", "weighted", "sign")
        )
        require(np.isfinite(q).all() and np.all(target == -cost), "invalid event prediction or terminal target")
        clipping = np.clip(q - target, -cutoff, cutoff)
        normalization = np.reciprocal(active_count[step].astype(np.float32) + np.float32(1e-8))
        require(bitwise(clipping, derivative) and bitwise(clipping * normalization, weighted)
                and np.array_equal(np.sign(clipping), sign), "event derivative or normalization disagreement")
    taken = np.unique(index)
    pairs = np.unique(np.column_stack([head, index]), axis=0)
    return {
        "unique_terminal_rows_available": int(dataset.catastrophe_mask.sum()),
        "unique_terminal_rows_sampled": int(np.unique(draws[terminal]).size),
        "unique_active_terminal_rows": int(taken.size), "distinct_active_head_rows": len(pairs),
        "active_terminal_head_row_uses": len(events), "affected_updates": int(np.unique(step).size),
        "min_c10_margin": float((events["q10"].astype(np.float64) + 10 - cutoff).min()),
        "min_c20_over_3_margin": float((events["q10"].astype(np.float64) + 20 / 3 - cutoff).min()),
        "head_event_counts": [int(n) for n in schedule.masks[dataset.catastrophe_mask].sum(axis=0)],
    }


def compare_readouts(arrays, cases, block, cutoff, values, optimal, regrets):
    endpoints = {}
    for readout in ("online", "target"):
        q = checked(arrays[f"{readout}_q"], (2, 3, HEADS, 5, 2), "float32", readout)
        tail = checked(arrays[f"{readout}_start_q"], (2, 500, HEADS, 2), "float32", readout)
        require(bitwise(q[:, -1, :, 0], tail[:, -1]), "endpoint and window differ")
        if cutoff == 1:
            require(bitwise(q[0], q[1]) and bitwise(tail[0], tail[1]), f"Huber 1 {readout} arrays differ")
        endpoints[readout] = {}
        for index, cost in enumerate(COSTS):
            best_start = int(regrets[cost].argmin())
            state_ensemble = q[index, -1, :, :4].mean(axis=0)
            actions = state_ensemble.argmax(axis=-1)
            policy = "".join(map(str, actions))
            start = int(actions[0])
            support = int((q[index, -1, :, 0].argmax(axis=-1) == start).sum())
            gap = float(state_ensemble[0, 1] - state_ensemble[0, 0])
            policy_value = float(values[cost][policy][0])
            loss = max(0.0, float(optimal[cost][0]) - policy_value)
            archived = cases[block, cutoff, cost, readout]
            require((archived["policy"], int(archived["support_votes"]), float(archived["gap"])) ==
                    (policy, support, gap), f"case endpoint mismatch: {block}, {cutoff}, {cost}, {readout}")
            for key, value in (("policy_value", policy_value), ("whole_policy_loss", loss),
                               ("start_action_regret", regrets[cost][start])):
                require(abs(float(archived[key]) - value) <= 1e-12, f"case value mismatch: {key}")
            require(archived["correct_start"] == str(start == best_start)
                    and archived["unanimous"] == str(support == HEADS), "case status mismatch")
            start_tail = tail[index].mean(axis=1).argmax(axis=-1)
            support_tail = (tail[index].argmax(axis=-1) == start_tail[:, None]).sum(axis=1)
            wrong_tail = start_tail != best_start
            endpoints[readout][str(cost)] = {
                "policy": policy, "start_gap": gap, "support_votes": support, "correct_start": start == best_start,
                "start_action_regret": float(regrets[cost][start]), "whole_policy_loss": loss,
                "masked_ideal_gap": float(archived["masked_ideal_gap"]),
                "window_wrong_start_readouts": int(wrong_tail.sum()),
                "window_wrong_unanimous_readouts": int((wrong_tail & (support_tail == HEADS)).sum()),
                "window_correct_unanimous_readouts": int((~wrong_tail & (support_tail == HEADS)).sum()),
            }
    return endpoints


def compare_flags(arrays, meta, comparisons, mismatches):
    pair_id = meta["pair_id"]
    shape = (STEPS, len(COMPONENTS))
    bit = checked(arrays["step_bitwise_equal"], shape, "bool", "comparison flags")
    numeric = checked(arrays["step_numerically_equal"], shape, "bool", "numerical flags")
    maximum = checked(arrays["step_max_abs_diff"], shape, "float64", "comparison maxima")
    signed = checked(arrays["step_signed_zero_differences"], shape, "int64", "signed zeros")
    require(tuple(arrays["comparison_components"]) == COMPONENTS, "unexpected comparison component keys")
    require(np.all(maximum >= 0) and np.all(signed >= 0)
            and np.array_equal(numeric, maximum == 0)
            and np.array_equal(bit, numeric & (signed == 0)), "inconsistent comparison arrays")
    first_steps = {}
    for i, name in enumerate(COMPONENTS):
        differing = np.flatnonzero(~bit[:, i])
        first = int(differing[0] + 1) if len(differing) else None
        summary = comparisons[pair_id, name]
        require(summary["first_bitwise_mismatch_step"] == (str(first) if first else "")
                and int(summary["updates_compared"]) == STEPS
                and int(summary["bitwise_equal_steps"]) == int(bit[:, i].sum())
                and int(summary["numerically_equal_steps"]) == int(numeric[:, i].sum())
                and float(summary["maximum_absolute_difference"]) == float(maximum[:, i].max())
                and int(summary["signed_zero_differences"]) == int(signed[:, i].sum()), "comparison summary differs")
        entry = meta["first_mismatch"].get(name)
        saved = mismatches.get((pair_id, name))
        if first is not None:
            require(entry is not None and saved is not None and entry["step"] == int(saved["step"]) == first,
                    f"comparison coordinates differ for {pair_id}, {name}")
            require(tuple(entry["coordinate"]) == tuple(json.loads(saved["coordinate"]))
                    and entry["tensor"] == saved["tensor"], "first mismatch tensor or coordinate changed")
        else:
            require(entry is None and saved is None, f"unexpected discrepancy for {pair_id}, {name}")
        first_steps[name] = first
    return first_steps


def control_stats(arrays, first, cutoff):
    shape = (STEPS, 2)
    residuals = checked(arrays["step_max_active_residual"], shape, "float32", "maximum residuals")
    quadratic = checked(arrays["step_in_quadratic"], shape, "int64", "quadratic counts")
    norms = checked(arrays["step_gradient_norm"], shape, "float64", "gradient norms")
    factor = checked(arrays["step_clip_coefficient"], shape, "float32", "clip factors")
    clipped = checked(arrays["step_gradient_clipped"], shape, "bool", "clip flags")
    active = arrays["step_active_entries"][:, None]
    require(np.all((quadratic >= 0) & (quadratic <= active)) and np.all(norms >= 0)
            and np.array_equal(clipped, factor < 1)
            and np.array_equal(factor, np.minimum(1, 10 / (norms.astype(np.float32) + np.float32(1e-6)))),
            "invalid clipping or residual diagnostics")
    if cutoff == 64:
        events = arrays["events"]
        require(np.all(residuals <= cutoff) and np.array_equal(quadratic, np.broadcast_to(active, quadratic.shape))
                and not clipped.any(), "Huber 64 positive control was clipped")
        step = int(events["step"][0])
        first_events = events["step"] == step
        require(bitwise(events["q10"][first_events], events["q40"][first_events])
                and np.all(events["derivative10"][first_events] != events["derivative40"][first_events]),
                "wide Huber first active event contrast failed")
        require(all(first[name] == step for name in COMPONENTS if name != "frozen_parameters")
                and first["frozen_parameters"] is None, "wide Huber first divergence inconsistent")
    return {"quadratic_active_entries_by_cost": [int(v) for v in quadratic.sum(axis=0)],
            "all_active_entries_per_cost": int(active.sum()),
            "maximum_residual_by_cost": [float(v) for v in residuals.max(axis=0)],
            "globally_clipped_updates_by_cost": [int(v) for v in clipped.sum(axis=0)]}


def archive_parity(arrays, old, index):
    fields = {key: arrays[key] for key in INITIAL}
    fields.update({
        "updates": arrays["checkpoint_updates"], "trace_updates": arrays["trace_updates"],
        "q_samples": arrays["online_q"][0, :, :, :4], "target_q_samples": arrays["target_q"][0, :, :, :4],
        "online_start_q": arrays["online_start_q"][0], "target_start_q": arrays["target_start_q"][0],
    })
    require(all(bitwise(array, old[key][index]) for key, array in fields.items()), "04D3 saved baseline differs")
    require(bitwise(arrays["old_online_q"], old["q_samples"][index, -1])
            and bitwise(arrays["old_target_q"], old["target_q_samples"][index, -1]),
            "embedded old 04D3 endpoints differ")


def audited_pair(root, plan, source, block, receipt_hash, cases, comparisons, mismatches,
                 old, old_positions, values, optimal, regrets):
    pair_id, cutoff = plan["pair_id"], plan["cutoff"]
    directory = root / "pairs" / pair_id
    receipt_path, trace_path, meta_path = (directory / name for name in ("receipt.json", "trace.npz", "metadata.json"))
    require(sha(receipt_path) == receipt_hash, f"receipt hash differs for {pair_id}")
    receipt = json.loads(receipt_path.read_text())
    require((receipt["pair_id"], receipt["protocol_sha256"], receipt["freeze_commit"],
             receipt["trace_sha256"], receipt["metadata_sha256"]) ==
            (pair_id, PROTOCOL_SHA, FREEZE, sha(trace_path), sha(meta_path)), f"unexpected receipt {pair_id}")
    meta = json.loads(meta_path.read_text())
    require(all(meta[k] == v for k, v in plan.items()) and meta["status"] == "completed"
            and meta["optimizer_steps"] == STEPS and meta["failure"] is None
            and meta["archive_job_id"] == block["archive_job_id"] and meta["dataset_id"] == block["dataset_id"]
            and meta["input_checks_verified"] is True and meta["rng_unchanged"] is True
            and meta["input_checks"] == block["checks"], f"inconsistent metadata {pair_id}")
    for observed, expected in (
        ("observed_prefix_sha256", "expected_prefix_sha256"),
        ("observed_reward_independent_sha256", "expected_reward_independent_sha256"),
    ):
        require(meta[observed] == block["checks"][expected], f"consumed prefix mismatch {pair_id}")
    with np.load(trace_path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    for key in INITIAL:
        array = checked(arrays[key], (HEADS, 5, 2), "float32", key)
        require(_sha256(array) == block["initial_sha256"][key] == meta["initial_sha256"][key],
                f"unexpected initial {key}")
    expected_keys = {
        "costs": COSTS, "cutoff": cutoff, "checkpoint_updates": CHECKPOINTS,
        "step_updates": np.arange(1, STEPS + 1), "trace_updates": np.arange(2501, STEPS + 1),
    }
    for key, expected in expected_keys.items():
        require(np.array_equal(checked(arrays[key], np.shape(expected), "int64", key), expected), f"bad {key}")
    event_counts = check_events(source, arrays, cutoff)
    first = compare_flags(arrays, meta, comparisons, mismatches)
    control = control_stats(arrays, first, cutoff)
    endpoints = compare_readouts(arrays, cases, plan["base_block"], cutoff, values, optimal, regrets)
    result = {"pair_id": pair_id, "cutoff": cutoff, "block": plan["base_block"], **event_counts,
              **control, "first_bitwise_difference_runtime_by_component": first, "readouts": endpoints}
    loss = checked(arrays["step_loss"], (STEPS, len(COSTS)), "float64", "scalar loss")
    require(np.all(loss >= 0) and np.array_equal(loss, loss.astype(np.float32)), "unexpected Huber loss dtype or sign")
    if cutoff == 1:
        events = arrays["events"]
        require(len(events) and all(step is None for step in first.values())
                and bitwise(events["q10"], events["q40"]) and np.all(events["q10"].astype(float) + 10 >= 1)
                and bitwise(events["derivative10"], events["derivative40"])
                and bitwise(events["weighted10"], events["weighted40"])
                and bitwise(arrays["step_gradient_norm"][:, 0], arrays["step_gradient_norm"][:, 1]),
                "Huber 1 runtime or saved event equality failed")
        archive_parity(arrays, old, old_positions[meta["archive_job_id"]])
        result["loss_difference"] = event_loss_error(
            loss, arrays["step_active_entries"], arrays["step_active_catastrophes"],
        )
    return result


def summarize_endpoints(pairs):
    output = []
    for cutoff in CUTS:
        for readout in ("online", "target"):
            for cost in COSTS:
                records = [p["readouts"][readout][str(cost)] for p in pairs if p["cutoff"] == cutoff]
                unanimity = sum(r["support_votes"] == HEADS for r in records)
                wrong_unanimity = sum(not r["correct_start"] and r["support_votes"] == HEADS for r in records)
                output.append({
                    "cutoff": cutoff, "cost": cost, "readout": readout, "blocks": len(records),
                    "wrong_start_blocks": sum(not r["correct_start"] for r in records),
                    "unanimous_blocks": unanimity, "wrong_unanimous_blocks": wrong_unanimity,
                    "conditional_error_given_unanimity": wrong_unanimity / unanimity if unanimity else None,
                    "mean_start_action_regret": float(np.mean([r["start_action_regret"] for r in records])),
                    "mean_whole_policy_loss": float(np.mean([r["whole_policy_loss"] for r in records])),
                })
    return output


def audit(repo: Path) -> dict:
    """Return named numerical checks with provenance and per-block readouts."""
    root = repo / STAGE
    require(subprocess.check_output(["git", "rev-parse", f"{RESULT}^"], cwd=repo, text=True).strip() == FREEZE,
            "04D4 results have unexpected freeze parent")
    require(pinned(repo, FREEZE, STAGE / "protocol.json") == PROTOCOL_SHA, "unexpected protocol hash")
    sources = {"protocol.json": PROTOCOL_SHA}
    protocol = json.loads((root / "protocol.json").read_text())
    for filename, revision in (("AMENDMENTS.json", RESULT), ("PRE_TRAINING_REVISION.json", RESULT),
                               ("analysis/summary.json", RESULT)):
        sources[filename] = pinned(repo, revision, STAGE / filename)
    amendments = json.loads((root / "AMENDMENTS.json").read_text())
    require(amendments["scientific_or_implementation_amendments_after_freeze"] == []
            and amendments["publication_sequence"][0]["production_freeze"] == FREEZE, "amendment mismatch")
    for filename, expected in protocol["files_sha256"].items():
        require(sha(root / filename) == expected, f"frozen source differs: {filename}")
    for filename, expected in protocol["source_sha256"].items():
        require(sha(repo / filename) == expected, f"frozen implementation differs: {filename}")
    require(protocol["archive"]["revision"] == ARCHIVE, "unexpected 04D3 archive pin")
    for filename in ("src/agents/bootstrapped_dqn.py", "src/cliff_trap_boundary_c_inputs.py", "src/fixed_replay.py"):
        sources[filename] = pinned(repo, FREEZE, Path(filename))
    protocol_archive = json.loads((root / "PRE_TRAINING_REVISION.json").read_text())
    require((protocol_archive["freeze_commit"], protocol_archive["archive_commit"],
             protocol_archive["protocol_sha256"]) == (FREEZE, ARCHIVE, PROTOCOL_SHA), "revision receipt mismatch")
    summary = json.loads((root / "analysis/summary.json").read_text())
    require(summary["inputs"]["frozen_protocol_sha256"] == PROTOCOL_SHA
            and summary["inputs"]["freeze_commit"] == FREEZE, "analysis references another freeze")
    for filename, expected in summary["table_and_note_sha256"].items():
        require(sha(root / "analysis" / filename) == expected, f"analysis source differs: {filename}")
    jobs = {b["archive_job_id"] for b in protocol["blocks"]}
    require(len(jobs) == 10 and [b["base_block"] for b in protocol["blocks"]] == list(range(10)), "wrong cohort")
    cases = rows(root / "analysis/case_policies.csv", lambda r: (int(r["block"]), int(r["cutoff"]), int(r["cost"]),
                                                                r["readout"]))
    comparisons = rows(root / "analysis/step_comparisons.csv", lambda r: (r["pair_id"], r["component"]))
    mismatches = rows(root / "analysis/first_mismatches.csv", lambda r: (r["pair_id"], r["component"]))
    require(len(cases) == 80 and len(comparisons) == 200 and set(mismatches) <= set(comparisons),
            "unexpected analysis report inventory")
    comparison, values, optimal, regrets = policy_analysis(root)

    archive_path = STAGE.parent / "04D3_v1/analysis/predictions.npz"
    archive_hash = pinned(repo, ARCHIVE, archive_path)
    require(archive_hash == protocol["archive"]["files_sha256"][archive_path.as_posix()], "04D3 archive hash")
    sources["04D3_v1/analysis/predictions.npz"] = archive_hash
    with np.load(repo / archive_path, allow_pickle=False) as archive:
        keys = archive["job_id"].tolist()
        require(len(keys) == len(set(keys)) == 120 and jobs <= set(keys), "duplicate or missing archival jobs")
        ids = [i for i, key in enumerate(keys) if key in jobs]
        old = {k: archive[k][ids] for k in (
            *INITIAL, "updates", "trace_updates", "q_samples", "target_q_samples", "online_start_q", "target_start_q",
        )}
        old_positions = {keys[i]: j for j, i in enumerate(ids)}
    with np.load(root / "archive_baselines.npz", allow_pickle=False) as compact:
        saved_ids = compact["job_id"].tolist()
        require(set(saved_ids) == jobs and len(saved_ids) == len(jobs), "unexpected compact archive jobs")
        ordering = [old_positions[key] for key in saved_ids]
        require(all(bitwise(old[key][ordering], compact[key]) for key in old), "04D4 compact baseline differs from 04D3")
    plans = {p["pair_id"]: p for p in protocol["pairs"]}
    receipts = summary["inputs"]["pair_receipts_sha256"]
    require(len(plans) == len(protocol["pairs"]) == 20 and set(plans) == set(receipts), "incomplete pair list")
    pairs = []
    for block in protocol["blocks"]:
        b = block["base_block"]
        require((block["p"], block["N"], block["max_updates"]) == (HAZARD, 3200, STEPS), "unexpected replay cell")
        source = replay(block)
        require(all(block[key] == actual for key, actual in describe(source).items()), f"replay hashes differ for {b}")
        require(source.schedule.masks.shape == (8800, HEADS)
                and source.schedule.minibatch_indices.shape == (STEPS, BATCH)
                and len(np.unique(source.row_ids)) == 8800, "unexpected reconstructed replay size")
        for cutoff in CUTS:
            label = f"block{b:02d}-d{cutoff:02d}"
            plan = plans[label]
            require((plan["base_block"], plan["cutoff"], plan["costs"], plan["checkpoints"], plan["trace_start"]) ==
                    (b, cutoff, list(COSTS), list(CHECKPOINTS), 2501), f"unexpected plan {label}")
            pairs.append(audited_pair(root, plan, source, block, receipts[label], cases, comparisons, mismatches,
                                      old, old_positions, values, optimal, regrets))

    narrow = [p for p in pairs if p["cutoff"] == 1]
    count_keys = ("unique_terminal_rows_available", "unique_terminal_rows_sampled", "unique_active_terminal_rows",
                  "distinct_active_head_rows", "active_terminal_head_row_uses", "affected_updates")
    exposure = {key: sum(p[key] for p in narrow) for key in count_keys}
    worst_loss = max(narrow, key=lambda p: p["loss_difference"]["maximum_deviation"])
    average_loss = float(np.mean([p["readouts"]["online"][str(cost)]["whole_policy_loss"]
                                  for p in narrow for cost in COSTS]))
    comparison["measured_equal_weight_huber1_loss"] = average_loss
    return {
        "freeze": FREEZE, "results": RESULT, "source_sha256": sources, "huber1_pair_exposure": exposure,
        "huber1_worst_loss_discrepancy": {"block": worst_loss["block"], **worst_loss["loss_difference"]},
        "huber1_min_c10_saturation_margin": min(p["min_c10_margin"] for p in narrow),
        "huber1_sufficient_real_penalty_bound": max(0.0, 10 - min(p["min_c10_margin"] for p in narrow)),
        "huber1_min_c20_over_3_saturation_margin": min(p["min_c20_over_3_margin"] for p in narrow),
        "whole_policy_and_first_action_limits": comparison, "pairs": pairs,
        "endpoint_summary": summarize_endpoints(pairs),
    }
