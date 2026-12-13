"""Exploratory within-block gap comparisons from the saved 04B replay study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_analysis import CONTROLLED_CUTOFFS, write_rows
from src.cliff_trap_boundary_b_inputs import describe_input, generate_input


BOOTSTRAP_SEED = 2026121302
BOOTSTRAP_REPLICATES = 20_000
RESIDUALS = (
    "empirical_backup_residual_max",
    "empirical_backup_residual_mean_head_max",
    "empirical_score_residual_max",
)
INIT_ARRAYS = (
    "initial_q_samples", "initial_target_q_samples", "initial_trainable_q_samples", "prior_q_samples",
)


def _paired_endpoints(rows: list[dict]) -> dict[tuple, dict]:
    lookup = {}
    for row in rows:
        if row["arm"] not in ("primary", "controlled") or row["huber_delta"] not in CONTROLLED_CUTOFFS:
            continue
        key = tuple(row[field] for field in ("arm", "architecture", "block", "huber_delta", "updates"))
        if key in lookup:
            raise ValueError(f"duplicate response endpoint: {key}")
        lookup[key] = row
    return lookup


def paired_gap(before: dict, after: dict, ideal_tie_atol: float) -> dict:
    """Subtract in the named direction, always after minus before."""
    fitted_before, fitted_after = (row["fitted_gap"] for row in (before, after))
    ideal_before, ideal_after = (row["masked_gap"] for row in (before, after))
    if not np.isfinite([fitted_before, fitted_after, ideal_before, ideal_after]).all():
        raise ValueError("paired response requires finite fitted and masked gaps")
    if any(row["fitted_action"] != int(row["fitted_gap"] > 0) for row in (before, after)):
        raise ValueError("paired response action disagrees with its fitted gap")
    fitted_change = fitted_after - fitted_before
    ideal_change = ideal_after - ideal_before
    error_before, error_after = fitted_before - ideal_before, fitted_after - ideal_after
    response_error = fitted_change - ideal_change
    magnitude_before, magnitude_after = abs(error_before), abs(error_after)
    endpoint_error_total = magnitude_before + magnitude_after
    same_sign = (error_before > 0 and error_after > 0) or (error_before < 0 and error_after < 0)
    cancelled = 2 * min(magnitude_before, magnitude_after) if same_sign else 0.0
    ideal_direction = int(ideal_change > ideal_tie_atol) - int(ideal_change < -ideal_tie_atol)
    fitted_direction = int(fitted_change > 0) - int(fitted_change < 0)
    result = {
        **{field: before[field] for field in ("architecture", "block", "dataset_id",
                                              "data_seed", "replay_seed", "model_seed")},
        **{f"{side}_{field}": row[field] for side, row in (("before", before), ("after", after))
           for field in ("job_id", "updates", "mask_design", "huber_delta", "fitted_gap",
                         "fitted_action", "masked_gap", "pooled_gap")},
        "fitted_change": fitted_change,
        "ideal_change": ideal_change,
        "pooled_ideal_change": after["pooled_gap"] - before["pooled_gap"],
        "response_error": response_error,
        "absolute_response_error": abs(response_error),
        "fitted_direction": fitted_direction,
        "ideal_direction": ideal_direction,
        "follows_nonzero_ideal_direction": bool(fitted_direction == ideal_direction) if ideal_direction else None,
        "before_signed_gap_error": error_before,
        "after_signed_gap_error": error_after,
        "before_absolute_gap_error": magnitude_before,
        "after_absolute_gap_error": magnitude_after,
        "change_in_absolute_gap_error": magnitude_after - magnitude_before,
        "endpoint_error_cancellation": cancelled,
        "endpoint_error_cancellation_fraction": cancelled / endpoint_error_total if endpoint_error_total else None,
        "same_fitted_action": before["fitted_action"] == after["fitted_action"],
        "advance_to_safe": before["fitted_action"] == 1 and after["fitted_action"] == 0,
        "safe_to_advance": before["fitted_action"] == 0 and after["fitted_action"] == 1,
    }
    for field in RESIDUALS:
        earlier, later = before.get(field), after.get(field)
        result[f"before_{field}"] = earlier
        result[f"after_{field}"] = later
        result[f"change_in_{field}"] = None if earlier is None or later is None else later - earlier
    return result


def _mean(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return float(np.mean(values)) if values else None


def _median(rows: list[dict], field: str) -> float | None:
    return float(np.median([row[field] for row in rows])) if rows else None


def summarize_pairs(rows: list[dict], draws: np.ndarray | None = None) -> dict:
    same_action = [row for row in rows if row["same_fitted_action"]]
    directional = [row for row in rows if row["ideal_direction"] != 0]
    same_action_directional = [row for row in directional if row["same_fitted_action"]]
    counts = {
        "blocks": len(rows),
        "down": sum(row["fitted_direction"] == -1 for row in rows),
        "up": sum(row["fitted_direction"] == 1 for row in rows),
        "unchanged_gap": sum(row["fitted_direction"] == 0 for row in rows),
        "before_advance": sum(row["before_fitted_action"] for row in rows),
        "after_advance": sum(row["after_fitted_action"] for row in rows),
        "advance_to_safe": sum(row["advance_to_safe"] for row in rows),
        "safe_to_advance": sum(row["safe_to_advance"] for row in rows),
        "same_fitted_action": len(same_action),
        "down_when_same_action": sum(row["fitted_direction"] == -1 for row in same_action),
        "nonzero_ideal_directions": len(directional),
        "follows_nonzero_ideal_direction": sum(row["follows_nonzero_ideal_direction"] for row in directional),
        "nonzero_ideal_directions_when_same_action": len(same_action_directional),
        "follows_nonzero_ideal_direction_when_same_action": sum(
            row["follows_nonzero_ideal_direction"] for row in same_action_directional
        ),
        "closer_to_empirical_ideal": sum(row["change_in_absolute_gap_error"] < 0 for row in rows),
    }
    mean_fields = ("before_fitted_gap", "after_fitted_gap", "before_masked_gap", "after_masked_gap",
                   "fitted_change", "ideal_change", "response_error", "absolute_response_error",
                   "before_signed_gap_error", "after_signed_gap_error",
                   "before_absolute_gap_error", "after_absolute_gap_error", "change_in_absolute_gap_error",
                   "endpoint_error_cancellation", "endpoint_error_cancellation_fraction",
                   *(f"{prefix}_{field}" for prefix in ("before", "after", "change_in") for field in RESIDUALS))
    summary = {
        **counts,
        **{f"mean_{field}": _mean(rows, field) for field in mean_fields},
        **{f"median_{field}": _median(rows, field)
           for field in ("fitted_change", "ideal_change", "response_error", "absolute_response_error")},
        "fraction_down": counts["down"] / len(rows),
        "fraction_down_when_same_action": counts["down_when_same_action"] / len(same_action) if same_action else None,
        "mean_fitted_change_when_same_action": _mean(same_action, "fitted_change"),
        "mean_ideal_change_when_same_action": _mean(same_action, "ideal_change"),
        "mean_response_error_when_same_action": _mean(same_action, "response_error"),
        "mean_absolute_response_error_when_same_action": _mean(same_action, "absolute_response_error"),
        "before_advance_rate": counts["before_advance"] / len(rows),
        "after_advance_rate": counts["after_advance"] / len(rows),
    }
    endpoint_error = summary["mean_before_absolute_gap_error"] + summary["mean_after_absolute_gap_error"]
    summary["overall_share_of_endpoint_error_cancelled"] = (
        summary["mean_endpoint_error_cancellation"] / endpoint_error if endpoint_error else None
    )
    if draws is not None:
        for field in ("fitted_change", "response_error"):
            values = np.array([row[field] for row in rows])[draws]
            for estimator, estimates in (("mean", values.mean(axis=1)), ("median", np.median(values, axis=1))):
                lower, upper = np.quantile(estimates, [0.025, 0.975], method="linear").tolist()
                summary[f"{estimator}_{field}_ci95_low"] = lower
                summary[f"{estimator}_{field}_ci95_high"] = upper
    return summary


def _verify_mask_pair(ordinary: dict, controlled: dict, archive: Path,
                      datasets: dict, schedules: dict) -> dict:
    varied_fields = {
        "job_id", "arm", "mask_design", "head_support", "head_hazard_count", "head_event_count",
        "mask_sha256", "schedule_sha256", "replay_prefix_sha256", "consumed_prefix_sha256",
    }
    fields = (set(ordinary) | set(controlled)) - varied_fields
    changes = sorted(field for field in fields if ordinary.get(field) != controlled.get(field))
    if changes:
        raise ValueError(f"non-mask job settings differ for {ordinary['job_id']}: {changes}")
    first, second = (generate_input(job, datasets, schedules) for job in (ordinary, controlled))
    for job, replay in ((ordinary, first), (controlled, second)):
        if any(job[field] != value for field, value in describe_input(replay, job["checkpoints"]).items()):
            raise ValueError(f"regenerated input does not match the frozen fingerprints for {job['job_id']}")
    for old, new in zip(first.dataset.transitions, second.dataset.transitions, strict=True):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(first.schedule.minibatch_indices, second.schedule.minibatch_indices)
    hazard, catastrophe = first.dataset.hazard_mask, first.dataset.catastrophe_mask
    before_masks, after_masks = first.schedule.masks, second.schedule.masks
    np.testing.assert_array_equal(after_masks[~hazard], before_masks[~hazard])
    np.testing.assert_array_equal(after_masks[hazard].sum(axis=0), 400)
    np.testing.assert_array_equal(after_masks[catastrophe].sum(axis=0), 8)
    changed = before_masks != after_masks
    if not changed.any():
        raise ValueError(f"no hazard mask difference for {ordinary['job_id']}")

    shard_prefix = archive / "shards"
    before_shard, after_shard = (shard_prefix / f"{job['job_id']}.npz" for job in (ordinary, controlled))
    with np.load(before_shard, allow_pickle=False) as old_file, np.load(after_shard, allow_pickle=False) as new_file:
        for field in INIT_ARRAYS:
            np.testing.assert_array_equal(old_file[field], new_file[field])
    for job, path in ((ordinary, before_shard), (controlled, after_shard)):
        with path.with_suffix(".json").open(encoding="utf-8") as handle:
            record = json.load(handle)
        if record["observed_prefix_sha256"] != job["consumed_prefix_sha256"]:
            raise ValueError(f"observed replay fingerprint differs from frozen input for {job['job_id']}")
    return {
        "changed_hazard_mask_entries": int(changed[hazard].sum()),
        "changed_nonhazard_mask_entries": int(changed[~hazard].sum()),
        "controlled_hazard_rows_per_head": 400,
        "controlled_catastrophe_rows_per_head": 8,
        "verified_batch_updates": len(first.schedule.minibatch_indices),
        "initial_q_and_prior_equal": True,
    }


def audit_responses(rows: list[dict], protocol: dict, output: Path, *, archive: Path) -> dict:
    """Check replay controls and report paired cutoff, mask, and continuation responses."""
    lookup = _paired_endpoints(rows)
    job_index = {job["job_id"]: job for job in protocol["jobs"]}
    block_count = 20
    tolerance = float(protocol["analysis"]["ideal_tie_atol"])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, block_count, (BOOTSTRAP_REPLICATES, block_count)
    )
    all_cutoff, all_mask, all_cont = [], [], []
    cutoff_summary, mask_summary, cont_summary = [], [], []
    datasets, schedules = {}, {}
    for architecture in ("dqn", "table"):
        for cutoff in CONTROLLED_CUTOFFS:
            these = []
            for block in range(block_count):
                ordinary, controlled = (lookup[(arm, architecture, block, cutoff, 3000)]
                                        for arm in ("primary", "controlled"))
                pair = paired_gap(ordinary, controlled, tolerance)
                lhs, rhs = (job_index[row["job_id"]] for row in (ordinary, controlled))
                evidence = _verify_mask_pair(lhs, rhs, archive, datasets, schedules)
                if abs(controlled["masked_gap"] - controlled["pooled_gap"]) > tolerance:
                    raise ValueError(f"controlled masked forecast should reproduce pooled: {rhs['job_id']}")
                these.append({"huber_delta": cutoff, **pair, **evidence})
            all_mask.extend(these)
            mask_summary.append({"architecture": architecture, "huber_delta": cutoff, **summarize_pairs(these, draws)})

        cutoff_rows = []
        for block in range(block_count):
            lower, higher = (lookup[("controlled", architecture, block, cutoff, 3000)] for cutoff in (6.5, 6.7))
            before_job, after_job = (job_index[row["job_id"]] for row in (lower, higher))
            for field in ("dataset_sha256", "mask_sha256", "data_seed", "model_seed", "replay_seed"):
                if before_job[field] != after_job[field]:
                    raise ValueError(f"cutoff pair differs at {field}: {after_job['job_id']}")
            for field in ("batch_prefix_sha256", "replay_prefix_sha256", "consumed_prefix_sha256"):
                if before_job[field]["3000"] != after_job[field]["3000"]:
                    raise ValueError(f"cutoff pair differs at {field}: {after_job['job_id']}")
            cutoff_rows.append(paired_gap(lower, higher, tolerance))
        all_cutoff.extend(cutoff_rows)
        cutoff_summary.append({"architecture": architecture, **summarize_pairs(cutoff_rows, draws)})

        for arm in ("primary", "controlled"):
            pairs = []
            for block in range(3):
                earlier, later = (lookup[(arm, architecture, block, 6.5, updates)] for updates in (3000, 12000))
                if earlier["job_id"] != later["job_id"] or earlier["masked_gap"] != later["masked_gap"]:
                    raise ValueError(f"continuation endpoints disagree on replay or ideal gap: {earlier['job_id']}")
                pairs.append(paired_gap(earlier, later, tolerance))
            all_cont.extend(pairs)
            cont_summary.append({
                "architecture": architecture, "mask_design": pairs[0]["before_mask_design"],
                **summarize_pairs(pairs),
            })

    write_rows(output / "controlled_cutoff_response_blocks.csv", all_cutoff)
    write_rows(output / "controlled_cutoff_response_summary.csv", cutoff_summary)
    write_rows(output / "controlled_minus_ordinary_blocks.csv", all_mask)
    write_rows(output / "controlled_minus_ordinary_summary.csv", mask_summary)
    write_rows(output / "continuation_response_blocks.csv", all_cont)
    write_rows(output / "continuation_response_summary.csv", cont_summary)
    return {
        "inference": {
            "exploratory": True,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "interval": "Percentile bootstrap resampling complete blocks. Same block draws across comparison groups.",
            "no_switch_subset": "Descriptive, conditional on the fitted actions at both endpoints.",
            "continuations": "Three selected blocks per mask design at cutoff 6.5. Descriptive.",
            "cancellation": "Sum of absolute endpoint errors minus absolute paired error. The overall share uses the sum of absolute endpoint errors as denominator.",
        },
        "hazard_only_pairs_verified": len(all_mask),
        "controlled_cutoff_response": cutoff_summary,
        "controlled_minus_ordinary_response": mask_summary,
        "continuation_response": cont_summary,
    }
