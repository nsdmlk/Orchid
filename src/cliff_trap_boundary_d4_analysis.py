"""Regenerate the paired penalty readouts from compact, verified evidence."""

from __future__ import annotations

from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts.run_cliff_trap_boundary_b import file_sha256, write_json
from src.cliff_trap_boundary_b_analysis import write_rows
from src.cliff_trap_boundary_c_metrics import HEADS, IDEAL_ATOL, ORACLE_ATOL
from src.cliff_trap_boundary_d2_readouts import PolicyScores, solve_policies
from src.cliff_trap_boundary_d4_oracle import true_policy_oracles
from src.envs.tabular_mdps import make_cliff_trap


COSTS = (10, 40)
CUTOFFS = (1, 64)
NETWORKS = ("online", "target")
STATE_COMPONENTS = (
    "raw_gradient", "post_clip_gradient", "online_parameters", "adam",
    "target_parameters", "frozen_parameters", "online_prediction", "target_prediction",
)
OUTPUT_FILES = (
    "case_policies.csv", "paired_online.csv", "fixed_policy_cross_scores.csv",
    "pair_status.csv", "step_comparisons.csv", "first_mismatches.csv",
    "head_exposure.csv", "control.csv", "archival_parity.csv", "summary.json", "NOTE.md",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def _active_q(q: np.ndarray) -> np.ndarray:
    if q.shape not in {(HEADS, 4, 2), (HEADS, 5, 2)} or q.dtype != np.float32:
        raise ValueError("expected ten float32 fitted heads with four or five states")
    if not np.isfinite(q).all():
        raise ValueError("nonfinite fitted outputs")
    return q[:, :4]


def _fitted_policy(q: np.ndarray) -> tuple[str, float, int, int]:
    active = _active_q(q)
    mean = active.mean(axis=0, dtype=np.float32)
    greedy = mean.argmax(axis=-1)
    head_actions = active[:, 0].argmax(axis=-1)
    return ("".join(map(str, greedy)), float(mean[0, 1] - mean[0, 0]),
            int(np.count_nonzero(head_actions)), int(np.count_nonzero(head_actions == greedy[0])))


def _ideal_policy(q: np.ndarray, support: np.ndarray) -> tuple[str | None, float | None]:
    if q.shape != (HEADS, 4, 2) or q.dtype != np.float64 or support.shape != (HEADS,):
        raise ValueError("invalid masked ideal shape or precision")
    np.testing.assert_array_equal(np.isfinite(q).all(axis=(1, 2)), support)
    if not support.all():
        return None, None
    average = q.mean(axis=0)
    gaps = average[:, 1] - average[:, 0]
    return "".join(map(str, (gaps > IDEAL_ATOL).astype(int))), float(gaps[0])


def _policy_score(policy: str, oracle: PolicyScores) -> dict:
    action = int(policy[0])
    value = oracle.values_by_policy[policy]
    start_regret = max(0., oracle.optimal_value - float(oracle.optimal_q_start[action]))
    return {
        "policy": policy, "action": _action(action), "correct_start": start_regret <= ORACLE_ATOL,
        "start_action_regret": start_regret, "policy_value": value,
        "whole_policy_loss": max(0., oracle.optimal_value - value),
    }


def _action(index: int) -> str:
    return ("safe", "advance")[index]


def fitted_case(q: np.ndarray, ideal: np.ndarray, support: np.ndarray, oracle: PolicyScores) -> dict:
    """Score a saved policy and measure its gap from the average masked Q table."""
    policy, gap, advance_votes, support_votes = _fitted_policy(q)
    ideal_policy, ideal_gap = _ideal_policy(ideal, support)
    active = _active_q(q)
    fitted_head_gaps = active[:, 0, 1] - active[:, 0, 0]
    ideal_head_gaps = ideal[:, 0, 1] - ideal[:, 0, 0]
    return {
        **_policy_score(policy, oracle), "gap": gap, "support_votes": support_votes,
        "advance_votes": advance_votes, "unanimous": support_votes == HEADS,
        "ideal_support_heads": int(support.sum()), "masked_ideal_policy": ideal_policy,
        "masked_ideal_action": _action(int(ideal_policy[0])) if ideal_policy is not None else None,
        "masked_ideal_gap": ideal_gap, "fitted_minus_masked_gap": gap - ideal_gap if ideal_gap is not None else None,
        "start_matches_masked": policy[0] == ideal_policy[0] if ideal_policy is not None else None,
        "whole_policy_matches_masked": policy == ideal_policy if ideal_policy is not None else None,
        "mean_abs_head_gap_error": (
            float(np.abs(fitted_head_gaps[support] - ideal_head_gaps[support]).mean()) if support.any() else None
        ),
    }


def _mean(values: list) -> float | None:
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def _minimum(values: list) -> float | None:
    return min((value for value in values if value is not None), default=None)


def _maximum(values: list) -> float | None:
    return max((value for value in values if value is not None), default=None)


def _fmt(value: float | None, precision: int = 6) -> str:
    return f"{value:.{precision}f}" if value is not None else "—"


def _optional_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _array_equal_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def _write_table(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    # Partial results can have optional columns that first occur in later rows.
    columns = list(dict.fromkeys((*fields, *(key for row in rows for key in row))))
    write_rows(path, [{key: row.get(key) for key in columns} for row in rows], fields=tuple(columns))


def _rows_by_pair(cases: list[dict], pairs: list[dict]) -> list[dict]:
    online = {(row["block"], row["cutoff"], row["cost"]): row
              for row in cases if row["readout"] == "online" and row["status"] == "available"}
    result = []
    for pair in pairs:
        key = pair["block"], pair["cutoff"]
        first, second = (online.get((*key, cost)) for cost in COSTS)
        row = {
            "block": key[0], "cutoff": key[1], "status": pair["status"],
            "exact_update_identity": pair.get("primary_identity") if key[1] == 1 else pair.get("exact_update_identity"),
        }
        for cost, endpoint in zip(COSTS, (first, second), strict=True):
            row.update({f"{field}_{cost}": None if endpoint is None else endpoint[field] for field in (
                "gap", "action", "support_votes", "unanimous", "correct_start", "policy",
                "whole_policy_loss", "masked_ideal_gap", "masked_ideal_action", "fitted_minus_masked_gap",
            )})
        row.update(
            delta_gap_40_minus_10=second["gap"] - first["gap"] if first and second else None,
            changed_action=first["action"] != second["action"] if first and second else None,
            changed_policy=first["policy"] != second["policy"] if first and second else None,
            delta_whole_policy_loss_40_minus_10=(
                second["whole_policy_loss"] - first["whole_policy_loss"] if first and second else None
            ),
        )
        result.append(row)
    return result


def _read_step_summary(meta: dict, arrays: dict, expected_steps: int) -> tuple[list[dict], list[dict], dict]:
    updates = arrays["step_updates"]
    if updates.ndim != 1 or not np.array_equal(updates, np.arange(1, len(updates) + 1)):
        raise ValueError("step updates must be a contiguous one-based prefix")
    if len(updates) > expected_steps or ((meta["status"] == "completed") != (len(updates) == expected_steps)):
        raise ValueError("invalid number of recorded updates")
    names = arrays["comparison_components"].tolist()
    if len(set(names)) != len(names) or not set(STATE_COMPONENTS).issubset(names):
        raise ValueError("missing or duplicate comparison components")
    flags = arrays["step_bitwise_equal"]
    numeric = arrays["step_numerically_equal"]
    diff = arrays["step_max_abs_diff"]
    signed = arrays["step_signed_zero_differences"]
    shape = len(updates), len(names)
    if any(table.shape != shape for table in (flags, numeric, diff, signed)):
        raise ValueError("mismatched step comparison shapes")
    if flags.dtype != np.bool_ or numeric.dtype != np.bool_ or np.any(flags & ~numeric):
        raise ValueError("inconsistent bitwise or numerical step flags")
    if not np.isfinite(diff).all() or np.any(diff < 0) or np.any(signed < 0):
        raise ValueError("invalid comparison differences")
    if np.any(flags & (signed != 0)) or np.any(numeric & (diff != 0)):
        raise ValueError("step flags conflict with recorded differences")
    rows, first_rows, first_different_steps = [], [], {}
    for index, component in enumerate(names):
        per_step_equal = flags[:, index]
        different = np.flatnonzero(~per_step_equal)
        first = int(updates[different[0]]) if different.size else None
        first_different_steps[component] = first
        rows.append({
            "component": component, "updates_compared": len(updates),
            "bitwise_equal_steps": int(per_step_equal.sum()),
            "numerically_equal_steps": int(numeric[:, index].sum()),
            "first_bitwise_mismatch_step": first,
            "maximum_absolute_difference": float(diff[:, index].max()) if len(updates) else None,
            "signed_zero_differences": int(signed[:, index].sum()),
        })
        detail = meta.get("first_mismatch", {}).get(component)
        if first is not None:
            if detail is None or detail["step"] != first:
                raise ValueError(f"first mismatch receipt inconsistent for {component}")
            first_rows.append({
                "component": component,
                **{key: (json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value)
                   for key, value in detail.items()},
            })
    events = arrays["events"]
    counts = arrays["step_active_catastrophes"]
    if counts.shape != (len(updates),) or int(counts.sum()) != len(events):
        raise ValueError("step-level and event-level active counts differ")
    heads = meta.get("head_exposure", [])
    if sorted(row["head"] for row in heads) != list(range(HEADS)):
        raise ValueError("incomplete per-head exposure receipt")
    if sum(row["active_entries"] for row in heads) != len(events):
        raise ValueError("head-level and event-level active counts differ")
    statuses = {
        "steps_compared": len(updates),
        "complete_steps": len(updates) == expected_steps,
        "active_event_entries": len(events),
        "distinct_event_rows": len(np.unique(events["row_id"])),
        "active_event_heads": sum(row["active_entries"] > 0 for row in heads),
        "no_active_event_heads": sum(row["active_entries"] == 0 for row in heads),
        "zero_active_batches": int(np.count_nonzero(arrays["step_active_entries"] == 0)),
        "zero_sampled_catastrophe_batches": int(np.count_nonzero(arrays["step_catastrophe_rows"] == 0)),
        "sampled_catastrophe_but_no_active_batches": int(np.count_nonzero((counts == 0) & (arrays["step_catastrophe_rows"] > 0))),
        "minimum_c10_margin": _minimum([row["min_margin_c10"] for row in heads]),
        "sufficient_penalty_lower_bound": _maximum([row["sufficient_penalty_lower_bound"] for row in heads]),
        "minimum_c20_over_3_margin": _minimum([row["min_margin_c20_over_3"] for row in heads]),
        "catastrophe_derivative_bitwise_equal": (
            _array_equal_bytes(events["derivative10"], events["derivative40"]) if len(events) else None
        ),
        "catastrophe_weighted_derivative_bitwise_equal": (
            _array_equal_bytes(events["weighted10"], events["weighted40"]) if len(events) else None
        ),
        "first_differing_active_derivative_step": first_different_steps.get("active_derivative"),
        "first_differing_weighted_derivative_step": first_different_steps.get("active_weighted_derivative"),
        "first_differing_raw_gradient_step": first_different_steps["raw_gradient"],
        "first_differing_post_clip_gradient_step": first_different_steps["post_clip_gradient"],
        "first_differing_adam_step": first_different_steps["adam"],
        "first_differing_online_parameters_step": first_different_steps["online_parameters"],
        "first_differing_target_parameters_step": first_different_steps["target_parameters"],
        "first_differing_online_prediction_step": first_different_steps["online_prediction"],
        "first_differing_target_prediction_step": first_different_steps["target_prediction"],
        "first_state_mismatch_step": _minimum([first_different_steps[k] for k in STATE_COMPONENTS]),
    }
    statuses["recorded_prefix_identity"] = bool(len(updates)) and all(
        first_different_steps[key] is None for key in STATE_COMPONENTS
    )
    statuses["exact_update_identity"] = statuses["recorded_prefix_identity"] if statuses["complete_steps"] else None
    return rows, first_rows, statuses


def _control_summary(arrays: dict, status: dict, global_clip: float) -> dict:
    events = arrays["events"]
    first = events[0] if len(events) else None
    step = int(first["step"]) if first is not None else None
    by_cost = {}
    total = int(arrays["step_active_entries"].sum())
    for index, cost in enumerate(COSTS):
        quadratic = int(arrays["step_in_quadratic"][:, index].sum())
        if not 0 <= quadratic <= total:
            raise ValueError("invalid quadratic residual count")
        gradient_norm = arrays["step_gradient_norm"][:, index]
        maximum = arrays["step_max_active_residual"][:, index]
        coefficient = arrays["step_clip_coefficient"][:, index]
        clipped = coefficient < 1
        np.testing.assert_array_equal(clipped, arrays["step_gradient_clipped"][:, index])
        by_cost.update({
            f"all_active_residuals_{cost}": total,
            f"quadratic_residuals_{cost}": quadratic,
            f"quadratic_proportion_{cost}": _optional_ratio(quadratic, total),
            f"max_active_residual_{cost}": float(maximum.max()) if len(maximum) else None,
            f"global_clip_steps_{cost}": int(clipped.sum()),
            f"pre_clip_norm_above_threshold_steps_{cost}": int(np.count_nonzero(gradient_norm > global_clip)),
            f"first_event_global_clip_{cost}": bool(clipped[step - 1]) if step is not None else None,
            f"first_event_gradient_norm_{cost}": float(gradient_norm[step - 1]) if step is not None else None,
            f"first_event_clip_coefficient_{cost}": float(coefficient[step - 1]) if step is not None else None,
        })
    return {
        **{key: value for key, value in status.items() if key.startswith("first_differing_")},
        "first_active_step": step,
        **({f"first_event_{name}": _scalar(first[name]) for name in events.dtype.names} if first is not None else {}),
        "first_event_derivative_difference": float(first["derivative40"] - first["derivative10"]) if first is not None else None,
        **by_cost,
    }


def _compare_baseline(arrays: dict, archive: dict, index: int, checkpoints: list[int]) -> list[dict]:
    rows = []
    for name, before, after in (
        ("online_checkpoint", "q_samples", "online_q"),
        ("target_checkpoint", "target_q_samples", "target_q"),
        ("online_final_window", "online_start_q", "online_start_q"),
        ("target_final_window", "target_start_q", "target_start_q"),
    ):
        old = archive[before][index]
        live = arrays[after][0]
        is_checkpoint = name.endswith("_checkpoint")
        desired_steps = archive["updates" if is_checkpoint else "trace_updates"][index]
        observed_steps = arrays["checkpoint_updates" if is_checkpoint else "trace_updates"]
        if is_checkpoint:
            # The archive stores the four active states from an all-five-state forward.
            live = live[:, :, :4]
            np.testing.assert_array_equal(desired_steps, checkpoints)
            groups = (([step], f"step_{step}") for step in checkpoints)
        else:
            groups = ((desired_steps.tolist(), "all_500_starts"),)
        for required, window in groups:
            historical = np.flatnonzero(np.isin(desired_steps, required))
            observed = np.flatnonzero(np.isin(observed_steps, required))
            covered = np.array_equal(observed_steps[observed], np.asarray(required))
            row = {"array": name, "window": window, "steps_compared": len(observed), "available": covered}
            if covered:
                a, b = np.ascontiguousarray(old[historical]), np.ascontiguousarray(live[observed])
                comparable = a.shape == b.shape and a.dtype == b.dtype
                row.update(
                    bitwise_equal=_array_equal_bytes(a, b),
                    numerically_equal=comparable and bool(np.array_equal(a, b)),
                    max_abs_difference=float(np.max(np.abs(a.astype(np.float64) - b))) if comparable else None,
                    signed_zero_differences=int(np.count_nonzero((a == 0) & (b == 0) & (np.signbit(a) != np.signbit(b))))
                    if comparable else None,
                )
            rows.append(row)
    return rows


def _frozen_source(root: Path, protocol: dict, name: str) -> dict:
    path = root / name
    if file_sha256(path) != protocol["files_sha256"][name]:
        raise ValueError(f"frozen analysis source hash mismatch for {name}")
    return _read_npz(path)


def _summarize(pairs: list[dict], endpoints: list[dict], control: list[dict], parity: list[dict]) -> dict:
    output = {}
    for cutoff in CUTOFFS:
        group = [row for row in pairs if row["cutoff"] == cutoff]
        completed = [row for row in group if row["status"] == "completed"]
        observed = [row for row in group if row.get("steps_compared", 0) > 0]
        measured = [row for row in completed if row.get("active_event_entries", 0) > 0]
        changes = [row for row in endpoints if row["cutoff"] == cutoff and row["changed_action"] is not None]
        populated = [row for row in control if row["cutoff"] == cutoff]
        output[str(cutoff)] = {
            "planned_pairs": len(group),
            "pair_status_counts": dict(sorted(Counter(row["status"] for row in group).items())),
            "completed_pairs": len(completed), "fully_observed_pairs_with_active_events": len(measured),
            "exact_update_identity_pairs": sum(row.get("exact_update_identity") is True for row in completed),
            "primary_identity_pairs": sum(row.get("primary_identity") is True for row in measured) if cutoff == 1 else None,
            "paired_endpoints": len(changes),
            "action_changes": sum(row["changed_action"] is True for row in changes),
            "policy_changes": sum(row["changed_policy"] is True for row in changes),
            "safe_to_advance": sum(row["action_10"] == "safe" and row["action_40"] == "advance" for row in changes),
            "advance_to_safe": sum(row["action_10"] == "advance" and row["action_40"] == "safe" for row in changes),
            "paired_mean_delta_gap": _mean([row["delta_gap_40_minus_10"] for row in changes]),
            "catastrophe_derivative_bitwise_equal_pairs": sum(
                row["catastrophe_derivative_bitwise_equal"] for row in measured
            ),
            "catastrophe_weighted_derivative_bitwise_equal_pairs": sum(
                row["catastrophe_weighted_derivative_bitwise_equal"] for row in measured
            ),
            "identity_by_component_on_completed_pairs": {
                component: sum(row.get(f"first_differing_{component}_step") is None for row in completed)
                for component in (
                    "active_derivative", "weighted_derivative", "raw_gradient", "post_clip_gradient", "adam",
                    "online_parameters", "target_parameters", "online_prediction", "target_prediction",
                )
            },
            "first_state_discrepancies": [
                {"block": row["block"], "step": row["first_state_mismatch_step"]}
                for row in observed if row.get("first_state_mismatch_step") is not None
            ],
            "measured_active_event_entries": sum(row["active_event_entries"] for row in observed),
            "heads_without_active_events": sum(row["no_active_event_heads"] for row in observed),
            "minimum_c10_margin": _minimum([row["minimum_c10_margin"] for row in observed]),
            "sufficient_penalty_lower_bound": _maximum([row["sufficient_penalty_lower_bound"] for row in observed]),
            "minimum_c20_over_3_margin": _minimum([row["minimum_c20_over_3_margin"] for row in observed]),
            "blocks_with_first_event_derivative_difference": sum(
                row["first_event_derivative_difference"] not in (None, 0) for row in populated
            ),
            "blocks_with_raw_gradient_difference": sum(
                row["first_differing_raw_gradient_step"] is not None for row in populated
            ),
            "blocks_with_post_clip_gradient_difference": sum(
                row["first_differing_post_clip_gradient_step"] is not None for row in populated
            ),
            "blocks_with_adam_difference": sum(row["first_differing_adam_step"] is not None for row in populated),
            "first_observed_active_step_min": _minimum([row["first_active_step"] for row in populated]),
            "first_observed_active_step_max": _maximum([row["first_active_step"] for row in populated]),
            "costs": {},
        }
        for cost in COSTS:
            rows = [row for row in endpoints if row["cutoff"] == cutoff and row[f"gap_{cost}"] is not None]
            quadratic = sum(row[f"quadratic_residuals_{cost}"] for row in populated)
            total = sum(row[f"all_active_residuals_{cost}"] for row in populated)
            output[str(cutoff)]["costs"][str(cost)] = {
                "available_online_endpoints": len(rows),
                "advance": sum(row[f"action_{cost}"] == "advance" for row in rows),
                "correct_start": sum(row[f"correct_start_{cost}"] for row in rows),
                "unanimous": sum(row[f"unanimous_{cost}"] for row in rows),
                "mean_whole_policy_loss": _mean([row[f"whole_policy_loss_{cost}"] for row in rows]),
                "minimum_whole_policy_loss": _minimum([row[f"whole_policy_loss_{cost}"] for row in rows]),
                "maximum_whole_policy_loss": _maximum([row[f"whole_policy_loss_{cost}"] for row in rows]),
                "mean_signed_gap_error": _mean([row[f"fitted_minus_masked_gap_{cost}"] for row in rows]),
                "mean_abs_gap_error": _mean([abs(row[f"fitted_minus_masked_gap_{cost}"]) for row in rows
                                            if row[f"fitted_minus_masked_gap_{cost}"] is not None]),
                "masked_ideal_advance_on_available_endpoints": sum(row[f"masked_ideal_action_{cost}"] == "advance" for row in rows),
                "fitted_matches_masked": sum(row[f"action_{cost}"] == row[f"masked_ideal_action_{cost}"] for row in rows),
                "all_active_residuals": total,
                "quadratic_residuals": quadratic,
                "quadratic_proportion": _optional_ratio(quadratic, total),
                "max_active_residual": _maximum([row[f"max_active_residual_{cost}"] for row in populated]),
                "global_clip_steps": sum(row[f"global_clip_steps_{cost}"] for row in populated),
            }
    archived = [row for row in parity if row["available"]]
    return {
        "cutoffs": output, "analytical_optimizer_steps": 0,
        "archive_baseline_comparisons_available": len(archived),
        "archive_baseline_comparisons_bitwise_equal": sum(row["bitwise_equal"] for row in archived),
        "archive_baseline_mismatch_rows": [
            {key: row[key] for key in ("block", "array", "window", "max_abs_difference")}
            for row in archived if not row["bitwise_equal"]
        ],
        "archive_baselines_all_bitwise_equal": sum(
            len(rows) == 8 and all(row["available"] and row["bitwise_equal"] for row in rows)
            for block in sorted({row["block"] for row in pairs})
            for rows in [[row for row in parity if row["block"] == block]]
        ),
    }


def _cutoff_response(cutoff: int, stats: dict) -> str:
    legacy, larger = (stats["costs"][str(cost)] for cost in COSTS)
    n = stats["paired_endpoints"]
    return (
        f"Huber {cutoff} had {stats['advance_to_safe']} advance-to-safe and "
        f"{stats['safe_to_advance']} safe-to-advance switches among {n} paired endpoints. "
        f"Advancing starts were {legacy['advance']}/{legacy['available_online_endpoints']} at −10 and "
        f"{larger['advance']}/{larger['available_online_endpoints']} at −40, with "
        f"{legacy['correct_start']} and {larger['correct_start']} correct starts. "
        f"The mean paired ΔG was {_fmt(stats['paired_mean_delta_gap'])}. "
        f"Mean whole-policy loss was {_fmt(legacy['mean_whole_policy_loss'])} and "
        f"{_fmt(larger['mean_whole_policy_loss'])} reward units in the respective games."
    )


def _note(summary: dict, rows: list[dict], cross_scores: list[dict], oracles: dict) -> str:
    narrow, wide = (summary["cutoffs"][str(key)] for key in CUTOFFS)
    wide10, wide40 = (wide["costs"][str(cost)] for cost in COSTS)
    old_cross = [r["whole_policy_loss"] for r in cross_scores
                 if r["source"] == "04D3_archived_huber1" and r["readout"] == "online"]
    policy_loss_advance40 = _policy_score("1111", oracles[40])["whole_policy_loss"]
    description = (
        "This report uses the disjoint smoke fixture to exercise the analysis path." if summary["smoke"] else
        "The original constant −10 comparison remains primary. This secondary mechanism check pairs −10 "
        "and −40 at true hazard .005 on the ten reused 04D3 low-hazard Arm A blocks. The optimal start is "
        "advance at −10 and safe at −40. The online network is the acting policy."
    )
    archive_result = (
        "" if summary["smoke"] else
        f" Archival Huber 1 parity held on {summary['archive_baselines_all_bitwise_equal']}/{narrow['planned_pairs']} "
        "baselines across all three online and target snapshots and both final 500-step start readouts."
    )
    lines = [
        "# 04D4 smoke fixture" if summary["smoke"] else "# 04D4 decision note for Erik and Ilya", "",
        description, "",
        "## Did the penalties change the updates?", "",
        f"Huber 1 met the frozen exact-update criterion on **{narrow['primary_identity_pairs']}/"
        f"{narrow['fully_observed_pairs_with_active_events']}** completed pairs with measured active events, "
        f"out of {narrow['planned_pairs']} planned blocks. The completed-pair bitwise equality counts for "
        "active derivatives, raw gradients, post-clip gradients, Adam, online predictions and target predictions "
        "were " + ", ".join(str(narrow["identity_by_component_on_completed_pairs"][c]) for c in (
            "active_derivative", "raw_gradient", "post_clip_gradient", "adam", "online_prediction", "target_prediction",
        )) + f" of {narrow['completed_pairs']} in that order." + archive_result, "",
        f"The comparison observed {narrow['measured_active_event_entries']:,} active catastrophe head-row exposures "
        f"at Huber 1. The minimum C=10 saturation margin was "
        f"{_fmt(narrow['minimum_c10_margin'])}, and the common sufficient penalty bound on the observed path was "
        f"{_fmt(narrow['sufficient_penalty_lower_bound'])}. The C=20/3 margin was "
        f"{_fmt(narrow['minimum_c20_over_3_margin'])} as a solver-only diagnostic. "
        "The bound includes equality at the positive kink and is conditional on the observed common path, "
        "fixed inputs and arithmetic. It provides no floating-point guarantee for arbitrarily large "
        "draws or different 04B datasets. [Proof](../PROOF.md) · [Exposure](head_exposure.csv) · "
        "[Step comparisons](step_comparisons.csv) · [First discrepancies](first_mismatches.csv) · "
        "[Archive parity](archival_parity.csv)", "",
        f"Huber 64 showed different first active event derivatives on "
        f"{wide['blocks_with_first_event_derivative_difference']} blocks, different raw gradients on "
        f"{wide['blocks_with_raw_gradient_difference']}, post-clip gradients on "
        f"{wide['blocks_with_post_clip_gradient_difference']}, and Adam states or counters on "
        f"{wide['blocks_with_adam_difference']}. Across recorded active residuals, "
        f"{_fmt(wide10['quadratic_proportion'])} at −10 and {_fmt(wide40['quadratic_proportion'])} at −40 "
        f"were at or inside the quadratic boundary. Maximum residual magnitudes were "
        f"{_fmt(wide10['max_active_residual'])} and {_fmt(wide40['max_active_residual'])}. "
        f"Global norm clipping rescaled gradients on {wide10['global_clip_steps']:,} "
        f"and {wide40['global_clip_steps']:,} recorded updates. The control table links each first active "
        "target and derivative to the batch norm and first downstream difference. "
        "[Control evidence](control.csv)", "",
        "## Did the decisions and reward lost change?", "",
        _cutoff_response(1, narrow), "", _cutoff_response(64, wide), "",
        f"Revaluing the archived −10 acting Huber 1 policies in the −40 game gave mean whole-policy loss "
        f"{_fmt(_mean(old_cross))} across {len(old_cross)} policies. Whole-policy loss for a fixed always-advance "
        f"policy in the −40 game is {policy_loss_advance40:.6f}. The cross-scores hold the policies fixed and "
        "the paired endpoints score each actual learned policy in its own game. Target policies are hypothetical. "
        "[Fixed-policy cross-scores](fixed_policy_cross_scores.csv) · [All fitted policies](case_policies.csv)", "",
        "## Paired acting policies at the endpoint", "",
        "G is the float32 advance-minus-safe mean Q gap. The action cells give the start and the number of heads "
        "supporting it. Ten votes indicate unanimity. An asterisk marks an incorrect start. "
        "The loss columns score all four actions of each policy "
        "in its own true game. A dash marks unavailable evidence.", "",
        "| Cutoff | Block | G at −10 | G at −40 | ΔG | Start at −10 | Start at −40 | Loss at −10 | Loss at −40 |",
        "|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in rows:
        starts = [
            f"{row[f'action_{cost}']} ({row[f'support_votes_{cost}']})"
            + (r"\*" if row[f"correct_start_{cost}"] is False else "")
            if row[f"action_{cost}"] is not None else "—" for cost in COSTS
        ]
        cell = (row["block"], _fmt(row["gap_10"]), _fmt(row["gap_40"]), _fmt(row["delta_gap_40_minus_10"]),
                *starts, _fmt(row["whole_policy_loss_10"]), _fmt(row["whole_policy_loss_40"]))
        lines.append("| " + " | ".join(map(str, (row["cutoff"], *cell))) + " |")
    lines += ["", "[Paired table source](paired_online.csv) · [Pair completion and exposure](pair_status.csv)", "",
              "## Masked ideals and what identical outputs imply", ""]
    for cutoff, stats in ((1, narrow), (64, wide)):
        first, second = (stats["costs"][str(cost)] for cost in COSTS)
        lines += [
            f"At Huber {cutoff}, masked advancing starts on blocks with fitted endpoints were "
            f"{first['masked_ideal_advance_on_available_endpoints']} at −10 and "
            f"{second['masked_ideal_advance_on_available_endpoints']} at −40. "
            "The fitted minus masked start gaps had mean absolute values "
            f"{_fmt(first['mean_abs_gap_error'])} and {_fmt(second['mean_abs_gap_error'])}.",
            "",
        ]
    lines += [
        "Huber 20 is an analytic control. It can clip the larger penalty. Frozen ideal decisions average masked "
        "Q values and use the archived absolute tie tolerance of 1e−10. Fitted decisions use the first argmax of the "
        "float32 mean, so exact fitted ties choose safe. [Masked ensemble ideals](../masked_ideal_ensembles.csv) · "
        "[Population ideals](../population_ideal.csv) · [Linear policy values](../oracle_policies.csv)", "",
        "For a pair with identical outputs and opposite optimal starts, a rule seeing only those outputs and using the same mapping in both "
        "games must assign the same action and acceptance decision. At equal game weights, a common action is "
        "wrong in exactly one game because the optimal starts differ. Any nonempty subset of such pairs accepted "
        "symmetrically still has one wrong start out of two accepted games per pair. A randomized rule with the "
        "same output-conditioned distribution and no information about game identity has the same 50% expected "
        "error among accepted games under this equal weighting. Abstaining from both games reduces coverage. "
        "With zero coverage, conditional error is undefined. A rule that sees raw rewards or environment identity "
        "can distinguish the interventions.", "",
        "The ten blocks are reused comparisons. Heads and updates are repeated observations. Vote counts report "
        "support for the selected action. Results concern the measured finite training paths. "
        "[Source hashes and regeneration](summary.json)",
    ]
    if summary["archive_baseline_mismatch_rows"]:
        lines += ["", "Some historical reproductions failed exact archive comparison. These differences are recorded "
                  "separately from the new pair comparisons. [Archive parity](archival_parity.csv)"]
    if any(item["completed_pairs"] != item["planned_pairs"] for item in (narrow, wide)):
        lines += ["", "This handoff contains partial results. Counts and scores use the available evidence and "
                  "the missing planned blocks remain in the tables. [Pair status](pair_status.csv)"]
    return "\n".join(lines) + "\n"


def _validate_run_inputs(meta: dict, arrays: dict, record: dict, plan: dict) -> None:
    completed = int(meta["optimizer_steps"])
    checkpoints = [step for step in plan["checkpoints"] if step <= completed]
    np.testing.assert_array_equal(arrays["checkpoint_updates"], checkpoints)
    np.testing.assert_array_equal(arrays["trace_updates"], np.arange(plan["trace_start"], completed + 1))
    np.testing.assert_array_equal(arrays["costs"], COSTS)
    if (completed != len(arrays["step_updates"]) or arrays["cutoff"].item() != plan["cutoff"]
            or any(meta[key] != value for key, value in plan.items()) or meta["input_checks_verified"] is not True
            or meta["status"] not in {"completed", "partial_failure"}
            or meta["initial_sha256"] != record["initial_sha256"] or meta["rng_unchanged"] is not True):
        raise ValueError(f"trace timing, initial outputs, or seed use differs for {plan['pair_id']}")
    for observed, expected in (
        ("observed_prefix_sha256", "expected_prefix_sha256"),
        ("observed_reward_independent_sha256", "expected_reward_independent_sha256"),
    ):
        values = {str(cost): {str(step): record["checks"][expected][str(cost)][str(step)] for step in checkpoints}
                  for cost in COSTS}
        if meta[observed] != values:
            raise ValueError(f"observed consumption differs for {plan['pair_id']}: {observed}")
    for prefix, indices, n_states in (
        ("q", checkpoints, 5), ("start_q", arrays["trace_updates"], None),
    ):
        shape = ((2, len(indices), HEADS, n_states, 2) if n_states
                 else (2, len(indices), HEADS, 2))
        for name in NETWORKS:
            values = arrays[f"{name}_{prefix}"]
            if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"invalid saved {name} {prefix} predictions for {plan['pair_id']}")
    for field in ("step_gradient_norm", "step_clip_coefficient", "step_max_active_residual", "step_loss"):
        if arrays[field].shape != (completed, len(COSTS)) or not np.isfinite(arrays[field]).all():
            raise ValueError(f"invalid diagnostic {field} for {plan['pair_id']}")


def regenerate(root: Path, destination: Path, *, compare: Path | None = None) -> dict:
    """Rebuild identical tables and decisions using frozen sources and compact pair receipts."""
    from src.cliff_trap_boundary_d4_inputs import checked_pair, load_protocol

    root, destination = Path(root), Path(destination)
    protocol, protocol_digest = load_protocol(root)
    freeze_commit = None if protocol["smoke"] else _read_json(root / "PRE_TRAINING_REVISION.json")["freeze_commit"]
    models = protocol["blocks"]
    archived = (_frozen_source(root, protocol, "archive_baselines.npz") if not protocol["smoke"] else None)
    archive_index = ({job_id: index for index, job_id in enumerate(archived["job_id"].tolist())}
                     if archived is not None else {})
    forecasts = _frozen_source(root, protocol, "masked_ideal_q.npz")
    config = _read_json(root / "resolved_config.json")
    oracles, _ = true_policy_oracles()
    if protocol["smoke"]:
        oracles = {cost: solve_policies(make_cliff_trap(catastrophe_prob=models[0]["p"], catastrophe_mean=cost,
                                                      loss_distribution="constant")) for cost in COSTS}
    block_index = {row["base_block"]: row for row in models}
    forecast_index = {key: index for index, key in enumerate(forecasts["block"].tolist())}
    if (sorted(forecast_index) != sorted(block_index)
            or len(forecast_index) != len(forecasts["block"])):
        raise ValueError("masked ideal blocks differ from the frozen plan")
    if archived is not None and (
        archive_index.keys() != {row["archive_job_id"] for row in models}
        or len(archive_index) != len(archived["job_id"])
    ):
        raise ValueError("archived baseline jobs differ from the frozen plan")
    cutoff_index = {key: index for index, key in enumerate(forecasts["cutoff"].tolist())}
    np.testing.assert_array_equal(forecasts["cost"], COSTS)
    pair_root = root / "pairs"
    ids = {plan["pair_id"] for plan in protocol["pairs"]}
    if pair_root.is_dir():
        extra = {item.name for item in pair_root.iterdir() if not item.name.startswith(".")} - ids
        if extra:
            raise ValueError(f"unexpected pair entries: {sorted(extra)}")
    training_status = root / "training_status.json"
    execution_failures = {row["pair_id"]: row for row in _read_json(training_status)["pairs"]
                          if row["status"] == "execution_failure"} if training_status.is_file() else {}

    cases, pairs, cross_scores, steps, mismatches, heads, control, parity = ([] for _ in range(8))
    input_hashes = {
        "frozen_protocol_sha256": protocol_digest, "freeze_commit": freeze_commit,
        "frozen_sources": {key: protocol["files_sha256"][key] for key in (
            "archive_baselines.npz", "masked_ideal_q.npz", "oracle_verification.json", "resolved_config.json",
        ) if key in protocol["files_sha256"]},
        "pair_receipts_sha256": {},
    }
    for plan in protocol["pairs"]:
        block, cutoff = plan["base_block"], plan["cutoff"]
        record = block_index[block]
        common = {"block": block, "cutoff": cutoff, "pair_id": plan["pair_id"], "dataset_id": record["dataset_id"]}
        location = pair_root / plan["pair_id"]
        endpoints = None
        if location.is_dir():
            meta = checked_pair(location, protocol_sha256=protocol_digest, freeze_commit=freeze_commit,
                                input_check=record["checks"])
            arrays = _read_npz(location / "trace.npz")
            _validate_run_inputs(meta, arrays, record, plan)
            per_step, first, status = _read_step_summary(meta, arrays, plan["checkpoints"][-1])
            status.update(
                **common, status=meta["status"], verified_inputs=True,
                first_failure_step=meta["failure"]["step"] if meta["failure"] else None,
                first_failure_cost=meta["failure"]["cost"] if meta["failure"] else None,
                first_failure_reason=meta["failure"]["reason"] if meta["failure"] else None,
            )
            eligible = cutoff == 1 and status["complete_steps"] and status["active_event_entries"] > 0
            status["primary_identity"] = status["exact_update_identity"] if eligible else None
            pairs.append(status)
            steps.extend({**common, **row} for row in per_step)
            mismatches.extend({**common, **row} for row in first)
            heads.extend({**common, **{key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                                      for key, value in row.items()}} for row in meta["head_exposure"])
            control.append({**common, **_control_summary(arrays, status, config["agent"]["grad_clip"])})
            input_hashes["pair_receipts_sha256"][plan["pair_id"]] = file_sha256(location / "receipt.json")
            if status["complete_steps"]:
                endpoints = {network: arrays[f"{network}_q"][:, -1] for network in NETWORKS}
            if cutoff == 1 and archived is not None:
                parity.extend({**common, **row} for row in _compare_baseline(
                    arrays, archived, archive_index[record["archive_job_id"]], plan["checkpoints"],
                ))
        else:
            failure = execution_failures.get(plan["pair_id"], {})
            pairs.append({**common, "status": failure.get("status", "missing"),
                          "first_failure_reason": failure.get("message"), "steps_compared": 0,
                          "verified_inputs": False})
        if cutoff == 1 and archived is not None:
            aidx = archive_index[record["archive_job_id"]]
            for network, field in zip(NETWORKS, ("q_samples", "target_q_samples"), strict=True):
                policy = _fitted_policy(archived[field][aidx, -1])[0]
                cross_scores.append({**common, "source": "04D3_archived_huber1", "readout": network,
                                     "original_cost": 10, "scoring_cost": 40, **_policy_score(policy, oracles[40])})
        midx = forecast_index[block]
        for cost_index, network in product(range(len(COSTS)), NETWORKS):
            cost = COSTS[cost_index]
            row = {**common, "cost": cost, "readout": network, "acting_policy": network == "online",
                   "update": plan["checkpoints"][-1], "status": "unavailable"}
            if endpoints is not None:
                metrics = fitted_case(endpoints[network][cost_index], forecasts["q"][midx, cost_index, cutoff_index[cutoff]],
                                      forecasts["supported"][midx], oracles[cost])
                row.update(status="available", **metrics)
                if cost == 10:
                    cross_scores.append({**common, "source": "04D4_fitted_c10", "readout": network,
                                         "original_cost": 10, "scoring_cost": 40,
                                         **_policy_score(metrics["policy"], oracles[40])})
            cases.append(row)

    row_pairs = _rows_by_pair(cases, pairs)
    summary = {
        **_summarize(pairs, row_pairs, control, parity), "inputs": input_hashes, "smoke": protocol["smoke"],
        "masked_advance_counts_by_cutoff_cost10_then_cost40": _read_json(root / "oracle_verification.json")[
            "masked_advance_counts_by_cutoff_cost10_then_cost40"
        ],
    }
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("analysis destination must be fresh or empty")
    destination.mkdir(parents=True, exist_ok=True)
    identifying = ("block", "cutoff", "pair_id", "dataset_id")
    for name, rows, fields in (
        ("case_policies.csv", cases, (*identifying, "cost", "readout", "status")),
        ("paired_online.csv", row_pairs, ("block", "cutoff", "status")),
        ("fixed_policy_cross_scores.csv", cross_scores, (*identifying, "source", "readout", "scoring_cost", "policy")),
        ("pair_status.csv", pairs, (*identifying, "status")),
        ("step_comparisons.csv", steps, (*identifying, "component")),
        ("first_mismatches.csv", mismatches, (*identifying, "component", "step", "tensor", "coordinate")),
        ("head_exposure.csv", heads, (*identifying, "head")),
        ("control.csv", control, (*identifying, "first_active_step")),
        ("archival_parity.csv", parity, (*identifying, "array", "window")),
    ):
        _write_table(destination / name, rows, fields)
    (destination / "NOTE.md").write_text(_note(summary, row_pairs, cross_scores, oracles), encoding="utf-8")
    summary["table_and_note_sha256"] = {name: file_sha256(destination / name)
                                       for name in OUTPUT_FILES if name != "summary.json"}
    write_json(destination / "summary.json", summary)
    if compare is not None:
        for name in OUTPUT_FILES:
            if (destination / name).read_bytes() != (Path(compare) / name).read_bytes():
                raise ValueError(f"independent regeneration differs for {name}")
    return summary
