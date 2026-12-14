"""Analyze the frozen replay boundary experiment without training any models."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay_eval import cliff_trap_policy_values


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_CUTOFFS = (5.0, 5.5, 6.0, 6.5, 6.7, 7.0)
CONTROLLED_CUTOFFS = (6.0, 6.5, 6.7)
TIE_TOLERANCE = 1e-10


def write_rows(path: Path, rows: list[dict], *, fields: tuple[str, ...] = ()) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else fields)
        writer.writeheader()
        writer.writerows(rows)


def group_rows(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    by_group = defaultdict(list)
    for row in rows:
        by_group[tuple(row[key] for key in keys)].append(row)
    return dict(by_group)


def sign(gap: float | None, tolerance: float = TIE_TOLERANCE) -> int | None:
    if gap is None:
        return None
    return int(gap > tolerance) - int(gap < -tolerance)


def decision(q: np.ndarray, *, empirical: bool = False) -> dict:
    """Choose by signed mean-Q gap and separately count each head's argmax vote."""
    heads = q.ndim == 3
    if not np.isfinite(q).all():
        return dict(gap=None, action=None, advance_votes=None, safe_votes=None, confidence=None)
    means = q.mean(axis=0) if heads else q
    gap = float(means[0, 1] - means[0, 0])
    tolerance = TIE_TOLERANCE if empirical else 0.0
    action = int(gap > tolerance)
    votes = None if not heads else q[:, 0, 1] - q[:, 0, 0] > tolerance
    return dict(gap=gap, action=action,
                advance_votes=None if votes is None else int(votes.sum()),
                safe_votes=None if votes is None else int((~votes).sum()),
                confidence=None if votes is None else float(np.mean(votes == action)))


def _prefix(prefix: str, fields: dict) -> dict:
    return {f"{prefix}_{name}": value for name, value in fields.items()}


def _fit_error(fit: float, ideal: float | None) -> float | None:
    return None if ideal is None else fit - ideal


def _job_metadata(job: dict) -> dict:
    return {key: job.get(key) for key in ("job_id", "dataset_id", "arm", "architecture", "block", "mask_design",
                                          "loss_type", "huber_delta", "generating_p", "event_count",
                                          "hazard_count", "requested_count", "order", "evaluation_probability")}


def read_endpoints(archive: Path, output: Path, protocol: dict) -> tuple[list[dict], dict, list[dict]]:
    """Join frozen forecasts with learned head and residual arrays exactly once per endpoint."""
    jobs = protocol["jobs"]
    with np.load(archive / "forecasts.npz", allow_pickle=False) as file:
        raw_forecasts = dict(file)
    np.testing.assert_array_equal(raw_forecasts["job_id"], [job["job_id"] for job in jobs])
    results, tail_rows = [], []
    packed = defaultdict(list)
    for idx, job in enumerate(jobs):
        meta = _job_metadata(job)
        job_id = job["job_id"]
        with np.load(archive / "shards" / f"{job_id}.npz", allow_pickle=False) as file:
            data = dict(file)
        updates = data["updates"]
        np.testing.assert_array_equal(updates, job["checkpoints"], err_msg=f"{job_id} checkpoints")
        pooled_q, masked_q = raw_forecasts["pooled_q"][idx], raw_forecasts["masked_q"][idx]
        n_head = len(data["head_hazard_count"])
        shape = (len(updates), n_head, *pooled_q.shape)
        if data["q_samples"].shape != shape or masked_q.shape != shape[1:] or not np.isfinite(data["q_samples"]).all():
            raise ValueError(f"{job_id} has incomplete or nonfinite fitted Q samples")
        pooled = decision(pooled_q, empirical=True)
        masked = decision(masked_q, empirical=True)
        for endpoint, update in enumerate(updates):
            arrays = {key: data[key][endpoint] for key in (
                "q_samples", "backup_residuals", "head_hazard_replay_count", "head_event_replay_count",
                "hazard_replay_count", "event_replay_count", "residual_linear_count", "residual_total_count",
                "gradient_clipped_count", "backup_scores", "target_q_samples", "head_replay_count", "replay_count",
                "gradient_norm_max",
            )}
            learned = decision(arrays["q_samples"])
            head_sup_norm = np.max(np.abs(arrays["backup_residuals"]), axis=(1, 2))
            head_score_norm = np.max(np.abs(arrays["backup_scores"]), axis=(1, 2))
            total_residuals = int(arrays["residual_total_count"])
            linear_count = int(arrays["residual_linear_count"])
            hazard_draws, event_draws = int(arrays["hazard_replay_count"]), int(arrays["event_replay_count"])
            results.append({
                **meta, "updates": int(update),
                **_prefix("pooled", pooled), **_prefix("masked", masked), **_prefix("learned", learned),
                "learned_minus_pooled_gap": _fit_error(learned["gap"], pooled["gap"]),
                "learned_minus_masked_gap": _fit_error(learned["gap"], masked["gap"]),
                "masked_undefined_heads": int(np.count_nonzero(~np.isfinite(masked_q).all(axis=(1, 2)))),
                "empirical_backup_residual_max": float(np.max(head_sup_norm)) if np.isfinite(head_sup_norm).all() else None,
                "empirical_backup_residual_mean_head_max": (float(np.mean(head_sup_norm))
                                                            if np.isfinite(head_sup_norm).all() else None),
                "empirical_score_residual_max": float(np.max(head_score_norm)) if np.isfinite(head_score_norm).all() else None,
                "observed_event_frequency": meta["event_count"] / meta["hazard_count"] if meta["hazard_count"] else None,
                "replay_count": int(arrays["replay_count"]), "hazard_replay_count": hazard_draws,
                "event_replay_count": event_draws,
                "replay_event_frequency": event_draws / hazard_draws if hazard_draws else None,
                "residual_linear_count": linear_count if linear_count >= 0 else None,
                "residual_total_count": total_residuals if total_residuals >= 0 else None,
                "residual_linear_fraction": linear_count / total_residuals if total_residuals > 0 else None,
                "gradient_clipped_count": int(arrays["gradient_clipped_count"]),
                "gradient_norm_max": float(arrays["gradient_norm_max"]),
            })
            packed["job_id"].append(job_id)
            packed["updates"].append(update)
            for name, value in {
                **arrays, "pooled_q": pooled_q, "masked_q": masked_q, "head_backup_residual_sup_norm": head_sup_norm,
                "head_backup_score_sup_norm": head_score_norm, "head_pair_support": data["head_pair_support"],
                "head_hazard_count": data["head_hazard_count"], "head_event_count": data["head_event_count"],
            }.items():
                packed[name].append(value)
        if job["arm"] == "order":
            tail = data["start_gap_tail"]
            if tail.shape != (500,) or not np.isfinite(tail).all():
                raise ValueError(f"{job_id} must include 500 final-update start gaps")
            last = int(updates[-1])
            # The tail uses torch.mean on a one-state forward, while the saved
            # endpoint uses NumPy on the full Q grid. Compare at float32 scale.
            start_q = data["q_samples"][-1, :, 0, :]
            q_scale = max(1.0, float(np.abs(start_q).max()))
            reduction_atol = 2 * n_head * np.finfo(start_q.dtype).eps * q_scale
            np.testing.assert_allclose(tail[-1], results[-1]["learned_gap"], rtol=0,
                                       atol=reduction_atol, err_msg=f"{job_id} last-update start gap")
            np.testing.assert_array_equal(data["start_gap_tail_updates"], np.arange(last - len(tail) + 1, last + 1),
                                          err_msg=f"{job_id} final update window")
            tail_rows.extend({**meta, "updates": update, "learned_gap": float(gap), "learned_action": int(gap > 0.0)}
                             for update, gap in zip(range(last - len(tail) + 1, last + 1), tail, strict=True))
    arrays = {name: np.asarray(values) for name, values in packed.items()}
    if any(len(values) != len(results) for values in arrays.values()):
        raise ValueError("a learned checkpoint array is missing from one or more shards")
    arrays["learned_head_start_gaps"] = arrays["q_samples"][:, :, 0, 1] - arrays["q_samples"][:, :, 0, 0]
    arrays["learned_head_start_actions"] = (arrays["learned_head_start_gaps"] > 0.0).astype(np.int8)
    arrays["masked_head_start_gaps"] = arrays["masked_q"][:, :, 0, 1] - arrays["masked_q"][:, :, 0, 0]
    arrays["masked_head_start_actions"] = np.where(
        np.isfinite(arrays["masked_head_start_gaps"]), arrays["masked_head_start_gaps"] > TIE_TOLERANCE, -1,
    ).astype(np.int8)
    np.savez_compressed(output / "endpoint_predictions.npz", **arrays)
    write_rows(output / "endpoints.csv", results)
    return results, arrays, tail_rows


def _strict_pair_grid(rows: list[dict], architecture: str) -> list[list[dict]]:
    selected = [row for row in rows if row["architecture"] == architecture]
    groups = group_rows(selected, ("block",))
    if len(groups) != 20:
        raise ValueError(f"{architecture} primary analysis requires exactly 20 independent blocks")
    result = []
    for block, points in sorted(groups.items()):
        points = sorted(points, key=lambda row: row["huber_delta"])
        if tuple(row["huber_delta"] for row in points) != PRIMARY_CUTOFFS:
            raise ValueError(f"{architecture} block {block[0]} has missing or duplicate cutoff rows")
        result.append(points)
    return result


def analyze_primary(endpoints: list[dict], output: Path, rules: dict) -> dict:
    rows = [row for row in endpoints if row["arm"] == "primary" and row["updates"] == 3000]
    common_cutoff = float(rules["common_cutoff"])
    seed = int(rules.get("bootstrap_seed", 2026121205))
    resamples = int(rules["bootstrap_replicates"])
    rng = np.random.default_rng(seed)
    block_draws = rng.integers(0, 20, size=(resamples, 20))
    fields = ("pooled_miss", "masked_miss", "common_miss", "pooled_masked_predictors_disagree",
              "common_masked_predictors_disagree", "common_pooled_predictors_disagree",
              "pooled_minus_masked", "common_minus_masked")
    score_rows, block_rows, summary = [], [], {}
    for architecture in ("dqn", "table"):
        grids = _strict_pair_grid(rows, architecture)
        architecture_rows = []
        for grid in grids:
            raw = []
            for row in grid:
                learned, pooled, masked = (row[key] for key in ("learned_action", "pooled_action", "masked_action"))
                common = int(common_cutoff - row["huber_delta"] > TIE_TOLERANCE)
                pooled_miss = None if pooled is None else int(learned != pooled)
                masked_miss = None if masked is None else int(learned != masked)
                common_miss = int(learned != common)
                raw.append({
                    **row, "common_cutoff": common_cutoff, "common_action": common,
                    "pooled_miss": pooled_miss, "masked_miss": masked_miss, "common_miss": common_miss,
                    "pooled_masked_predictors_disagree": None if pooled is None or masked is None else int(pooled != masked),
                    "common_masked_predictors_disagree": None if masked is None else int(common != masked),
                    "common_pooled_predictors_disagree": None if pooled is None else int(common != pooled),
                    "pooled_minus_masked": None if pooled_miss is None or masked_miss is None else pooled_miss - masked_miss,
                    "common_minus_masked": None if masked_miss is None else common_miss - masked_miss,
                })
            score_rows.extend(raw)
            block_scores = {"architecture": architecture, "block": grid[0]["block"], "cutoffs": len(grid),
                            **{name: _complete_mean(raw, name) for name in fields}}
            block_rows.append(block_scores)
            architecture_rows.append(block_scores)
        summary[architecture] = {"blocks": len(grids), "rows": sum(len(grid) for grid in grids),
                                 **{name: _complete_mean(architecture_rows, name) for name in fields},
                                 "blocks_undefined_for_primary": sum(
                                     row["pooled_minus_masked"] is None for row in architecture_rows
                                 )}
        for name in ("pooled_minus_masked", "common_minus_masked"):
            interval = None
            if summary[architecture][name] is not None:
                block_values = np.asarray([row[name] for row in architecture_rows])
                estimates = block_values[block_draws].mean(axis=1)
                interval = np.quantile(estimates, (0.025, 0.975), method="linear").tolist()
            summary[architecture][f"{name}_paired_95_percentile_ci"] = interval
    write_rows(output / "ordinary_k16_primary_runs.csv", score_rows)
    write_rows(output / "ordinary_k16_primary_blocks.csv", block_rows)
    cutoff_rows = [{"architecture": architecture, "huber_delta": cutoff, "blocks": len(rows),
                    **{name: _complete_mean(rows, name) for name in fields}}
                   for (architecture, cutoff), rows in group_rows(score_rows, ("architecture", "huber_delta")).items()]
    write_rows(output / "ordinary_k16_primary_by_cutoff.csv", cutoff_rows)
    return {"cutoffs": list(PRIMARY_CUTOFFS), "common_cutoff": common_cutoff,
            "bootstrap_seed": seed, "bootstrap_resamples": resamples, "architectures": summary}


def _mean(rows: list[dict], field: str) -> float:
    return float(np.mean([row[field] for row in rows]))


def _complete_mean(rows: list[dict], field: str) -> float | None:
    return None if any(row[field] is None for row in rows) else _mean(rows, field)


def analyze_controlled(endpoints: list[dict], output: Path) -> dict:
    relevant = [row for row in endpoints if row["arm"] in {"primary", "controlled"}
                and row["huber_delta"] in CONTROLLED_CUTOFFS]
    lookup = {(row["arm"], row["architecture"], row["block"], row["huber_delta"], row["updates"]): row
              for row in relevant}
    if len(lookup) != len(relevant):
        raise ValueError("controlled contrast has duplicate paired endpoints")
    paired = []
    for row in relevant:
        if row["arm"] != "controlled":
            continue
        ordinary = lookup[("primary", row["architecture"], row["block"], row["huber_delta"], row["updates"])]
        fields = ("learned_gap", "learned_action", "learned_advance_votes", "learned_confidence", "pooled_gap",
                  "masked_gap", "masked_action", "learned_minus_pooled_gap", "learned_minus_masked_gap")
        paired.append({
            "architecture": row["architecture"], "block": row["block"], "huber_delta": row["huber_delta"],
            "updates": row["updates"], "ordinary_job_id": ordinary["job_id"], "controlled_job_id": row["job_id"],
            **_prefix("ordinary", {name: ordinary[name] for name in fields}),
            **_prefix("controlled", {name: row[name] for name in fields}),
            "controlled_minus_ordinary_learned_gap": row["learned_gap"] - ordinary["learned_gap"],
            "ordinary_advance_controlled_safe": ordinary["learned_action"] == 1 and row["learned_action"] == 0,
            "ordinary_safe_controlled_advance": ordinary["learned_action"] == 0 and row["learned_action"] == 1,
        })
    write_rows(output / "controlled_ordinary_pairs.csv", paired)

    within = []
    for first in relevant:
        if first["huber_delta"] != 6.5:
            continue
        identity = {key: first[key] for key in ("arm", "architecture", "block", "updates")}
        key = (first["arm"], first["architecture"], first["block"], 6.7, first["updates"])
        if key not in lookup:
            continue  # Only 6.5 was extended to 12,000 updates.
        second = lookup[key]
        fields = ("job_id", "learned_gap", "learned_action", "learned_advance_votes", "pooled_gap", "masked_gap",
                  "learned_minus_pooled_gap", "learned_minus_masked_gap")
        within.append({
            **identity, **_prefix("d6_5", {name: first[name] for name in fields}),
            **_prefix("d6_7", {name: second[name] for name in fields}),
            "d6_7_minus_d6_5_learned_gap": second["learned_gap"] - first["learned_gap"],
            "d6_5_advance_d6_7_safe": first["learned_action"] == 1 and second["learned_action"] == 0,
            "d6_5_safe_d6_7_advance": first["learned_action"] == 0 and second["learned_action"] == 1,
        })
    write_rows(output / "controlled_and_ordinary_adjacent_pairs.csv", within)

    summary, within_summary = [], []
    for keys, rows in group_rows([row for row in paired if row["updates"] == 3000],
                                 ("architecture", "huber_delta")).items():
        architecture, cutoff = keys
        summary.append({
            "architecture": architecture, "huber_delta": cutoff, "blocks": len(rows),
            "pooled_ideal_gap": _mean(rows, "ordinary_pooled_gap"),
            "ordinary_mean_gap": _mean(rows, "ordinary_learned_gap"),
            "controlled_mean_gap": _mean(rows, "controlled_learned_gap"),
            "ordinary_mean_fitting_error": _mean(rows, "ordinary_learned_minus_pooled_gap"),
            "controlled_mean_fitting_error": _mean(rows, "controlled_learned_minus_pooled_gap"),
            "mean_paired_gap_difference": _mean(rows, "controlled_minus_ordinary_learned_gap"),
            "ordinary_advance_controlled_safe": sum(row["ordinary_advance_controlled_safe"] for row in rows),
            "ordinary_safe_controlled_advance": sum(row["ordinary_safe_controlled_advance"] for row in rows),
        })
    for keys, rows in group_rows([row for row in within if row["updates"] == 3000], ("arm", "architecture")).items():
        within_summary.append({
            "arm": keys[0], "architecture": keys[1], "blocks": len(rows),
            "mean_paired_gap_difference": _mean(rows, "d6_7_minus_d6_5_learned_gap"),
            "d6_5_advance_d6_7_safe": sum(row["d6_5_advance_d6_7_safe"] for row in rows),
            "d6_5_safe_d6_7_advance": sum(row["d6_5_safe_d6_7_advance"] for row in rows),
        })
    write_rows(output / "controlled_ordinary_summary_3000.csv", summary)
    write_rows(output / "controlled_and_ordinary_adjacent_summary_3000.csv", within_summary)
    extended = {row["job_id"] for row in relevant if row["updates"] == 12_000}
    extended_rows = [row for row in relevant if row["job_id"] in extended]
    write_rows(output / "extended_650_fits.csv", extended_rows)
    return {"paired_3000": summary, "adjacent_3000": within_summary, "extended_jobs": len(extended)}


def scan_grid(points: list[tuple[float, float | None]], tolerance: float) -> dict:
    """Mark strict adjacent brackets and ties without inferring a single switch."""
    if any(first[0] >= second[0] for first, second in zip(points, points[1:])):
        raise ValueError("crossing grids require distinct increasing points")
    signs = [sign(gap, tolerance) for _, gap in points]
    brackets = []
    increasing = 0
    for (lo, lower_gap), (hi, upper_gap), before, after in zip(points, points[1:], signs, signs[1:]):
        if lower_gap is None or upper_gap is None:
            continue
        if upper_gap - lower_gap > tolerance:
            increasing += 1
        if before * after == -1:
            direction = "advance_to_safe" if before == 1 else "safe_to_advance"
            brackets.append((lo, hi, lower_gap, upper_gap, direction))
    ties = [(x, x, gap, gap, "tie") for (x, gap), direction in zip(points, signs, strict=True) if direction == 0]
    undefined = sum(direction is None for direction in signs)
    return {"brackets": sorted([*brackets, *ties]), "strict_brackets": len(brackets),
            "ties": len(ties), "reverse_crossings": sum(item[-1] == "safe_to_advance" for item in brackets),
            "increasing_adjacent_gaps": increasing, "undefined_points": undefined,
            "unresolved": not brackets, "all_advance": bool(signs) and all(direction == 1 for direction in signs),
            "all_safe": bool(signs) and all(direction == -1 for direction in signs)}


def analyze_crossings(endpoints: list[dict], output: Path) -> dict:
    axes = {"primary": "huber_delta", "controlled": "huber_delta", "event_count": "requested_count",
            "natural": "generating_p"}
    groups, bracket_rows = [], []
    for arm, x_field in axes.items():
        selected = [row for row in endpoints if row["arm"] == arm]
        keys = ("architecture", "block", "updates")
        if arm in {"event_count", "natural"}:
            keys += ("loss_type", "huber_delta")
        for group, rows in group_rows(selected, keys).items():
            group_meta = {"arm": arm, "x_field": x_field, "loss_type": "huber", "huber_delta": None,
                          **dict(zip(keys, group, strict=True))}
            rows = sorted(rows, key=lambda row: row[x_field])
            by_x = {row[x_field]: row for row in rows}
            for predicted in ("learned", "pooled", "masked"):
                points = [(row[x_field], row[f"{predicted}_gap"]) for row in rows]
                result = scan_grid(points, 0 if predicted == "learned" else TIE_TOLERANCE)
                meta = {**group_meta, "estimator": predicted}
                for lo, hi, lo_gap, hi_gap, direction in result.pop("brackets"):
                    bracket_rows.append({
                        **meta, "lower": lo, "upper": hi, "lower_gap": lo_gap, "upper_gap": hi_gap,
                        "direction": direction, "lower_job_id": by_x[lo]["job_id"], "upper_job_id": by_x[hi]["job_id"],
                        "lower_observed_events": by_x[lo]["event_count"], "upper_observed_events": by_x[hi]["event_count"],
                    })
                groups.append({**meta, "points": len(points), "first_x": points[0][0], "last_x": points[-1][0],
                               "first_gap": points[0][1], "last_gap": points[-1][1], **result})
    write_rows(output / "crossing_brackets.csv", bracket_rows, fields=(
        "arm", "x_field", "loss_type", "huber_delta", "architecture", "block", "updates", "estimator",
        "lower", "upper", "lower_gap", "upper_gap", "direction", "lower_job_id", "upper_job_id",
        "lower_observed_events", "upper_observed_events",
    ))
    write_rows(output / "crossing_groups.csv", groups)
    summaries = []
    keys = ("arm", "architecture", "updates", "loss_type", "huber_delta", "estimator")
    count_fields = ("strict_brackets", "ties", "reverse_crossings", "increasing_adjacent_gaps", "undefined_points",
                    "unresolved", "all_advance", "all_safe")
    for key, rows in group_rows(groups, keys).items():
        summaries.append({**dict(zip(keys, key, strict=True)), "groups": len(rows),
                          **{field: sum(row[field] for row in rows) for field in count_fields}})
    write_rows(output / "crossing_summary.csv", summaries)
    return {"bracket_rows": len(bracket_rows), "group_rows": len(groups), "summary": summaries}


def analyze_natural(endpoints: list[dict], arrays: dict[str, np.ndarray], output: Path, environment: dict) -> dict:
    p_values = {row["evaluation_probability"] for row in endpoints if row["arm"] == "natural"}
    games = {}
    for probability in sorted(p_values):
        game = make_cliff_trap(**{**environment, "catastrophe_prob": probability})
        games[probability] = game, *enumerate_expected_return(game)
    natural, representative = [], None
    for i, row in enumerate(endpoints):
        if row["arm"] != "natural":
            continue
        probability = row["evaluation_probability"]
        game, q_star, v_star = games[probability]
        for label, array in (("learned", "q_samples"), ("pooled", "pooled_q"), ("masked", "masked_q")):
            q = arrays[array][i]
            policy = None
            if np.isfinite(q).all():
                q = q if q.ndim == 2 else q.mean(axis=0)
                tolerance = 0.0 if label == "learned" else TIE_TOLERANCE
                policy = (q[:, 1] - q[:, 0] > tolerance).astype(int)
            regret = start_value = loss = correct = None
            if policy is not None:
                value = linear_policy_values(game, policy)
                start_value = float(value[0])
                loss = max(0.0, float(v_star[0]) - start_value)
                regret = max(0.0, float(v_star[0] - q_star[0, policy[0]]))
                correct = regret <= 1e-8
            result = {**row, "estimator": label, "scored_start_action": row[f"{label}_action"],
                      "start_correct": correct, "start_action_regret": regret,
                      "policy_value_loss": loss, "policy_start_value": start_value}
            natural.append(result)
            if (label == "learned" and row["architecture"] == "dqn" and row["updates"] == 3000
                    and (representative is None or loss > representative[0]["policy_value_loss"])):
                representative = result, game, policy, q_star.argmax(axis=1)
    result, game, fitted_policy, optimal_policy = representative
    closed_form_loss = float(cliff_trap_policy_values(game, optimal_policy)[0]
                             - cliff_trap_policy_values(game, fitted_policy)[0])
    np.testing.assert_allclose(closed_form_loss, result["policy_value_loss"], rtol=0.0, atol=1e-8)
    independent_check = {"job_id": result["job_id"], "updates": result["updates"],
                         "true_probability": result["evaluation_probability"],
                         "linear_solve_policy_loss": result["policy_value_loss"],
                         "independent_corridor_policy_loss": closed_form_loss}

    summaries = []
    keys = ("architecture", "loss_type", "huber_delta", "updates", "evaluation_probability", "estimator")
    for key, rows in group_rows(natural, keys).items():
        defined = [row for row in rows if row["start_correct"] is not None]
        summaries.append({
            **dict(zip(keys, key, strict=True)), "datasets": len(rows), "scored": len(defined),
            "correct": sum(row["start_correct"] for row in defined),
            "accuracy": _mean(defined, "start_correct") if defined else None,
            "mean_one_action_regret": _mean(defined, "start_action_regret") if defined else None,
            "mean_policy_loss": _mean(defined, "policy_value_loss") if defined else None,
        })
    write_rows(output / "natural_scores.csv", natural)
    write_rows(output / "natural_score_summary.csv", summaries)
    return {"scores": len(natural), "independent_policy_loss_check": independent_check, "cells": summaries}


def analyze_order(endpoints: list[dict], arrays: dict[str, np.ndarray], tail_rows: list[dict], output: Path,
                  historical: Path) -> dict:
    with (historical / "runs.csv").open(newline="", encoding="utf-8") as file:
        original = {row["dataset_id"]: row for row in csv.DictReader(file) if row["loss"] == "mse"}
    by_job = group_rows(tail_rows, ("job_id",))
    selected = [i for i, row in enumerate(endpoints) if row["arm"] == "order" and row["updates"] == 3000]
    historical_endpoints = [endpoints[i] for i in selected]
    groups = group_rows(historical_endpoints, ("dataset_id", "architecture"))
    expected_orders = {"original", "reverse", "half", "perm1", "perm2"}
    if len(groups) != 4 or len(selected) != 20:
        raise ValueError("historical order diagnostic requires both datasets and architectures")
    references = {}
    for key, rows in groups.items():
        if {row["order"] for row in rows} != expected_orders or len(rows) != len(expected_orders):
            raise ValueError(f"historical order diagnostic is missing an order for {key}")
        references[key] = next(row for row in rows if row["order"] == "original")
    packed_index = {(row["job_id"], row["updates"]): i for i, row in enumerate(endpoints)}
    summaries, reproduced = [], []
    count_fields = ("head_hazard_count", "head_event_count", "hazard_replay_count", "event_replay_count",
                    "head_hazard_replay_count", "head_event_replay_count", "head_replay_count")
    for i in selected:
        row = endpoints[i]
        key = row["dataset_id"], row["architecture"]
        reference = references[key]
        reference_index = packed_index[reference["job_id"], 3000]
        for count in count_fields:
            if count in arrays:
                np.testing.assert_array_equal(arrays[count][i], arrays[count][reference_index],
                                              err_msg=f"{row['job_id']} final replay-preserving {count}")
        tails = np.asarray([point["learned_gap"] for point in by_job[(row["job_id"],)]])
        choices = tails > 0.0
        archived_gap = float(original[row["dataset_id"]]["start_advance_q_gap"])
        archived_action = int(original[row["dataset_id"]]["start_action"])
        delta = row["learned_gap"] - archived_gap if row["architecture"] == "dqn" else None
        summaries.append({
            **row, "archived_dqn_gap": archived_gap, "archived_dqn_action": archived_action,
            "learned_minus_archived_dqn_gap": delta,
            "difference_from_original_order_gap": row["learned_gap"] - reference["learned_gap"],
            "differs_from_original_order_action": row["learned_action"] != reference["learned_action"],
            "last500_gap_mean": float(tails.mean()), "last500_gap_std": float(tails.std()),
            "last500_gap_min": float(tails.min()), "last500_gap_median": float(np.median(tails)),
            "last500_gap_max": float(tails.max()), "last500_advance_fraction": float(choices.mean()),
            "last500_action_changes": int(np.count_nonzero(choices[1:] != choices[:-1])),
        })
        if row["architecture"] == "dqn" and row["order"] == "original":
            reproduced.append({
                "dataset_id": row["dataset_id"], "job_id": row["job_id"], "archived_gap": archived_gap,
                "rerun_gap": row["learned_gap"], "gap_difference": delta, "archived_action": archived_action,
                "rerun_action": row["learned_action"],
                "matches_to_1e_7": abs(delta) <= 1e-7 and row["learned_action"] == archived_action,
            })
    write_rows(output / "historical_order_3000.csv", summaries)
    write_rows(output / "historical_last500.csv", tail_rows)
    return {"rows": len(summaries), "last500_rows": len(tail_rows), "dqn_original_reproduction": reproduced,
            "runs": summaries}


def analyze(archive: Path) -> dict:
    """Analyze the complete frozen archive and save the tables and numerical summary."""
    protocol = json.loads((archive / "protocol.json").read_text(encoding="utf-8"))
    resolved = json.loads((archive / "resolved_config.json").read_text(encoding="utf-8"))
    output = archive / "analysis"
    output.mkdir(exist_ok=True)
    endpoints, arrays, tails = read_endpoints(archive, output, protocol)
    result = {
        "jobs": len(protocol["jobs"]), "endpoints": len(endpoints),
        "primary": analyze_primary(endpoints, output, protocol["analysis"]),
        "controlled": analyze_controlled(endpoints, output),
        "crossings": analyze_crossings(endpoints, output),
        "natural": analyze_natural(endpoints, arrays, output, resolved["environment"]),
        "historical": analyze_order(endpoints, arrays, tails, output, ROOT / protocol["fixed_archive"]),
    }
    temporary = output / "analysis.tmp"
    temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "analysis.json")
    return result
