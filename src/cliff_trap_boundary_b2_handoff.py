"""Training-free 04B2 natural-game and historical replay-order diagnostics."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_analysis import write_rows


ESTIMATORS = {"learned": "q_samples", "pooled": "pooled_q", "masked": "masked_q"}
CASES = ("constructed_n800_k8", "natural_p0.005_n800_r4")
ORDERS = ("original", "reverse", "half", "perm1", "perm2")
ANCHORS = (0.005, 0.020)
SCORE_ATOL = 1e-8


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _unique_index(rows, key, label: str) -> dict:
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"duplicate {label} key: {identity}")
        result[identity] = row
    return result


def _endpoint_key(row: dict) -> tuple[str, int]:
    return row["job_id"], int(row["updates"])


def _verify_keys(actual: dict, expected: set, label: str) -> None:
    if actual.keys() != expected:
        missing = sorted(expected - actual.keys())[:3]
        extra = sorted(actual.keys() - expected)[:3]
        raise ValueError(f"{label} keys differ; examples missing {missing}, extra {extra}")


def _returns(probs, environment: dict) -> dict:
    """Calculate independent start returns from reset cycles and terminal loss."""
    gamma = environment["gamma"]
    safe = environment["safe_reward"]
    success = environment["success_reward"]
    penalty = environment["catastrophe_mean"]
    states = environment["corridor_length"]
    if states != 4 or environment["loss_distribution"] != "constant" or safe <= 0 or not 0 < gamma < 1:
        raise ValueError("renewal check requires the four-state constant-penalty corridor with positive safe reward")

    safe_values = [gamma**depth * safe / (1 - gamma**(depth + 1)) for depth in range(states)]
    games = {}
    for p in probs:
        always_advance = gamma**(states - 1) * ((1 - p) * success - p * penalty)
        always_advance /= 1 - gamma**states * (1 - p)
        best = max(safe_values[0], always_advance)
        q_safe = safe + gamma * best
        q_advance = (1 - p) * (success + gamma * best) - p * penalty
        for _ in range(states - 1):
            q_advance = gamma * max(q_safe, q_advance)
        games[p] = best, (q_safe, q_advance), (*safe_values, always_advance)
    return games


def _score(policy: np.ndarray, game: tuple) -> tuple[int, bool, float, float, float]:
    """Return first action, correctness, first-action regret, whole-policy loss and value."""
    best, optimal_start_actions, cycle_values = game
    start = int(policy[0])
    safe_states = np.flatnonzero(policy == 0)
    stop = int(safe_states[0]) if safe_states.size else len(policy)
    value = cycle_values[stop]
    regret = max(0., best - optimal_start_actions[start])
    return start, regret <= SCORE_ATOL, regret, max(0., best - value), value


def _natural(rows: list[dict], arrays: dict[str, np.ndarray], archive: Path, output: Path) -> dict:
    endpoints = _unique_index(rows, _endpoint_key, "reconstructed endpoint")
    positions = _unique_index(
        enumerate(zip(arrays["job_id"], arrays["updates"], strict=True)),
        lambda item: (str(item[1][0]), int(item[1][1])), "packed prediction",
    )
    _verify_keys(positions, set(endpoints), "packed prediction")
    natural = {key: row for key, row in endpoints.items() if row["arm"] == "natural"}
    if len(natural) != 600 or len({key[0] for key in natural}) != 300:
        raise ValueError("expected 300 natural jobs at two endpoints")
    if any(key[1] not in (1_000, 3_000) for key in natural):
        raise ValueError("unexpected natural endpoint")
    path = archive / "analysis/natural_scores.csv"
    archived = _unique_index(_read_csv(path), lambda row: (*_endpoint_key(row), row["estimator"]), "natural score")
    _verify_keys(archived, {(*key, label) for key in natural for label in ESTIMATORS}, "natural score")

    resolved = json.loads((archive / "resolved_config.json").read_text())
    games = _returns({row["evaluation_probability"] for row in natural.values()}, resolved["environment"])
    heads = resolved["agent"]["n_heads"]
    reference_config = json.loads((archive / "protocol.json").read_text())["analysis"]
    tie_tolerance = reference_config["ideal_tie_atol"]

    checked, anchor_runs = [], []
    max_error = 0.
    for key, row in natural.items():
        probability = row["evaluation_probability"]
        if probability != row["generating_p"]:
            raise ValueError(f"natural generating and scoring probabilities differ for {key}")
        best, q_star, _ = games[probability]
        true_gap = q_star[1] - q_star[0]
        for estimator, q_key in ESTIMATORS.items():
            original = archived[(*key, estimator)]
            for field in ("dataset_id", "architecture", "loss_type", "mask_design"):
                if original[field] != row[field]:
                    raise ValueError(f"{key} natural metadata differs at {field}")
            for field in ("block", "event_count", "hazard_count", "generating_p", "evaluation_probability"):
                if float(original[field]) != row[field]:
                    raise ValueError(f"{key} natural metadata differs at {field}")
            cutoff = float(original["huber_delta"]) if original["huber_delta"] else None
            if cutoff != row["huber_delta"]:
                raise ValueError(f"{key} natural cutoff mismatch")
            values = arrays[q_key][positions[key][0]]
            if not np.isfinite(values).all():
                raise ValueError(f"undefined natural prediction for {key}, {estimator}")
            mean = values.mean(axis=0) if values.ndim == 3 else values
            tol = 0. if estimator == "learned" else tie_tolerance
            policy = (mean[:4, 1] - mean[:4, 0] > tol).astype(int)
            action, correct, regret, loss, value = _score(policy, games[probability])
            tag = "fitted" if estimator == "learned" else estimator
            gap = float(mean[0, 1] - mean[0, 0])
            if (action != row[f"{tag}_action"] or gap != row[f"{tag}_gap"]
                    or action != int(original["scored_start_action"])
                    or original["start_correct"] != str(correct)):
                raise ValueError(f"natural decision, gap or correctness mismatch for {key}, {estimator}")
            original_scores = [float(original[name]) for name in (
                "start_action_regret", "policy_value_loss", "policy_start_value",
            )]
            error = max(abs(ours - prior) for ours, prior in zip((regret, loss, value), original_scores, strict=True))
            if error > SCORE_ATOL:
                raise ValueError(f"natural expected-return scores differ by {error:g} for {key}, {estimator}")
            max_error = max(error, max_error)
            checked.append({
                "job_id": key[0], "updates": key[1], "dataset_id": row["dataset_id"],
                "architecture": row["architecture"], "loss_type": row["loss_type"],
                "huber_delta": cutoff, "block": row["block"],
                "generating_p": probability, "estimator": estimator, "scored_start_action": action,
                "optimal_start_action": int(true_gap > 0.), "true_oracle_start_gap": true_gap,
                "start_correct": correct, "start_action_regret": regret, "policy_value_loss": loss,
                "policy_start_value": value, "optimal_start_value": best, "archive_max_score_error": error,
            })
            if estimator == "learned" and probability in ANCHORS:
                advance_votes = int(np.count_nonzero(values[:, 0, 1] > values[:, 0, 0]))
                safe_votes = heads - advance_votes
                if (advance_votes != row["fitted_advance_votes"] or safe_votes != row["fitted_safe_votes"]
                        or advance_votes != int(original["learned_advance_votes"])
                        or safe_votes != int(original["learned_safe_votes"])):
                    raise ValueError(f"fitted vote mismatch for {key}")
                chosen_votes = advance_votes if action == 1 else safe_votes
                anchor_runs.append({
                    **checked[-1], "data_seed": row["data_seed"], "model_seed": row["model_seed"],
                    "replay_seed": row["replay_seed"], "event_count": row["event_count"],
                    "hazard_count": row["hazard_count"], "advance_votes": advance_votes,
                    "safe_votes": safe_votes, "chosen_action_vote_share": chosen_votes / heads,
                    "unanimous": chosen_votes == heads,
                    "wrong_unanimous": (not correct) and chosen_votes == heads,
                    "fitted_gap": gap, "pooled_gap": row["pooled_gap"], "masked_gap": row["masked_gap"],
                    "fitted_minus_pooled_gap": gap - row["pooled_gap"],
                    "fitted_minus_masked_gap": gap - row["masked_gap"],
                    "fitted_minus_true_oracle_gap": gap - true_gap,
                })

    cells, pairs = _anchor_summaries(anchor_runs, output)
    write_rows(output / "natural_policy_scores.csv", checked)
    write_rows(output / "natural_anchor_runs.csv", anchor_runs)
    return {"scores_checked": len(checked), "natural_jobs": 300, "natural_endpoints": len(natural),
            "max_absolute_independent_score_error": max_error, "anchor_cells": cells, "anchor_pairs": pairs}


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def _anchor_summaries(rows: list[dict], output: Path) -> tuple[list[dict], list[dict]]:
    cell_keys = ("architecture", "loss_type", "huber_delta", "updates", "generating_p")
    cells, pairs = defaultdict(list), defaultdict(dict)
    for row in rows:
        group = tuple(row[field] for field in cell_keys)
        cells[group].append(row)
        pair = pairs[(*group[:-1], row["block"])]
        if group[-1] in pair:
            raise ValueError(f"duplicate anchor fit at {group}, block {row['block']}")
        pair[group[-1]] = row
    if len(rows) != 240 or len(cells) != 24 or len(pairs) != 120:
        raise ValueError("wrong natural anchor grid cardinality")

    stats = []
    for cell, items in cells.items():
        if {row["block"] for row in items} != set(range(10)):
            raise ValueError(f"missing natural anchor blocks in {cell}")
        n = len(items)
        advance = sum(row["scored_start_action"] for row in items)
        correct = sum(row["start_correct"] for row in items)
        unanimous = sum(row["unanimous"] for row in items)
        wrong_unanimous = sum(row["wrong_unanimous"] for row in items)
        stats.append({
            **dict(zip(cell_keys, cell, strict=True)), "blocks": n, "advances": advance,
            "advance_rate": advance / n, "correct": correct, "wrong": n - correct,
            "unanimous": unanimous, "wrong_unanimous": wrong_unanimous,
            "wrong_unanimous_rate_all": wrong_unanimous / n,
            "wrong_unanimous_rate_given_unanimous": wrong_unanimous / unanimous if unanimous else None,
            "wrong_unanimous_rate_given_wrong": wrong_unanimous / (n - correct) if correct < n else None,
            **{f"mean_{key}": _mean(items, key) for key in (
                "fitted_gap", "pooled_gap", "masked_gap", "fitted_minus_pooled_gap", "fitted_minus_masked_gap",
                "fitted_minus_true_oracle_gap", "start_action_regret", "policy_value_loss",
            )},
        })
    paired_rows = []
    for pair_key, pair in pairs.items():
        if set(pair) != set(ANCHORS):
            raise ValueError(f"missing an anchor probability for {pair_key}")
        low, high = (pair[p] for p in ANCHORS)
        if any(low[field] != high[field] for field in ("data_seed", "model_seed", "replay_seed")):
            raise ValueError(f"unpaired anchor seeds in {pair_key}")
        paired_rows.append({
            **dict(zip((*cell_keys[:-1], "block"), pair_key, strict=True)),
            "low_job_id": low["job_id"], "high_job_id": high["job_id"],
            "low_event_count": low["event_count"], "high_event_count": high["event_count"],
            "low_action": low["scored_start_action"], "high_action": high["scored_start_action"],
            "low_fitted_gap": low["fitted_gap"], "high_fitted_gap": high["fitted_gap"],
            "fitted_gap_high_minus_low": high["fitted_gap"] - low["fitted_gap"],
            "masked_gap_high_minus_low": high["masked_gap"] - low["masked_gap"],
            "pooled_gap_high_minus_low": high["pooled_gap"] - low["pooled_gap"],
            "policy_loss_high_minus_low": high["policy_value_loss"] - low["policy_value_loss"],
        })
    pair_cells = defaultdict(list)
    for row in paired_rows:
        pair_cells[tuple(row[key] for key in cell_keys[:-1])].append(row)
    pair_summary = [{
        **dict(zip(cell_keys[:-1], cell, strict=True)), "paired_blocks": len(items),
        "low_advance_high_safe": sum(row["low_action"] == 1 and row["high_action"] == 0 for row in items),
        "low_safe_high_advance": sum(row["low_action"] == 0 and row["high_action"] == 1 for row in items),
        "high_fitted_gap_lower": sum(row["fitted_gap_high_minus_low"] < 0 for row in items),
        "high_fitted_gap_tied": sum(row["fitted_gap_high_minus_low"] == 0 for row in items),
        "mean_fitted_gap_high_minus_low": _mean(items, "fitted_gap_high_minus_low"),
        "mean_masked_gap_high_minus_low": _mean(items, "masked_gap_high_minus_low"),
        "mean_pooled_gap_high_minus_low": _mean(items, "pooled_gap_high_minus_low"),
    } for cell, items in pair_cells.items()]
    write_rows(output / "natural_anchor_summary.csv", stats)
    write_rows(output / "natural_anchor_block_pairs.csv", paired_rows)
    write_rows(output / "natural_anchor_pair_summary.csv", pair_summary)
    return stats, pair_summary


def _historical(rows: list[dict], archive: Path, output: Path) -> dict:
    endpoints = [row for row in rows if row["arm"] == "order" and row["updates"] == 3_000]
    expected = {(case, architecture, order) for case in CASES for architecture in ("dqn", "table") for order in ORDERS}
    by_condition = _unique_index(endpoints, lambda row: (row["dataset_id"], row["architecture"], row["order"]), "order")
    originals = _unique_index(
        _read_csv(archive / "analysis/historical_order_3000.csv"), lambda row: row["job_id"], "archived order"
    )
    _verify_keys(by_condition, expected, "order conditions")
    _verify_keys(originals, {row["job_id"] for row in endpoints}, "archived order")
    tail_rows = _unique_index(_read_csv(archive / "analysis/historical_last500.csv"), _endpoint_key, "archived tail")
    _verify_keys(tail_rows, {(row["job_id"], update) for row in endpoints for update in range(2501, 3001)}, "archived tail")

    records, summaries = [], []
    for case in CASES:
        for architecture in ("dqn", "table"):
            first = by_condition[(case, architecture, "original")]
            comparison = []
            for order in ORDERS:
                row = by_condition[(case, architecture, order)]
                job = row["job_id"]
                archived = originals[job]
                with np.load(archive / "shards" / f"{job}.npz", allow_pickle=False) as stored:
                    updates, gaps = stored["start_gap_tail_updates"], stored["start_gap_tail"]
                if not np.array_equal(updates, np.arange(2501, 3001)) or gaps.shape != (500,) or not np.isfinite(gaps).all():
                    raise ValueError(f"invalid historical tail for {job}")
                advances = gaps > 0.
                for update, gap, advance in zip(updates, gaps, advances, strict=True):
                    tail = tail_rows[(job, int(update))]
                    if (float(tail["learned_gap"]) != gap or int(tail["learned_action"]) != advance):
                        raise ValueError(f"stored historical tail disagrees with archived tail at {job}, update {update}")
                changed = row["fitted_action"] != first["fitted_action"]
                advance_rate = float(advances.mean())
                if (int(archived["learned_action"]) != row["fitted_action"]
                        or float(archived["learned_gap"]) != row["fitted_gap"]
                        or float(archived["last500_advance_fraction"]) != advance_rate
                        or (archived["differs_from_original_order_action"] == "True") != changed):
                    raise ValueError(f"stored historical endpoint disagrees with order summary for {job}")
                comparison.append({
                    "dataset_id": case, "architecture": architecture, "order": order, "job_id": job,
                    "historical_generating_p": (row.get("historical_row") or {}).get("true_probability"),
                    "evaluation_probability": row["evaluation_probability"], "updates": row["updates"],
                    "event_count": row["event_count"], "hazard_count": row["hazard_count"],
                    "pooled_gap": row["pooled_gap"], "pooled_action": row["pooled_action"],
                    "masked_gap": row["masked_gap"], "masked_action": row["masked_action"],
                    "fitted_gap": row["fitted_gap"], "fitted_action": row["fitted_action"],
                    "fitted_advance_votes": row["fitted_advance_votes"],
                    "fitted_minus_masked_gap": row["fitted_gap"] - row["masked_gap"],
                    "gap_change_from_original": row["fitted_gap"] - first["fitted_gap"],
                    "action_change_from_original": changed, "tail_updates": len(gaps),
                    "tail_gap_mean": float(gaps.mean()), "tail_gap_min": float(gaps.min()),
                    "tail_gap_max": float(gaps.max()), "tail_advances": int(advances.sum()),
                    "tail_advance_rate": advance_rate,
                    "tail_action_changes": int(np.count_nonzero(advances[1:] != advances[:-1])),
                })
            records.extend(comparison)
            summaries.append({
                "dataset_id": case, "architecture": architecture, "orders": len(comparison),
                "masked_gap": first["masked_gap"], "masked_action": first["masked_action"],
                "original_fitted_gap": first["fitted_gap"], "original_fitted_action": first["fitted_action"],
                "order_advances": sum(row["fitted_action"] for row in comparison),
                "orders_flipping_action": ", ".join(row["order"] for row in comparison if row["action_change_from_original"]),
                "min_fitted_gap": min(row["fitted_gap"] for row in comparison),
                "max_fitted_gap": max(row["fitted_gap"] for row in comparison),
                "min_tail_advance_rate": min(row["tail_advance_rate"] for row in comparison),
                "max_tail_advance_rate": max(row["tail_advance_rate"] for row in comparison),
            })
    write_rows(output / "historical_order_runs.csv", records)
    write_rows(output / "historical_order_by_case.csv", summaries)
    return {"order_endpoints": len(records), "tail_rows_checked": len(tail_rows), "cases": summaries}


def audit_handoff(rows: list[dict], arrays: dict[str, np.ndarray], archive: Path, output: Path) -> dict:
    """Verify natural score keys and returns, and report anchor and order diagnostics."""
    return {"natural": _natural(rows, arrays, archive, output),
            "historical_order": _historical(rows, archive, output)}
