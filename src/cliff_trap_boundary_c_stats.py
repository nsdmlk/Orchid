"""Frozen paired contrasts for the 04C Cliff-Trap study."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_analysis import write_rows
from src.cliff_trap_boundary_b_design import start_gaps
from src.cliff_trap_boundary_online import exact_binomial_interval


HIGH = .020
LOW = .005
SIZES = (200, 800, 3200)
ARCHITECTURES = ("dqn", "table")
CUTOFFS = {"huber1": 1., "huber20": 20., "mse": None}
VARIANTS = tuple(CUTOFFS)
BASE_BLOCKS = {HIGH: tuple(range(20)), LOW: tuple(range(10))}
LONG_BLOCKS = {HIGH: tuple(range(10)), LOW: tuple(range(5))}
NORMAL_ENDPOINTS = (750, 1000, 3000)
LONG_ENDPOINTS = (6000, 12000)


def _paired_bootstrap(values: np.ndarray, draws: np.ndarray) -> tuple[float, float]:
    if values.ndim != 1 or draws.ndim != 2 or draws.shape[1] != len(values):
        raise ValueError("expected one value per block and resampled complete blocks")
    bounds = np.quantile(values[draws].mean(axis=1), [.025, .975], method="linear")
    return float(bounds[0]), float(bounds[1])


def paired_binary_interval(left: np.ndarray, right: np.ndarray, draws: np.ndarray) -> dict:
    """Rate difference left minus right of events paired by independent block."""
    if (left.ndim != 1 or left.shape != right.shape or not len(left)
            or not np.isin(left, (False, True)).all() or not np.isin(right, (False, True)).all()):
        raise ValueError("paired binary samples must have equal nonzero size and binary entries")
    left = left.astype(bool)
    right = right.astype(bool)
    differences = left.astype(int) - right
    n = len(left)
    left_count, right_count = int(left.sum()), int(right.sum())
    left_lo, left_hi = exact_binomial_interval(left_count, n)
    right_lo, right_hi = exact_binomial_interval(right_count, n)
    lo, hi = _paired_bootstrap(differences, draws)
    positive = int((left & ~right).sum())
    negative = int((~left & right).sum())
    result = {
        "blocks": n,
        "left_events": left_count,
        "right_events": right_count,
        "left_rate": left_count / n,
        "right_rate": right_count / n,
        "left_marginal_exact95_low": left_lo,
        "left_marginal_exact95_high": left_hi,
        "right_marginal_exact95_low": right_lo,
        "right_marginal_exact95_high": right_hi,
        "both_event": int((left & right).sum()),
        "left_only_event": positive,
        "right_only_event": negative,
        "neither_event": int((~left & ~right).sum()),
        "difference": float(differences.mean()),
        "paired_bootstrap95_low": lo,
        "paired_bootstrap95_high": hi,
        "paired_bootstrap_collapsed": lo == hi,
        "left_only_exact975_low": None,
        "left_only_exact975_high": None,
        "right_only_exact975_low": None,
        "right_only_exact975_high": None,
        "conservative95_low": None,
        "conservative95_high": None,
    }
    if lo == hi:
        # Two 97.5% exact intervals have joint coverage of at least 95% by
        # Bonferroni, even though the two discordance counts are dependent.
        plus_lo, plus_hi = exact_binomial_interval(positive, n, alpha=.025)
        minus_lo, minus_hi = exact_binomial_interval(negative, n, alpha=.025)
        result.update(left_only_exact975_low=plus_lo, left_only_exact975_high=plus_hi,
                      right_only_exact975_low=minus_lo, right_only_exact975_high=minus_hi,
                      conservative95_low=plus_lo - minus_hi, conservative95_high=plus_hi - minus_lo)
    return result


def _key(row: dict) -> tuple:
    return tuple(row[field] for field in ("architecture", "variant", "p", "N", "base_block", "updates"))


def _index_fits(rows: list[dict]) -> dict:
    indexed = {}
    job_updates = set()
    for row in rows:
        key = _key(row)
        if key in indexed or (row["job_id"], row["updates"]) in job_updates:
            raise ValueError(f"duplicate fitted endpoint {key}")
        indexed[key] = row
        job_updates.add((row["job_id"], row["updates"]))
    expected = {
        (arch, variant, p, n, block, u)
        for arch in ARCHITECTURES for variant in VARIANTS for p, blocks in BASE_BLOCKS.items()
        for n in SIZES for block in blocks
        for u in (NORMAL_ENDPOINTS + LONG_ENDPOINTS
                  if variant != "mse" and block in LONG_BLOCKS[p] else NORMAL_ENDPOINTS)
    }
    if indexed.keys() != expected:
        raise ValueError(f"fitted endpoints differ from the frozen design: "
                         f"{len(expected - indexed.keys())} missing and {len(indexed.keys() - expected)} extra")
    return indexed


def _series(indexed: dict, architecture: str, variant: str, p: float, n: int,
            updates: int, blocks: Sequence[int]) -> list[dict]:
    return [indexed[architecture, variant, p, n, block, updates] for block in blocks]


def _contrast(identity: dict, left: list[dict], right: list[dict],
              draws: np.ndarray) -> tuple[list[dict], dict]:
    if [row["base_block"] for row in left] != [row["base_block"] for row in right]:
        raise ValueError("unmatched or reordered paired blocks")
    block_rows = []
    for first, second in zip(left, right, strict=True):
        block_rows.append({
            **identity, "base_block": first["base_block"], "pair_id": first["pair_id"],
            "left_job_id": first["job_id"], "right_job_id": second["job_id"],
            "left_dataset_id": first["dataset_id"], "right_dataset_id": second["dataset_id"],
            "left_wrong_unanimous": bool(first["wrong_unanimous"]), "right_wrong_unanimous": bool(second["wrong_unanimous"]),
            "difference": int(first["wrong_unanimous"]) - int(second["wrong_unanimous"]),
            "left_gap": first["gap"], "right_gap": second["gap"], "gap_difference": first["gap"] - second["gap"],
            "left_action": first["action"], "right_action": second["action"],
            "left_policy_loss": first["policy_loss"], "right_policy_loss": second["policy_loss"],
        })
    result = {
        **identity,
        **paired_binary_interval(np.asarray([row["left_wrong_unanimous"] for row in block_rows]),
                                 np.asarray([row["right_wrong_unanimous"] for row in block_rows]), draws),
    }
    return block_rows, result


def _margin(rows: list[dict], *, purpose: str, size: int, updates: int, batch_size: int) -> dict:
    n_blocks = len(rows)
    wrong_unanimous = sum(bool(row["wrong_unanimous"]) for row in rows)
    lo, hi = exact_binomial_interval(wrong_unanimous, n_blocks)

    def average(field: str) -> float:
        return float(np.mean([row[field] for row in rows]))

    return {
        "view": purpose, "architecture": rows[0]["architecture"], "variant": rows[0]["variant"],
        "p": rows[0]["p"], "N": size, "updates": updates, "blocks": n_blocks,
        "expected_replay_draws_per_row": updates * batch_size / (size * 11 // 4),
        "wrong_unanimous_count": wrong_unanimous, "wrong_unanimous_rate": wrong_unanimous / n_blocks,
        "wrong_unanimous_exact95_low": lo, "wrong_unanimous_exact95_high": hi,
        "advance_rate": average("action"), "accuracy": 1 - average("oracle_wrong"),
        "mean_gap": average("gap"), "mean_vote_agreement": average("confidence"),
        "mean_policy_loss": average("policy_loss"), "mean_one_action_regret": average("one_action_regret"),
    }


def _budget(indexed: dict, draws: dict, batch_size: int) -> tuple[list[dict], list[dict], list[dict]]:
    margins, per_block, paired = [], [], []
    for p, base_blocks in BASE_BLOCKS.items():
        long_blocks = LONG_BLOCKS[p]
        budget_views = (
            ("growth_all", base_blocks, [(size, 3000) for size in SIZES]),
            ("fixed_N_long", long_blocks, [(size, updates) for size in SIZES for updates in (3000, 12000)]),
            ("equal_expected_draws", long_blocks, list(zip(SIZES, (750, 3000, 12000), strict=True))),
        )
        contrasts = {
            "growth_all": [((800, 3000), (200, 3000)), ((3200, 3000), (200, 3000)),
                           ((3200, 3000), (800, 3000))],
            "fixed_N_long": [((size, 12000), (size, 3000)) for size in SIZES],
            "equal_expected_draws": [((800, 3000), (200, 750)), ((3200, 12000), (200, 750)),
                                     ((3200, 12000), (800, 3000))],
        }
        for arch in ARCHITECTURES:
            for variant in VARIANTS:
                for view, blocks, plan in budget_views:
                    if variant == "mse" and view != "growth_all":
                        continue
                    records = {key: _series(indexed, arch, variant, p, *key, blocks) for key in plan}
                    for (size, updates), rows in records.items():
                        margins.append(_margin(rows, purpose=view, size=size, updates=updates,
                                               batch_size=batch_size))
                    for first, second in contrasts[view]:
                        identity = {
                            "view": view, "architecture": arch, "variant": variant, "p": p,
                            "left_N": first[0], "left_updates": first[1], "right_N": second[0],
                            "right_updates": second[1],
                            "key_growth_contrast": (view, arch, variant, p, first, second) == (
                                "growth_all", "dqn", "huber1", HIGH, (3200, 3000), (200, 3000)
                            ),
                        }
                        raw, comparison = _contrast(identity, records[first], records[second], draws[blocks])
                        per_block.extend(raw)
                        paired.append(comparison)
    return margins, per_block, paired


def _try_delta(high: float | None, low: float | None) -> float | None:
    return high - low if high is not None and low is not None else None


def _sign(value: float | None, tolerance: float = 0.) -> int | None:
    if value is None:
        return None
    return int(value > tolerance) - int(value < -tolerance)


def _population_forecast() -> dict:
    forecast = {name: float(np.diff(start_gaps(np.asarray([LOW, HIGH]), cutoff))[0])
                for name, cutoff in CUTOFFS.items()}
    for name, target in (("huber1", -.003555), ("huber20", -.152086), ("mse", -.152086)):
        np.testing.assert_allclose(forecast[name], target, rtol=0, atol=1e-6)
    return forecast


def _verify_hazard_pair(low: dict, high: dict, low_fit: dict, high_fit: dict, updates: int) -> None:
    fields = ("pair_id", "base_block", "N", "data_seed", "mask_seed", "model_seed",
              "row_order_seed", "replay_seed", "row_order_sha256", "mask_sha256")
    prefix = low["batch_prefix_sha256"].get(str(updates))
    matching_fit_ids = all(
        fit[name] == record[name]
        for record, fit in ((low, low_fit), (high, high_fit))
        for name in ("dataset_id", "pair_id", "p", "N", "base_block")
    )
    if (low["p"] != LOW or high["p"] != HIGH or not low["pair_id"]
            or any(low[name] != high[name] for name in fields)
            or not prefix or prefix != high["batch_prefix_sha256"].get(str(updates))
            or not matching_fit_ids):
        raise ValueError(f"unverified cross-hazard pairing at {low['dataset_id']} and {high['dataset_id']}")
    if low["dataset_sha256"] == high["dataset_sha256"]:
        # A legitimate seed pair may produce identical transition arrays.
        for field in ("gap", "action", "confidence", "masked_gap", "pooled_gap"):
            if low_fit[field] != high_fit[field]:
                raise ValueError(f"identical paired replay had different fitted or ideal {field}")


def _hazard_sample(low: dict, high: dict, low_fit: dict, high_fit: dict,
                   settled: dict, tie_atol: float, updates: int) -> dict:
    _verify_hazard_pair(low, high, low_fit, high_fit, updates)
    variant = high_fit["variant"]
    low_gap, high_gap = (fit["gap"] for fit in (low_fit, high_fit))
    delta = high_gap - low_gap
    masked = _try_delta(high_fit["masked_gap"], low_fit["masked_gap"])
    pooled = _try_delta(high_fit["pooled_gap"], low_fit["pooled_gap"])
    a_lo, a_hi = int(low_fit["action"]), int(high_fit["action"])
    return {
        "architecture": high_fit["architecture"], "variant": variant, "N": high["N"],
        "updates": updates, "base_block": high["base_block"], "pair_id": high["pair_id"],
        "low_dataset_id": low["dataset_id"], "high_dataset_id": high["dataset_id"],
        "low_job_id": low_fit["job_id"], "high_job_id": high_fit["job_id"],
        "equal_realized_datasets": low["dataset_sha256"] == high["dataset_sha256"],
        "low_event_count": low_fit["event_count"], "high_event_count": high_fit["event_count"],
        "low_fitted_gap": low_gap, "high_fitted_gap": high_gap,
        "fitted_gap_change": delta, "fitted_change_sign": _sign(delta),
        "low_masked_gap": low_fit["masked_gap"], "high_masked_gap": high_fit["masked_gap"],
        "masked_gap_change": masked, "masked_change_sign": _sign(masked, tie_atol),
        "pooled_gap_change": pooled, "pooled_change_sign": _sign(pooled, tie_atol),
        "population_ideal_gap_change": settled[variant],
        "fitted_minus_masked_change": None if masked is None else delta - masked,
        "low_fitted_action": a_lo, "high_fitted_action": a_hi,
        "low_masked_action": low_fit["masked_action"], "high_masked_action": high_fit["masked_action"],
        "advance_to_safe": a_lo == 1 and a_hi == 0,
        "safe_to_advance": a_lo == 0 and a_hi == 1,
        "same_action": a_lo == a_hi,
    }


def _hazard_summary(rows: list[dict], draws: np.ndarray) -> dict:
    result = {field: rows[0][field] for field in ("architecture", "variant", "N", "updates",
                                                 "population_ideal_gap_change")}
    result.update({
        "paired_blocks": len(rows), "equal_realized_datasets": sum(row["equal_realized_datasets"] for row in rows),
        "advance_at_low": sum(row["low_fitted_action"] for row in rows),
        "advance_at_high": sum(row["high_fitted_action"] for row in rows),
        "advance_to_safe": sum(row["advance_to_safe"] for row in rows),
        "safe_to_advance": sum(row["safe_to_advance"] for row in rows),
        "same_action": sum(row["same_action"] for row in rows),
        "negative_with_same_action": sum(row["same_action"] and row["fitted_change_sign"] == -1 for row in rows),
    })
    for prefix in ("fitted", "masked", "pooled"):
        defined = [row for row in rows if row[f"{prefix}_change_sign"] is not None]
        signs = Counter(row[f"{prefix}_change_sign"] for row in defined)
        values = np.asarray([row[f"{prefix}_gap_change"] for row in defined])
        result.update({
            f"{prefix}_defined_pairs": len(defined), f"{prefix}_negative": signs[-1],
            f"{prefix}_ties": signs[0], f"{prefix}_positive": signs[1],
            f"mean_{prefix}_gap_change": float(values.mean()) if len(values) else None,
            f"median_{prefix}_gap_change": float(np.median(values)) if len(values) else None,
        })
        # The frozen bootstrap is shared across each complete cohort. With
        # missing support give a descriptive complete-case masked estimate.
        lo, hi = _paired_bootstrap(values, draws) if len(defined) == len(rows) else (None, None)
        result.update({f"{prefix}_gap_change_bootstrap95_low": lo, f"{prefix}_gap_change_bootstrap95_high": hi})
    comparable = [row for row in rows if row["fitted_minus_masked_change"] is not None]
    difference = np.asarray([row["fitted_minus_masked_change"] for row in comparable])
    result.update({
        "mean_fitted_minus_masked_change": float(difference.mean()) if len(difference) else None,
        "fitted_matches_nonzero_masked_sign": sum(
            row["masked_change_sign"] != 0 and row["fitted_change_sign"] == row["masked_change_sign"]
            for row in comparable
        ),
        "nonzero_masked_sign_pairs": sum(row["masked_change_sign"] != 0 for row in comparable),
    })
    lo, hi = _paired_bootstrap(difference, draws) if len(comparable) == len(rows) else (None, None)
    result.update(fitted_minus_masked_bootstrap95_low=lo, fitted_minus_masked_bootstrap95_high=hi)
    return result


def _hazard(indexed: dict, protocol: dict, draws: dict,
            forecasts: dict) -> tuple[list[dict], list[dict]]:
    datasets = {(d["p"], d["N"], d["base_block"]): d for d in protocol["datasets"]}
    if len(datasets) != len(protocol["datasets"]):
        raise ValueError("duplicate (probability, size, base block) in the protocol's datasets")
    tie = protocol["analysis"]["ideal_tie_atol"]
    raw, summaries = [], []
    for arch in ARCHITECTURES:
        for variant in VARIANTS:
            for u in ((3000,) if variant == "mse" else (3000, 12000)):
                blocks = BASE_BLOCKS[LOW] if u == 3000 else LONG_BLOCKS[LOW]
                for n in SIZES:
                    cell = []
                    low = _series(indexed, arch, variant, LOW, n, u, blocks)
                    high = _series(indexed, arch, variant, HIGH, n, u, blocks)
                    for i, lower, higher in zip(blocks, low, high, strict=True):
                        cell.append(_hazard_sample(datasets[LOW, n, i], datasets[HIGH, n, i],
                                                   lower, higher, forecasts, tie, u))
                    raw.extend(cell)
                    summaries.append(_hazard_summary(cell, draws[blocks]))
    return raw, summaries


def analyze_contrasts(rows: list[dict], protocol: dict, output: Path) -> dict:
    """Report the frozen 04C contrasts using shared whole-block resamples."""
    indexed = _index_fits(rows)
    rules = protocol["analysis"]
    count, seed = rules["bootstrap_replicates"], rules["bootstrap_seed"]
    rng = np.random.default_rng(seed)
    draws = {blocks: rng.integers(0, len(blocks), size=(count, len(blocks)))
             for blocks in (BASE_BLOCKS[HIGH], BASE_BLOCKS[LOW], LONG_BLOCKS[LOW])}
    batch_size = 64
    primary_blocks = BASE_BLOCKS[HIGH]
    first = _series(indexed, "dqn", "huber1", HIGH, 3200, 3000, primary_blocks)
    second = _series(indexed, "dqn", "huber20", HIGH, 3200, 3000, primary_blocks)
    for left, right in zip(first, second, strict=True):
        if left["dataset_id"] != right["dataset_id"]:
            raise ValueError("primary loss contrast is not paired on the same dataset")
    primary_rows, primary = _contrast({"architecture": "dqn", "p": HIGH, "N": 3200, "updates": 3000,
                                       "left_variant": "huber1", "right_variant": "huber20"},
                                      first, second, draws[primary_blocks])
    margins, budgets_raw, budgets = _budget(indexed, draws, batch_size)
    forecasts = _population_forecast()
    hazards_raw, hazards = _hazard(indexed, protocol, draws, forecasts)
    for filename, file_rows in (
        ("primary_blocks.csv", primary_rows), ("primary_summary.csv", [primary]),
        ("budget_cells.csv", margins), ("budget_contrast_blocks.csv", budgets_raw),
        ("budget_contrasts.csv", budgets), ("hazard_pairs.csv", hazards_raw),
        ("hazard_sensitivity.csv", hazards),
    ):
        write_rows(output / filename, file_rows)
    result = {
        "resampling": {"method": "Percentile bootstrap on independent base blocks",
                       "seed": seed, "replicates": count,
                       "cohorts": [list(blocks) for blocks in draws],
                       "scope": "Shared index draws within each cohort; all linked hazards, sizes, variants and "
                                "checkpoints stay together. Masked hazard estimates with missing support are "
                                "descriptive complete cases."},
        "binomial_intervals": {
            "marginal95": "two-sided Clopper–Pearson",
            "collapsed95": "opposite endpoints of two two-sided 97.5% directional discordance "
                           "Clopper–Pearson intervals, with joint coverage at least 95% by Bonferroni",
        },
        "primary": primary,
        "key_growth": next(row for row in budgets if row["key_growth_contrast"]),
        "budget_cells": margins,
        "budget_contrasts": budgets,
        "hazard_sensitivity": hazards,
        "population_ideal_gap_changes": forecasts,
    }
    (output / "contrasts.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
