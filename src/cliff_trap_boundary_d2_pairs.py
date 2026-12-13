"""Explore paired checkpoint readouts without treating the target as another fit."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_analysis import group_rows, write_rows
from src.cliff_trap_boundary_b2_archive import require_equal, require_keys, unique_index
from src.cliff_trap_boundary_c_metrics import HEADS
from src.cliff_trap_boundary_c_stats import (
    BASE_BLOCKS,
    HIGH,
    LONG_BLOCKS,
    _index_fits,
    _paired_bootstrap,
    paired_binary_interval,
)


BOOTSTRAP_SEED = 541948
BOOTSTRAP_DRAWS = 20_000
NETWORKS = ("online", "target")
ID = ("job_id", "dataset_id", "pair_id", "base_block", "p", "N", "event_count",
      "architecture", "variant", "updates", "num_support_heads")
CELL = ("architecture", "variant", "p", "N", "updates")
THRESHOLDS = ("unanimous", "ge9")
BINARIES = (
    "action", "oracle_wrong", "covered_unanimous", "wrong_unanimous", "correct_unanimous",
    "covered_ge9", "wrong_ge9", "correct_ge9",
)
CONTINUOUS = (
    "gap", "advance_votes", "support_votes", "confidence", "one_action_regret", "policy_loss",
    "policy_start_value", "mean_head_abs_gap_error", "mean_gap_error", "head_gap_sd",
    "head_gap_error_mse", "head_gap_error_mean_squared", "head_gap_error_centered_variance",
)
SIGNALS = (*BINARIES, *CONTINUOUS)
INTERVAL_FIELDS = (
    "online_events", "target_events", "both_event", "online_only_event", "target_only_event",
    "neither_event", "online_marginal_exact95_low", "online_marginal_exact95_high",
    "target_marginal_exact95_low", "target_marginal_exact95_high", "online_only_exact975_low",
    "online_only_exact975_high", "target_only_exact975_low", "target_only_exact975_high",
    "conservative95_low", "conservative95_high", "paired_bootstrap95_low",
    "paired_bootstrap95_high", "paired_bootstrap_collapsed",
)


def _share(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _difference(online, target):
    return None if online is None or target is None else float(target) - float(online)


def _mean(values) -> float | None:
    defined = [float(value) for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def _head_identity(heads: list[dict], endpoints: dict) -> dict:
    """Index by actual head identity, never by incidental CSV or array row order."""
    by_key = unique_index(heads, lambda h: (h["job_id"], h["updates"], h["head"]), "04D2 head")
    require_keys(by_key, ((*key, h) for key in endpoints for h in range(HEADS)), "04C head joins")
    return by_key


def _head_geometry(gaps: np.ndarray, ideal: np.ndarray) -> dict:
    if gaps.shape != (HEADS,) or ideal.shape != (HEADS,) or not np.isfinite(gaps).all():
        raise ValueError("expected finite fitted gaps and one ideal slot per head")
    supported = np.isfinite(ideal)
    error = gaps[supported] - ideal[supported]
    result = {"head_gap_mean_float64": float(gaps.mean()), "head_gap_sd": float(gaps.std(ddof=0)),
              "geometry_supported_heads": int(supported.sum()), "head_gap_error_mse": None,
              "head_gap_error_mean": None, "head_gap_error_mean_squared": None,
              "head_gap_error_centered_variance": None, "variance_identity_absolute_error": None}
    if not error.size:
        return result
    mean_error = float(error.mean())
    mse = float(np.mean(error**2))
    squared = mean_error**2
    variance = float(np.mean((error - mean_error)**2))
    np.testing.assert_allclose(mse, squared + variance, rtol=8 * np.finfo(np.float64).eps, atol=0)
    result.update(head_gap_error_mse=mse, head_gap_error_mean=mean_error,
                  head_gap_error_mean_squared=squared, head_gap_error_centered_variance=variance,
                  variance_identity_absolute_error=abs(mse - (squared + variance)))
    return result


def _synthetic_readout(mean_donor: np.ndarray, center_donor: np.ndarray) -> dict:
    """Use arithmetic head gaps for the hybrid. The exact donor mean determines its action."""
    mean_gap = float(mean_donor.mean())
    synthetic = mean_gap + (center_donor - center_donor.mean())
    action = int(mean_gap > 0.)
    advances = synthetic > 0.
    return {"hybrid_mean_gap": mean_gap, "hybrid_action": action, "hybrid_advance_votes": int(advances.sum()),
            "hybrid_support_votes": int(np.count_nonzero(advances == action)),
            "hybrid_exact_head_gap_ties": int(np.count_nonzero(synthetic == 0.))}


def _hybrids(identity: dict, row: dict, arrays: dict) -> list[dict]:
    records = []
    for baseline, counterpart in (("online", "target"), ("target", "online")):
        actual = _synthetic_readout(arrays[baseline], arrays[baseline])
        for replaced, mean_donor, center_donor in (("mean", counterpart, baseline),
                                                    ("centered_gaps", baseline, counterpart)):
            readout = _synthetic_readout(arrays[mean_donor], arrays[center_donor])
            baseline_action = actual["hybrid_action"]
            baseline_votes = actual["hybrid_support_votes"]
            records.append({
                **identity, "baseline": baseline, "replaced": replaced, "mean_donor": mean_donor,
                "center_donor": center_donor, "baseline_saved_action": row[f"{baseline}_action"],
                "baseline_saved_support_votes": row[f"{baseline}_support_votes"],
                "baseline_arithmetic_action": baseline_action, "baseline_arithmetic_support_votes": baseline_votes,
                **readout, "support_vote_change_vs_arithmetic_baseline": readout["hybrid_support_votes"] - baseline_votes,
                "action_changed_vs_arithmetic_baseline": readout["hybrid_action"] != baseline_action,
            })
    return records


def _enrich(endpoints: list[dict], heads: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    # Validate the frozen design as well as head counts. A duplicate cannot
    # replace a missing checkpoint even if both runs have the same block ID.
    _index_fits(endpoints)
    indexed = unique_index(endpoints, lambda row: (row["job_id"], row["updates"]), "04D2 endpoint")
    head_records = _head_identity(heads, indexed)
    enriched, geometry, hybrids = [], [], []
    for key, record in sorted(indexed.items()):
        observations = [head_records[(*key, i)] for i in range(HEADS)]
        ideal = np.array([row["masked_gap"] for row in observations], dtype=np.float64)
        identity = {field: record[field] for field in ID}
        details = identity.copy()
        appended = record.copy()
        arrays = {}
        for network in NETWORKS:
            gaps = np.asarray([row[f"{network}_gap"] for row in observations], dtype=np.float64)
            arrays[network] = gaps
            results = _head_geometry(gaps, ideal)
            require_equal(results["geometry_supported_heads"], record["num_support_heads"],
                          f"{key} unsupported ideal heads")
            for name, value in results.items():
                field = f"{network}_{name}"
                details[field] = value
                appended[field] = value
            for suffix in THRESHOLDS:
                covered = record[f"{network}_covered_{suffix}"]
                wrong = record[f"{network}_wrong_{suffix}"]
                appended[f"{network}_correct_{suffix}"] = (covered and not wrong) if covered is not None else None
        for field in tuple(details):
            if field.startswith("online_"):
                name = field.removeprefix("online_")
                details[f"target_minus_online_{name}"] = _difference(details[field], details[f"target_{name}"])
        geometry.append(details)
        hybrids.extend(_hybrids(identity, record, arrays))
        enriched.append(appended)
    return enriched, geometry, hybrids


def _cell(rows: list[dict], network: str) -> dict:
    def grab(field):
        return [row[f"{network}_{field}"] for row in rows]

    first = rows[0]
    starts, wrong = grab("action"), grab("oracle_wrong")
    assessed = sum(x is not None for x in wrong)
    mistakes = sum(x is True for x in wrong)
    n = len(rows)
    agreement = grab("support_votes")
    votes_defined = sum(x is not None for x in agreement)
    disciplines = {
        **{field: first[field] for field in CELL}, "network": network, "blocks": n,
        "scored": assessed, "agreement_defined": votes_defined, "starts_wrong": mistakes,
        "starts_correct": assessed - mistakes, "start_error_rate": _share(mistakes, assessed),
        "advance_actions": sum(action == 1 for action in starts),
        "advance_head_votes_total": sum(v for v in grab("advance_votes") if v is not None),
        "available_head_votes_total": votes_defined * HEADS,
        "agreement_increased_vs_online": sum(
            row["online_support_votes"] is not None and row["target_support_votes"] is not None
            and row["target_support_votes"] > row["online_support_votes"] for row in rows
        ) if network == "target" else None,
        "head_gap_error_defined_blocks": sum(x is not None for x in grab("mean_head_abs_gap_error")),
        "unsupported_heads": sum(HEADS - row["num_support_heads"] for row in rows),
    }
    for field in CONTINUOUS:
        disciplines[f"mean_{field}" if not field.startswith("mean_") else field] = _mean(grab(field))
    disciplines.update({f"count_support_votes_{count}": agreement.count(count) for count in range(HEADS + 1)})
    for suffix in THRESHOLDS:
        covered = sum(v is True for v in grab(f"covered_{suffix}"))
        wrong_covered = sum(v is True for v in grab(f"wrong_{suffix}"))
        correct_covered = sum(v is True for v in grab(f"correct_{suffix}"))
        require_equal(wrong_covered + correct_covered, covered, "covered wrong/correct split")
        disciplines.update({
            f"covered_{suffix}": covered, f"wrong_{suffix}": wrong_covered,
            f"correct_{suffix}": correct_covered, f"coverage_{suffix}": _share(covered, n),
            f"joint_wrong_{suffix}": _share(wrong_covered, n),
            f"conditional_wrong_{suffix}": _share(wrong_covered, covered),
        })
    return disciplines


def _cells(rows: list[dict]) -> list[dict]:
    return [_cell(group, network) for group in group_rows(rows, CELL).values() for network in NETWORKS]


def _interval(metric: str, online: list, target: list, draws: np.ndarray) -> dict:
    if len(online) != len(target) or not online:
        raise ValueError("expected equal nonempty paired samples")
    binary = metric in BINARIES
    n = len(online)
    values = [(_difference(x, y), x, y) for x, y in zip(online, target, strict=True)]
    valid = [(d, x, y) for d, x, y in values if d is not None]
    diffs = np.asarray([d for d, _, _ in valid], dtype=np.float64)
    result = {"metric": metric, "kind": "binary" if binary else "continuous", "blocks": n,
              "defined_pairs": len(valid), "online_mean": _mean(x for _, x, _ in valid),
              "target_mean": _mean(y for _, _, y in valid), "target_minus_online": _mean(diffs),
              "positive_differences": int(np.count_nonzero(diffs > 0.)),
              "negative_differences": int(np.count_nonzero(diffs < 0.)),
              "zero_differences": int(np.count_nonzero(diffs == 0.)),
              **dict.fromkeys(INTERVAL_FIELDS)}
    if len(valid) != n:
        return result
    if binary:
        stats = paired_binary_interval(np.asarray(target), np.asarray(online), draws)
        for field in INTERVAL_FIELDS:
            key = field.replace("target", "left").replace("online", "right")
            result[field] = stats[key]
    else:
        low, high = _paired_bootstrap(diffs, draws)
        result.update(paired_bootstrap95_low=low, paired_bootstrap95_high=high,
                      paired_bootstrap_collapsed=low == high)
    return result


def _flatten_pairs(rows: list[dict]) -> list[dict]:
    pairs = []
    for row in rows:
        pairs.append({**{field: row[field] for field in ID}, **{
            f"{network}_{field}": row[f"{network}_{field}"]
            for network in NETWORKS for field in ("policy", *SIGNALS)
        }, **{
            f"target_minus_online_{field}": _difference(row[f"online_{field}"], row[f"target_{field}"])
            for field in SIGNALS
        }})
    return pairs


def _long_views(endpoints: list[dict], indices: dict) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    matched = [row for row in endpoints if row["variant"] != "mse" and row["base_block"] in LONG_BLOCKS[row["p"]]]
    summaries = _cells(matched)
    group = group_rows(matched, CELL)
    reduced_cell = ("architecture", "variant", "p", "N")
    records, overview = [], []
    selected_metrics = ("oracle_wrong", "wrong_unanimous", "wrong_ge9", "gap", "policy_loss",
                        "one_action_regret", "support_votes", "mean_head_abs_gap_error")
    before_updates, after_updates = 3000, 12000
    for key in sorted({k[:-1] for k in group}):
        identity = dict(zip(reduced_cell, key, strict=True))
        indexed = []
        for update in (before_updates, after_updates):
            rows = unique_index(group[(*key, update)], lambda row: row["base_block"], "04D2 continuation")
            require_equal(tuple(sorted(rows)), LONG_BLOCKS[identity["p"]], f"{key} long-cohort pairing")
            indexed.append([rows[block] for block in sorted(rows)])
        starts, ends = indexed
        for start, end in zip(starts, ends, strict=True):
            for field in ("job_id", "dataset_id", "base_block", "pair_id", "event_count"):
                require_equal(start[field], end[field], f"matched continuation {key} {field}")
        draws = indices[len(starts)]
        for network in NETWORKS:
            shared = {**identity, "network": network, "first_updates": before_updates, "last_updates": after_updates}
            for start, end in zip(starts, ends, strict=True):
                records.append({
                    **shared, "base_block": start["base_block"], "pair_id": start["pair_id"],
                    "dataset_id": start["dataset_id"], "job_id": start["job_id"],
                    **{f"{phase}_{field}": row[f"{network}_{field}"]
                       for phase, row in (("at_3000", start), ("at_12000", end))
                       for field in ("action", "policy", *selected_metrics)},
                })
            for field in selected_metrics:
                result = _interval(field, [row[f"{network}_{field}"] for row in starts],
                                   [row[f"{network}_{field}"] for row in ends], draws)
                renamed = {
                    name.replace("target_minus_online", "change")
                    .replace("target", "at_12000").replace("online", "at_3000"): value
                    for name, value in result.items()
                }
                overview.append({**shared, **renamed})
    return _flatten_pairs(matched), summaries, records, overview


def _geometry_cells(rows: list[dict]) -> list[dict]:
    summaries = []
    for key, rows_in_cell in group_rows(rows, CELL).items():
        cell = {**dict(zip(CELL, key, strict=True)), "blocks": len(rows_in_cell)}
        names = tuple(name for name in rows_in_cell[0] if name.startswith(("online_", "target_")))
        for field in names:
            cell[f"mean_{field}"] = _mean(row[field] for row in rows_in_cell)
        summaries.append(cell)
    return summaries


def _hybrid_cells(rows: list[dict]) -> list[dict]:
    dimensions = (*CELL, "baseline", "replaced", "mean_donor", "center_donor")
    summaries = []
    for key, subset in group_rows(rows, dimensions).items():
        changes = Counter(row["support_vote_change_vs_arithmetic_baseline"] for row in subset)
        summaries.append({
            **dict(zip(dimensions, key, strict=True)), "blocks": len(subset),
            "support_votes_higher_blocks": sum(n for delta, n in changes.items() if delta > 0),
            "support_votes_unchanged_blocks": changes[0],
            "support_votes_lower_blocks": sum(n for delta, n in changes.items() if delta < 0),
            "actions_changed_vs_arithmetic_baseline": sum(row["action_changed_vs_arithmetic_baseline"] for row in subset),
            "hybrid_advances": sum(row["hybrid_action"] for row in subset),
            "hybrid_unanimous": sum(row["hybrid_support_votes"] == HEADS for row in subset),
            "arithmetic_baseline_action_disagrees_with_saved": sum(
                row["baseline_arithmetic_action"] != row["baseline_saved_action"] for row in subset),
            "arithmetic_baseline_votes_disagree_with_saved": sum(
                row["baseline_arithmetic_support_votes"] != row["baseline_saved_support_votes"] for row in subset),
            "mean_hybrid_support_votes": _mean(row["hybrid_support_votes"] for row in subset),
            "mean_support_vote_change": _mean(row["support_vote_change_vs_arithmetic_baseline"] for row in subset),
        })
    return summaries


def _scope(rows: list[dict]) -> list[dict]:
    selected = [row for row in rows if (row["architecture"], row["variant"]) == ("dqn", "huber1")]
    views = [("both", selected), *[(str(p), [row for row in selected if row["p"] == p]) for p in sorted(BASE_BLOCKS)]]
    return [{"p": p, "readouts": len(group), "unique_fit_jobs": len({r["job_id"] for r in group}),
             "unique_datasets": len({r["dataset_id"] for r in group}),
             "independent_base_blocks": len({r["base_block"] for r in group}),
             "target_all_heads_advance": sum(row["target_advance_votes"] == HEADS for row in group),
             "online_all_heads_advance": sum(row["online_advance_votes"] == HEADS for row in group)}
            for p, group in views]


def paired_aggregation(endpoints: list[dict], heads: list[dict], output: Path) -> dict:
    """Export complete-block comparisons, fitted geometry, and arithmetic hybrids."""
    rows, geometry, hybrids = _enrich(endpoints, heads)
    primary_key = ("dqn", "huber1", HIGH, 3200, 3000)
    primary = sorted((row for row in rows if tuple(row[f] for f in CELL) == primary_key),
                     key=lambda row: row["base_block"])
    require_equal(tuple(row["base_block"] for row in primary), BASE_BLOCKS[HIGH], "primary sorted blocks")
    indices = {n: np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, (BOOTSTRAP_DRAWS, n))
               for n in (20, 10, 5)}
    primary_intervals = [_interval(field, [row[f"online_{field}"] for row in primary],
                                   [row[f"target_{field}"] for row in primary], indices[len(primary)])
                         for field in SIGNALS]
    matched, matched_cells, long_pairs, long_changes = _long_views(rows, indices)
    scope = _scope(rows)
    cells = _cells(rows)
    tables = {
        "primary_pairs.csv": _flatten_pairs(primary), "primary_intervals.csv": primary_intervals,
        "cell_summaries.csv": cells, "matched_long_pairs.csv": matched, "matched_long_cells.csv": matched_cells,
        "matched_long_change_blocks.csv": long_pairs, "matched_long_changes.csv": long_changes,
        "geometry_blocks.csv": geometry, "geometry_cells.csv": _geometry_cells(geometry),
        "hybrid_blocks.csv": hybrids, "hybrid_cells.csv": _hybrid_cells(hybrids), "huber1_dqn_scope.csv": scope,
    }
    for filename, table in tables.items():
        write_rows(output / filename, table)
    return {
        "seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_DRAWS, "unit": "whole independent base block",
        "contrast": "target minus online", "primary_block_ids": list(BASE_BLOCKS[HIGH]),
        "primary": {row["metric"]: row for row in primary_intervals},
        "huber1_dqn_repeated_readouts": scope,
        "maximum_error_variance_identity_discrepancy": max(
            row[f"{net}_variance_identity_absolute_error"] or 0. for row in geometry for net in NETWORKS
        ),
        "table_rows": {name: len(table) for name, table in tables.items()},
    }
