"""Exploratory whole-block tests of the archived 04B start forecasts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_analysis import PRIMARY_CUTOFFS, write_rows


ARCHITECTURES = ("dqn", "table")
PREDICTORS = ("pooled", "masked", "common", "always_safe", "always_advance")
COMPARISONS = (("pooled", "masked"), ("common", "masked"), ("pooled", "common"))
SEED_FIELDS = ("data_seed", "replay_seed", "model_seed")
PERMUTATION_SEED = 2026121301
PERMUTATIONS = 50_000


def ordered_grid(rows: list[dict], architecture: str) -> list[list[dict]]:
    """Return one row per predetermined block and cutoff, in that order."""
    indexed = {}
    for row in rows:
        if row["architecture"] != architecture:
            continue
        key = row["block"], row["huber_delta"]
        if key in indexed:
            raise ValueError(f"duplicate primary block/cutoff: {architecture}, {key}")
        indexed[key] = row
    expected = {(block, cutoff) for block in range(20) for cutoff in PRIMARY_CUTOFFS}
    if indexed.keys() != expected:
        raise ValueError(f"incomplete primary grid: {architecture}")
    return [[indexed[block, cutoff] for cutoff in PRIMARY_CUTOFFS] for block in range(20)]


def cross_mismatch_counts(fitted: np.ndarray, masked: np.ndarray) -> np.ndarray:
    """Count mismatch across corresponding cutoffs for every block pair."""
    if (fitted.shape != masked.shape or fitted.ndim != 2 or min(fitted.shape) == 0
            or not np.isin(fitted, (0, 1)).all() or not np.isin(masked, (0, 1)).all()):
        raise ValueError("expected equally shaped binary block-by-cutoff arrays")
    return np.count_nonzero(fitted[:, None, :] != masked[None, :, :], axis=2)


def permutation_test(
    mismatch: np.ndarray, n_cutoffs: int, *, seed: int, resamples: int
) -> dict:
    """Compute an integer-count lower-tail permutation test with ties included."""
    n = len(mismatch) if mismatch.ndim == 2 else 0
    if (mismatch.shape != (n, n) or n < 2 or n_cutoffs < 1 or resamples < 1
            or not np.issubdtype(mismatch.dtype, np.integer)
            or np.any(mismatch < 0) or np.any(mismatch > n_cutoffs)):
        raise ValueError("invalid square mismatch-count matrix or resampling settings")
    rows = np.arange(n)
    observed = int(mismatch.trace())
    off_diagonal = int(mismatch.sum()) - observed
    diagonal_error = observed / (n * n_cutoffs)
    off_diagonal_error = off_diagonal / (n * (n - 1) * n_cutoffs)
    gain = (off_diagonal - (n - 1) * observed) / (n * (n - 1) * n_cutoffs)
    rng = np.random.default_rng(seed)
    totals = np.asarray([mismatch[rows, rng.permutation(n)].sum() for _ in range(resamples)])
    below, tied = int(np.count_nonzero(totals < observed)), int(np.count_nonzero(totals == observed))
    return {
        "blocks": n, "cutoffs": n_cutoffs, "diagonal_misses": observed,
        "diagonal_error": diagonal_error, "off_diagonal_error": off_diagonal_error,
        "off_diagonal_minus_diagonal": gain, "seed": seed, "permutations": resamples,
        "permuted_less": below, "permuted_equal": tied, "permuted_less_or_equal": below + tied,
        "lower_tail_p_value": (1 + below + tied) / (resamples + 1),
        "permuted_error_mean": float(totals.mean() / (n * n_cutoffs)),
        "permuted_error_95_percentiles": np.quantile(totals / (n * n_cutoffs), (.025, .975)).tolist(),
    }


def summarize_predictions(actions: np.ndarray) -> dict:
    """Summarize action counts and directional disagreements for a row group."""
    if (actions.ndim != 2 or not len(actions) or actions.shape[1] != len(PREDICTORS) + 1
            or not np.isin(actions, (0, 1)).all()):
        raise ValueError("expected fitted and predicted binary actions")
    fitted = actions[:, 0].astype(bool)
    predictions = dict(zip(PREDICTORS, actions[:, 1:].T.astype(bool), strict=True))
    count = len(fitted)
    advances = int(fitted.sum())
    stats = {"observations": count, "fitted_advances": advances,
             "fitted_safe": count - advances, "fitted_advance_rate": advances / count}
    for field, predicted in predictions.items():
        advance_fitted_safe = int(np.count_nonzero(predicted & ~fitted))
        safe_fitted_advance = int(np.count_nonzero(~predicted & fitted))
        misses = advance_fitted_safe + safe_fitted_advance
        stats.update({
            f"{field}_misses": misses, f"{field}_miss_rate": misses / count,
            f"{field}_advances": int(predicted.sum()), f"{field}_advance_rate": float(predicted.mean()),
            f"{field}_advance_fitted_safe": advance_fitted_safe,
            f"{field}_safe_fitted_advance": safe_fitted_advance,
        })
    for first, second in COMPARISONS:
        a, b = predictions[first], predictions[second]
        up, down = b & ~a, ~b & a
        wins = int(np.count_nonzero((a != fitted) & (b == fitted)))
        losses = int(np.count_nonzero((a == fitted) & (b != fitted)))
        stats.update({
            f"{first}_{second}_disagree": wins + losses,
            f"{second}_advance_{first}_safe": int(np.count_nonzero(up)),
            f"{second}_safe_{first}_advance": int(np.count_nonzero(down)),
            f"{second}_advance_{first}_safe_fitted_advance": int(np.count_nonzero(up & fitted)),
            f"{second}_safe_{first}_advance_fitted_safe": int(np.count_nonzero(down & ~fitted)),
            f"{second}_wins_over_{first}": wins, f"{second}_losses_to_{first}": losses,
            f"{first}_minus_{second}": (wins - losses) / count,
        })
    return stats


def _read_frozen_scores(path: Path) -> dict:
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row["architecture"], int(row["block"])
            if key in rows:
                raise ValueError(f"duplicate frozen primary block: {key}")
            rows[key] = row
    if rows.keys() != {(arch, block) for arch in ARCHITECTURES for block in range(20)}:
        raise ValueError("incomplete frozen primary block table")
    return rows


def _validate_frozen_block(archive: dict, stats: dict) -> None:
    n = stats["observations"]
    frozen = {
        "cutoffs": n,
        "pooled_miss": stats["pooled_miss_rate"],
        "masked_miss": stats["masked_miss_rate"],
        "common_miss": stats["common_miss_rate"],
        "pooled_masked_predictors_disagree": stats["pooled_masked_disagree"] / n,
        "common_masked_predictors_disagree": stats["common_masked_disagree"] / n,
        "common_pooled_predictors_disagree": stats["pooled_common_disagree"] / n,
        "pooled_minus_masked": stats["pooled_minus_masked"],
        "common_minus_masked": stats["common_minus_masked"],
    }
    for key, expected in frozen.items():
        if float(archive[key]) != expected:
            raise ValueError(f"archived {key} differs in {archive['architecture']} block {archive['block']}")


def _validate_seed_design(grids: dict) -> dict:
    profiles = []
    for dqn, table in zip(grids["dqn"], grids["table"], strict=True):
        block_seeds = tuple(dqn[0][field] for field in SEED_FIELDS)
        for row in dqn + table:
            if tuple(row[field] for field in SEED_FIELDS) != block_seeds:
                raise ValueError(f"primary replay seeds differ inside block {row['block']}")
            if (row.get("arm"), row.get("mask_design"), row.get("event_count"), row.get("hazard_count")) != (
                "primary", "ordinary", 16, 800,
            ):
                raise ValueError(f"unexpected design for primary replay {row['job_id']}")
        for left, right in zip(dqn, table, strict=True):
            for field in ("dataset_sha256", "mask_sha256", "masked_action", "pooled_action"):
                if left[field] != right[field]:
                    raise ValueError(f"architectures use different {field} for {left['job_id']}")
        for field in ("dataset_sha256", "mask_sha256"):
            if len({row[field] for row in dqn}) != 1:
                raise ValueError(f"fit inputs vary by cutoff for {dqn[0]['job_id']}")
        profiles.append(block_seeds)
    for seeds in zip(*profiles, strict=True):
        if len(set(seeds)) != len(profiles):
            raise ValueError("the independent primary blocks share a seed")
    return {
        "blocks": len(profiles), "unique_data_replay_model_seeds_by_role": True,
        "design": "One ordinary-mask design with 16 events in 800 rows, common allocation and six aligned cutoffs",
        "permutation_null": "No association between fitted and mask-specific profiles within the common design",
        "inference_condition": (
            "Permutation inference assumes whole profiles are exchangeable under that null. "
            "Design and seed checks support one stratum. "
            "The test evaluates pairing association conditional on the observed profiles and does not isolate a causal mechanism."
        ),
    }


def _threshold_deductions(actions: np.ndarray, stats: dict) -> dict:
    fitted, pooled, masked, common = actions[:, :, :4].transpose((2, 0, 1))
    different = pooled != common
    cutoffs = [float(PRIMARY_CUTOFFS[i]) for i in np.flatnonzero(different.any(axis=0))]
    if cutoffs != [6.0, 6.5] or np.count_nonzero(different) != 40:
        raise ValueError("pooled and common thresholds differ on unexpected rows")
    if not (pooled[different] == 1).all() or not (common[different] == 0).all():
        raise ValueError("threshold opposition has an unexpected direction")
    difference = stats["pooled_misses"] - stats["common_misses"]
    safe = int(np.count_nonzero(fitted[different] == 0))
    advance = int(np.count_nonzero(fitted[different] == 1))
    if safe - advance != difference or safe + advance != 40:
        raise ValueError("pooled/common totals contradict opposite-action rows")
    return {
        "different_cutoffs": cutoffs, "different_rows": 40,
        "pooled_advance_common_safe": 40, "pooled_safe_common_advance": 0,
        "safe_choices": safe, "advance_choices": advance, "miss_difference": difference,
        "by_cutoff": [{"huber_delta": cutoff, "safe_choices": int(np.count_nonzero(fitted[:, i] == 0)),
                       "advance_choices": int(np.count_nonzero(fitted[:, i] == 1))}
                      for i, cutoff in enumerate(PRIMARY_CUTOFFS) if cutoff in cutoffs],
        "masked_wins_vs_pooled": stats["masked_wins_over_pooled"],
        "masked_losses_vs_pooled": stats["masked_losses_to_pooled"],
        "masked_wins_vs_common": stats["masked_wins_over_common"],
        "masked_losses_vs_common": stats["masked_losses_to_common"],
        "masked_advance_rate": float(masked.mean()),
        "totals_leave_unknown": (
            "The pooled/common miss difference identifies the total split on the 40 opposed rows. "
            "It leaves the split by cutoff, block identities and the direction of mask-specific changes unknown. "
            "For masks versus another forecast the signed miss difference alone leaves wins and losses unknown "
            "until the number of forecast disagreements is known."
        ),
    }


def audit_pairing(primary: list[dict], frozen_blocks_path: Path, rules: dict, output: Path) -> dict:
    """Reproduce frozen forecasts and add exploratory conditional pairing analyses."""
    if len(primary) != 240 or len({row["job_id"] for row in primary}) != 240:
        raise ValueError("expected 240 unique primary learner fits")
    grids = {arch: ordered_grid(primary, arch) for arch in ARCHITECTURES}
    design = _validate_seed_design(grids)
    common_cutoff = rules["common_cutoff"]
    tie_atol = rules["common_cutoff_tie_atol"]
    bootstrap = np.random.default_rng(rules["bootstrap_seed"]).integers(
        0, 20, size=(rules["bootstrap_replicates"], 20),
    )
    frozen_scores = _read_frozen_scores(frozen_blocks_path)
    historical_summary = json.loads((frozen_blocks_path.parent / "analysis.json").read_text())["primary"]["architectures"]
    decisions, blocks, cutoffs, matrices, summaries = [], [], [], [], []
    combined = {}
    for architecture, grid in grids.items():
        data = []
        for block, rows in enumerate(grid):
            points = []
            for row in rows:
                common = int(common_cutoff - row["huber_delta"] > tie_atol)
                point = [row[f"{kind}_action"] for kind in ("fitted", "pooled", "masked")] + [common, 0, 1]
                points.append(point)
                decisions.append({
                    **{field: row[field] for field in ("job_id", "architecture", "block", "huber_delta", *SEED_FIELDS,
                                                        "fitted_gap", "pooled_gap", "masked_gap")},
                    "fitted_action": point[0], "common_cutoff": common_cutoff,
                    **{f"{kind}_action": action for kind, action in zip(PREDICTORS, point[1:], strict=True)},
                    **summarize_predictions(np.asarray([point])),
                })
            block_data = np.asarray(points)
            stats = summarize_predictions(block_data)
            _validate_frozen_block(frozen_scores[architecture, block], stats)
            blocks.append({"architecture": architecture, "block": block,
                           **{field: rows[0][field] for field in SEED_FIELDS}, **stats})
            data.append(block_data)
        actions = np.asarray(data)
        for i, cutoff in enumerate(PRIMARY_CUTOFFS):
            cutoffs.append({"architecture": architecture, "huber_delta": cutoff,
                            **summarize_predictions(actions[:, i, :])})
        stats = summarize_predictions(actions.reshape(-1, len(PREDICTORS) + 1))
        expected = (55, 44, 41) if architecture == "dqn" else (80, 49, 40)
        if tuple(stats[f"{key}_misses"] for key in ("pooled", "masked", "common")) != expected:
            raise ValueError(f"failed to reproduce 04B miss counts for {architecture}")
        threshold = _threshold_deductions(actions, stats)
        if architecture == "dqn" and (
            threshold["safe_choices"], threshold["advance_choices"],
            threshold["masked_wins_vs_pooled"], threshold["masked_losses_vs_pooled"],
        ) != (27, 13, 21, 10):
            raise ValueError("failed to reproduce 04B DQN contrast deductions")
        architecture_blocks = blocks[-20:]
        uncertainty = {}
        for key in ("pooled_minus_masked", "common_minus_masked"):
            scores = np.asarray([r[key] for r in architecture_blocks])
            interval = np.quantile(scores[bootstrap].mean(axis=1), (.025, .975), method="linear").tolist()
            estimate = float(scores.mean())
            archived = historical_summary[architecture]
            if estimate != archived[key] or interval != archived[f"{key}_paired_95_percentile_ci"]:
                raise ValueError(f"failed to reproduce frozen {key} estimate or interval for {architecture}")
            uncertainty[key] = {"estimate": estimate, "interval_95": interval}
        mismatch = cross_mismatch_counts(actions[:, :, 0], actions[:, :, 2])
        permutation = permutation_test(mismatch, len(PRIMARY_CUTOFFS),
                                       seed=PERMUTATION_SEED, resamples=PERMUTATIONS)
        for i, row_counts in enumerate(mismatch):
            for j, count in enumerate(row_counts):
                matrices.append({"architecture": architecture, "fitted_block": i, "masked_profile_block": j,
                                 "mismatches": int(count), "mean_mismatch": int(count) / len(PRIMARY_CUTOFFS)})
        if architecture == "table":
            if stats["fitted_advances"] != 0 or stats["always_safe_misses"] != 0:
                raise ValueError("archived fitted table expected to choose safe on all primary fits")
            for key in PREDICTORS:
                if stats[f"{key}_misses"] != stats[f"{key}_advances"]:
                    raise ValueError("all-safe fitted decisions must miss exactly the forecast advances")
            if permutation["off_diagonal_minus_diagonal"] != 0 or permutation["lower_tail_p_value"] != 1:
                raise ValueError("all-safe fitted decisions must have zero pairing gain")
        summaries.append({
            "architecture": architecture, **stats,
            **{f"{key}_{bound}_95": item["interval_95"][index]
               for key, item in uncertainty.items() for index, bound in enumerate(("lower", "upper"))},
            **{f"pairing_{key}": permutation[key] for key in
               ("diagonal_error", "off_diagonal_error", "off_diagonal_minus_diagonal", "lower_tail_p_value")},
        })
        combined[architecture] = {
            "metrics": stats, "paired_improvements": uncertainty, "permutation": permutation,
            "threshold_deductions": threshold,
        }
    for name, rows in (
        ("pairing_decisions", decisions), ("pairing_blocks", blocks), ("pairing_by_cutoff", cutoffs),
        ("pairing_mismatch_matrix", matrices), ("pairing_summary", summaries),
    ):
        write_rows(output / f"{name}.csv", rows)
    return {
        "exploratory": True, "common_cutoff": common_cutoff,
        "bootstrap_seed": rules["bootstrap_seed"], "bootstrap_replicates": rules["bootstrap_replicates"],
        "exchangeability": design, "architectures": combined,
    }
