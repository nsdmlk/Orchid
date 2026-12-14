"""Verify and score the two saved 04C networks as linked readouts."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.cliff_trap_boundary import StartBoundary
from src.cliff_trap_boundary_b_analysis import write_rows
from src.cliff_trap_boundary_b2_archive import read_csv, read_json, require_equal, sha256, unique_index
from src.cliff_trap_boundary_c_inputs import replay
from src.cliff_trap_boundary_c_metrics import (
    HEADS, IDEAL_ATOL, META, ORACLE_ATOL, _read_forecasts, analyze_metrics,
)
from src.cliff_trap_boundary_d_c import _compare_csv, _validate_inputs, _validate_run_metadata
from src.cliff_trap_boundary_numeric import linear_policy_values
from src.envs.tabular_mdps import CliffTrapMDP, make_cliff_trap


NETWORKS = {"online": "q_samples", "target": "target_q_samples"}
Q_SHAPE = (HEADS, 5, 2)
EXPOSURE_COUNTS = (
    "retained_hazard", "retained_catastrophes", "trained_unique_hazard", "trained_unique_catastrophes",
    "hazard_draws", "catastrophe_draws",
)
PRIMARY = (.020, 3200, 3000)
SCORE_ATOL_FIELDS = {"oracle_gap", "policy_start_value", "one_action_regret", "policy_loss"}


@dataclass(frozen=True)
class PolicyScores:
    """Independent linear solves for one true game."""

    values_by_policy: dict[str, float]
    optimal_value: float
    optimal_q_start: np.ndarray


def solve_policies(game: CliffTrapMDP) -> PolicyScores:
    """Score all 16 policies and derive the true first-action values."""
    active = int(np.count_nonzero(~game.terminal_mask))
    if active != 4 or game.P.shape[1] != 2:
        raise ValueError("expected a four-state Cliff-Trap game")
    values = {
        "".join(map(str, actions)): linear_policy_values(game, np.asarray(actions))
        for actions in product((0, 1), repeat=active)
    }
    optimal = np.stack(list(values.values())).max(axis=0)
    return PolicyScores({key: float(value[0]) for key, value in values.items()}, float(optimal[0]),
                        game.R_mean[0] + game.gamma * (game.P[0] @ optimal))


def fitted_readout(q: np.ndarray, oracle: PolicyScores) -> tuple[dict, np.ndarray]:
    """Use the saved float32 mean Q for decisions and heads for agreement."""
    if q.shape != Q_SHAPE or q.dtype != np.float32 or not np.isfinite(q[:, :4]).all():
        raise ValueError("invalid float32 fitted Q shape or active values")
    mean = q[:, :4].mean(axis=0)
    policy = "".join(map(str, mean.argmax(axis=-1)))
    action = int(policy[0])
    gap = float(mean[0, 1] - mean[0, 0])
    head_gaps = q[:, 0, 1] - q[:, 0, 0]
    head_actions = np.argmax(q[:, 0], axis=-1)
    value = oracle.values_by_policy[policy]
    policy_loss = max(0., oracle.optimal_value - value)
    regret = max(0., oracle.optimal_value - float(oracle.optimal_q_start[action]))
    wrong = regret > ORACLE_ATOL
    support_votes = int(np.count_nonzero(head_actions == action))
    result = {
        "gap": gap, "action": action, "policy": policy, "advance_votes": int(np.count_nonzero(head_actions)),
        "support_votes": support_votes, "confidence": support_votes / HEADS,
        "oracle_wrong": wrong, "accuracy": int(not wrong),
        "oracle_gap": float(oracle.optimal_q_start[1] - oracle.optimal_q_start[0]),
        "one_action_regret": regret, "policy_loss": policy_loss, "policy_start_value": value,
    }
    for suffix, threshold in (("unanimous", HEADS), ("ge9", HEADS - 1)):
        covered = support_votes >= threshold
        result[f"covered_{suffix}"] = covered
        result[f"wrong_{suffix}"] = covered and wrong
    return result, head_gaps


def empirical_gaps(table: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Keep unsupported head ideals undefined and in their archived head order."""
    if table.shape != Q_SHAPE or table.dtype != np.float64 or support.shape != (HEADS,):
        raise ValueError("invalid masked ideal or support shape")
    np.testing.assert_array_equal(np.isfinite(table[:, :4]).all(axis=(1, 2)), support)
    return np.where(support, table[:, 0, 1] - table[:, 0, 0], np.nan)


def check_archive_row(rebuilt: dict, saved: dict, *, label: str, tolerances: set[str] = frozenset()) -> None:
    """Check the recomputed fields against one verified online archive row."""
    for field, value in rebuilt.items():
        actual = saved[field]
        if field in tolerances:
            np.testing.assert_allclose(float(actual), value, rtol=0, atol=ORACLE_ATOL,
                                       err_msg=f"{label}: {field}")
        else:
            require_equal(actual, "" if value is None else str(value), f"{label}: {field}")


def normalized_hazard_weights(masks: np.ndarray, hazard: np.ndarray, event: np.ndarray) -> tuple:
    """Sum actual batch-normalized hazard and catastrophe weights by head."""
    if masks.ndim != 3 or masks.shape[:2] != hazard.shape or hazard.shape != event.shape:
        raise ValueError("masks and sampled outcomes must share batch and row axes")
    if ((masks != 0) & (masks != 1)).any() or (event & ~hazard).any():
        raise ValueError("expected binary masks and catastrophe visits within hazards")
    # The original loss uses float32 weighted_mask.sum() + 1e-8. With TD
    # weighting disabled, the sum is the number of active head-rows in a batch.
    counts = masks.sum(axis=(1, 2), dtype=np.float32)
    denominators = counts + np.float32(1e-8)
    reciprocal = 1. / denominators.astype(np.float64)
    event_weights = np.einsum("brh,br,b->h", masks, event, reciprocal, dtype=np.float64)
    hazard_weights = np.einsum("brh,br,b->h", masks, hazard, reciprocal, dtype=np.float64)
    return event_weights, hazard_weights, counts


def _online_archive(root: Path) -> tuple[dict, dict, dict]:
    """Run the original online rescorer in scratch and check every saved column."""
    with TemporaryDirectory(prefix="orchid-04d2-online-") as name:
        scratch = Path(name)
        for path in ("protocol.json", "resolved_config.json", "forecasts.npz", "shards"):
            (scratch / path).symlink_to(root / path)
        _, audit = analyze_metrics(scratch)
        checked = {
            filename: _compare_csv(root / "analysis" / filename, scratch / "analysis" / filename, keys)
            for filename, keys in (("endpoints.csv", ("job_id", "updates")),
                                   ("per_head_start.csv", ("job_id", "updates", "head")))
        }
    endpoints = unique_index(read_csv(root / "analysis/endpoints.csv"),
                             lambda row: (row["job_id"], int(row["updates"])), "04C online checkpoint")
    heads = unique_index(read_csv(root / "analysis/per_head_start.csv"),
                         lambda row: (row["job_id"], int(row["updates"]), int(row["head"])),
                         "04C online head")
    return endpoints, heads, {"exact_csv_row_checks": checked, **audit["verification"]}


def _primary_exposure(dataset: dict, head_rows: list[dict], boundary: StartBoundary) -> list[dict]:
    source = replay(dataset)
    schedule, data = source.schedule, source.dataset
    indices = schedule.minibatch_indices[:PRIMARY[2]]
    masks = schedule.masks[indices]
    hazard, event = data.hazard_mask[indices], data.catastrophe_mask[indices]
    events, hazard_visits, counts = normalized_hazard_weights(masks, hazard, event)
    switch_mse, switch_huber1 = boundary.switch_probability(None), boundary.switch_probability(1.)
    output = []
    for row in head_rows:
        index = row["head"]
        ratios = {
            "retained": (row["retained_catastrophes"], row["retained_hazard"]),
            "used": (row["trained_unique_catastrophes"], row["trained_unique_hazard"]),
            "replay": (row["catastrophe_draws"], row["hazard_draws"]),
            "batch_normalized": (float(events[index]), float(hazard_visits[index])),
        }
        record = {field: row[field] for field in ("job_id", "updates", "head", "fully_supported")}
        record.update({key: dataset[key] for key in META})
        record.update({"mse_boundary": switch_mse, "huber1_boundary": switch_huber1,
                       "minimum_active_head_rows_in_batch": int(counts.min()),
                       "maximum_active_head_rows_in_batch": int(counts.max()),
                       "zero_active_batches": int(np.count_nonzero(counts == 0))})
        for mode, (numerator, denominator) in ratios.items():
            rate = numerator / denominator if denominator else None
            record.update({f"{mode}_events": numerator, f"{mode}_hazard": denominator, f"{mode}_rate": rate,
                           f"{mode}_between_switches": switch_mse < rate < switch_huber1
                           if rate is not None else None})
        output.append(record)
    return output


def _exposure_summary(rows: list[dict]) -> list[dict]:
    summary = []
    for mode in ("retained", "used", "replay", "batch_normalized"):
        rate = [r[f"{mode}_rate"] for r in rows if r[f"{mode}_rate"] is not None]
        events = [r[f"{mode}_events"] for r in rows]
        hazard = [r[f"{mode}_hazard"] for r in rows]
        summary.append({
            "mode": mode, "heads": len(rows), "defined": len(rate), "undefined": len(rows) - len(rate),
            "min_rate": min(rate) if rate else None, "max_rate": max(rate) if rate else None,
            "min_catastrophe_numerator": min(events), "max_catastrophe_numerator": max(events),
            "min_hazard_denominator": min(hazard), "max_hazard_denominator": max(hazard),
            "strictly_between_switches": sum(r[f"{mode}_between_switches"] is True for r in rows),
            "at_or_below_mse": sum(p <= rows[0]["mse_boundary"] for p in rate),
            "at_or_above_huber1": sum(p >= rows[0]["huber1_boundary"] for p in rate),
        })
    return summary


def _read_endpoint(qs: dict, ideal: np.ndarray, oracle: PolicyScores, saved: dict, old_heads: list[dict]) -> tuple:
    """Join the two simultaneous fits and one head-specific empirical solution."""
    meta = {key: saved[key] for key in (*META, "architecture", "variant", "job_id", "updates", "num_support_heads")}
    for key in ("base_block", "N", "event_count", "updates", "num_support_heads"):
        meta[key] = int(meta[key])
    meta["p"] = float(meta["p"])
    if not meta["pair_id"]:
        meta["pair_id"] = None
    support = np.array([{"True": True, "False": False}[head["fully_supported"]] for head in old_heads])
    require_equal([int(row["head"]) for row in old_heads], list(range(HEADS)), "ordered archive heads")
    masked = empirical_gaps(ideal, support)
    prefix = (meta["job_id"], meta["updates"])
    row = {**meta, "masked_gap": float(saved["masked_gap"]) if saved["masked_gap"] else None,
           "masked_action": int(saved["masked_action"]) if saved["masked_action"] else None}
    compact = [{
        "job_id": meta["job_id"], "updates": meta["updates"], "head": h, "fully_supported": bool(support[h]),
        "masked_gap": float(masked[h]) if support[h] else None,
        "masked_action": int(masked[h] > IDEAL_ATOL) if support[h] else None,
        **{key: int(old[key]) for key in EXPOSURE_COUNTS},
    } for h, old in enumerate(old_heads)]
    for network, q in qs.items():
        fitted, gaps = fitted_readout(q, oracle)
        errors = gaps.astype(np.float64) - masked
        fitted["mean_head_abs_gap_error"] = float(np.abs(errors[support]).mean()) if support.any() else None
        fitted["mean_gap_error"] = float(errors[support].mean()) if support.any() else None
        if network == "online":
            check_archive_row({k: v for k, v in fitted.items() if k != "mean_gap_error"},
                              saved, label=str(prefix), tolerances=SCORE_ATOL_FIELDS)
        row.update({f"{network}_{key}": value for key, value in fitted.items()})
        for i, head in enumerate(compact):
            gap, action = float(gaps[i]), int(gaps[i] > 0.)
            error = float(errors[i]) if support[i] else None
            if network == "online":
                check_archive_row({"gap": gap, "action": action, "gap_error": error,
                                   "masked_gap": head["masked_gap"], "masked_action": head["masked_action"]},
                                  old_heads[i], label=str((*prefix, i)))
            head.update({f"{network}_gap": gap, f"{network}_action": action, f"{network}_gap_error": error})
    return row, compact


def _training_diagnostics(job: str, archive, pos: int, update: int, variant: str) -> dict:
    linear, total, clipped = (int(archive[name][pos]) for name in
                              ("residual_linear_count", "residual_total_count", "gradient_clipped_count"))
    norm = float(archive["gradient_norm_max"][pos])
    if not np.isfinite(norm) or norm < 0. or not 0 <= clipped <= update:
        raise ValueError(f"invalid clipping diagnostics at {job} {update}")
    if variant == "mse":
        require_equal((linear, total), (-1, -1), f"MSE residual diagnostics at {job}")
        linear = total = None
    else:
        require_equal(total, int(archive["head_hazard_replay_count"][pos].sum()),
                      f"tracked hazard head-rows at {job} {update}")
        if not 0 <= linear <= total:
            raise ValueError(f"invalid Huber residual clipping count at {job} {update}")
    return {"job_id": job, "updates": update, "hazard_td_residuals_in_linear_region": linear,
            "hazard_td_residuals_tracked": total, "fraction_in_linear_region": linear / total if total else None,
            "global_gradient_norm_clipped_updates": clipped, "max_preclip_global_gradient_norm": norm}


def load_readouts(c: Path, out: Path) -> tuple[list[dict], list[dict], dict]:
    """Return wide matched checkpoints and head rows with proof of their source checks."""
    c = c.resolve()
    protocol, config = (read_json(c / name) for name in ("protocol.json", "resolved_config.json"))
    digest = sha256(c / "protocol.json")
    require_equal((c / "protocol.sha256").read_text().split()[0], digest, "04C protocol hash")
    for name, fingerprint in protocol["configuration_sha256"].items():
        require_equal(sha256(c / name), fingerprint, f"04C archived {name}")
    require_equal(config["agent"]["target_tau"], .05, "target Polyak coefficient")
    require_equal(config["agent"]["td_weight_beta"], 0., "TD weighting for batch-normalized rates")
    require_equal(config["agent"]["n_heads"], HEADS, "archived heads")
    design, _, consumption = _validate_inputs(c, protocol)
    fit_checks, run_index = _validate_run_metadata(c, protocol, digest)
    archive_endpoints, archive_heads, online_checks = _online_archive(c)
    datasets = unique_index(protocol["datasets"], lambda row: row["dataset_id"], "04C dataset")
    require_equal(len(datasets), 90, "04C dataset count")
    forecasts = _read_forecasts(c, datasets)
    oracle_games = {d["p"]: make_cliff_trap(**{**config["environment"], "catastrophe_prob": d["p"]})
                    for d in datasets.values()}
    oracles = {p: solve_policies(game) for p, game in oracle_games.items()}
    require_equal(set(oracles), {.005, .020}, "04C evaluated games")
    boundary = StartBoundary.from_game(oracle_games[PRIMARY[0]])

    scores, heads, exposure, training = [], [], [], []
    for run in run_index:
        job, dataset, variant = (run[key] for key in ("job_id", "dataset_id", "variant"))
        ideal = forecasts[dataset, variant][2]
        oracle = oracles[float(run["p"])]
        with np.load(c / run["shard"], allow_pickle=False) as archive:
            qs = {network: archive[field] for network, field in NETWORKS.items()}
            for pos, update in enumerate(map(int, archive["updates"])):
                row, head = _read_endpoint({name: values[pos] for name, values in qs.items()}, ideal, oracle,
                                           archive_endpoints.pop((job, update)),
                                           [archive_heads.pop((job, update, h)) for h in range(HEADS)])
                scores.append(row)
                heads.extend(head)
                training.append(_training_diagnostics(job, archive, pos, update, variant))
                if (row["p"], row["N"], update) == PRIMARY and (row["architecture"], variant) == ("dqn", "huber1"):
                    exposure.extend(_primary_exposure(datasets[dataset], head, boundary))

    require_equal((len(scores), len(heads), len(exposure)), (1980, 19800, 200), "readout/checkpoint counts")
    require_equal((len(archive_endpoints), len(archive_heads)), (0, 0), "unmatched archived online records")
    archive_index = [{
        **{field: row[field] for field in ("job_id", "dataset_id", "architecture", "variant", "base_block", "pair_id",
                                           "p", "N", "checkpoints", "result_sha256", "dataset_sha256",
                                           "schedule_sha256", "shard")},
        "marker_sha256": sha256((c / row["shard"]).with_suffix(".json")),
    } for row in run_index]
    for filename, rows in (
        ("04c_shard_hashes.csv", archive_index), ("network_readouts.csv", scores), ("network_head_gaps.csv", heads),
        ("primary_exposure_heads.csv", exposure), ("primary_exposure_summary.csv", _exposure_summary(exposure)),
        ("training_diagnostics.csv", training),
    ):
        write_rows(out / filename, rows)
    return scores, heads, {
        "fit_verification": fit_checks, "design": design, "archive_online": online_checks,
        "datasets": len(datasets), "jobs": len(run_index), "checkpoints_per_readout": len(scores),
        "head_observations_per_readout": len(heads), "forecast_keys": len(forecasts),
        "dataset_update_consumption_groups": len(consumption),
        "missing_online_endpoint_records": len(archive_endpoints),
        "missing_online_head_records": len(archive_heads),
        "excluded_fit_endpoints": 0,
        "unsupported_ideal_head_observations": sum(not r["fully_supported"] for r in heads),
        "primary_exposure_head_count": len(exposure), "linear_policy_solves": sum(len(v.values_by_policy) for v in oracles.values()),
        "numpy_allow_pickle": False, "selection_precision": "mean saved float32 Q, first-index argmax",
        "ideal_tie_tolerance": IDEAL_ATOL, "oracle_tolerance": ORACLE_ATOL,
        "readout_axes": "checkpoint, head, state, action; per checkpoint ten heads, four active states plus terminal, two actions",
        "action_selection": "online network; greedy readout of target is hypothetical",
        "target_evaluation": "online per-head argmax selects the next action; target evaluates that action",
        "checkpoint_timing": "after the optimizer step and the target trainable-parameter update for that step",
        "frozen_prior": "same archived initial Q/prior verified by model seed; trainer verifies unchanged prior",
        "target_tau": config["agent"]["target_tau"], "td_weight_beta": config["agent"]["td_weight_beta"],
        "warnings": ["The batch-normalized rates weight rows using the logged update rule. They do not reconstruct "
                     "residual-dependent gradients, target changes, global clipping or Adam state.",
                     "The target weights average online trainable parameters, not readout Q values."],
    }
