"""Closed-form empirical Cliff-Trap forecasts and historical design checks."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_numeric import solve_backup
from src.fixed_replay import generate_cliff_trap_dataset, make_replay_schedule


GAMMA = 0.95
SAFE_REWARD = 0.2
SUCCESS_REWARD = 1.0
CATASTROPHE_LOSS = 10.0
SAFE_VALUE = SAFE_REWARD / (1 - GAMMA)
TIE_TOLERANCE = 1e-10
MASK_SEED = 2026121204
MASK_ENSEMBLES = 100_000
MASK_HEADS = 10


def head_probabilities(event_counts: np.ndarray, exposures: np.ndarray) -> np.ndarray:
    """Estimate rates and represent an unobserved hazard by NaN."""
    events, visits = np.broadcast_arrays(event_counts, exposures)
    if (
        not np.issubdtype(events.dtype, np.integer)
        or not np.issubdtype(visits.dtype, np.integer)
        or np.any(events < 0)
        or np.any(events > visits)
    ):
        raise ValueError("expected integer counts satisfying 0 <= events <= exposures")
    return np.divide(events, visits, out=np.full(events.shape, np.nan), where=visits > 0)


def _backup_terms(
    probabilities: np.ndarray, cutoff: np.ndarray | float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return safe-action Q and final advance Q at the optimal start value."""
    success_probability = 1 - probabilities
    expected_cycle = (
        GAMMA**3 * (success_probability * SUCCESS_REWARD - probabilities * CATASTROPHE_LOSS)
        / (1 - GAMMA**4 * success_probability)
    )
    if cutoff is None:
        start_value = np.maximum(SAFE_VALUE, expected_cycle)
        success_q = SUCCESS_REWARD + GAMMA * start_value
        final_q = success_probability * success_q - probabilities * CATASTROPHE_LOSS
    else:
        # If advancing is optimal, a cycle proceeds through all four states.
        # The relevant clipped branch has the catastrophe target in the linear region.
        minority_ratio = np.minimum(probabilities, success_probability) / np.maximum(
            probabilities, success_probability
        )
        clipped_cycle = GAMMA**3 * (SUCCESS_REWARD - cutoff * minority_ratio) / (1 - GAMMA**4)
        mean_cycle_target_gap = SUCCESS_REWARD + GAMMA * expected_cycle + CATASTROPHE_LOSS
        clipped_success_majority = (
            (probabilities < 0.5) & (success_probability * mean_cycle_target_gap > cutoff)
        )
        start_value = np.maximum(
            SAFE_VALUE, np.where(clipped_success_majority, clipped_cycle, expected_cycle)
        )
        success_q = SUCCESS_REWARD + GAMMA * start_value
        target_gap = success_q + CATASTROPHE_LOSS
        mean_q = success_probability * success_q - probabilities * CATASTROPHE_LOSS
        clipped_q = np.where(
            probabilities < 0.5,
            success_q - cutoff * minority_ratio,
            -CATASTROPHE_LOSS + cutoff * minority_ratio,
        )
        # At p=.5 the midpoint of the zero-score interval equals the mean.
        final_q = np.where(
            (np.maximum(probabilities, success_probability) * target_gap <= cutoff)
            | (probabilities == 0.5), mean_q, clipped_q,
        )
    return SAFE_REWARD + GAMMA * start_value, final_q


def _validate_inputs(
    probabilities: np.ndarray | float, cutoff: np.ndarray | float | None
) -> tuple[np.ndarray, np.ndarray | None]:
    p = np.asarray(probabilities, dtype=np.float64)
    if np.any(~np.isnan(p) & (~np.isfinite(p) | (p < 0) | (p > 1))):
        raise ValueError("probabilities must be in [0, 1] or NaN if unsupported")
    d = None if cutoff is None else np.asarray(cutoff, dtype=np.float64)
    if d is not None and (np.any(~np.isfinite(d)) or np.any(d <= 0)):
        raise ValueError("Huber cutoff must be finite and positive")
    return p, d


def ideal_q(
    probabilities: np.ndarray | float, cutoff: np.ndarray | float | None,
) -> np.ndarray:
    """Return Q for each rate, with trailing axes (state, action) and a dummy trap row."""
    safe_q, final_q = _backup_terms(*_validate_inputs(probabilities, cutoff))
    q = np.zeros((*final_q.shape, 5, 2), dtype=np.float64)
    q[..., :4, 0] = safe_q[..., None]
    q[..., 3, 1] = final_q
    for state in (2, 1, 0):
        q[..., state, 1] = GAMMA * np.maximum(safe_q, q[..., state + 1, 1])
    return q


def _start_gaps(probabilities: np.ndarray, cutoff: np.ndarray | float | None) -> np.ndarray:
    safe_q, final_q = _backup_terms(probabilities, cutoff)
    # After the first advance, the best delayed safe reset is the first one.
    return np.maximum(GAMMA * safe_q, GAMMA**3 * final_q) - safe_q


def start_gaps(
    probabilities: np.ndarray | float, cutoff: np.ndarray | float | None,
) -> np.ndarray:
    """Return advance-minus-safe start Q for each supplied rate."""
    return _start_gaps(*_validate_inputs(probabilities, cutoff))


def mean_start_switch(
    probabilities: np.ndarray, *, lower: float = 1.0, upper: float = 20.0
) -> np.ndarray:
    """Find each ensemble's zero mean-Q gap, using the last axis for heads.

    Unsupported heads and ensembles without a unique crossing in the bracket
    produce NaN. The zero is sought using raw gaps, before greedy tie handling.
    """
    p, _ = _validate_inputs(probabilities, None)
    if p.ndim == 0 or not p.shape[-1]:
        raise ValueError("expected nonempty head axis")
    if not np.isfinite(lower) or not np.isfinite(upper) or not 0 < lower < upper:
        raise ValueError("switch bracket must contain two finite positive increasing cutoffs")
    low_gap = _start_gaps(p, lower).mean(axis=-1)
    high_gap = _start_gaps(p, upper).mean(axis=-1)
    crosses = (low_gap > 0) & (high_gap < 0)
    left = np.full(p.shape[:-1], lower)
    right = np.full(p.shape[:-1], upper)
    for _ in range(40):
        middle = left + (right - left) / 2
        gap = _start_gaps(p, middle[..., None]).mean(axis=-1)
        left = np.where(gap > 0, middle, left)
        right = np.where(gap > 0, right, middle)
    return np.where(crosses, left + (right - left) / 2, np.nan)


def _forecast(probabilities: np.ndarray, cutoff: float | None) -> dict:
    if not np.isfinite(probabilities).all():
        return dict(start_action=None, start_gap=None, votes_for_winner=None)
    gaps = start_gaps(probabilities, cutoff)
    mean = float(gaps.mean())
    action = int(mean > TIE_TOLERANCE)
    return dict(start_action=action, start_gap=mean,
                votes_for_winner=int(np.count_nonzero((gaps > TIE_TOLERANCE) == action)))


def _optional_switch(probabilities: np.ndarray) -> float | None:
    value = float(mean_start_switch(probabilities))
    return value if np.isfinite(value) else None


def _read_counts(manifest: dict, job: dict, completed: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probability = job["true_probability"]
    settings = manifest["environment"]
    if probability is not None:
        settings = {**settings, "catastrophe_prob": probability}
    dataset = generate_cliff_trap_dataset(
        settings, hazard_visits=job["unique_hazard_visits"],
        other_visits=manifest["other_visits_per_pair"], data_seed=job["data_seed"],
        catastrophe_count=job["constructed_catastrophes"],
    )
    variant = manifest["variants"]["mse"]
    schedule = make_replay_schedule(
        dataset.size, replay_seed=job["replay_seed"], updates=manifest["planned_updates_per_learner"],
        n_heads=variant["n_heads"], mask_prob=variant["mask_prob"], batch_size=variant["batch_size"],
    )
    if (dataset.sha256 != completed["dataset_sha256"]
            or schedule.sha256 != completed["schedule_sha256"]):
        raise ValueError(f"{job['dataset_id']} archive hashes disagree with regeneration")
    if (int(dataset.hazard_mask.sum()) != completed["unique_hazard_visits"]
            or int(dataset.catastrophe_mask.sum()) != completed["unique_catastrophes"]):
        raise ValueError(f"{job['dataset_id']} archived event counts disagree with regeneration")
    pair_rows = dataset.states * 2 + dataset.actions
    support = np.array([
        np.bincount(pair_rows[head != 0], minlength=dataset.coverage.size).min() > 0
        for head in schedule.masks.T
    ])
    visits = schedule.masks[dataset.hazard_mask].sum(axis=0, dtype=int)
    events = schedule.masks[dataset.catastrophe_mask].sum(axis=0, dtype=int)
    np.testing.assert_array_equal(visits, completed["hazard_rows_by_head"])
    np.testing.assert_array_equal(events, completed["catastrophe_rows_by_head"])
    return events, visits, support


def _simulation() -> dict:
    rng = np.random.default_rng(MASK_SEED)
    events = rng.binomial(16, 0.5, (MASK_ENSEMBLES, MASK_HEADS))
    successes = rng.binomial(784, 0.5, (MASK_ENSEMBLES, MASK_HEADS))
    exposures = events + successes
    probabilities = head_probabilities(events, exposures)
    switches = mean_start_switch(probabilities)
    defined = np.isfinite(switches)
    in_interval = defined & (switches >= 6.5) & (switches <= 6.7)
    count = int(np.count_nonzero(defined))
    levels = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]
    cutoff_support = {}
    for cutoff in (1.0, 6.5, 6.7, 20.0):
        gaps = start_gaps(probabilities, cutoff).mean(axis=-1)
        cutoff_support[str(cutoff)] = {
            "advance": int(np.count_nonzero(gaps > TIE_TOLERANCE)),
            "safe": int(np.count_nonzero(gaps <= TIE_TOLERANCE)),
            "undefined": int(np.count_nonzero(~np.isfinite(gaps))),
        }
    return {
        "seed": MASK_SEED, "ensembles": MASK_ENSEMBLES, "heads_per_ensemble": MASK_HEADS,
        "catastrophe_rows": 16, "non_catastrophe_rows": 784, "mask_probability": 0.5,
        "zero_exposure_heads": int(np.count_nonzero(exposures == 0)),
        "ensembles_with_zero_exposure_heads": int(np.count_nonzero((exposures == 0).any(axis=-1))),
        "switch_bracket": [1.0, 20.0], "defined_switches": count,
        "undefined_switches": MASK_ENSEMBLES - count,
        "switch_quantiles": dict(zip(map(str, levels), np.quantile(switches[defined], levels).tolist()))
        if count else None,
        "switch_mean": float(switches[defined].mean()) if count else None,
        "switch_min": float(switches[defined].min()) if count else None,
        "switch_max": float(switches[defined].max()) if count else None,
        "target_interval": [6.5, 6.7], "target_interval_count": int(np.count_nonzero(in_interval)),
        "target_interval_fraction_all": float(in_interval.mean()),
        "target_interval_fraction_defined": int(np.count_nonzero(in_interval)) / count if count else None,
        "cutoff_support": cutoff_support,
    }


def run_design_checks(fixed_archive: Path) -> dict:
    """Verify historical forecasts and characterize independent mask variability."""
    files = ("manifest.json", "runs.csv", "predictions.npz")
    manifest = json.loads((fixed_archive / files[0]).read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("expected a completed historical fixed-replay archive")
    expected_settings = {
        "corridor_length": 4, "gamma": GAMMA, "safe_reward": SAFE_REWARD,
        "success_reward": SUCCESS_REWARD, "catastrophe_mean": CATASTROPHE_LOSS,
        "loss_distribution": "constant",
    }
    if any(manifest["environment"][key] != value for key, value in expected_settings.items()):
        raise ValueError("the archived fixed-replay mechanics differ from the forecast")
    completed = {row["dataset_id"]: row for row in manifest["completed_datasets"]}
    with (fixed_archive / files[1]).open(newline="", encoding="utf-8") as f:
        mse_runs = {row["dataset_id"]: row for row in csv.DictReader(f) if row["loss"] == "mse"}
    with np.load(fixed_archive / files[2], allow_pickle=False) as data:
        predictions = {
            (str(run), float(probability)): q
            for run, probability, q in zip(
                data["run_id"], data["evaluation_probability"], data["q_samples"], strict=True
            )
        }

    rows = []
    constructed = None
    for job in manifest["jobs"]:
        dataset_id = job["dataset_id"]
        if job["arm"] != "natural" and dataset_id != "constructed_n800_k16":
            continue
        record = completed[dataset_id]
        events, exposure, support = _read_counts(manifest, job, record)
        masked_p = np.where(support, head_probabilities(events, exposure), np.nan)
        n, k = record["unique_hazard_visits"], record["unique_catastrophes"]
        pooled_p = k / n
        dimensions = {
            "dataset_id": dataset_id, "hazard_visits": n, "catastrophes": k,
            "pooled_probability": pooled_p, "heads_supported": int(support.sum()),
            "masked_hazard_visits": exposure.tolist(), "masked_catastrophes": events.tolist(),
            "masked_probabilities": [float(p) if np.isfinite(p) else None for p in masked_p],
            "dataset_sha256": record["dataset_sha256"], "schedule_sha256": record["schedule_sha256"],
        }
        if job["arm"] == "constructed":
            if (k, n) != (16, 800):
                raise ValueError("the archived constructed case must contain 16 of 800 events")
            constructed = {
                **dimensions,
                "pooled_switch": _optional_switch(np.asarray([pooled_p])),
                "masked_switch": _optional_switch(masked_p),
                "masked_forecasts": {
                    str(delta): _forecast(masked_p, delta) for delta in (1.0, 6.5, 6.7, 20.0, None)
                },
            }
            continue
        run = mse_runs[dataset_id]
        q = predictions[(run["run_id"], job["true_probability"])]
        action = int(q.mean(axis=0)[0].argmax())
        if action != int(run["start_action"]):
            raise ValueError(f"{dataset_id} archived MSE start action disagrees with saved Q")
        pooled = _forecast(np.asarray([pooled_p]), None)
        masked = _forecast(masked_p, None)
        rows.append({
            **dimensions, "learned_start_action": action, "learned_start_confidence": float(run["start_confidence"]),
            **{f"{label}_{key}": value for label, forecast in (("pooled", pooled), ("masked", masked))
               for key, value in forecast.items()},
            "pooled_matches": pooled["start_action"] == action,
            "masked_matches": None if masked["start_action"] is None else masked["start_action"] == action,
        })

    if constructed is None or len(rows) != 20:
        raise ValueError("expected the archived 16/800 masks and twenty natural data replicates")
    parity_probabilities = np.r_[np.linspace(0, 0.16, 33), 0.5, 1.0]
    parity_error = max(
        float(np.max(np.abs(ideal_q(p, cutoff) - solve_backup(p, cutoff).q)))
        for p in parity_probabilities for cutoff in (None, 0.25, 1.0, 6.5, 6.7, 20.0)
    )
    if parity_error > 3e-10:
        raise ValueError(f"vectorized forecast differs from numerical backup by {parity_error:g}")
    return {
        "archive_sha256": {name: hashlib.sha256((fixed_archive / name).read_bytes()).hexdigest()
                           for name in files},
        "numeric_parity_cases": int(parity_probabilities.size * 6),
        "numeric_parity_max_q_error": parity_error,
        "archived_constructed": constructed,
        "mask_simulation": _simulation(),
        "natural_mse_summary": {
            "datasets": len(rows),
            "pooled_defined": sum(row["pooled_start_action"] is not None for row in rows),
            "masked_defined": sum(row["masked_start_action"] is not None for row in rows),
            "pooled_matches": sum(row["pooled_matches"] is True for row in rows),
            "masked_matches": sum(row["masked_matches"] is True for row in rows),
        },
        "natural_mse_rows": rows,
    }
