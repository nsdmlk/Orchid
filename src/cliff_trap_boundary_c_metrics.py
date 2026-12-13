"""Training-free endpoint, confidence, and head-evidence scoring for 04C."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_analysis import group_rows, write_rows
from src.cliff_trap_boundary_c_inputs import replay
from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay_eval import cliff_trap_policy_values


VARIANTS = ("huber1", "huber20", "mse")
ARCHITECTURES = ("dqn", "table")
TESTED_P = (.005, .020)
HEADS = 10
ORACLE_ATOL = 1e-8
IDEAL_ATOL = 1e-10
META = ("dataset_id", "base_block", "pair_id", "p", "N", "event_count")
DRAW_FIELDS = (
    "head_hazard_replay_count", "head_event_replay_count", "head_replay_count",
    "head_unique_hazard_trained", "head_unique_event_trained",
    "hazard_replay_count", "event_replay_count", "replay_count",
)


def _index(rows, key, label: str) -> dict:
    result = {}
    for row in rows:
        item = key(row)
        if item in result:
            raise ValueError(f"duplicate {label} {item}")
        result[item] = row
    return result


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_policy(policy: np.ndarray | None) -> str | None:
    return "".join(str(a) for a in policy[:4]) if policy is not None else None


def _greedy(q: np.ndarray, atol: float) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
    """Compute mean-Q action and voting separately in their saved arithmetic."""
    if q.shape not in {(5, 2), (HEADS, 5, 2)}:
        raise ValueError(f"unexpected forecast shape {q.shape}")
    if not np.isfinite(q).all():
        return None, None, None
    mean = q.mean(axis=0) if q.ndim == 3 else q
    gaps = mean[:, 1] - mean[:, 0]
    head_votes = q[:, 0, 1] - q[:, 0, 0] > atol if q.ndim == 3 else None
    return float(gaps[0]), (gaps > atol).astype(int), head_votes


def _score(gap, policy, head_votes, game, q_star, v_star, policy_cache) -> dict:
    if policy is None:
        action = regret = loss = value = wrong = None
    else:
        action = int(policy[0])
        regret = max(0.0, float(v_star[0] - q_star[0, action]))
        wrong = regret > ORACLE_ATOL
        policy_key = (float(game.catastrophe_prob), _format_policy(policy))
        if policy_key not in policy_cache:
            recurrence = float(cliff_trap_policy_values(game, policy)[0])
            independent = float(linear_policy_values(game, policy)[0])
            np.testing.assert_allclose(recurrence, independent, atol=ORACLE_ATOL, rtol=0)
            policy_cache[policy_key] = recurrence, abs(recurrence - independent)
        value = policy_cache[policy_key][0]
        loss = max(0.0, float(v_star[0]) - value)

    if head_votes is None:
        advance_votes = support_votes = confidence = None
    else:
        advance_votes = int(head_votes.sum())
        support_votes = int(np.count_nonzero(head_votes == action))
        confidence = support_votes / HEADS
    row = {
        "gap": gap, "action": action, "policy": _format_policy(policy),
        "advance_votes": advance_votes, "support_votes": support_votes, "confidence": confidence,
        "oracle_wrong": wrong, "accuracy": None if wrong is None else int(not wrong),
        "oracle_gap": float(q_star[0, 1] - q_star[0, 0]),
        "one_action_regret": regret, "policy_loss": loss, "policy_start_value": value,
    }
    for name, threshold in (("unanimous", 10), ("ge9", 9)):
        covered = None if support_votes is None else support_votes >= threshold
        row[f"covered_{name}"] = covered
        row[f"wrong_{name}"] = None if covered is None else bool(wrong and covered)
    return row


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _describe_cells(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    result = []
    for key, group in group_rows(rows, keys).items():
        scored = [row for row in group if row["action"] is not None]
        ensemble = [row for row in group if row["confidence"] is not None]
        correct = sum(not row["oracle_wrong"] for row in scored)
        advances = sum(row["action"] for row in scored)
        summary = {**dict(zip(keys, key, strict=True)), "datasets": len(group),
                   "scored": len(scored), "confidence_defined": len(ensemble),
                   "advances": advances, "advance_rate": _rate(advances, len(scored)),
                   "correct": correct, "accuracy": _rate(correct, len(scored))}
        for field in ("gap", "one_action_regret", "policy_loss", "policy_start_value", "confidence",
                      "gap_minus_masked", "gap_minus_pooled", "mean_head_abs_gap_error",
                      "max_empirical_backup_residual", "max_empirical_score_residual"):
            if field not in group[0]:
                continue
            values = [row[field] for row in group if row[field] is not None]
            summary[f"mean_{field}"] = float(np.mean(values)) if values else None
        for name in ("unanimous", "ge9"):
            covered = sum(row[f"covered_{name}"] for row in ensemble)
            wrong = sum(row[f"wrong_{name}"] for row in ensemble)
            summary.update({
                f"covered_{name}": covered, f"coverage_{name}": _rate(covered, len(ensemble)),
                f"wrong_{name}": wrong, f"joint_wrong_{name}": _rate(wrong, len(ensemble)),
                f"conditional_wrong_{name}": _rate(wrong, covered),
            })
        result.append(summary)
    return result


def _check_draw_counts(raw: dict, dataset: dict, update_i: int, update: int, batch_size: int) -> dict:
    draw = {name: raw[name][update_i] for name in DRAW_FIELDS}
    for name, values in draw.items():
        expected_shape = (HEADS,) if name.startswith("head_") else ()
        if np.shape(values) != expected_shape or not np.issubdtype(np.asarray(values).dtype, np.integer):
            raise ValueError(f"invalid replay count shape/type for {name}")
        if (values < 0).any():
            raise ValueError(f"negative replay counts for {name}")
    inequalities = (
        ("event_replay_count", "hazard_replay_count"), ("hazard_replay_count", "replay_count"),
        ("head_replay_count", "replay_count"), ("head_event_replay_count", "event_replay_count"),
        ("head_hazard_replay_count", "hazard_replay_count"), ("head_hazard_replay_count", "head_replay_count"),
        ("head_event_replay_count", "head_hazard_replay_count"),
        ("head_unique_event_trained", "head_unique_hazard_trained"),
        ("head_unique_event_trained", "head_event_replay_count"),
        ("head_unique_hazard_trained", "head_hazard_replay_count"),
    )
    for small, big in inequalities:
        if (draw[small] > draw[big]).any():
            raise ValueError(f"replay count {small} exceeds {big}")
    if int(draw["replay_count"]) != batch_size * update:
        raise ValueError("replay count does not equal updates times the batch size")
    for trained, retained in (("head_unique_event_trained", "head_event_count"),
                              ("head_unique_hazard_trained", "head_hazard_count")):
        if (draw[trained] > np.asarray(dataset[retained])).any():
            raise ValueError(f"unique {trained} count exceeds retained support")
    return draw


def _expected_replay_counts(source, update: int) -> dict:
    """Check mask-filtered exposures from independent row multiplicities."""
    dataset = source.dataset
    schedule = source.schedule
    indices = schedule.minibatch_indices[:update]
    frequency = np.bincount(indices.ravel(), minlength=dataset.size)
    present = frequency > 0
    hazard, event = dataset.hazard_mask, dataset.catastrophe_mask
    masks = schedule.masks.astype(np.int64)
    return {
        "head_replay_count": frequency @ masks,
        "head_hazard_replay_count": frequency[hazard] @ masks[hazard],
        "head_event_replay_count": frequency[event] @ masks[event],
        "head_unique_hazard_trained": present[hazard].astype(np.int64) @ masks[hazard],
        "head_unique_event_trained": present[event].astype(np.int64) @ masks[event],
        "hazard_replay_count": frequency[hazard].sum(),
        "event_replay_count": frequency[event].sum(),
        "replay_count": frequency.sum(),
    }


def _strict_evidence(mse_gap: np.ndarray, huber_gap: np.ndarray, support: np.ndarray, atol: float) -> dict:
    all_supported = bool(support.all())
    # Safe at the numerical tie is the policy convention. The theoretical
    # strict-between-switches event excludes edge ties on both sides.
    supports_mse_safe = np.count_nonzero(support & (mse_gap <= atol))
    supports_huber_advance = np.count_nonzero(support & (huber_gap > atol))
    return {
        "num_supported_heads": int(support.sum()),
        "all_ten_mse_safe": supports_mse_safe == HEADS,
        "all_ten_huber1_advance": supports_huber_advance == HEADS,
        "all_ten_joint_ideal": supports_mse_safe == HEADS and supports_huber_advance == HEADS,
        "all_ten_strict_joint_ideal": all_supported and bool((mse_gap < -atol).all() and (huber_gap > atol).all()),
        "head_mse_safe": int(supports_mse_safe), "head_huber1_advance": int(supports_huber_advance),
        "head_mse_ties": int(np.count_nonzero(support & (abs(mse_gap) <= atol))),
        "head_huber1_ties": int(np.count_nonzero(support & (abs(huber_gap) <= atol))),
    }


def _evidence_summaries(evidence: list[dict]) -> list[dict]:
    summaries = []
    for key, rows in group_rows(evidence, ("architecture", "N", "updates")).items():
        n = len(rows)
        eligible = [row for row in rows if row["all_ten_joint_ideal"]]
        strict = [row for row in rows if row["all_ten_strict_joint_ideal"]]
        retained = [row for row in rows if row["all_heads_retained_catastrophe"]]
        trained = [row for row in rows if row["all_heads_trained_catastrophe"]]
        summaries.append({
            **dict(zip(("architecture", "N", "updates"), key, strict=True)),
            "datasets": n,
            "datasets_all_ten_joint_ideal": len(eligible), "rate_all_ten_joint_ideal": len(eligible) / n,
            "datasets_all_ten_strict_joint_ideal": len(strict), "rate_all_ten_strict_joint_ideal": len(strict) / n,
            "datasets_with_unsupported_head": sum(row["num_supported_heads"] < HEADS for row in rows),
            "datasets_with_zero_retained_hazard_head": sum(row["head_zero_retained_exposure"] > 0 for row in rows),
            "datasets_with_zero_trained_hazard_head": sum(row["head_zero_trained_exposure"] > 0 for row in rows),
            "datasets_all_heads_retained_catastrophe": len(retained), "rate_all_heads_retained_catastrophe": len(retained) / n,
            "datasets_all_heads_trained_catastrophe": len(trained), "rate_all_heads_trained_catastrophe": len(trained) / n,
            "datasets_fitted_huber1_wrong_unanimous": sum(row["fitted_huber1_wrong_unanimous"] for row in rows),
            "datasets_joint_ideal_and_trained_catastrophe": sum(row["all_heads_trained_catastrophe"] for row in eligible),
            "datasets_joint_ideal_and_fitted_huber1_wrong_unanimous": sum(row["fitted_huber1_wrong_unanimous"] for row in eligible),
            "rate_joint_ideal_and_fitted_huber1_wrong_unanimous": (
                sum(row["fitted_huber1_wrong_unanimous"] for row in eligible) / n
            ),
            "fitted_huber1_wrong_given_joint_ideal": _rate(sum(row["fitted_huber1_wrong"] for row in eligible), len(eligible)),
            "fitted_huber1_wrong_unanimous_given_joint_ideal": _rate(
                sum(row["fitted_huber1_wrong_unanimous"] for row in eligible), len(eligible)
            ),
            "fitted_huber1_wrong_unanimous_given_all_heads_trained_catastrophe": _rate(
                sum(row["fitted_huber1_wrong_unanimous"] for row in trained), len(trained)
            ),
            "paired_fitted_huber20_advance_given_joint_ideal": _rate(
                sum(row["fitted_huber20_action"] for row in eligible), len(eligible)
            ),
            "paired_fitted_huber20_wrong_unanimous_given_joint_ideal": _rate(
                sum(row["fitted_huber20_wrong_unanimous"] for row in eligible), len(eligible)
            ),
        })
    return summaries


def _read_forecasts(root: Path, datasets: dict) -> dict:
    with np.load(root / "forecasts.npz", allow_pickle=False) as arrays:
        labels = list(zip(map(str, arrays["dataset_id"]), map(str, arrays["variant"]), strict=True))
        forecasts = _index(zip(labels, arrays["pooled_q"], arrays["masked_q"], strict=True),
                           lambda row: row[0], "empirical forecast")
    if forecasts.keys() != {(dataset_id, variant) for dataset_id in datasets for variant in VARIANTS}:
        raise ValueError("frozen forecasts and dataset × loss grid differ")
    return forecasts


def analyze_metrics(root: Path) -> tuple[list[dict], dict]:
    """Score verified shards, preserving dataset, endpoint, and head granularity."""
    protocol = _read_json(root / "protocol.json")
    config_path = root / "resolved_config.json"
    config = _read_json(config_path) if config_path.is_file() else protocol
    environment = config["environment"]
    batch_size = config.get("agent", {}).get("batch_size", 64)
    tolerance = protocol.get("analysis", {}).get("ideal_tie_atol", IDEAL_ATOL)
    if tolerance != IDEAL_ATOL or protocol.get("analysis", {}).get("oracle_atol", ORACLE_ATOL) != ORACLE_ATOL:
        raise ValueError("04C tolerances differ from the tested solver")
    datasets = _index(protocol["datasets"], lambda row: row["dataset_id"], "dataset")
    jobs = _index(protocol["jobs"], lambda row: (row["dataset_id"], row["variant"], row["architecture"]), "fit")
    forecasts = _read_forecasts(root, datasets)
    if jobs.keys() != {(dataset_id, v, a) for dataset_id, v in forecasts for a in ARCHITECTURES}:
        raise ValueError("paired fits and forecast grids differ")
    if len({spec["job_id"] for spec in jobs.values()}) != len(jobs):
        raise ValueError("duplicate fit ID")
    games = {p: make_cliff_trap(**{**environment, "catastrophe_prob": p}) for p in TESTED_P}
    oracles = {p: (mdp, *enumerate_expected_return(mdp)) for p, mdp in games.items()}
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    fitted, ideal, heads, evidence = [], [], [], []
    scored_policies, draw_cache, evidence_by_dataset = {}, {}, {}
    fitted_lookup = {}

    for dataset in datasets.values():
        dataset_id = dataset["dataset_id"]
        meta = {key: dataset[key] for key in META}
        oracle = oracles[dataset["p"]]
        exposures, events = (np.asarray(dataset[key]) for key in ("head_hazard_count", "head_event_count"))
        coverage = np.asarray(dataset["head_support"])
        if coverage.shape != (4, 2, HEADS):
            raise ValueError(f"head support must specify all eight pairs for {dataset_id}")
        np.testing.assert_array_equal(coverage[3, 1], exposures)
        if (events < 0).any() or (events > exposures).any() or (events > dataset["event_count"]).any():
            raise ValueError(f"inconsistent retained event counts in {dataset_id}")
        support = np.all(coverage > 0, axis=(0, 1))
        source = replay(dataset)
        head_gaps = {}
        for variant in VARIANTS:
            _, pooled_q, masked_q = forecasts[dataset_id, variant]
            np.testing.assert_array_equal(np.isfinite(masked_q).all(axis=(1, 2)), support)
            head_gaps[variant] = masked_q[:, 0, 1] - masked_q[:, 0, 0]
            named = {"pooled": pooled_q, "masked": masked_q}
            by_method = {}
            for method, q in named.items():
                decision = _score(*_greedy(q, tolerance), *oracle, scored_policies)
                by_method[method] = decision
                ideal.append({**meta, "method": method, "variant": variant,
                              "num_support_heads": int(support.sum()), **decision})
            for architecture in ARCHITECTURES:
                job = jobs[dataset_id, variant, architecture]
                job_id = job["job_id"]
                with np.load(root / "shards" / f"{job_id}.npz", allow_pickle=False) as archive:
                    raw = dict(archive)
                updates = raw["updates"]
                np.testing.assert_array_equal(updates, job["checkpoints"])
                if len(set(updates)) != len(updates):
                    raise ValueError(f"duplicate endpoint for {job_id}")
                if raw["q_samples"].shape != (len(updates), HEADS, 5, 2) or not np.isfinite(raw["q_samples"]).all():
                    raise ValueError(f"invalid fitted Q for {job_id}")
                for field, values in (("head_pair_support", coverage), ("head_hazard_count", exposures),
                                      ("head_event_count", events)):
                    np.testing.assert_array_equal(raw[field], values, err_msg=f"{job_id} {field}")

                for i, update in enumerate(map(int, updates)):
                    draw = _check_draw_counts(raw, dataset, i, update, batch_size)
                    key = (dataset_id, update)
                    if key not in draw_cache:
                        draw_cache[key] = _expected_replay_counts(source, update)
                    old = draw_cache[key]
                    for key in DRAW_FIELDS:
                        np.testing.assert_array_equal(draw[key], old[key], err_msg=f"replay row multiplicity mismatch {job_id} {update} {key}")
                        if i:
                            previous = raw[key][i - 1]
                            if (draw[key] < previous).any():
                                raise ValueError(f"nonmonotone replay counts {job_id} {update} {key}")
                    q = raw["q_samples"][i]
                    decision = _score(*_greedy(q, 0.0), *oracle, scored_policies)
                    gaps = q[:, 0, 1] - q[:, 0, 0]
                    ideal_gaps = head_gaps[variant]
                    errors = gaps.astype(np.float64) - ideal_gaps
                    residuals = raw["backup_residuals"][i]
                    scores = raw["backup_scores"][i]
                    if residuals.shape != (HEADS, 4, 2) or scores.shape != residuals.shape:
                        raise ValueError(f"bad residual shape for {job_id}")
                    np.testing.assert_array_equal(np.isfinite(residuals), np.moveaxis(coverage > 0, -1, 0))
                    np.testing.assert_array_equal(np.isfinite(scores), np.moveaxis(coverage > 0, -1, 0))
                    abs_residual = np.max(np.abs(residuals), axis=(1, 2))
                    abs_score = np.max(np.abs(scores), axis=(1, 2))
                    entry = {
                        **meta, "architecture": architecture, "variant": variant, "job_id": job_id,
                        "updates": update, "num_support_heads": int(support.sum()), **decision,
                        **{f"{method}_{field}": pred[field] for method, pred in by_method.items()
                           for field in ("gap", "action", "confidence", "oracle_wrong", "wrong_unanimous")},
                        "gap_minus_masked": _delta(decision["gap"], by_method["masked"]["gap"]),
                        "gap_minus_pooled": _delta(decision["gap"], by_method["pooled"]["gap"]),
                        "mean_head_abs_gap_error": float(np.mean(abs(errors[support]))) if support.any() else None,
                        "max_empirical_backup_residual": _max_finite(abs_residual),
                        "max_empirical_score_residual": _max_finite(abs_score),
                        "all_heads_retained_catastrophe": bool((events > 0).all()),
                        "all_heads_trained_catastrophe": bool((draw["head_unique_event_trained"] > 0).all()),
                        "head_zero_retained_exposure": int(np.count_nonzero(exposures == 0)),
                        "head_zero_trained_exposure": int(np.count_nonzero(draw["head_unique_hazard_trained"] == 0)),
                        **{key: int(draw[key]) for key in ("replay_count", "hazard_replay_count", "event_replay_count")},
                    }
                    fitted.append(entry)
                    fitted_lookup[dataset_id, architecture, variant, update] = entry
                    for h in range(HEADS):
                        heads.append({
                            "job_id": job_id, "updates": update, "head": h,
                            "retained_hazard": int(exposures[h]), "retained_catastrophes": int(events[h]),
                            "trained_unique_hazard": int(draw["head_unique_hazard_trained"][h]),
                            "trained_unique_catastrophes": int(draw["head_unique_event_trained"][h]),
                            "hazard_draws": int(draw["head_hazard_replay_count"][h]),
                            "catastrophe_draws": int(draw["head_event_replay_count"][h]),
                            "fully_supported": bool(support[h]), "gap": float(gaps[h]), "action": int(gaps[h] > 0),
                            "masked_gap": float(ideal_gaps[h]) if support[h] else None,
                            "masked_action": int(ideal_gaps[h] > tolerance) if support[h] else None,
                            "gap_error": float(errors[h]) if support[h] else None,
                            "max_backup_residual": _max_finite(np.asarray(abs_residual[h])),
                            "max_score_residual": _max_finite(np.asarray(abs_score[h])),
                        })

        for action, name in ((0, "always_safe"), (1, "always_advance")):
            policy = np.full(5, action)
            ideal.append({**meta, "method": name, "variant": None, "num_support_heads": None,
                          **_score(None, policy, None, *oracle, scored_policies)})
        if dataset["p"] == .020:
            evidence_by_dataset[dataset_id] = _strict_evidence(head_gaps["mse"], head_gaps["huber1"], support, tolerance)

    for row in fitted:
        if row["p"] != .020 or row["variant"] != "huber1":
            continue
        dataset_id, architecture, update = (row[key] for key in ("dataset_id", "architecture", "updates"))
        paired = fitted_lookup[dataset_id, architecture, "huber20", update]
        evidence.append({
            **{field: row[field] for field in (*META, "architecture", "updates")},
            **evidence_by_dataset[dataset_id],
            **{key: row[key] for key in ("all_heads_retained_catastrophe", "all_heads_trained_catastrophe",
                                         "head_zero_retained_exposure", "head_zero_trained_exposure")},
            "fitted_huber1_job_id": row["job_id"], "fitted_huber1_action": row["action"],
            "fitted_huber1_confidence": row["confidence"], "fitted_huber1_wrong": row["oracle_wrong"],
            "fitted_huber1_wrong_unanimous": row["wrong_unanimous"],
            "fitted_huber20_job_id": paired["job_id"], "fitted_huber20_action": paired["action"],
            "fitted_huber20_confidence": paired["confidence"], "fitted_huber20_wrong": paired["oracle_wrong"],
            "fitted_huber20_wrong_unanimous": paired["wrong_unanimous"],
        })
    fitted_cells = _describe_cells(fitted, ("architecture", "variant", "p", "N", "updates"))
    ideal_cells = _describe_cells(ideal, ("method", "variant", "p", "N"))
    evidence_cells = _evidence_summaries(evidence)
    for name, rows in (
        ("endpoints", fitted), ("fitted_cells", fitted_cells), ("ideal_endpoints", ideal),
        ("ideal_cells", ideal_cells), ("per_head_start", heads),
        ("evidence_endpoints", evidence), ("evidence_summary", evidence_cells),
    ):
        write_rows(output / f"{name}.csv", rows)
    verification = {
        "datasets": len(datasets), "fitted_endpoints": len(fitted), "ideal_and_baseline_rows": len(ideal),
        "fitted_head_rows": len(heads), "head_evidence_rows": len(evidence),
        "dataset_endpoint_count_groups_independently_regenerated": len(draw_cache),
        "unique_policy_game_pairs_checked_by_linear_solve": len(scored_policies),
        "max_abs_start_value_difference_vs_linear_solve": max(error for _, error in scored_policies.values()),
    }
    (output / "metrics_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    return fitted, {"verification": verification, "fitted_cells": fitted_cells,
                    "ideal_cells": ideal_cells, "evidence_cells": evidence_cells}


def _delta(value: float | None, reference: float | None) -> float | None:
    return value - reference if value is not None and reference is not None else None


def _max_finite(values: np.ndarray) -> float | None:
    return float(np.max(values[np.isfinite(values)])) if np.isfinite(values).any() else None
