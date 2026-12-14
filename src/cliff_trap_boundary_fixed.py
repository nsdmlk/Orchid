"""Compare empirical Bellman decisions with archived fixed-replay DQN decisions."""
from __future__ import annotations

import csv
from functools import cache
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values, solve_backup
from src.envs.tabular_mdps import CliffTrapMDP, make_cliff_trap
from src.fixed_replay import generate_cliff_trap_dataset, make_replay_schedule


INPUT_FILES = ("manifest.json", "runs.csv", "evaluations.csv", "predictions.npz")


def _index_csv(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    indexed = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = tuple(row[field] for field in key_fields)
            if key in indexed:
                raise ValueError(f"{path} has duplicate record {key}")
            indexed[key] = row
    return indexed


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, list) else value
                             for key, value in row.items()})


def _options(q: np.ndarray | None, head_q: np.ndarray | None = None) -> dict:
    if q is None:
        return dict(q=None, policy=None, start_gap=None, start_action=None,
                    start_safe_votes=None, start_advance_votes=None, start_confidence=None)
    policy = q.argmax(axis=1)
    head_choices = None if head_q is None else head_q[:, 0].argmax(axis=1)
    return dict(
        q=q.tolist(), policy=policy.tolist(), start_gap=float(q[0, 1] - q[0, 0]),
        start_action=int(policy[0]),
        start_safe_votes=None if head_choices is None else int(np.count_nonzero(head_choices == 0)),
        start_advance_votes=None if head_choices is None else int(np.count_nonzero(head_choices == 1)),
        start_confidence=None if head_choices is None else float(np.mean(head_choices == policy[0])),
    )


def _score(game: CliffTrapMDP, q_star: np.ndarray, v_star: np.ndarray, policy: list[int] | None) -> dict:
    if policy is None:
        return dict(start_correct=None, start_action_regret=None, policy_value_loss=None, greedy_start_value=None)
    values = linear_policy_values(game, np.asarray(policy))
    action_regret = max(0.0, float(v_star[0] - q_star[0, policy[0]]))
    return dict(start_correct=action_regret <= 1e-8, start_action_regret=action_regret,
                policy_value_loss=max(0.0, float(v_star[0] - values[0])), greedy_start_value=float(values[0]))


def _check_csv(row: dict[str, str], expected: dict, context: str) -> None:
    for field, value in expected.items():
        archived = row[field]
        if isinstance(value, list):
            different = json.loads(archived) != value
        elif isinstance(value, float):
            different = not np.isclose(float(archived), value, rtol=0, atol=1e-8)
        else:
            different = archived != ("" if value is None else str(value))
        if different:
            raise ValueError(f"{context} disagrees with the archive on {field}")


def _regenerate(job: dict, manifest: dict, saved: dict, schedule_config: dict) -> tuple[dict, list[dict]]:
    dataset_id = job["dataset_id"]
    settings = manifest["environment"]
    true_p = job["true_probability"]
    sampling_settings = settings if true_p is None else {**settings, "catastrophe_prob": true_p}
    dataset = generate_cliff_trap_dataset(
        sampling_settings, hazard_visits=job["unique_hazard_visits"],
        other_visits=manifest["other_visits_per_pair"], data_seed=job["data_seed"],
        catastrophe_count=job["constructed_catastrophes"],
    )
    schedule = make_replay_schedule(
        dataset.size, replay_seed=job["replay_seed"], updates=manifest["planned_updates_per_learner"],
        **schedule_config,
    )
    hazards, events = dataset.hazard_mask, dataset.catastrophe_mask
    draw_counts = np.bincount(schedule.minibatch_indices.ravel(), minlength=dataset.size)
    masks = schedule.masks.astype(bool)
    masked_draw_counts = masks * draw_counts[:, None]
    hazard_rows = masks[hazards].sum(axis=0).tolist()
    catastrophe_rows = masks[events].sum(axis=0).tolist()
    replay_hazards = int(draw_counts[hazards].sum())
    replay_events = int(draw_counts[events].sum())
    count_fields = {
        **job, "dataset_sha256": dataset.sha256, "schedule_sha256": schedule.sha256,
        "coverage_by_state_action": dataset.coverage.tolist(), "unique_catastrophes": int(events.sum()),
        "replay_draws": int(draw_counts.sum()), "hazard_replay_draws": replay_hazards,
        "catastrophe_replay_draws": replay_events, "hazard_rows_by_head": hazard_rows,
        "catastrophe_rows_by_head": catastrophe_rows,
    }
    for key, value in count_fields.items():
        if saved[key] != value:
            raise ValueError(f"{dataset_id} regenerated {key} disagrees with manifest")

    pooled_supported = bool(np.all(dataset.coverage > 0))
    dataset_row = {
        **count_fields, "pooled_supported": pooled_supported,
        "pooled_empirical_probability": int(events.sum()) / int(hazards.sum()) if hazards.any() else None,
        "replay_catastrophe_frequency": replay_events / replay_hazards if replay_hazards else None,
    }
    pair_indices = dataset.states * 2 + dataset.actions
    by_head = []
    for head, mask in enumerate(masks.T):
        coverage = np.bincount(pair_indices[mask], minlength=dataset.coverage.size).reshape(dataset.coverage.shape)
        supported = bool(np.all(coverage > 0))
        n, k = hazard_rows[head], catastrophe_rows[head]
        n_draws = int(masked_draw_counts[hazards, head].sum())
        k_draws = int(masked_draw_counts[events, head].sum())
        by_head.append({
            "dataset_id": dataset_id, "arm": job["arm"], "head": head,
            "masked_coverage_by_state_action": coverage.tolist(), "masked_supported": supported,
            "masked_unique_hazard_visits": n, "masked_unique_catastrophes": k,
            "masked_empirical_probability": k / n if n else None,
            "masked_replay_draws": int(masked_draw_counts[:, head].sum()),
            "masked_hazard_replay_draws": n_draws, "masked_catastrophe_replay_draws": k_draws,
            "masked_replay_catastrophe_frequency": k_draws / n_draws if n_draws else None,
        })
    return dataset_row, by_head


def _learned_q(predictions: dict[str, np.ndarray], indices: list[int], run: dict, context: str) -> np.ndarray:
    q = predictions["q_samples"][indices[0]]
    if not np.isfinite(q).all():
        raise ValueError(f"{context} has nonfinite learned predictions")
    for index in indices:
        np.testing.assert_array_equal(predictions["q_samples"][index], q, err_msg=f"{context} same trained heads")
        np.testing.assert_array_equal(predictions["chosen_actions"][index], q.mean(axis=0).argmax(axis=1),
                                      err_msg=f"{context} mean-Q actions")
        head_actions = q.argmax(axis=2)
        np.testing.assert_array_equal(predictions["head_actions"][index], head_actions,
                                      err_msg=f"{context} head actions")
        np.testing.assert_array_equal(predictions["confidences"][index],
                                      np.mean(head_actions == predictions["chosen_actions"][index], axis=0),
                                      err_msg=f"{context} action votes")
    _check_csv(run, {"final_advance_q_gap": float(q.mean(axis=0)[-2, 1] - q.mean(axis=0)[-2, 0])}, context)
    return q


def _prefixed(prefix: str, values: dict) -> dict:
    return {f"{prefix}_{name}": value for name, value in values.items()}


def _summary(start_rows: list[dict], dataset_rows: list[dict], support_rows: list[dict]) -> dict:
    summaries = {}
    for arm in ("natural", "constructed"):
        variants = {}
        for loss in sorted({row["loss"] for row in start_rows}):
            selected = [row for row in start_rows if row["arm"] == arm and row["loss"] == loss]
            result = {"learned_predictions": len(selected)}
            for estimator in ("pooled", "masked"):
                matches = [row for row in selected if row[f"{estimator}_matches_learned"] is not None]
                result[f"{estimator}_defined"] = len(matches)
                result[f"{estimator}_start_matches"] = sum(row[f"{estimator}_matches_learned"] for row in matches)
                result[f"{estimator}_learned_advance_ideal_safe"] = sum(
                    row["learned_start_action"] == 1 and row[f"{estimator}_start_action"] == 0 for row in matches
                )
                result[f"{estimator}_learned_safe_ideal_advance"] = sum(
                    row["learned_start_action"] == 0 and row[f"{estimator}_start_action"] == 1 for row in matches
                )
            variants[loss] = result
        summaries[arm] = variants
    lead_record = next(row for row in start_rows if row["arm"] == "constructed" and row["unique_catastrophes"] == 8
                       and row["loss"] == "mse")
    keys = ("start_action", "start_gap", "start_safe_votes", "start_advance_votes", "start_confidence")
    return {
        "verified_datasets": len(dataset_rows), "verified_replay_schedules": len(dataset_rows),
        "pooled_datasets_with_undefined_solution": sum(not row["pooled_supported"] for row in dataset_rows),
        "masked_heads_with_undefined_solution": sum(not row["masked_supported"] for row in support_rows),
        "start_agreement": summaries,
        "constructed_8_of_800_mse": {f"{estimator}_{key}": lead_record[f"{estimator}_{key}"]
                                     for estimator in ("pooled", "masked", "learned") for key in keys},
        "natural_mse_masked_mismatches": [
            {key: row[key] for key in ("dataset_id", "unique_catastrophes", "unique_hazard_visits",
                                       "masked_start_gap", "masked_start_advance_votes", "masked_start_action",
                                       "learned_start_gap", "learned_start_advance_votes", "learned_start_action")}
            for row in start_rows if row["arm"] == "natural" and row["loss"] == "mse"
            and row["masked_matches_learned"] is False
        ],
    }


def run_fixed(archive: Path, output: Path) -> dict:
    """Regenerate fixed data and audit one learned decision per archived learner."""
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    jobs = manifest["jobs"]
    completed = {row["dataset_id"]: row for row in manifest["completed_datasets"]}
    variants = manifest["variants"]
    ids = {job["dataset_id"] for job in jobs}
    arms = [job["arm"] for job in jobs]
    if (manifest["status"] != "complete" or len(jobs) != len(ids) or ids != completed.keys()
            or len(completed) != len(manifest["completed_datasets"])
            or arms.count("natural") != 20 or arms.count("constructed") != 4
            or variants.keys() != {"huber", "mse", "huber_wide"}
            or manifest["environment"]["loss_distribution"] != "constant"):
        raise ValueError("fixed archive does not contain the complete constant-loss experiment")
    schedule_fields = ("n_heads", "mask_prob", "batch_size")
    schedule_config = {key: variants["mse"][key] for key in schedule_fields}
    if any({key: cfg[key] for key in schedule_fields} != schedule_config for cfg in variants.values()):
        raise ValueError("loss variants have different replay schedules")

    runs = _index_csv(archive / "runs.csv", ("dataset_id", "loss"))
    eval_csv = _index_csv(archive / "evaluations.csv", ("run_id", "evaluation_probability"))
    with np.load(archive / "predictions.npz", allow_pickle=False) as file:
        predictions = dict(file)
    npz_index = {(str(run_id), float(p)): idx for idx, (run_id, p) in enumerate(zip(
        predictions["run_id"], predictions["evaluation_probability"], strict=True,
    ))}
    environments = manifest["environment"]
    games = {}
    for probability in manifest["true_probabilities"]:
        game = make_cliff_trap(**environments, catastrophe_prob=probability)
        games[probability] = (game, *enumerate_expected_return(game))

    @cache
    def empirical_q(observed: float, delta: float | None) -> np.ndarray:
        game = make_cliff_trap(**environments, catastrophe_prob=observed)
        return solve_backup(observed, delta, game=game).q

    datasets, head_support, head_comparisons, start_rows, scores = [], [], [], [], []
    for job in jobs:
        dataset_id = job["dataset_id"]
        data_row, support = _regenerate(job, manifest, completed[dataset_id], schedule_config)
        datasets.append(data_row)
        head_support.extend(support)
        evaluation_games = tuple(games) if job["true_probability"] is None else (job["true_probability"],)
        for loss, variant in variants.items():
            settings = runs.pop((dataset_id, loss))
            run_id = settings["run_id"]
            if run_id != f"{dataset_id}_{loss}":
                raise ValueError(f"unexpected run ID {run_id} for {dataset_id} and {loss}")
            _check_csv(settings, completed[dataset_id], run_id)
            indices = [npz_index.pop((run_id, p)) for p in evaluation_games]
            learned_heads = _learned_q(predictions, indices, settings, run_id)
            expected_shape = (schedule_config["n_heads"], environments["corridor_length"] + 1, 2)
            if learned_heads.shape != expected_shape:
                raise ValueError(f"{run_id} has predictions with shape {learned_heads.shape}, expected {expected_shape}")

            delta = variant["huber_delta"] if variant["loss_type"] == "huber" else None
            pooled_table = (empirical_q(data_row["pooled_empirical_probability"], delta)
                            if data_row["pooled_supported"] else None)
            masked_tables = [empirical_q(row["masked_empirical_probability"], delta) if row["masked_supported"]
                             else None for row in support]
            masked_heads = np.stack(masked_tables) if all(row is not None for row in masked_tables) else None
            pooled = _options(pooled_table)
            masked = _options(None if masked_heads is None else masked_heads.mean(axis=0), masked_heads)
            learned = _options(learned_heads.mean(axis=0), learned_heads)
            _check_csv(settings, {"start_action": learned["start_action"], "start_confidence": learned["start_confidence"],
                                  "start_advance_q_gap": learned["start_gap"],
                                  "start_safe_votes": learned["start_safe_votes"],
                                  "start_advance_votes": learned["start_advance_votes"], "huber_delta": delta}, run_id)

            for row, ideal, fitted in zip(support, masked_tables, learned_heads, strict=True):
                masked_head, learned_head = _options(ideal), _options(fitted)
                fields = ("q", "policy", "start_gap", "start_action")
                head_comparisons.append({
                    **row, "run_id": run_id, "loss": loss, "huber_delta": delta,
                    **_prefixed("masked", {key: masked_head[key] for key in fields}),
                    **_prefixed("learned", {key: learned_head[key] for key in fields}),
                    "learned_minus_masked_start_gap": (None if ideal is None else
                                                       learned_head["start_gap"] - masked_head["start_gap"]),
                    "masked_matches_learned": (None if ideal is None else
                                               masked_head["start_action"] == learned_head["start_action"]),
                })

            identity = {key: data_row[key] for key in ("dataset_id", "arm", "true_probability", "replicate",
                                                       "unique_catastrophes", "unique_hazard_visits",
                                                       "pooled_empirical_probability", "replay_catastrophe_frequency")}
            identity.update(run_id=run_id, loss=loss, huber_delta=delta)
            row = {**identity, **_prefixed("pooled", pooled), **_prefixed("masked", masked),
                   **_prefixed("learned", learned)}
            for label, ideal in (("pooled", pooled), ("masked", masked)):
                available = ideal["start_action"] is not None
                row[f"{label}_matches_learned"] = ideal["start_action"] == learned["start_action"] if available else None
                row[f"learned_minus_{label}_start_gap"] = learned["start_gap"] - ideal["start_gap"] if available else None
            start_rows.append(row)

            for probability in evaluation_games:
                # Apply the same held-fixed decision to each game only after all predictions are set.
                game = games[probability]
                scored = {label: _score(*game, options["policy"]) for label, options in
                          (("pooled", pooled), ("masked", masked), ("learned", learned))}
                evaluation = eval_csv.pop((run_id, str(probability)))
                _check_csv(evaluation, {**scored["learned"], "arm": job["arm"], "start_action": learned["start_action"],
                                        "start_confidence": learned["start_confidence"]}, run_id)
                scores.append({**identity, "evaluation_probability": probability,
                               **{key: value for label, metrics in scored.items()
                                  for key, value in _prefixed(label, metrics).items()}})

    if runs or eval_csv or npz_index or len(predictions["run_id"]) != len(scores):
        raise ValueError("fixed archive contains unmatched learner runs or evaluation predictions")
    if {row["run_id"] for row in start_rows} != set(manifest["completed_runs"]):
        raise ValueError("completed run IDs in fixed archive disagree with the predictions")
    tables = {"fixed_datasets.csv": datasets, "fixed_head_support.csv": head_support,
              "fixed_head_comparisons.csv": head_comparisons, "fixed_start_comparisons.csv": start_rows,
              "fixed_true_game_scores.csv": scores}
    for name, rows in tables.items():
        _write_csv(output / name, rows)
    return {
        "input_paths": [str(archive / name) for name in INPUT_FILES],
        "table_rows": {name: len(rows) for name, rows in tables.items()},
        **_summary(start_rows, datasets, head_support),
    }
