"""Reconcile saved online Cliff-Trap decisions and the exploratory counting policy."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.analyze_cliff_trap_confirmation import paired_interval, summarize
from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap


PANEL_RUNS = {"original160": 160, "confirmation80": 80, "confirmation20": 20}
WEIGHTINGS = {"uniform", "occupancy_greedy_active"}
DECISION_INTS = ("start_action", "total_steps", "hazard_exposures", "catastrophes_seen", "first_catastrophe_step")
DECISION_FLOATS = ("start_confidence", "start_action_regret", "policy_value_loss")
TOLERANCE = 1e-8


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _by_key(rows: list[dict], *fields: str) -> dict:
    index = {tuple(row[field] for field in fields): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"duplicate archive key on {fields}")
    return index


def _near(actual: float, expected: float, label: str) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOLERANCE, err_msg=label)


def _loss_label(job: dict) -> str:
    agent = job["agent"]
    return f"huber{agent['huber_delta']:g}" if agent["loss_type"] == "huber" else agent["loss_type"]


def _run_key(job: dict, panel: str) -> dict:
    environment = job["environment"]
    return {
        "panel": panel, "run_id": job["run_id"], "seed": job["seed"],
        "environment_seed": job["environment_seed"], "episode": job["training"]["n_episodes"],
        "catastrophe_prob": environment["catastrophe_prob"], "loss_distribution": environment["loss_distribution"],
        "mode": job["mode"], "loss": _loss_label(job),
        "huber_delta": job["agent"]["huber_delta"] if job["agent"]["loss_type"] == "huber" else None,
    }


def _validate_metrics(
    rows: list[dict], jobs: list[dict], panel: str, audited: dict,
) -> dict[tuple[str, int], dict]:
    weighted = _by_key(rows, "run_id", "episode", "weighting")
    decisions = {}
    for job in jobs:
        expected = _run_key(job, panel)
        fields = ("seed", "environment_seed", "catastrophe_prob", "loss_distribution", "mode")
        identity = {key: str(expected[key]) for key in fields}
        identity["loss_type"] = job["agent"]["loss_type"]
        for episode in job["training"]["eval_checkpoints"]:
            run_id = job["run_id"]
            pair = [weighted.pop((run_id, str(episode), name)) for name in sorted(WEIGHTINGS)]
            report = audited.pop((panel, run_id, str(episode)))
            for field, value in identity.items():
                if any(row[field] != value for row in pair):
                    raise ValueError(f"{panel}/{run_id}/{episode}: mismatch in {field}")
            for field in (*DECISION_INTS, *DECISION_FLOATS, "start_correct"):
                if pair[0][field] != pair[1][field]:
                    raise ValueError(f"{panel}/{run_id}/{episode}: weighting rows disagree on {field}")
                if field in DECISION_FLOATS:
                    _near(float(pair[0][field]), float(report[field]), f"{panel}/{run_id}/{episode}: {field}")
                elif pair[0][field] != report[field]:
                    raise ValueError(f"{panel}/{run_id}/{episode}: audit table disagrees on {field}")
            decisions[run_id, episode] = pair[0]
    if weighted:
        raise ValueError(f"{panel} has unexpected metric keys")
    return decisions


def _final_policy(path: Path, job: dict, identity: dict, logged: dict, analytical: dict) -> dict:
    game = make_cliff_trap(**job["environment"])
    oracle_q, oracle_v = enumerate_expected_return(game)
    with np.load(path, allow_pickle=False) as archive:
        episodes = sorted(job["training"]["eval_checkpoints"])
        np.testing.assert_array_equal(archive["episode"], episodes)
        for key in ("P", "R_mean", "terminal_mask", "init_dist"):
            np.testing.assert_array_equal(archive[key], getattr(game, key))
        samples = archive["q_samples"]
        if samples.shape != (len(episodes), job["agent"]["n_heads"], *game.R_mean.shape):
            raise ValueError(f"{path}: invalid per-head Q shape")
        if not np.isfinite(samples).all():
            raise ValueError(f"{path}: nonfinite per-head Q")
        q = samples[-1]
        policy = q.mean(axis=0).argmax(axis=1)
        head_starts = q[:, 0].argmax(axis=1)
        start_action = int(policy[0])
        chosen_votes = int(np.count_nonzero(head_starts == start_action))
        confidence = chosen_votes / head_starts.size
        policy_value = float(linear_policy_values(game, policy)[0])
        action_regret = max(0.0, float(oracle_v[0] - oracle_q[0, start_action]))
        policy_loss = max(0.0, float(oracle_v[0] - policy_value))
        _near(archive["v_greedy"][-1, 0], policy_value, "archived policy value")
        np.testing.assert_array_equal(archive["chosen_actions"][-1], policy)

        hazard = (game.corridor_length - 1, 1)
        visits = archive["visit_counts"][-1]
        exposures = archive["hazard_exposures"][-1]
        events = archive["catastrophe_counts"][-1]
        total_steps = int(visits.sum())
        n, k = int(exposures[hazard]), int(events[hazard])
        if (
            not 0 <= k <= n or n != visits[hazard]
            or np.count_nonzero(exposures) != int(n > 0) or np.count_nonzero(events) != int(k > 0)
            or total_steps != archive["total_steps"][-1]
        ):
            raise ValueError(f"{path}: event and exposure counts disagree with unique environment visits")
        first_event = int(archive["first_catastrophe_step"][-1])

    result = {
        **identity, "start_action": start_action, "start_correct": action_regret <= TOLERANCE,
        "start_confidence": confidence, "start_safe_votes": int(np.count_nonzero(head_starts == 0)),
        "start_advance_votes": int(np.count_nonzero(head_starts == 1)), "n_heads": head_starts.size,
        "chosen_start_votes": chosen_votes, "start_high_confidence": confidence >= 0.9,
        "start_unanimous": chosen_votes == head_starts.size, "start_action_regret": action_regret,
        "policy_value_loss": policy_loss, "policy_start_value": policy_value,
        "optimal_start_value": float(oracle_v[0]),
        "active_policy": json.dumps(policy[:game.corridor_length].tolist()),
        "total_steps": total_steps, "hazard_exposures": n, "catastrophes_seen": k,
        "first_catastrophe_step": first_event,
    }
    for field in DECISION_FLOATS:
        _near(result[field], float(logged[field]), f"{path}: {field}")
    for field in (*DECISION_INTS, "start_correct"):
        if str(result[field]) != logged[field]:
            raise ValueError(f"{path}: archive differs from weighted metrics on {field}")
    for field in ("start_safe_votes", "start_advance_votes", "n_heads", "active_policy"):
        if str(result[field]) != analytical[field]:
            raise ValueError(f"{path}: reconstructed actions or votes differ on {field}")
    return result


def exact_binomial_interval(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Clopper–Pearson interval by inversion of exact binomial tails."""
    if not 0 <= successes <= trials or trials < 1 or not 0 < alpha < 1:
        raise ValueError("a positive binomial sample and valid alpha are required")

    def lower_bound(count: int) -> float:
        if count == 0:
            return 0.0
        low, high = 0.0, 1.0
        for _ in range(60):
            p = (low + high) / 2
            upper_tail = sum(
                comb(trials, i) * p ** i * (1 - p) ** (trials - i)
                for i in range(count, trials + 1)
            )
            if upper_tail < alpha / 2:
                low = p
            else:
                high = p
        return (low + high) / 2

    return lower_bound(successes), 1.0 - lower_bound(trials - successes)


def _read_online(root: Path) -> tuple[dict, list[dict], list[Path], dict]:
    doc_path, protocol_path = root / "PROTOCOL.md", root / "protocol.json"
    if not doc_path.read_text(encoding="utf-8").strip():
        raise ValueError("online protocol text is empty")
    protocol = _json(protocol_path)
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    study_path = root / "manifest.json"
    study = _json(study_path)
    if study["status"] != "complete" or study["provenance"]["protocol_sha256"] != protocol_hash:
        raise ValueError("online study is incomplete or uses a different protocol")
    index_path = root / "analysis/run_index.csv"
    checkpoints_path = root / "analysis/checkpoints.csv"
    index = _by_key(_rows(index_path), "panel", "run_id")
    checkpoint_rows = _rows(checkpoints_path)
    audited_finals = _by_key(
        [row for row in checkpoint_rows if row["episode"] == "1000"], "panel", "run_id",
    )
    audited = _by_key(checkpoint_rows, "panel", "run_id", "episode")
    input_paths = [doc_path, protocol_path, study_path, index_path, checkpoints_path]
    decisions, metric_rows = 0, 0
    finals = []
    for panel, expected_runs in PANEL_RUNS.items():
        plan = protocol["panels"][panel]
        jobs = plan["jobs"]
        manifest_path, metrics_path = root / panel / "manifest.json", root / panel / "metrics.csv"
        manifest = _json(manifest_path)
        job_ids = {job["run_id"] for job in jobs}
        if (
            len(jobs) != expected_runs or len(job_ids) != expected_runs
            or manifest["status"] != "complete" or manifest["jobs"] != jobs
            or set(manifest["completed_runs"]) != job_ids or len(manifest["completed_runs"]) != expected_runs
            or manifest["provenance"]["protocol_sha256"] != protocol_hash
        ):
            raise ValueError(f"{panel} does not contain the expected complete set of frozen jobs")
        rows = _rows(metrics_path)
        decision_rows = _validate_metrics(rows, jobs, panel, audited)
        decisions += len(decision_rows)
        metric_rows += len(rows)
        input_paths.extend((manifest_path, metrics_path))
        for job in jobs:
            identity = _run_key(job, panel)
            run_id, episode = identity["run_id"], identity["episode"]
            indexed = index.pop((panel, run_id))
            for key, value in identity.items():
                if indexed[key] != ("" if value is None else str(value)):
                    raise ValueError(f"{panel}/{run_id}: run index disagrees on {key}")
            audit_path = (index_path.parent / indexed["audit_path"]).resolve()
            if audit_path != (root / panel / f"{run_id}.npz").resolve():
                raise ValueError(f"{panel}/{run_id}: run index points to the wrong audit archive")
            if hashlib.sha256(audit_path.read_bytes()).hexdigest() != indexed["audit_sha256"]:
                raise ValueError(f"{audit_path}: published audit hash differs from run index")
            input_paths.append(audit_path)
            finals.append(_final_policy(
                audit_path, job, identity, decision_rows[run_id, episode], audited_finals[panel, run_id],
            ))
    if index or audited or (len(finals), decisions, metric_rows) != (260, 1560, 3120):
        raise ValueError("online archive counts differ from 260 runs, 1,560 decisions and 3,120 rows")
    counts = {"runs": len(finals), "decisions": decisions, "metric_rows": metric_rows}
    return protocol, finals, input_paths, counts


def _verify_contrasts(root: Path, summaries: list[dict], pairs: list[dict]) -> list[Path]:
    summary_path = root / "analysis/paired_summary.csv"
    seeds_path = root / "analysis/paired_seeds.csv"
    keys = ("cohort", "catastrophe_prob", "loss_distribution", "mode", "episode", "left_loss", "right_loss")
    summary_index = _by_key([row for row in _rows(summary_path) if row["episode"] == "1000"], *keys)
    seed_index = _by_key([row for row in _rows(seeds_path) if row["episode"] == "1000"], *keys, "seed")
    for summary in summaries:
        key = tuple(str(summary[field]) for field in keys)
        old = summary_index.pop(key)
        for field in (
            "paired_seed_n", "right_safe_to_left_advance_n", "right_advance_to_left_safe_n",
            "shared_start_n", "shared_start_downstream_disagreement_n",
        ):
            if str(summary[field]) != old[field]:
                raise ValueError(f"archived paired summary disagrees on {key}: {field}")
        for field in (
            "mean_policy_value_loss_difference", "mean_policy_value_loss_difference_ci95_low",
            "mean_policy_value_loss_difference_ci95_high",
        ):
            _near(summary[field], float(old[field]), f"{key}: {field}")
    for pair in pairs:
        key = tuple(str(pair[field]) for field in (*keys, "seed"))
        old = seed_index.pop(key)
        for side in ("left", "right"):
            for field in ("run_id", "panel", "active_policy", "start_safe_votes", "start_advance_votes"):
                field = f"{side}_{field}"
                if str(pair[field]) != old[field]:
                    raise ValueError(f"archived seed pair disagrees on {key}: {field}")
            field = f"{side}_policy_value_loss"
            _near(pair[field], float(old[field]), f"{key}: {field}")
    if summary_index or seed_index:
        raise ValueError("archived final contrasts include unexpected keys")
    return [summary_path, seeds_path]


def _counting_rows(finals: list[dict], protocol: dict) -> list[dict]:
    from src.counting_reference import CliffTrapMechanics, predict, score

    environments = {
        (panel, job["run_id"]): job["environment"]
        for panel, plan in protocol["panels"].items() for job in plan["jobs"]
    }
    mechanics_fields = ("corridor_length", "gamma", "safe_reward", "success_reward", "catastrophe_mean")
    output = []
    for row in finals:
        environment = environments[row["panel"], row["run_id"]]
        mechanics = CliffTrapMechanics(**{key: environment[key] for key in mechanics_fields})
        prediction = predict(row["catastrophes_seen"], row["hazard_exposures"], mechanics)
        scored = score(prediction, row["catastrophe_prob"], mechanics)
        output.append({
            "cohort": "original" if row["panel"] == "original160" else "fresh",
            **row,
            "counting_p_hat": prediction.p_hat,
            "counting_abstained": prediction.abstained,
            "counting_start_action": prediction.start_action,
            "counting_active_policy": json.dumps(prediction.policy) if prediction.policy is not None else None,
            "counting_start_correct": scored.start_correct if scored else None,
            "counting_start_action_regret": scored.start_action_regret if scored else None,
            "counting_policy_value_loss": scored.policy_value_loss if scored else None,
            "start_disagreement": row["start_action"] != prediction.start_action if scored else None,
            "learner_minus_counting_policy_value_loss": (
                row["policy_value_loss"] - scored.policy_value_loss if scored else None
            ),
        })
    return output


def _counting_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], "all", "all", "all", "all"].append(row)
        groups[row["cohort"], row["catastrophe_prob"], row["loss_distribution"], row["mode"], row["loss"]].append(row)
    summaries = []
    for (cohort, p, distribution, mode, loss), records in groups.items():
        covered = [row for row in records if not row["counting_abstained"]]
        n, n_covered = len(records), len(covered)
        summaries.append({
            "comparison": "exploratory",
            "cohort": cohort, "catastrophe_prob": p, "loss_distribution": distribution, "mode": mode, "loss": loss,
            "histories_n": n, "coverage_n": n_covered, "coverage_rate": n_covered / n,
            "abstentions_n": n - n_covered,
            "counting_correct_covered_n": sum(row["counting_start_correct"] for row in covered),
            "learner_correct_covered_n": sum(row["start_correct"] for row in covered),
            "learner_correct_all_n": sum(row["start_correct"] for row in records),
            "counting_mean_action_regret_covered": mean(row["counting_start_action_regret"] for row in covered)
            if covered else None,
            "learner_mean_action_regret_covered": mean(row["start_action_regret"] for row in covered)
            if covered else None,
            "learner_mean_action_regret_all": mean(row["start_action_regret"] for row in records),
            "counting_mean_policy_loss_covered": mean(row["counting_policy_value_loss"] for row in covered)
            if covered else None,
            "learner_mean_policy_loss_covered": mean(row["policy_value_loss"] for row in covered)
            if covered else None,
            "learner_mean_policy_loss_all": mean(row["policy_value_loss"] for row in records),
            "paired_mean_learner_minus_counting_policy_loss_covered": mean(
                row["learner_minus_counting_policy_value_loss"] for row in covered
            ) if covered else None,
            "disagreements_covered_n": sum(row["start_disagreement"] for row in covered),
            "hazard_exposures_sum": sum(row["hazard_exposures"] for row in records),
            "catastrophes_sum": sum(row["catastrophes_seen"] for row in records),
        })
    return summaries


def _read_pilot_counting(path: Path) -> tuple[dict | None, list[Path], list[Path]]:
    comparisons = path / "learner_comparisons.csv"
    archive_summary = path / "summary.csv"
    inputs = [comparisons, archive_summary]
    missing = [file for file in inputs if not file.is_file()]
    if missing:
        return None, [], missing
    rows = [
        row for row in _rows(comparisons)
        if row["source"] == "online" and row["is_final"] == "True"
    ]
    by_run = _by_key(rows, "run_id")
    summary = next(
        row for row in _rows(archive_summary)
        if row["source"] == "online" and row["is_final"] == "True"
        and row["evaluation_probability"] == "all" and row["learner_loss"] == "all"
        and row["history_subset"] == "all"
    )
    covered = [row for row in rows if row["abstained"] == "False"]
    recorded = {
        "histories": len(by_run), "reference_covered": len(covered),
        "reference_correct": sum(row["reference_start_correct"] == "True" for row in covered),
        "learner_correct": sum(row["learner_start_correct"] == "True" for row in rows),
    }
    if any(value != int(summary[key]) for key, value in recorded.items()):
        raise ValueError("archived pilot counting summary disagrees with its final histories")
    return {
        **recorded,
        "learner_correct_covered": sum(row["learner_start_correct"] == "True" for row in covered),
        "counting_mean_policy_loss_covered": mean(float(row["reference_policy_value_loss"]) for row in covered),
        "learner_mean_policy_loss_covered": mean(float(row["learner_policy_value_loss"]) for row in covered),
        "learner_mean_policy_loss_all": mean(float(row["learner_policy_value_loss"]) for row in rows),
    }, inputs, []


def run_online(confirmation: Path, counting: Path, output: Path) -> dict:
    """Write provenance-checked online results using only saved experiment artifacts."""
    protocol, finals, input_paths, counts = _read_online(confirmation)
    frozen = protocol["analysis"]
    settings = {"seed": frozen["bootstrap_seed"], "resamples": frozen["bootstrap_resamples"]}
    if frozen["quantiles"] != [0.025, 0.975] or frozen["quantile_method"] != "linear":
        raise ValueError("archived protocol uses a different bootstrap interval")
    cells, pairs, contrasts = summarize(
        finals, bootstrap_seed=settings["seed"], bootstrap_resamples=settings["resamples"],
    )
    input_paths.extend(_verify_contrasts(confirmation, contrasts, pairs))
    primary_pairs = [pair for pair in pairs if pair["endpoint"] == "primary"]
    if len(primary_pairs) != 10:
        raise ValueError("the frozen primary endpoint must have ten paired seeds")
    differences = [row["policy_value_loss_difference"] for row in primary_pairs]
    interval = paired_interval(differences, **settings)
    switches = sum(row["start_switch"] == "right_safe_to_left_advance" for row in primary_pairs)
    switch_ci = exact_binomial_interval(switches, len(primary_pairs))
    primary = {
        "seed_pairs": len(primary_pairs), "mean_policy_value_loss_difference": mean(differences),
        "bootstrap_lower": interval[0], "bootstrap_upper": interval[1],
        "bootstrap_seed": settings["seed"], "bootstrap_resamples": settings["resamples"],
        "bootstrap_quantile_method": "linear", "identical_observed_differences": len(set(differences)) == 1,
        "bootstrap_interpretation": (
            "Each resample can only include the same observed difference, so all resampled means coincide."
            if len(set(differences)) == 1 else None
        ),
        "mse_safe_to_huber1_advance_n": switches,
        "switch_fraction": switches / len(primary_pairs),
        "switch_fraction_ci95_lower": switch_ci[0], "switch_fraction_ci95_upper": switch_ci[1],
        "switch_fraction_interval": "Two-sided 95% Clopper–Pearson over independent seed pairs",
    }

    fresh = [row for row in finals if row["panel"] != "original160"]
    if len(fresh) != 100 or {row["catastrophe_prob"] for row in fresh} != {0.005, 0.008, 0.010, 0.020}:
        raise ValueError("fresh final results must cover 100 runs and all four frozen probabilities")
    fresh_cells = []
    for cell in cells:
        if cell["cohort"] != "confirmation":
            continue
        selected = [
            row for row in fresh
            if row["catastrophe_prob"] == cell["catastrophe_prob"] and row["loss"] == cell["loss"]
        ]
        at_least_nine = [row for row in selected if row["chosen_start_votes"] >= 9]
        ten = [row for row in selected if row["chosen_start_votes"] == 10]
        fresh_cells.append({
            **cell,
            "chosen_at_least_9_votes_n": len(at_least_nine),
            "errors_with_at_least_9_votes_n": sum(not row["start_correct"] for row in at_least_nine),
            "chosen_10_votes_n": len(ten),
            "errors_with_10_votes_n": sum(not row["start_correct"] for row in ten),
        })

    counting_summary = []
    missing_counting_code = None
    try:
        counting_rows = _counting_rows(finals, protocol)
    except ModuleNotFoundError as error:
        if error.name != "src.counting_reference":
            raise
        missing_counting_code = "src/counting_reference.py"
    else:
        counting_summary = _counting_summary(counting_rows)
        _write_rows(output / "online_counting_final.csv", counting_rows)
        _write_rows(output / "online_counting_summary.csv", counting_summary)
    pilot, pilot_inputs, missing_pilot_inputs = _read_pilot_counting(counting)
    input_paths.extend(pilot_inputs)
    _write_rows(output / "online_fresh_final.csv", fresh)
    _write_rows(output / "online_fresh_cells.csv", fresh_cells)
    _write_rows(output / "online_fresh_paired_contrasts.csv", [row for row in contrasts if row["cohort"] == "confirmation"])
    _write_rows(output / "online_original_paired_contrasts.csv", [row for row in contrasts if row["cohort"] != "confirmation"])
    _write_rows(output / "online_primary_pairs.csv", primary_pairs)
    _write_rows(output / "online_primary_summary.csv", [primary])
    return {
        **counts, "fresh_final_runs": len(fresh), "independent_final_policy_solves": len(finals),
        "primary": primary, "fresh_cells": fresh_cells,
        "exploratory_counting": [row for row in counting_summary if row["loss"] == "all"],
        "missing_counting_code": missing_counting_code,
        "missing_archived_pilot_counting_inputs": [str(path) for path in missing_pilot_inputs],
        "archived_pilot_counting": pilot, "input_paths": [str(path) for path in input_paths],
    }
