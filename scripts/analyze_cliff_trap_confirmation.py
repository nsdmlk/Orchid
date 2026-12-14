"""Analyze and verify the frozen online Cliff-Trap study from saved runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay_eval import cliff_trap_policy_values, verify_policy_loss
from src.oracle import solve_mdp_value_iteration


PANELS = ("original160", "confirmation80", "confirmation20")
CELL_KEYS = ("catastrophe_prob", "loss_distribution", "mode", "episode")
LOSSES = ("huber1", "huber20", "mse")
METRICS = (
    "start_correct", "start_confidence", "start_safe_votes", "start_advance_votes",
    "start_action_regret", "policy_value_loss", "hazard_exposures", "catastrophes_seen",
)
CONFIDENCE_THRESHOLD = 0.90
PRIMARY_EPISODE = 1000
PRIMARY_PROBABILITY = 0.020
BOOTSTRAP_SEED = 12345
BOOTSTRAP_RESAMPLES = 20_000


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _relative(path: Path, output: Path) -> str:
    return os.path.relpath(path, output)


def _loss_name(settings: dict) -> str:
    if settings["loss_type"] == "mse":
        return "mse"
    if settings["loss_type"] == "huber" and settings.get("huber_delta", 1.0) in (1.0, 20.0):
        return f"huber{settings.get('huber_delta', 1.0):g}"
    raise ValueError(f"unplanned TD loss settings: {settings}")


def _archived_run(job: dict, panel: str, archive_path: Path, metrics: list[dict]) -> list[dict]:
    """Recreate predictions and values from saved arrays and check the logged metrics."""
    game = make_cliff_trap(**job["environment"])
    optimal = solve_mdp_value_iteration(game.P, game.R_mean, game.gamma, game.terminal_mask)
    true_value = cliff_trap_policy_values(game, optimal.q_star.argmax(axis=1))
    true_q = game.R_mean + game.gamma * (game.P @ true_value)
    active = np.flatnonzero(~game.terminal_mask)
    episodes = sorted(job["training"]["eval_checkpoints"])
    seed = job["seed"]
    loss = _loss_name(job["agent"])
    with np.load(archive_path, allow_pickle=False) as archive:
        rows = sorted(metrics, key=lambda row: (int(row["episode"]), row["weighting"]))
        expected_keys = {
            (episode, weighting) for episode in episodes
            for weighting in ("uniform", "occupancy_greedy_active")
        }
        if len(rows) != len(expected_keys) or {
            (int(row["episode"]), row["weighting"]) for row in rows
        } != expected_keys:
            raise ValueError(f"unexpected checkpoint or weighting rows for {job['run_id']}")
        np.testing.assert_array_equal(archive["episode"], episodes)
        for key in ("P", "R_mean", "init_dist", "terminal_mask"):
            np.testing.assert_array_equal(archive[key], getattr(game, key))
        np.testing.assert_allclose(archive["v_star"], true_value, atol=1e-8, rtol=0)
        np.testing.assert_allclose(archive["q_star"], true_q, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(archive["opt_action_mask"], optimal.opt_action_mask)

        samples = archive["q_samples"]
        expected_shape = (len(episodes), job["agent"]["n_heads"], *game.R_mean.shape)
        if samples.shape != expected_shape or not np.isfinite(samples).all():
            raise ValueError(f"invalid Q samples for {job['run_id']}: {samples.shape}")
        policies = np.argmax(samples.mean(axis=1), axis=2)
        head_actions = np.argmax(samples, axis=3)
        confidences = (head_actions == policies[:, None]).mean(axis=1)
        correct = optimal.opt_action_mask[np.arange(game.R_mean.shape[0]), policies]
        regrets = np.maximum(0, true_value - true_q[np.arange(game.R_mean.shape[0]), policies])
        values = np.stack([cliff_trap_policy_values(game, policy) for policy in policies])
        losses = np.maximum(0, true_value[0] - values[:, 0])

        np.testing.assert_array_equal(archive["chosen_actions"], policies)
        np.testing.assert_array_equal(archive["confidences"], confidences)
        np.testing.assert_array_equal(archive["correct"], correct)
        np.testing.assert_allclose(archive["action_regrets"], regrets, atol=1e-8, rtol=0)
        np.testing.assert_allclose(archive["v_greedy"], values, atol=1e-8, rtol=0)

        visits, exposed, events = (archive[key] for key in (
            "visit_counts", "hazard_exposures", "catastrophe_counts",
        ))
        if np.any(events < 0) or np.any(events > exposed) or np.any(exposed > visits):
            raise ValueError(f"inconsistent event counts in {job['run_id']}")
        for counts in (visits, exposed, events):
            if np.any(np.diff(counts, axis=0) < 0):
                raise ValueError(f"noncumulative checkpoint counts in {job['run_id']}")
        hazard_only = np.zeros_like(exposed)
        hazard_only[:, game.corridor_length - 1, 1] = visits[:, game.corridor_length - 1, 1]
        np.testing.assert_array_equal(exposed, hazard_only)
        np.testing.assert_array_equal(archive["total_steps"], visits.sum(axis=(1, 2)))

        checkpoints = []
        for i, episode in enumerate(episodes):
            result = {
                "panel": panel, "run_id": job["run_id"], "seed": seed,
                "environment_seed": job["environment_seed"], "episode": episode,
                "catastrophe_prob": game.catastrophe_prob,
                "loss_distribution": game.catastrophe_loss.distribution,
                "mode": job["mode"], "loss": loss,
                "huber_delta": job["agent"].get("huber_delta", 1.0) if loss != "mse" else None,
                "start_action": int(policies[i, 0]),
                "start_correct": bool(correct[i, 0]),
                "start_confidence": float(confidences[i, 0]),
                "start_safe_votes": int(np.count_nonzero(head_actions[i, :, 0] == 0)),
                "start_advance_votes": int(np.count_nonzero(head_actions[i, :, 0] == 1)),
                "n_heads": expected_shape[1],
                "start_high_confidence": bool(confidences[i, 0] >= CONFIDENCE_THRESHOLD),
                "start_action_regret": float(regrets[i, 0]),
                "policy_value_loss": float(losses[i]),
                "policy_start_value": float(values[i, 0]),
                "optimal_start_value": float(true_value[0]),
                "active_policy": json.dumps(policies[i, active].tolist()),
                "total_steps": int(archive["total_steps"][i]),
                "hazard_exposures": int(exposed[i].sum()),
                "catastrophes_seen": int(events[i].sum()),
                "first_catastrophe_step": int(archive["first_catastrophe_step"][i]),
            }
            for offset in (0, 1):
                row = rows[2 * i + offset]
                for key in ("seed", "environment_seed", "start_action", "total_steps",
                            "hazard_exposures", "catastrophes_seen", "first_catastrophe_step"):
                    if int(row[key]) != result[key]:
                        raise ValueError(f"{job['run_id']} episode {episode}: {key} mismatch")
                for key, expected in {
                    "catastrophe_prob": game.catastrophe_prob,
                    "start_confidence": result["start_confidence"],
                    "start_action_regret": result["start_action_regret"],
                    "policy_value_loss": result["policy_value_loss"],
                }.items():
                    np.testing.assert_allclose(float(row[key]), expected, atol=1e-8, rtol=0)
                for key, expected in {
                    "start_correct": str(result["start_correct"]),
                    "mode": job["mode"], "loss_type": job["agent"]["loss_type"],
                    "loss_distribution": game.catastrophe_loss.distribution,
                }.items():
                    if row[key] != expected:
                        raise ValueError(f"{job['run_id']} episode {episode}: {key} mismatch")
            checkpoints.append(result)
    return checkpoints


def _cohorts(row: dict) -> tuple[str, ...]:
    if row["panel"] == "original160":
        split = "original_pilot_overlap_0_2" if row["seed"] in range(3) else "original_seeds_3_9"
        return "original_all", split
    return ("confirmation",)


def _cell_summary(rows: list[dict]) -> dict:
    size = len(rows)
    correct = sum(row["start_correct"] for row in rows)
    advanced = sum(row["start_action"] == 1 for row in rows)
    accepted = [row for row in rows if row["start_high_confidence"]]
    errors = sum(not row["start_correct"] for row in accepted)
    all_votes = sum(row["n_heads"] for row in rows)
    advance_votes = sum(row["start_advance_votes"] for row in rows)
    return {
        "seed_n": size,
        "start_safe_n": size - advanced,
        "start_advance_n": advanced,
        "start_correct_n": correct,
        "start_correct_rate": correct / size,
        "mean_start_confidence": np.mean([row["start_confidence"] for row in rows]).item(),
        "start_head_votes_n": all_votes,
        "start_safe_votes_n": all_votes - advance_votes,
        "start_advance_votes_n": advance_votes,
        "start_advance_vote_fraction": advance_votes / all_votes,
        "coverage_90_n": len(accepted),
        "coverage_90_denom": size,
        "coverage_90_rate": len(accepted) / size,
        "high_conf_error_90_n": errors,
        "high_conf_error_90_denom": len(accepted),
        "high_conf_error_90_rate": errors / len(accepted) if accepted else None,
        "mean_start_action_regret": np.mean([row["start_action_regret"] for row in rows]).item(),
        "mean_policy_value_loss": np.mean([row["policy_value_loss"] for row in rows]).item(),
        "hazard_exposures_sum": sum(row["hazard_exposures"] for row in rows),
        "catastrophes_seen_sum": sum(row["catastrophes_seen"] for row in rows),
        "zero_exposure_n": sum(row["hazard_exposures"] == 0 for row in rows),
        "zero_catastrophes_n": sum(row["catastrophes_seen"] == 0 for row in rows),
    }


def _paired_row(left: dict, right: dict) -> dict:
    if left["environment_seed"] != right["environment_seed"]:
        raise ValueError(f"environment seeds differ for {left['run_id']} and {right['run_id']}")
    a, b = left["start_action"], right["start_action"]
    direction = "same"
    if a != b:
        direction = "right_safe_to_left_advance" if b == 0 else "right_advance_to_left_safe"
    left_policy, right_policy = (json.loads(row["active_policy"]) for row in (left, right))
    return {
        "seed": left["seed"], "left_run_id": left["run_id"], "right_run_id": right["run_id"],
        "left_panel": left["panel"], "right_panel": right["panel"],
        "left_environment_seed": left["environment_seed"],
        "right_environment_seed": right["environment_seed"],
        "start_switch": direction,
        "downstream_disagreement": left_policy[1:] != right_policy[1:],
        **{
            f"{side}_{key}": row[key]
            for side, row in (("left", left), ("right", right))
            for key in ("start_action", "active_policy", "n_heads", "start_high_confidence", *METRICS)
        },
        **{f"{key}_difference": float(left[key]) - float(right[key]) for key in METRICS},
    }


def paired_interval(
    differences: list[float], *, seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    """Two-sided percentile interval after resampling paired seed differences."""
    values = np.asarray(differences)
    if values.ndim != 1 or not values.size or resamples < 1 or not np.isfinite(values).all():
        raise ValueError("expected finite paired differences and positive resamples")
    indices = np.random.default_rng(seed).integers(values.size, size=(resamples, values.size))
    low, high = np.quantile(values[indices].mean(axis=1), (0.025, 0.975), method="linear")
    return float(low), float(high)


def _paired_summary(left: list[dict], right: list[dict], pairs: list[dict], **bootstrap) -> dict:
    left_summary, right_summary = map(_cell_summary, (left, right))
    differences = [row["policy_value_loss_difference"] for row in pairs]
    low, high = paired_interval(differences, **bootstrap)
    return {
        "paired_seed_n": len(pairs),
        "right_safe_to_left_advance_n": sum(
            row["start_switch"] == "right_safe_to_left_advance" for row in pairs
        ),
        "right_advance_to_left_safe_n": sum(
            row["start_switch"] == "right_advance_to_left_safe" for row in pairs
        ),
        "shared_start_n": sum(row["start_switch"] == "same" for row in pairs),
        "downstream_disagreement_n": sum(row["downstream_disagreement"] for row in pairs),
        "shared_start_downstream_disagreement_n": sum(
            row["start_switch"] == "same" and row["downstream_disagreement"] for row in pairs
        ),
        "shared_start_confidence_disagreement_n": sum(
            row["start_switch"] == "same" and row["start_confidence_difference"] != 0
            for row in pairs
        ),
        **{
            f"mean_{key}_difference": np.mean([row[f"{key}_difference"] for row in pairs]).item()
            for key in METRICS
        },
        "mean_policy_value_loss_difference_ci95_low": low,
        "mean_policy_value_loss_difference_ci95_high": high,
        **{
            f"{side}_{key}": value for side, summary in (
                ("left", left_summary), ("right", right_summary)
            ) for key, value in summary.items()
        },
    }


def summarize(
    checkpoints: list[dict], *, bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[list[dict], list[dict], list[dict]]:
    groups = defaultdict(lambda: defaultdict(dict))
    for row in checkpoints:
        for cohort in _cohorts(row):
            key = tuple(row[key] for key in CELL_KEYS)
            seeds = groups[(cohort, *key)][row["loss"]]
            if row["seed"] in seeds:
                raise ValueError(f"duplicate logical seed: {cohort} {key} {row['loss']} {row['seed']}")
            seeds[row["seed"]] = row

    cells, paired_seeds, paired_summary = [], [], []
    for (cohort, *key), losses in sorted(groups.items()):
        group = {"cohort": cohort, **dict(zip(CELL_KEYS, key))}
        for loss, seeds in sorted(losses.items()):
            cells.append({**group, "loss": loss, **_cell_summary(list(seeds.values()))})
        for left_name, right_name in combinations([loss for loss in LOSSES if loss in losses], 2):
            left, right = losses[left_name], losses[right_name]
            if set(left) != set(right):
                raise ValueError(f"unpaired seeds: {group} {left_name} vs {right_name}")
            primary = (
                cohort == "confirmation" and group["catastrophe_prob"] == PRIMARY_PROBABILITY
                and group["episode"] == PRIMARY_EPISODE and left_name == "huber1" and right_name == "mse"
                and group["loss_distribution"] == "constant" and group["mode"] == "passive"
            )
            endpoint = "original" if cohort.startswith("original_") else "secondary"
            comparison = {
                **group, "left_loss": left_name, "right_loss": right_name,
                "endpoint": "primary" if primary else endpoint,
            }
            seeds = sorted(left)
            pairs = [_paired_row(left[seed], right[seed]) for seed in seeds]
            paired_seeds.extend({**comparison, **row} for row in pairs)
            paired_summary.append({
                **comparison, **_paired_summary(
                    [left[seed] for seed in seeds], [right[seed] for seed in seeds], pairs,
                    seed=bootstrap_seed, resamples=bootstrap_resamples,
                ),
            })
    return cells, paired_seeds, paired_summary


def _read_study(results: Path, output: Path, protocol: dict) -> tuple[list, list, list]:
    indexed_runs, checkpoints, spot_checks = [], [], []
    protocol_digest = _sha256(results / "protocol.json")
    paired_settings = {}
    for panel in PANELS:
        group_path = results / panel
        manifest_path = group_path / "manifest.json"
        metrics_path = group_path / "metrics.csv"
        manifest = json.loads(manifest_path.read_text())
        plan = protocol["panels"][panel]
        jobs = {job["run_id"]: job for job in plan["jobs"]}
        if (
            manifest["status"] != "complete"
            or len(jobs) != plan["expected_runs"]
            or len(manifest["completed_runs"]) != len(jobs)
            or set(manifest["completed_runs"]) != set(jobs)
            or manifest["jobs"] != plan["jobs"]
        ):
            raise ValueError(f"{panel} differs from its frozen run list or is incomplete")
        provenance = manifest["provenance"]
        if (
            provenance["protocol_sha256"] != protocol_digest
            or provenance["source_sha256"] != protocol["source_sha256"]
            or provenance["config_sha256"] != plan["config_sha256"]
            or provenance["budget"] != "full"
        ):
            raise ValueError(f"{panel} training provenance differs from the frozen protocol")
        by_run = defaultdict(list)
        for row in _csv_rows(metrics_path):
            by_run[row["run_id"]].append(row)
        if set(by_run) != set(jobs):
            raise ValueError(f"{panel} metrics do not cover the frozen run list")
        group_checkpoints = []
        for run_id, job in jobs.items():
            environment = job["environment"]
            pair_key = (
                panel == "original160", environment["catastrophe_prob"],
                environment["loss_distribution"], job["mode"], job["seed"],
            )
            settings = (
                environment, job["environment_seed"], job["training"],
                {key: value for key, value in job["agent"].items()
                 if key not in {"loss_type", "huber_delta"}},
            )
            if paired_settings.setdefault(pair_key, settings) != settings:
                raise ValueError(f"non-loss settings differ between paired runs for {panel} {run_id}")
            archive = group_path / f"{run_id}.npz"
            model = group_path / f"{run_id}.pt"
            model_manifest = group_path / f"{run_id}.model.json"
            declared_model = any(
                entry["panel"] == panel and entry["run_id"] == run_id
                for entry in protocol["model_exports"]
            )
            if model.is_file() != declared_model or model_manifest.is_file() != declared_model:
                raise ValueError(f"unexpected inference model presence for {panel} {run_id}")
            shard_manifest = group_path / "shards" / run_id / "complete.json"
            shard = json.loads(shard_manifest.read_text())
            archive_digest = _sha256(archive)
            model_digest = _sha256(model) if declared_model else None
            expected_digests = {archive.name: archive_digest}
            if declared_model:
                expected_digests.update({
                    model.name: model_digest, model_manifest.name: _sha256(model_manifest),
                })
            if (
                shard["job"] != job or shard["provenance"] != provenance
                or any(shard["artifacts_sha256"].get(name) != digest
                       for name, digest in expected_digests.items())
            ):
                raise ValueError(f"published artifacts differ from completed shard {panel} {run_id}")
            history = _archived_run(job, panel, archive, by_run[run_id])
            group_checkpoints.extend(history)
            final = history[-1]
            indexed_runs.append({
                "panel": panel, "run_id": run_id,
                **{key: final[key] for key in (
                    "seed", "environment_seed", "catastrophe_prob", "loss_distribution", "loss",
                    "huber_delta", "mode", "episode",
                )},
                "panel_manifest_path": _relative(manifest_path, output),
                "panel_metrics_path": _relative(metrics_path, output),
                "shard_manifest_path": _relative(shard_manifest, output),
                "audit_path": _relative(archive, output), "audit_sha256": archive_digest,
                "model_path": _relative(model, output) if declared_model else None,
                "model_manifest_path": _relative(model_manifest, output) if declared_model else None,
                "model_sha256": model_digest,
            })
        checkpoints.extend(group_checkpoints)
        # Select the largest p=.02 final loss in each panel, with deterministic ordering for ties.
        spot = max(
            (row for row in group_checkpoints
             if row["episode"] == PRIMARY_EPISODE and row["catastrophe_prob"] == PRIMARY_PROBABILITY),
            key=lambda row: row["policy_value_loss"],
        )
        policy = np.asarray([*json.loads(spot["active_policy"]), 0])
        game = make_cliff_trap(**jobs[spot["run_id"]]["environment"])
        independent = verify_policy_loss(game, policy, spot["policy_value_loss"])
        spot_checks.append({
            "panel": panel, "run_id": spot["run_id"], "episode": spot["episode"],
            "active_policy": json.loads(spot["active_policy"]),
            "policy_value_loss": spot["policy_value_loss"], "independent_linear_solve": independent,
        })
    return indexed_runs, checkpoints, spot_checks


def _summary_line(row: dict) -> str:
    return (
        f"{row['paired_seed_n']} | {row['mean_policy_value_loss_difference']:+.4f} | "
        f"[{row['mean_policy_value_loss_difference_ci95_low']:+.4f}, "
        f"{row['mean_policy_value_loss_difference_ci95_high']:+.4f}] | "
        f"{row['right_safe_to_left_advance_n']} / {row['right_advance_to_left_safe_n']} | "
        f"{row['shared_start_downstream_disagreement_n']}/{row['shared_start_n']} |"
    )


def _paper_tables(
    pairs: list[dict], cells: list[dict], primary_seeds: list[dict], run_count: int
) -> str:
    terminal = [row for row in pairs if row["episode"] == PRIMARY_EPISODE]
    confirmation = [row for row in terminal if row["cohort"] == "confirmation"]
    original = [row for row in terminal if row["cohort"] != "confirmation"]
    primary = next(row for row in confirmation if row["endpoint"] == "primary")
    count = primary["paired_seed_n"]
    rendered = [
        "# Cliff-Trap online confirmation", "",
        f"The study contains {run_count} runs. The primary endpoint is the paired "
        "Huber 1 minus MSE difference in whole-policy value loss at episode 1,000, "
        "constant catastrophe loss, passive exploration, and p = .020. A positive difference "
        "means Huber 1 leaves more discounted reward on the table.", "",
        f"Across the {count} reserved seed pairs the mean difference was "
        f"{primary['mean_policy_value_loss_difference']:+.6f} discounted reward units "
        f"(paired 95% interval "
        f"[{primary['mean_policy_value_loss_difference_ci95_low']:+.6f}, "
        f"{primary['mean_policy_value_loss_difference_ci95_high']:+.6f}]). "
        "Intervals use percentile bootstrapping over seed pairs. Online pair members can "
        "collect different transitions because their actions affect exposure. No practical "
        "equivalence margin was specified.", "",
        "| Reserved seed | Huber 1 policy loss | MSE policy loss | Huber 1 − MSE |",
        "|---:|---:|---:|---:|",
    ]
    for row in primary_seeds:
        rendered.append(
            f"| {row['seed']} | {row['left_policy_value_loss']:.6f} | "
            f"{row['right_policy_value_loss']:.6f} | {row['policy_value_loss_difference']:+.6f} |"
        )
    rendered += [
        "",
        "## Fresh confirmation at episode 1,000", "",
        "| p | Contrast (left − right) | Paired seeds | Mean policy loss difference | 95% interval | "
        "Safe→advance / advance→safe | Different downstream actions among shared starts |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in confirmation:
        rendered.append(
            f"| {row['catastrophe_prob']:.3f} | {row['left_loss']} − {row['right_loss']} "
            f"({row['endpoint']}) | {_summary_line(row)}"
        )
    rendered += [
        "", "Switch direction goes from the right-hand learner to the left-hand learner. "
        "Downstream disagreement compares the greedy actions at the remaining active states.", "",
        "### Start outcomes and evidence", "",
        "Coverage is the share of starts with at least 90% head agreement on the chosen action. "
        "The high-confidence error denominator is the number of covered starts. A dash means "
        "the rate is undefined because no starts were covered.", "",
        "| p | Loss | Correct starts | Mean chosen-action vote fraction | Coverage at 90% | "
        "Errors among covered starts | Hazard visits | Catastrophes | Mean one-action regret | "
        "Mean whole-policy loss |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cells:
        if row["cohort"] != "confirmation" or row["episode"] != PRIMARY_EPISODE:
            continue
        errors = (
            f"{row['high_conf_error_90_n']}/{row['high_conf_error_90_denom']}"
            if row["high_conf_error_90_denom"] else "— (0 covered)"
        )
        rendered.append(
            f"| {row['catastrophe_prob']:.3f} | {row['loss']} | "
            f"{row['start_correct_n']}/{row['seed_n']} | {row['mean_start_confidence']:.3f} | "
            f"{row['coverage_90_n']}/{row['coverage_90_denom']} | {errors} | "
            f"{row['hazard_exposures_sum']} | {row['catastrophes_seen_sum']} | "
            f"{row['mean_start_action_regret']:.4f} | {row['mean_policy_value_loss']:.4f} |"
        )

    cohorts = {"original_all": "0–9", "original_pilot_overlap_0_2": "0–2", "original_seeds_3_9": "3–9"}
    rendered += [
        "", "## Original design at episode 1,000", "",
        "Seeds 0–2 overlap the online pilot. Seeds 3–9 are reported separately. "
        "The paired comparisons keep the original reward distribution and exploration strata.", "",
        "| p | Distribution | Exploration | Seed cohort | Paired seeds | "
        "Mean Huber 1 − MSE policy loss | 95% interval | Safe→advance / advance→safe | "
        "Different downstream actions among shared starts |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in original:
        rendered.append(
            f"| {row['catastrophe_prob']:.3f} | {row['loss_distribution']} | {row['mode']} | "
            f"{cohorts[row['cohort']]} | {_summary_line(row)}"
        )
    rendered += [
        "", "## Data and checks", "",
        "- [Run index](run_index.csv) links each audit archive, panel manifest and saved model.",
        "- [Checkpoint rows](checkpoints.csv) give per-run actions, votes, regrets, exposure, event "
        "counts and the full active-state greedy policy.",
        "- [Cell summaries](cells.csv) give accuracy, coverage and error denominators, reward losses "
        "and evidence totals for every checkpoint, including the original seed cohorts.",
        "- [Paired seed differences](paired_seeds.csv) give both policies and each loss difference.",
        "- [Paired summaries](paired_summary.csv) give signed counts, loss intervals and both "
        "learners’ cell statistics by checkpoint.",
        "- [Archive verification](verification.json) records recomputation from per-head Q and "
        "independent linear-solve checks.",
        "",
    ]
    return "\n".join(rendered)


def analyze(results: Path, output: Path) -> None:
    protocol_path = results / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    # Refuse to reinterpret a protocol that differs from the predeclared analysis.
    expected_analysis = {
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "confidence_threshold": CONFIDENCE_THRESHOLD, "quantiles": [0.025, 0.975],
        "quantile_method": "linear", "equivalence_margin": None,
    }
    expected_endpoint = {
        "primary_panel": "fresh_confirmation", "catastrophe_prob": PRIMARY_PROBABILITY,
        "episode": PRIMARY_EPISODE, "loss_a": "huber1", "loss_b": "mse", "metric": "policy_value_loss",
    }
    for key, expected in (("analysis", expected_analysis), ("endpoint", expected_endpoint)):
        for field, value in expected.items():
            if protocol[key][field] != value:
                raise ValueError(f"protocol {key}.{field} does not match the analyzer")

    run_index, checkpoints, checks = _read_study(results, output, protocol)
    cells, paired_seeds, paired_summaries = summarize(checkpoints)
    primary = [row for row in paired_seeds if row["endpoint"] == "primary"]
    if sorted(row["seed"] for row in primary) != protocol["seed_allocation"]["fresh_confirmation"]:
        raise ValueError("primary endpoint does not include all frozen confirmation seeds")
    verification = {
        "protocol_sha256": _sha256(protocol_path),
        "training_source_sha256": protocol["source_sha256"],
        "verified_run_count": len(run_index),
        "verified_checkpoint_count": len(checkpoints),
        "verified_metric_csv_row_count": 2 * len(checkpoints),
        "value_absolute_tolerance": 1e-8,
        "independent_policy_losses": checks,
    }
    output.mkdir(parents=True, exist_ok=False)
    datasets = {
        "run_index.csv": run_index, "checkpoints.csv": checkpoints, "cells.csv": cells,
        "paired_seeds.csv": paired_seeds, "paired_summary.csv": paired_summaries,
    }
    for name, rows in datasets.items():
        _write_csv(output / name, rows)
    (output / "verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n")
    (output / "README.md").write_text(_paper_tables(paired_summaries, cells, primary, len(run_index)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Study directory with protocol.json")
    parser.add_argument("--output", type=Path, help="New analysis directory (default: RESULTS/analysis)")
    args = parser.parse_args()
    output = args.output or args.results / "analysis"
    analyze(args.results, output)
    print(f"Verified and summarized frozen online runs in {output}")


if __name__ == "__main__":
    main()
