"""Read the saved online Cliff-Trap pilot at one row per checkpoint."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from src.counting_reference import CliffTrapMechanics
from src.counting_reference_archives import Archive, History, LearnerEvaluation
from src.envs.tabular_mdps import CliffTrapMDP, make_cliff_trap
from src.fixed_replay_eval import evaluate_policy


_WEIGHTINGS = {"uniform", "occupancy_greedy_active"}
_COUNTERS = ("total_steps", "hazard_exposures", "catastrophes_seen", "first_catastrophe_step")
_NEURAL_FIELDS = ("start_action", "start_correct", "start_confidence", "start_action_regret", "policy_value_loss")


def _read_checkpoints(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    copies = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            copies[row["run_id"], int(row["episode"])].append(row)

    checkpoints = {}
    for key, rows in copies.items():
        if len(rows) != 2 or {row["weighting"] for row in rows} != _WEIGHTINGS:
            raise ValueError(f"{key} must have one row per pilot weighting")
        first, second = rows
        for name in (*_COUNTERS, *_NEURAL_FIELDS, "gamma", "catastrophe_prob", "seed",
                     "environment_seed", "loss_distribution", "loss_type", "mode"):
            if first[name] != second[name]:
                raise ValueError(f"{key} pilot weightings disagree on {name}")
        checkpoints[key] = first
    return checkpoints


def _read_counters(archive: dict[str, np.ndarray], rows: list[dict[str, str]],
                   mdp: CliffTrapMDP, run_id: str) -> dict[str, np.ndarray]:
    visits = archive["visit_counts"]
    hazard = archive["hazard_exposures"]
    events = archive["catastrophe_counts"]
    shape = (len(rows), *mdp.R_mean.shape)
    for counts in (visits, hazard, events):
        if (counts.shape != shape or not np.issubdtype(counts.dtype, np.integer)
                or np.any(counts < 0) or np.any(np.diff(counts, axis=0) < 0)):
            raise ValueError(f"{run_id} has invalid cumulative state-action counts")

    expected_hazard = np.zeros_like(visits)
    final_active = mdp.corridor_length - 1
    expected_hazard[:, final_active, 1] = visits[:, final_active, 1]
    np.testing.assert_array_equal(hazard, expected_hazard, err_msg=f"{run_id} hazard visits")
    if np.any(events > hazard) or np.any(visits[:, mdp.terminal_mask]):
        raise ValueError(f"{run_id} has events outside hazard visits or training in the trap")

    steps = archive["total_steps"]
    n = hazard.sum(axis=(1, 2))
    k = events.sum(axis=(1, 2))
    first = archive["first_catastrophe_step"]
    np.testing.assert_array_equal(steps, visits.sum(axis=(1, 2)), err_msg=f"{run_id} total visits")
    if np.any(first[k == 0] != -1):
        raise ValueError(f"{run_id} records a first catastrophe before any event")
    if np.any(k):
        index = int(np.flatnonzero(k)[0])
        previous_steps = steps[index - 1] if index else 0
        if not previous_steps < first[index] <= steps[index] or np.any(first[index:] != first[index]):
            raise ValueError(f"{run_id} first catastrophe step disagrees with its counter trace")

    counters = dict(zip(_COUNTERS, (steps, n, k, first)))
    for name, values in counters.items():
        np.testing.assert_array_equal(values, [int(row[name]) for row in rows],
                                      err_msg=f"{run_id} CSV and NPZ {name}")
    return counters


def _score_checkpoint(archive: dict[str, np.ndarray], index: int, row: dict[str, str],
                      mdp: CliffTrapMDP) -> dict[str, int | float | bool]:
    metrics, audit = evaluate_policy(archive["q_samples"][index], mdp)
    context = f"{row['run_id']} episode {row['episode']}"
    for name in ("chosen_actions", "confidences", "correct"):
        np.testing.assert_array_equal(audit[name], archive[name][index], err_msg=f"{context} {name}")
    # The pilot used approximate optimal values from value iteration. The
    # evaluator uses the resulting optimal policy's exact corridor value.
    for name in ("action_regrets", "v_greedy"):
        np.testing.assert_allclose(audit[name], archive[name][index], rtol=0, atol=1e-8,
                                   err_msg=f"{context} {name}")
    for name in ("start_action", "start_correct"):
        if str(metrics[name]) != row[name]:
            raise ValueError(f"{context} recomputed {name} disagrees with the pilot CSV")
    for name in ("start_confidence", "start_action_regret", "policy_value_loss"):
        np.testing.assert_allclose(metrics[name], float(row[name]), rtol=0, atol=1e-8,
                                   err_msg=f"{context} CSV {name}")
    return {name: metrics[name] for name in _NEURAL_FIELDS}


def load_online(path: Path) -> Archive:
    """Validate all CSV/NPZ histories and rescore the archived mean-Q greedy policies."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    jobs = {job["run_id"]: job for job in manifest["jobs"]}
    completed = set(manifest["completed_runs"])
    if (manifest["status"] != "complete" or len(jobs) != len(manifest["jobs"])
            or len(completed) != len(manifest["completed_runs"]) or completed != jobs.keys()
            or {file.stem for file in path.glob("*.npz")} != completed):
        raise ValueError("pilot manifest and NPZ archives must contain the same completed runs")
    rows = _read_checkpoints(path / "metrics.csv")
    expected_keys = {(run_id, episode) for run_id, job in jobs.items()
                     for episode in job["training"]["eval_checkpoints"]}
    if rows.keys() != expected_keys:
        raise ValueError("pilot CSV does not contain the complete set of manifest checkpoints")

    histories = []
    learners = []
    for run_id, job in sorted(jobs.items()):
        settings = job["environment"]
        mdp = make_cliff_trap(**settings)
        mechanics = CliffTrapMechanics(
            corridor_length=mdp.corridor_length, gamma=mdp.gamma, safe_reward=mdp.safe_reward,
            success_reward=mdp.success_reward, catastrophe_mean=mdp.catastrophe_loss.mean,
        )
        episodes = sorted(job["training"]["eval_checkpoints"])
        final = job["training"]["n_episodes"]
        if not episodes or episodes[-1] != final:
            raise ValueError(f"{run_id} is missing its final episode")
        checkpoint_rows = [rows[run_id, episode] for episode in episodes]
        with np.load(path / f"{run_id}.npz", allow_pickle=False) as file:
            archive = dict(file)
        np.testing.assert_array_equal(archive["episode"], episodes, err_msg=f"{run_id} episodes")
        for name in ("P", "R_mean", "init_dist", "terminal_mask"):
            np.testing.assert_array_equal(archive[name], getattr(mdp, name), err_msg=f"{run_id} {name}")
        q_samples = archive["q_samples"]
        shape = (len(episodes), job["agent"]["n_heads"], *mdp.R_mean.shape)
        if q_samples.shape != shape or not np.isfinite(q_samples).all():
            raise ValueError(f"{run_id} has incomplete or nonfinite archived Q predictions")
        counters = _read_counters(archive, checkpoint_rows, mdp, run_id)
        for index, (episode, row) in enumerate(zip(episodes, checkpoint_rows)):
            for name, value in (("gamma", mdp.gamma), ("catastrophe_prob", mdp.catastrophe_prob),
                                ("loss_distribution", settings["loss_distribution"]),
                                ("loss_type", job["agent"]["loss_type"]), ("mode", job["mode"]),
                                ("seed", job["seed"]), ("environment_seed", job["environment_seed"])):
                if row[name] != str(value):
                    raise ValueError(f"{run_id} episode {episode} CSV {name} disagrees with the manifest")
            histories.append(History(
                source="online", history_id=run_id, endpoint=str(episode), is_final=(episode == final),
                arm="pilot", k=int(counters["catastrophes_seen"][index]),
                n=int(counters["hazard_exposures"][index]), mechanics=mechanics,
                loss_distribution=settings["loss_distribution"],
            ))
            learners.append(LearnerEvaluation(
                history_id=run_id, endpoint=str(episode), evaluation_probability=mdp.catastrophe_prob,
                run_id=run_id, loss=job["agent"]["loss_type"], mode=job["mode"],
                **_score_checkpoint(archive, index, row, mdp),
            ))
    return Archive(histories=histories, learners=learners)
