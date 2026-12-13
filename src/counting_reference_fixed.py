"""Read fixed-replay histories and learner evaluations from a saved experiment."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.counting_reference import CliffTrapMechanics
from src.counting_reference_archives import Archive, History, LearnerEvaluation


VARIANTS = {"huber", "mse", "huber_wide"}


def load_fixed(path: Path) -> Archive:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError(f"{path}: fixed-replay archive is incomplete")
    settings = manifest["environment"]
    mechanics = CliffTrapMechanics(
        corridor_length=settings["corridor_length"], gamma=settings["gamma"],
        safe_reward=settings["safe_reward"], success_reward=settings["success_reward"],
        catastrophe_mean=settings["catastrophe_mean"],
    )
    games = set(manifest["true_probabilities"])
    dataset_ids = {job["dataset_id"] for job in manifest["jobs"]}
    histories: dict[str, History] = {}
    probabilities: dict[str, float | None] = {}
    losses_by_dataset: dict[str, set[str]] = {}
    runs: dict[str, tuple[str, str]] = {}

    with (path / "runs.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            dataset_id, run_id, loss = row["dataset_id"], row["run_id"], row["loss"]
            arm = row["arm"]
            k, n = int(row["unique_catastrophes"]), int(row["unique_hazard_visits"])
            probability = float(row["true_probability"]) if row["true_probability"] else None
            dataset_hash = row["dataset_sha256"]
            if not 0 <= k <= n or not dataset_hash:
                raise ValueError(f"{run_id}: invalid unique counts or missing dataset hash")
            if arm not in {"natural", "constructed"}:
                raise ValueError(f"{run_id}: unknown arm {arm!r}")
            if (arm == "natural" and probability not in games
                    or arm == "constructed" and probability is not None):
                raise ValueError(f"{run_id}: unexpected true probability {probability!r} for {arm}")
            history = History(
                source="fixed_replay", history_id=dataset_id, endpoint="final", is_final=True,
                arm=arm, k=k, n=n, mechanics=mechanics, dataset_sha256=dataset_hash,
                loss_distribution=settings["loss_distribution"],
            )
            if (histories.setdefault(dataset_id, history) != history
                    or probabilities.setdefault(dataset_id, probability) != probability):
                raise ValueError(f"{dataset_id}: loss variants disagree on the history counts, hash, or game")
            losses = losses_by_dataset.setdefault(dataset_id, set())
            if run_id in runs or loss in losses:
                raise ValueError(f"{dataset_id}: duplicate run ID or loss variant for {run_id}")
            losses.add(loss)
            runs[run_id] = (dataset_id, loss)

    if set(histories) != dataset_ids:
        raise ValueError(f"{path}: runs.csv dataset IDs do not match the manifest")
    for dataset_id, losses in losses_by_dataset.items():
        if losses != VARIANTS:
            raise ValueError(f"{dataset_id}: expected Huber, MSE and wide Huber runs")

    expected = set()
    for run_id, (dataset_id, _) in runs.items():
        probability = probabilities[dataset_id]
        scoring_games = games if probability is None else (probability,)
        expected.update((run_id, p) for p in scoring_games)

    learners = []
    with (path / "evaluations.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            run_id = row["run_id"]
            probability = float(row["evaluation_probability"])
            key = (run_id, probability)
            if key not in expected:
                raise ValueError(f"{run_id}: unexpected or duplicate evaluation at p={probability:g}")
            expected.remove(key)
            dataset_id, loss = runs[run_id]
            if row["arm"] != histories[dataset_id].arm:
                raise ValueError(f"{run_id}: evaluation arm does not match runs.csv")
            correct = row["start_correct"]
            action, confidence = int(row["start_action"]), float(row["start_confidence"])
            if correct not in {"True", "False"} or action not in {0, 1} or not 0 <= confidence <= 1:
                raise ValueError(f"{run_id}: invalid archived start decision or confidence")
            learners.append(LearnerEvaluation(
                history_id=dataset_id, endpoint="final", evaluation_probability=probability,
                run_id=run_id, loss=loss, start_action=action, start_correct=correct == "True",
                start_action_regret=float(row["start_action_regret"]),
                policy_value_loss=float(row["policy_value_loss"]), start_confidence=confidence,
            ))
    if expected:
        run_id, probability = min(expected)
        raise ValueError(f"{run_id}: missing evaluation at p={probability:g}")
    return Archive(histories=list(histories.values()), learners=learners)
