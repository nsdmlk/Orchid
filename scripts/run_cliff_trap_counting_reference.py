"""Compare the plug-in counting policy to saved Cliff-Trap learners."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from src.counting_reference import TIE_TOLERANCE, predict, score, start_switch
from src.counting_reference_archives import Archive
from src.counting_reference_fixed import load_fixed
from src.counting_reference_online import load_online
from src.fixed_replay_eval import verify_policy_loss


def compare_archive(archive: Archive) -> tuple[list[dict], list[dict], list[dict]]:
    evaluations = defaultdict(list)
    seen_learners = set()
    for learner in archive.learners:
        key = (learner.history_id, learner.endpoint)
        learner_key = (learner.run_id, learner.endpoint, learner.evaluation_probability)
        if learner_key in seen_learners:
            raise ValueError(f"Duplicate learner evaluation {learner_key}")
        seen_learners.add(learner_key)
        evaluations[key].append(learner)

    predictions, scores, comparisons = [], [], []
    for history in archive.histories:
        prediction = predict(history.k, history.n, history.mechanics)
        record = {
            "source": history.source,
            "arm": history.arm,
            "history_id": history.history_id,
            "endpoint": history.endpoint,
            "is_final": history.is_final,
            "dataset_sha256": history.dataset_sha256,
            "loss_distribution": history.loss_distribution,
            **asdict(history.mechanics),
            "k": history.k,
            "N": history.n,
            "p_hat": prediction.p_hat,
            "abstained": prediction.abstained,
            "reference_start_action": prediction.start_action,
            "reference_policy": json.dumps(prediction.policy) if prediction.policy is not None else None,
        }
        predictions.append(record)
        key = (history.history_id, history.endpoint)
        learners = evaluations.pop(key, [])
        if not learners:
            raise ValueError(f"Missing learner evaluations for history {key}")
        scores_by_game = {}
        for probability in sorted({learner.evaluation_probability for learner in learners}):
            result = score(prediction, probability, history.mechanics)
            row = {
                **record,
                "evaluation_probability": probability,
                "reference_start_correct": result.start_correct if result else None,
                "reference_start_action_regret": result.start_action_regret if result else None,
                "reference_policy_value_loss": result.policy_value_loss if result else None,
                "reference_policy_start_value": result.policy_start_value if result else None,
            }
            scores_by_game[probability] = row
            scores.append(row)

        for learner in learners:
            row = scores_by_game[learner.evaluation_probability]
            comparisons.append({
                **row,
                "run_id": learner.run_id,
                "learner_loss": learner.loss,
                "learner_mode": learner.mode,
                "learner_start_action": learner.start_action,
                "learner_start_confidence": learner.start_confidence,
                "learner_start_correct": learner.start_correct,
                "learner_start_action_regret": learner.start_action_regret,
                "learner_policy_value_loss": learner.policy_value_loss,
                "start_disagreement": None if prediction.abstained else (
                    prediction.start_action != learner.start_action
                ),
                "learner_minus_reference_policy_value_loss": None if prediction.abstained else (
                    learner.policy_value_loss - row["reference_policy_value_loss"]
                ),
            })

    if evaluations:
        raise ValueError(f"Learner evaluations have no matching histories: {list(evaluations)}")
    return predictions, scores, comparisons


def _history_game(row: dict) -> tuple[str, str, float]:
    return row["history_id"], row["endpoint"], row["evaluation_probability"]


def summarize(comparisons: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in comparisons:
        if row["arm"] == "constructed":
            continue
        stratum = (row["source"], row["arm"], row["endpoint"], row["is_final"])
        for probability in ("all", row["evaluation_probability"]):
            for loss in ("all", row["learner_loss"]):
                groups[(*stratum, probability, loss)].append(row)

    summaries = []
    for (source, arm, endpoint, is_final, probability, loss), rows in groups.items():
        for subset in ("all", "reference_covered"):
            selected = rows if subset == "all" else [row for row in rows if not row["abstained"]]
            histories = {_history_game(row): row for row in selected}.values()
            covered = [row for row in histories if not row["abstained"]]
            ref_correct = sum(row["reference_start_correct"] for row in covered)
            learner_correct = sum(row["learner_start_correct"] for row in selected)
            summaries.append({
                "source": source,
                "arm": arm,
                "endpoint": endpoint,
                "is_final": is_final,
                "evaluation_probability": probability,
                "learner_loss": loss,
                "history_subset": subset,
                "histories": len(histories),
                "reference_covered": len(covered),
                "reference_coverage": len(covered) / len(histories) if histories else None,
                "reference_correct": ref_correct,
                "reference_conditional_accuracy": ref_correct / len(covered) if covered else None,
                "reference_correct_per_history": ref_correct / len(histories) if histories else None,
                "reference_mean_start_action_regret": _mean_metric(covered, "reference_start_action_regret"),
                "reference_mean_policy_value_loss": _mean_metric(covered, "reference_policy_value_loss"),
                "learner_evaluations": len(selected),
                "learner_correct": learner_correct,
                "learner_accuracy": learner_correct / len(selected) if selected else None,
                "learner_mean_start_action_regret": _mean_metric(selected, "learner_start_action_regret"),
                "learner_mean_policy_value_loss": _mean_metric(selected, "learner_policy_value_loss"),
            })
    return summaries


def _mean_metric(rows: list[dict], key: str) -> float | None:
    return mean(row[key] for row in rows) if rows else None


def _check_policy_loss(archive: Archive, scores: list[dict]) -> dict | None:
    case = next((row for row in scores if (row["reference_policy_value_loss"] or 0) > 1e-8), None)
    if case is None:
        return None
    key = (case["history_id"], case["endpoint"])
    history = next(item for item in archive.histories if (item.history_id, item.endpoint) == key)
    probability = case["evaluation_probability"]
    game = history.mechanics.make_game(probability)
    actions = np.array([*json.loads(case["reference_policy"]), 0])
    recorded_loss = case["reference_policy_value_loss"]
    solved_loss = verify_policy_loss(game, actions, recorded_loss)
    return {
        "history_id": history.history_id,
        "endpoint": history.endpoint,
        "evaluation_probability": probability,
        "recorded_policy_loss": recorded_loss,
        "independent_linear_solve": solved_loss,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, default=Path("results/cliff_trap_pilot"))
    parser.add_argument("--fixed", type=Path, default=Path("results/fixed_replay/cliff_trap_v1"))
    parser.add_argument("--output", type=Path, required=True, help="Fresh results directory")
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")

    predictions, scores, comparisons = [], [], []
    archive_checks = {}
    inputs = (("online", args.online, load_online), ("fixed_replay", args.fixed, load_fixed))
    for source, path, loader in inputs:
        archive = loader(path)
        source_predictions, source_scores, source_comparisons = compare_archive(archive)
        predictions.extend(source_predictions)
        scores.extend(source_scores)
        comparisons.extend(source_comparisons)
        mechanics = dict.fromkeys(history.mechanics for history in archive.histories)
        archive_checks[source] = {
            "path": str(path),
            "predictions": len(source_predictions),
            "reference_scores": len(source_scores),
            "learner_comparisons": len(source_comparisons),
            "switches": [
                {"mechanics": asdict(model), "start_switch_probability": start_switch(model)}
                for model in mechanics
            ],
            "policy_loss_verification": _check_policy_loss(archive, source_scores),
        }

    command = shlex.join([
        "python", "-m", "scripts.run_cliff_trap_counting_reference",
        "--online", str(args.online), "--fixed", str(args.fixed), "--output", str(args.output),
    ])
    args.output.mkdir(parents=True)
    _write_csv(args.output / "predictions.csv", predictions)
    _write_csv(args.output / "reference_scores.csv", scores)
    _write_csv(args.output / "learner_comparisons.csv", comparisons)
    _write_csv(args.output / "summary.csv", summarize(comparisons))
    manifest = {
        "command": command,
        "tie_tolerance_absolute_q": TIE_TOLERANCE,
        "archives": archive_checks,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(predictions)} predictions, {len(scores)} scores and "
        f"{len(comparisons)} learner comparisons to {args.output}"
    )


if __name__ == "__main__":
    main()
