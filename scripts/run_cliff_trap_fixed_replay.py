"""Compare Cliff-Trap TD losses on fixed replay. Run from the root with python -m."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

from src.agents.bootstrapped_dqn import (
    BootstrappedDQNAgent,
    BootstrappedDQNConfig,
    MaskedReplayBuffer,
)
from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay import (
    FixedReplayDataset,
    FixedReplaySchedule,
    generate_cliff_trap_dataset,
    make_replay_schedule,
)
from src.fixed_replay_eval import evaluate_policy, verify_policy_loss


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = {
    "corridor_length": 4, "gamma": 0.95, "safe_reward": 0.2, "success_reward": 1.0,
    "catastrophe_mean": 10.0, "loss_distribution": "constant",
}
TRUE_PROBABILITIES = (0.005, 0.02)
HAZARD_VISITS = (200, 800)
OTHER_VISITS = 200
REPLICATES = 5
CONSTRUCTED_COUNTS = (0, 4, 8, 16)
UPDATES = 3000
MASTER_SEED = 20261212
VARIANTS = {
    "huber": {"loss_type": "huber", "huber_delta": 1.0},
    "mse": {"loss_type": "mse", "huber_delta": 1.0},
    "huber_wide": {"loss_type": "huber", "huber_delta": 20.0},
}
SOURCE_PATHS = (
    "scripts/run_cliff_trap_fixed_replay.py", "src/fixed_replay.py",
    "src/fixed_replay_eval.py", "src/agents/bootstrapped_dqn.py",
    "src/envs/tabular_mdps.py", "src/envs/reward_noise.py", "src/oracle.py",
)


def build_jobs() -> list[dict]:
    settings = list(product(TRUE_PROBABILITIES, HAZARD_VISITS, range(REPLICATES)))
    streams = np.random.SeedSequence(MASTER_SEED).spawn(len(settings) + 1)

    def seeds(stream: np.random.SeedSequence) -> dict:
        return dict(zip(("data_seed", "replay_seed", "model_seed"),
                        map(int, stream.generate_state(3))))

    jobs = [
        {
            "dataset_id": f"natural_p{p:g}_n{visits}_r{replicate}",
            "arm": "natural", "true_probability": p, "unique_hazard_visits": visits,
            "replicate": replicate, "constructed_catastrophes": None, **seeds(stream),
        }
        for (p, visits, replicate), stream in zip(settings, streams)
    ]
    diagnostic_seeds = seeds(streams[-1])
    jobs.extend({
        "dataset_id": f"constructed_n800_k{count}",
        "arm": "constructed", "true_probability": None, "unique_hazard_visits": 800,
        "replicate": None, "constructed_catastrophes": count, **diagnostic_seeds,
    } for count in CONSTRUCTED_COUNTS)
    return jobs


def train_variants(
    dataset: FixedReplayDataset,
    schedule: FixedReplaySchedule,
    base_config: BootstrappedDQNConfig,
    *,
    gamma: float,
    model_seed: int,
) -> dict:
    """Run one shared replay stream through the existing learner's update path."""
    n_states, n_actions = dataset.corridor_length + 1, dataset.coverage.shape[1]
    agents = {
        name: BootstrappedDQNAgent(
            n_states, n_actions, gamma, replace(base_config, **changes),
            seed=model_seed, device="cpu",
        )
        for name, changes in VARIANTS.items()
    }
    replay = MaskedReplayBuffer(dataset.size, base_config.n_heads, base_config.mask_prob)
    for stored, source in zip(
        (replay.s, replay.a, replay.r, replay.s_next, replay.terminated, replay.masks),
        (*dataset.transitions, schedule.masks),
    ):
        stored[:] = source

    tracked = dict.fromkeys(agents, 0)
    linear = dict.fromkeys(agents, 0)
    for indices in schedule.minibatch_indices:
        batch = replay.batch(indices, torch.device("cpu"))
        for name, agent in agents.items():
            update = agent.update_batch(batch, track_state_action=(dataset.corridor_length - 1, 1))
            if update.tracked_residuals is not None:
                tracked[name] += update.tracked_residuals
                linear[name] += update.linear_residuals

    return {
        name: (
            agent.predict_q_samples(np.arange(n_states)),
            {
                "huber_delta": agent.cfg.huber_delta if agent.cfg.loss_type == "huber" else None,
                "tracked_hazard_head_draws": tracked[name] if agent.cfg.loss_type == "huber" else None,
                "linear_hazard_head_draws": linear[name] if agent.cfg.loss_type == "huber" else None,
                "linear_residual_fraction": linear[name] / tracked[name] if tracked[name] else None,
            },
        )
        for name, agent in agents.items()
    }


def run_dataset(job: dict, config: BootstrappedDQNConfig) -> tuple:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    true_p = job["true_probability"]
    sampling_environment = ENVIRONMENT if true_p is None else {**ENVIRONMENT, "catastrophe_prob": true_p}
    dataset = generate_cliff_trap_dataset(
        sampling_environment, hazard_visits=job["unique_hazard_visits"], other_visits=OTHER_VISITS,
        data_seed=job["data_seed"], catastrophe_count=job["constructed_catastrophes"],
    )
    schedule = make_replay_schedule(
        dataset.size, replay_seed=job["replay_seed"], n_heads=config.n_heads,
        mask_prob=config.mask_prob, batch_size=config.batch_size, updates=UPDATES,
    )
    outcomes = train_variants(
        dataset, schedule, config, gamma=ENVIRONMENT["gamma"], model_seed=job["model_seed"],
    )
    draws = schedule.minibatch_indices
    hazard, catastrophe = dataset.hazard_mask, dataset.catastrophe_mask
    data_record = {
        **job, "dataset_sha256": dataset.sha256, "schedule_sha256": schedule.sha256,
        "coverage_by_state_action": dataset.coverage.tolist(), "unique_catastrophes": int(catastrophe.sum()),
        "replay_draws": int(draws.size), "hazard_replay_draws": int(hazard[draws].sum()),
        "catastrophe_replay_draws": int(catastrophe[draws].sum()),
        "hazard_rows_by_head": schedule.masks[hazard].sum(axis=0, dtype=int).tolist(),
        "catastrophe_rows_by_head": schedule.masks[catastrophe].sum(axis=0, dtype=int).tolist(),
    }
    games = {
        p: make_cliff_trap(**ENVIRONMENT, catastrophe_prob=p)
        for p in (TRUE_PROBABILITIES if true_p is None else (true_p,))
    }
    runs, evaluations, audits = [], [], []
    for name, (predictions, residuals) in outcomes.items():
        run = {"run_id": f"{job['dataset_id']}_{name}", **data_record, "loss": name, **residuals}
        for p, game in games.items():
            metrics, audit = evaluate_policy(predictions, game)
            evaluations.append({
                "run_id": run["run_id"], "arm": job["arm"], "evaluation_probability": p, **metrics,
            })
            audits.append((run["run_id"], p, audit))
        # Game-independent decision and votes apply to both evaluations of a constructed run.
        run.update(metrics)
        if true_p is None:
            for key in ("start_correct", "start_action_regret", "policy_value_loss", "greedy_start_value"):
                run[key] = None
        start_q = predictions[:, 0].mean(axis=0)
        hazard_q = predictions[:, dataset.corridor_length - 1].mean(axis=0)
        run.update(start_advance_q_gap=float(start_q[1] - start_q[0]),
                   final_advance_q_gap=float(hazard_q[1] - hazard_q[0]))
        runs.append(run)
    return data_record, runs, evaluations, audits


def paired_differences(runs: list[dict]) -> list[dict]:
    mse = {row["dataset_id"]: row for row in runs if row["loss"] == "mse"}
    differences = []
    for row in runs:
        if row["arm"] != "natural" or row["loss"] == "mse":
            continue
        reference = mse[row["dataset_id"]]
        pair = {key: row[key] for key in (
            "dataset_id", "true_probability", "unique_hazard_visits", "unique_catastrophes", "replicate",
        )}
        pair.update(variant=row["loss"], variant_run_id=row["run_id"], mse_run_id=reference["run_id"],
                    variant_start_action=row["start_action"], mse_start_action=reference["start_action"],
                    action_changed=row["start_action"] != reference["start_action"])
        for key in ("start_confidence", "start_correct", "start_action_regret", "policy_value_loss",
                    "start_advance_q_gap", "final_advance_q_gap"):
            pair[f"{key}_difference"] = float(row[key]) - float(reference[key])
        differences.append(pair)
    return differences


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/fixed_replay/cliff_trap_v1")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)

    config = BootstrappedDQNConfig()
    jobs = build_jobs()
    source_hash = hashlib.sha256()
    for name in SOURCE_PATHS:
        source_hash.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = {
        "schema_version": 1, "status": "running", "git_head_at_start": git.stdout.strip() or None,
        "source_sha256": source_hash.hexdigest(), "source_paths": SOURCE_PATHS,
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "device": "cpu", "torch_threads_per_worker": 1, "deterministic_algorithms": True,
        "workers": args.workers, "environment": ENVIRONMENT, "true_probabilities": TRUE_PROBABILITIES,
        "hazard_visits": HAZARD_VISITS, "other_visits_per_pair": OTHER_VISITS,
        "natural_replicates": REPLICATES, "constructed_catastrophe_counts": CONSTRUCTED_COUNTS,
        "planned_updates_per_learner": UPDATES, "master_seed": MASTER_SEED, "optimizer": "Adam",
        "variants": {name: asdict(replace(config, **changes)) for name, changes in VARIANTS.items()},
        "replay": "Uniform minibatch indices with replacement and fixed Bernoulli masks per row/head",
        "jobs": jobs, "completed_datasets": [],
    }
    manifest_path = args.output / "manifest.json"
    write_json(manifest_path, manifest)
    runs, evaluations, audits = [], [], []

    def save_result(result: tuple) -> None:
        data_record, dataset_runs, dataset_evaluations, dataset_audits = result
        runs.extend(dataset_runs)
        evaluations.extend(dataset_evaluations)
        audits.extend(dataset_audits)
        manifest["completed_datasets"].append(data_record)
        write_json(manifest_path, manifest)
        print(f"[{len(manifest['completed_datasets'])}/{len(jobs)}] {data_record['dataset_id']}", flush=True)

    try:
        if args.workers == 1:
            for job in jobs:
                save_result(run_dataset(job, config))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
                for result in pool.map(run_dataset, jobs, [config] * len(jobs)):
                    save_result(result)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        write_json(manifest_path, manifest)
        raise

    # Check the largest realized natural-arm loss so the cross-check covers a consequential policy.
    scored = [row for row in evaluations if row["arm"] == "natural"]
    checked = max(scored, key=lambda row: row["policy_value_loss"])
    _, p, selected = next(entry for entry in audits if entry[:2] == (
        checked["run_id"], checked["evaluation_probability"],
    ))
    independently_solved = verify_policy_loss(
        make_cliff_trap(**ENVIRONMENT, catastrophe_prob=p),
        selected["chosen_actions"], checked["policy_value_loss"],
    )
    manifest["independent_policy_loss_check"] = {
        "run_id": checked["run_id"], "evaluation_probability": p,
        "reported_loss": checked["policy_value_loss"], "linear_solve_loss": independently_solved,
    }
    write_csv(args.output / "runs.csv", runs)
    write_csv(args.output / "evaluations.csv", evaluations)
    write_csv(args.output / "paired_differences.csv", paired_differences(runs))
    np.savez_compressed(
        args.output / "predictions.npz",
        run_id=np.asarray([entry[0] for entry in audits]),
        evaluation_probability=np.asarray([entry[1] for entry in audits]),
        **{key: np.stack([entry[2][key] for entry in audits]) for key in audits[0][2]},
    )
    manifest.update(status="complete", completed_runs=[row["run_id"] for row in runs])
    write_json(manifest_path, manifest)
    print(f"Saved {len(runs)} training runs and {len(evaluations)} evaluations to {args.output}")


if __name__ == "__main__":
    main()
