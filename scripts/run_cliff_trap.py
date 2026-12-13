"""Stage 2 Cliff-Trap experiments; run from the root with python -m.

The .yaml config uses the JSON subset of YAML, parsed without extra dependencies.
Each completed run is flushed to metrics.csv; checkpoint audit arrays are saved
even if a later run fails. Output directories must be new to avoid overwrites.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from src.agents.bootstrapped_dqn import BootstrappedDQNConfig
from src.envs.tabular_mdps import make_cliff_trap
from src.oracle import extract_action_confidence, solve_mdp_value_iteration
from src.train_loop import run_experiment


ROOT = Path(__file__).resolve().parents[1]


def build_jobs(config: dict) -> list[dict]:
    grid = config["grid"]
    jobs = []
    for p, distribution, loss, mode, seed in itertools.product(
        grid["catastrophe_probs"], grid["loss_distributions"],
        grid["loss_types"], grid["modes"], grid["seeds"],
    ):
        env = {**config["environment"], "catastrophe_prob": p,
               "loss_distribution": distribution}
        make_cliff_trap(**env)  # Validate the entire grid before creating output.
        if loss not in {"huber", "mse"} or mode not in {"passive", "thompson", "ucb"}:
            raise ValueError("invalid loss or exploration mode")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seeds must be nonnegative integers")
        # Distinct environment stream; same env seed pairs conditions by replicate.
        env_seed = int(np.random.SeedSequence([seed, 20261209]).generate_state(1)[0])
        jobs.append({
            "run_id": f"p{p:g}_{distribution}_{loss}_{mode}_seed{seed}",
            "environment": env, "agent": asdict(BootstrappedDQNConfig(
                **{**config["agent"], "loss_type": loss})),
            "training": config["training"], "mode": mode,
            "seed": seed, "environment_seed": env_seed,
        })
    if not jobs or len({j["run_id"] for j in jobs}) != len(jobs):
        raise ValueError("grid must be nonempty and contain unique jobs")
    training = config["training"]
    for key in ("n_episodes", "max_steps", "update_every"):
        if not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    checkpoints = training["eval_checkpoints"]
    if (not checkpoints or len(set(checkpoints)) != len(checkpoints)
            or any(not isinstance(c, int) or not 1 <= c <= training["n_episodes"] for c in checkpoints)
            or training["n_episodes"] not in checkpoints):
        raise ValueError("checkpoints must be unique, in budget, and include the final episode")
    for key in ("eps_start", "eps_end"):
        if not 0 <= training[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    return jobs


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["run_id"], r["episode"], r["weighting"])))
    temporary.replace(path)


def run_job(job: dict, out_dir: str) -> list[dict]:
    import torch
    save_inference = job.get("save_inference", False)
    run_started = time.perf_counter() if save_inference else None
    torch.set_num_threads(1)
    mdp = make_cliff_trap(**job["environment"])
    oracle = solve_mdp_value_iteration(mdp.P, mdp.R_mean, mdp.gamma, mdp.terminal_mask)
    history = []
    summaries = {}
    out = Path(out_dir) / (job["run_id"] + ".npz")

    def checkpoint(data):
        chosen, confidence, margin = extract_action_confidence(data["q_samples"])
        policy_P = mdp.P[np.arange(len(chosen)), chosen].copy()
        policy_P[mdp.terminal_mask] = 0.0
        policy_R = mdp.R_mean[np.arange(len(chosen)), chosen].copy()
        policy_R[mdp.terminal_mask] = 0.0
        value = np.linalg.solve(np.eye(len(chosen)) - mdp.gamma * policy_P, policy_R)
        gap = np.maximum(0, oracle.v_star - oracle.q_star[np.arange(len(chosen)), chosen])
        data = {**data, "chosen_actions": chosen, "confidences": confidence,
                "margin_z": margin, "action_regrets": gap,
                "correct": oracle.opt_action_mask[np.arange(len(chosen)), chosen],
                "v_greedy": value}
        history.append(data)
        arrays = {key: np.stack([h[key] for h in history]) for key in data}
        arrays.update(P=mdp.P, R_mean=mdp.R_mean, init_dist=mdp.init_dist,
                      terminal_mask=mdp.terminal_mask, q_star=oracle.q_star,
                      v_star=oracle.v_star, opt_action_mask=oracle.opt_action_mask)
        # NPZ contains predictions/audit evidence, not resumable model checkpoints.
        temporary = out.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(f, **arrays)
        temporary.replace(out)
        summaries[data["episode"]] = {
            "catastrophes_seen": int(data["catastrophe_counts"].sum()),
            "hazard_exposures": int(data["hazard_exposures"].sum()),
            "first_catastrophe_step": int(data["first_catastrophe_step"]),
            "start_action": int(chosen[0]), "start_confidence": float(confidence[0]),
            "start_correct": bool(data["correct"][0]),
            "start_action_regret": float(gap[0]),
            "policy_value_loss": max(0.0, float(mdp.init_dist @ (oracle.v_star - value))),
        }

    def save_final_model(agent, training_wall_seconds):
        run_wall_seconds = time.perf_counter() - run_started
        weights = out.with_suffix(".pt")
        temporary = weights.with_suffix(".pt.tmp")
        state_dict = {key: tensor.detach().cpu() for key, tensor in agent.online.state_dict().items()}
        with temporary.open("wb") as f:
            torch.save(state_dict, f)
        temporary.replace(weights)
        _write_json(out.with_suffix(".model.json"), {
            "schema_version": 1,
            "run_id": job["run_id"],
            "weights_file": weights.name,
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "format": "PyTorch online-network state_dict with trainable and frozen prior tensors",
            "model_class": "src.agents.bootstrapped_dqn.BootstrappedQNet",
            "architecture": {
                "n_heads": agent.cfg.n_heads,
                "n_states": agent.n_states,
                "n_actions": agent.n_actions,
                "hidden_dim": agent.cfg.hidden_dim,
                "prior_scale": agent.cfg.prior_scale,
            },
            "agent": asdict(agent.cfg),
            "environment": job["environment"],
            "training": job["training"],
            "training_device": str(agent.device),
            "mode": job["mode"],
            "seed": job["seed"],
            "environment_seed": job["environment_seed"],
            "timing": {
                "online_training_wall_seconds": training_wall_seconds,
                "run_wall_seconds_before_model_export": run_wall_seconds,
                "clock": "time.perf_counter elapsed seconds",
                "online_training_scope": (
                    "Episode rollouts, replay bookkeeping, and optimizer updates after initialization. "
                    "Checkpoint evaluation and file I/O are excluded."
                ),
                "run_scope": "Worker setup, online training, checkpoint evaluation, and NPZ writes.",
            },
        })

    rows = run_experiment(
        mdp, mode=job["mode"], seed=job["seed"], environment_seed=job["environment_seed"],
        agent_cfg=BootstrappedDQNConfig(**job["agent"]), oracle=oracle,
        checkpoint_callback=checkpoint, final_model_callback=save_final_model if save_inference else None,
        **job["training"],
    )
    for row in rows:
        row.update(run_id=job["run_id"], environment_seed=job["environment_seed"],
                   catastrophe_prob=mdp.catastrophe_prob,
                   loss_distribution=mdp.catastrophe_loss.distribution,
                   catastrophe_mean=mdp.catastrophe_loss.mean,
                   pareto_alpha=mdp.catastrophe_loss.alpha,
                   **summaries[row["episode"]])
        if row["weighting"] == "occupancy_pi":
            row["weighting"] = "occupancy_greedy_active"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cliff_trap.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cliff_trap")
    parser.add_argument("--workers", type=int, default=2)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--smoke", action="store_true", help="1 seed, 4 episodes, all 16 conditions")
    budget.add_argument("--pilot", action="store_true", help="3 seeds, 200 episodes, all 16 conditions")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    config = json.loads(args.config.read_text())
    if args.smoke or args.pilot:
        config["grid"]["seeds"] = [0] if args.smoke else [0, 1, 2]
        config["training"]["n_episodes"] = 4 if args.smoke else 200
        config["training"]["eval_checkpoints"] = [4] if args.smoke else [50, 100, 200]
    jobs = build_jobs(config)
    print(f"Cliff-Trap: {len(jobs)} runs, {config['training']['n_episodes']} episodes", flush=True)
    if args.dry_run:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = ["src/envs/tabular_mdps.py", "src/envs/reward_noise.py",
                    "src/agents/bootstrapped_dqn.py", "src/oracle.py",
                    "src/train_loop.py", "scripts/run_cliff_trap.py"]
    source_hash = hashlib.sha256()
    for name in source_paths:
        source_hash.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    import torch
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=False).stdout.strip()
    manifest = {
        "schema_version": 1, "status": "running",
        "budget": "smoke" if args.smoke else "pilot" if args.pilot else "full",
        "git_head_at_start": revision, "source_sha256": source_hash.hexdigest(),
        "source_paths": source_paths, "python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__,
        "config": config, "jobs": jobs, "completed_runs": [],
        "occupancy_definition": "discounted greedy occupancy conditioned on active states",
        "objective": "risk-neutral discounted return until catastrophe; time limit is truncation",
    }
    manifest_path = args.output / "manifest.json"
    _write_json(manifest_path, manifest)
    rows = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, job, str(args.output)): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                manifest.update(status="failed", failed_run=job["run_id"], error=str(exc))
                _write_json(manifest_path, manifest)
                raise
            manifest["completed_runs"].append(job["run_id"])
            _write_csv(args.output / "metrics.csv", rows)
            _write_json(manifest_path, manifest)
            print(f"[{len(manifest['completed_runs'])}/{len(jobs)}] {job['run_id']}", flush=True)
    manifest.update(status="complete", elapsed_seconds=time.perf_counter() - start)
    _write_json(manifest_path, manifest)
    print(f"Saved {len(rows)} metric rows and {len(jobs)} audit archives to {args.output}")


if __name__ == "__main__":
    main()
