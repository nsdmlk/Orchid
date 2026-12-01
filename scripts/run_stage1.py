# scripts/run_stage1.py
from __future__ import annotations

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _run_single_job(job: Dict[str, Any]) -> Tuple[str, float, List[Dict[str, object]]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import torch
    torch.set_num_threads(1)

    from src.agents.bootstrapped_dqn import BootstrappedDQNConfig
    from src.envs.tabular_mdps import make_garnet_mdp, make_riverswim
    from src.train_loop import run_experiment

    t0 = time.perf_counter()
    cfg = BootstrappedDQNConfig(loss_type=job["loss_type"])

    if job["kind"] == "garnet":
        mdp = make_garnet_mdp(
            n_states=50,
            n_actions=4,
            branching=3,
            gamma=job["gamma"],
            seed=job["seed"],
            noise_type=job["noise_type"],
            noise_scale=0.5,
        )
        label = (
            f"Garnet g={job['gamma']:.2f} {job['noise_type']:8s} "
            f"{job['loss_type']:5s} seed={job['seed']}"
        )
    elif job["kind"] == "riverswim":
        mdp = make_riverswim(n_states=12, gamma=0.95)
        label = f"RiverSwim12 {job['mode']:8s} seed={job['seed']}"
    else:
        raise ValueError(f"Unknown job kind: {job['kind']}")

    rows = run_experiment(
        mdp,
        mode=job["mode"],
        n_episodes=job["n_episodes"],
        max_steps=job["max_steps"],
        eval_checkpoints=job["checkpoints"],
        update_every=job["update_every"],
        eps_start=job["eps_start"],
        eps_end=0.05,
        agent_cfg=cfg,
        seed=job["seed"],
        device="cpu",
    )
    elapsed = time.perf_counter() - t0
    return label, elapsed, rows


def build_jobs() -> List[Dict[str, Any]]:
    seeds = list(range(10))
    checkpoints = (50, 100, 200, 400, 600, 1000)

    jobs: List[Dict[str, Any]] = []

    # 1) Garnet: 2 gamma x 2 noise x 2 loss_type x 10 seeds = 80 прогонов
    for gamma in (0.0, 0.95):
        for noise_type in ("gaussian", "outlier"):
            for loss_type in ("huber", "mse"):
                for seed in seeds:
                    jobs.append(
                        {
                            "kind": "garnet",
                            "gamma": gamma,
                            "noise_type": noise_type,
                            "loss_type": loss_type,
                            "mode": "passive",
                            "n_episodes": 1000,
                            "max_steps": 30,
                            "eps_start": 0.5,
                            "checkpoints": checkpoints,
                            "update_every": 4,
                            "seed": seed,
                        }
                    )

    # 2) RiverSwim(N=12): 2 modes x 10 seeds = 20 прогонов
    for mode in ("passive", "thompson"):
        for seed in seeds:
            jobs.append(
                {
                    "kind": "riverswim",
                    "gamma": 0.95,
                    "noise_type": "none",
                    "loss_type": "huber",
                    "mode": mode,
                    "n_episodes": 1000,
                    "max_steps": 50,
                    "eps_start": 0.2,
                    "checkpoints": checkpoints,
                    "update_every": 4,
                    "seed": seed,
                }
            )

    return jobs


def main() -> None:
    out_path = Path("results/stage1.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs()
    n_workers = min(len(jobs), os.cpu_count() or 2)
    print(f"Старт Stage 1: {len(jobs)} прогонов на {n_workers} воркерах CPU...", flush=True)

    t_total = time.perf_counter()
    all_rows: List[Dict[str, object]] = []
    done_count = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_run_single_job, job) for job in jobs]
        for fut in as_completed(futures):
            label, elapsed, rows = fut.result()
            all_rows.extend(rows)
            done_count += 1
            wall = time.perf_counter() - t_total
            print(
                f"[{done_count:3d}/{len(jobs)}] {label} | {elapsed:5.1f}с (всего: {wall:6.1f}с)",
                flush=True,
            )

    all_rows.sort(
        key=lambda r: (
            str(r["env"]),
            float(r["gamma"]),
            str(r["noise_type"]),
            str(r["loss_type"]),
            str(r["mode"]),
            int(r["seed"]),
            int(r["episode"]),
            str(r["weighting"]),
        )
    )

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nГотово за {time.perf_counter() - t_total:.1f}с. Сохранено {len(all_rows)} строк в {out_path}")

    print("\n=== Сводка Stage 1 (episode=1000, uniform, 10 seeds) ===")
    summary_keys = sorted(
        {(r["env"], r["gamma"], r["noise_type"], r["loss_type"], r["mode"]) for r in all_rows}
    )
    for key in summary_keys:
        subset = [
            r
            for r in all_rows
            if (r["env"], r["gamma"], r["noise_type"], r["loss_type"], r["mode"]) == key
            and r["episode"] == 1000
            and r["weighting"] == "uniform"
        ]
        acc = np.nanmean([r["action_accuracy"] for r in subset])
        ece = np.nanmean([r["action_ece"] for r in subset])
        oer = np.nanmean([r["oer@0.9"] for r in subset])
        nhcr = np.nanmean([r["norm_hc_regret@0.9"] for r in subset])
        print(
            f"{key[0]:22s} | g={key[1]:.2f} | {key[2]:8s} | {key[3]:5s} | {key[4]:8s} "
            f"-> acc={acc:.3f}, ECE={ece:.3f}, OER@0.9={oer:.3f}, NormHC-Reg={nhcr:.5f}"
        )


if __name__ == "__main__":
    main()