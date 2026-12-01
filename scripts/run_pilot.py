# scripts/run_pilot.py
from __future__ import annotations

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _run_single_job(job: Dict[str, Any]) -> Tuple[str, float, List[Dict[str, object]]]:
    """Выполняет один прогон в отдельном процессе на 1 потоке CPU."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import torch
    torch.set_num_threads(1)

    from src.envs.tabular_mdps import make_garnet_mdp, make_riverswim
    from src.train_loop import run_experiment

    t0 = time.perf_counter()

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
        label = f"Garnet g={job['gamma']:.2f} {job['noise_type']:8s} seed={job['seed']}"
    elif job["kind"] == "riverswim":
        mdp = make_riverswim(n_states=6, gamma=0.95)
        label = f"RiverSwim mode={job['mode']:8s} seed={job['seed']}"
    else:
        raise ValueError(f"Unknown job kind: {job['kind']}")

    rows = run_experiment(
        mdp,
        mode=job["mode"],
        n_episodes=job["n_episodes"],
        max_steps=job["max_steps"],
        eval_checkpoints=job["checkpoints"],
        update_every=job["update_every"],
        seed=job["seed"],
        device="cpu",
    )
    elapsed = time.perf_counter() - t0
    return label, elapsed, rows


def build_jobs() -> List[Dict[str, Any]]:
    seeds = [0, 1, 2]
    checkpoints = (50, 200, 1000)
    common = {
        "n_episodes": 1000,
        "max_steps": 30,
        "checkpoints": checkpoints,
        "update_every": 4,
    }

    jobs: List[Dict[str, Any]] = []

    # 1) Garnet: 12 прогонов (горизонт gamma x тип шума x 3 сида)
    for gamma in (0.0, 0.95):
        for noise_type in ("gaussian", "outlier"):
            for seed in seeds:
                jobs.append(
                    {
                        **common,
                        "kind": "garnet",
                        "gamma": gamma,
                        "noise_type": noise_type,
                        "mode": "passive",
                        "seed": seed,
                    }
                )

    # 2) RiverSwim: 6 прогонов (passive vs thompson x 3 сида)
    for mode in ("passive", "thompson"):
        for seed in seeds:
            jobs.append(
                {
                    **common,
                    "kind": "riverswim",
                    "gamma": 0.95,
                    "noise_type": "none",
                    "mode": mode,
                    "seed": seed,
                }
            )

    return jobs


def main() -> None:
    out_path = Path("results/pilot.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs()
    n_workers = min(len(jobs), os.cpu_count() or 2)
    print(f"Старт пилота: {len(jobs)} прогонов на {n_workers} воркерах CPU...", flush=True)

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
                f"[{done_count:2d}/{len(jobs)}] {label} | {elapsed:5.1f}с (всего: {wall:5.1f}с)",
                flush=True,
            )

    # Сортируем строки для стабильного CSV вне зависимости от порядка завершения процессов
    all_rows.sort(
        key=lambda r: (
            str(r["env"]),
            float(r["gamma"]),
            str(r["noise_type"]),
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

    total_wall = time.perf_counter() - t_total
    print(f"\nГотово за {total_wall:.1f}с. Сохранено {len(all_rows)} строк в {out_path}")

    # Краткая сводка по последнему чекпоинту (episode=1000, weighting="uniform")
    print("\n=== Сводка (episode=1000, uniform) ===")
    summary_keys = sorted(
        {(r["env"], r["gamma"], r["noise_type"], r["mode"]) for r in all_rows}
    )
    for key in summary_keys:
        subset = [
            r
            for r in all_rows
            if (r["env"], r["gamma"], r["noise_type"], r["mode"]) == key
            and r["episode"] == 1000
            and r["weighting"] == "uniform"
        ]
        acc = np.nanmean([r["action_accuracy"] for r in subset])
        oer = np.nanmean([r["oer@0.9"] for r in subset])
        hcr = np.nanmean([r["hc_regret@0.9"] for r in subset])
        ece = np.nanmean([r["action_ece"] for r in subset])
        print(
            f"{key[0]:22s} | g={key[1]:.2f} | {key[2]:8s} | {key[3]:8s} "
            f"-> acc={acc:.3f}, ECE={ece:.3f}, OER@0.9={oer:.3f}, HC-Regret={hcr:.4f}"
        )


if __name__ == "__main__":
    main()