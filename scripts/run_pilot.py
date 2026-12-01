# scripts/run_pilot.py
from pathlib import Path
import csv
import numpy as np

from src.envs.tabular_mdps import make_garnet_mdp, make_riverswim
from src.train_loop import run_experiment


def main() -> None:
    out_path = Path("results/pilot.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    seeds = [0, 1, 2]
    checkpoints = (50, 200, 1000)

    # 1) Garnet: проверка влияния горизонта (gamma) и тяжелых хвостов шума
    for gamma in (0.0, 0.95):
        for noise_type in ("gaussian", "outlier"):
            for seed in seeds:
                mdp = make_garnet_mdp(
                    n_states=50,
                    n_actions=4,
                    branching=3,
                    gamma=gamma,
                    seed=seed,
                    noise_type=noise_type,
                    noise_scale=0.5,
                )
                rows = run_experiment(
                    mdp,
                    mode="passive",
                    n_episodes=1000,
                    max_steps=30,
                    eval_checkpoints=checkpoints,
                    seed=seed,
                )
                all_rows.extend(rows)

    # 2) RiverSwim: проверка, помогает ли уверенность в исследовании (passive vs thompson)
    for mode in ("passive", "thompson"):
        for seed in seeds:
            mdp = make_riverswim(n_states=6, gamma=0.95)
            rows = run_experiment(
                mdp,
                mode=mode,
                n_episodes=1000,
                max_steps=30,
                eval_checkpoints=checkpoints,
                seed=seed,
            )
            all_rows.extend(rows)

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Сохранено {len(all_rows)} строк в {out_path}")

    # Краткая сводка по последнему чекпоинту (episode=1000, weighting="uniform")
    print("\n=== Сводка (episode=1000, uniform) ===")
    summary_keys = sorted(
        {(r["env"], r["gamma"], r["noise_type"], r["mode"]) for r in all_rows}
    )
    for key in summary_keys:
        subset = [
            r for r in all_rows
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