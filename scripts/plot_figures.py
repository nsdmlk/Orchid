# scripts/plot_figures.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _plot_curve(ax, df, x_col, y_col, label, color, linestyle="-", marker="o"):
    grouped = df.groupby(x_col)[y_col]
    xs = np.array(sorted(grouped.groups.keys()))
    means = np.array([np.nanmean(grouped.get_group(x).values) for x in xs])
    stds = np.array([np.nanstd(grouped.get_group(x).values) for x in xs])

    ax.plot(xs, means, label=label, color=color, linestyle=linestyle, marker=marker, linewidth=2)
    valid = ~np.isnan(means) & ~np.isnan(stds)
    if np.any(valid):
        ax.fill_between(
            xs[valid],
            np.maximum(0.0, means[valid] - stds[valid]),
            means[valid] + stds[valid],
            color=color,
            alpha=0.15,
        )


def plot_garnet(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[df["env"].str.startswith("Garnet") & (df["weighting"] == "uniform")]
    if sub.empty:
        return

    metrics = [
        ("action_accuracy", "Action Accuracy"),
        ("action_ece", "Action-ECE"),
        ("oer@0.9", "Overconfident Error Rate (OER@0.9)"),
        ("hc_regret@0.9", "High-Confidence Regret (@0.9)"),
    ]

    styles = {
        (0.0, "gaussian"):  ("γ=0.0, Gaussian", "#1f77b4", "--", "o"),
        (0.0, "outlier"):   ("γ=0.0, Outlier",  "#ff7f0e", "--", "s"),
        (0.95, "gaussian"): ("γ=0.95, Gaussian", "#2ca02c", "-",  "^"),
        (0.95, "outlier"):  ("γ=0.95, Outlier",  "#d62728", "-",  "D"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (col, title) in zip(axes.flat, metrics):
        for (gamma, ntype), (label, color, ls, mk) in styles.items():
            part = sub[(sub["gamma"] == gamma) & (sub["noise_type"] == ntype)]
            if not part.empty:
                _plot_curve(ax, part, "episode", col, label, color, ls, mk)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.grid(True, alpha=0.3)

    axes[0, 0].legend(frameon=True, fontsize=9)
    fig.suptitle("Garnet MDP: Влияние горизонта (γ) и тяжёлых хвостов шума", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "garnet_horizon_noise.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Сохранено: {out_path}")


def plot_riverswim(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[df["env"].str.startswith("RiverSwim")]
    if sub.empty:
        return

    metrics = [
        ("action_accuracy", "Action Accuracy"),
        ("action_ece", "Action-ECE"),
        ("oer@0.9", "OER@0.9"),
    ]

    styles = {
        ("passive", "uniform"):       ("Passive (uniform)",      "#1f77b4", "-",  "o"),
        ("thompson", "uniform"):      ("Thompson (uniform)",     "#d62728", "-",  "s"),
        ("passive", "occupancy_pi"):  ("Passive (occupancy π)",  "#1f77b4", "--", "^"),
        ("thompson", "occupancy_pi"): ("Thompson (occupancy π)", "#d62728", "--", "D"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
    for ax, (col, title) in zip(axes, metrics):
        for (mode, w), (label, color, ls, mk) in styles.items():
            part = sub[(sub["mode"] == mode) & (sub["weighting"] == w)]
            if not part.empty:
                _plot_curve(ax, part, "episode", col, label, color, ls, mk)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.grid(True, alpha=0.3)

    axes[0].legend(frameon=True, fontsize=8.5)
    fig.suptitle("RiverSwim: Passive (ε-greedy) vs Thompson Sampling", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "riverswim_exploration.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Сохранено: {out_path}")


def main() -> None:
    csv_path = Path("results/pilot.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Файл {csv_path} не найден. Сначала запусти scripts/run_pilot.py")

    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    plot_garnet(df, out_dir)
    plot_riverswim(df, out_dir)


if __name__ == "__main__":
    main()