"""Plot the endpoint and linked training-window summaries from exportable data."""

from __future__ import annotations

from collections import defaultdict

import matplotlib
import numpy as np

from src.cliff_trap_boundary_b_analysis import write_rows
from src.cliff_trap_boundary_d_figures import BLUE, GRID, INK, RUST, _save, _style

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


LINE = {
    "online": ("Online", "#174b6c", "-"),
    "target": ("Target policy (hypothetical)", "#a53835", "-"),
    "ema": ("Average of online outputs", "#3a7556", "--"),
    "lag": ("Online outputs 19 steps earlier", "#684e84", ":"),
}


def _headline(figure, text, subtitle):
    figure.suptitle(f"{text}\n{subtitle}", x=.025, ha="left", fontsize=15, fontweight="semibold")


def _axis(axis, title, ylabel):
    axis.set_title(title, loc="left", fontweight="semibold")
    axis.set_ylabel(ylabel)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID)


def _rate(axis):
    axis.set_ylim(-.035, 1.12)
    axis.set_yticks(np.linspace(0, 1, 5))
    axis.yaxis.set_major_formatter(PercentFormatter(1))


def _draw_endpoints(output, cells, direct):
    final = max(r["updates"] for r in cells)
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 4.35), layout="constrained")
    high = sum(r["p"] == .02 and r["updates"] == final and r["arm"] == "A"
               and r["variant"] == "huber1" and r["readout"] == "online" for r in cells)
    if high != 1:
        raise ValueError("expected exactly one high-risk primary endpoint cell")
    for axis, hazard, title in zip(axes[:2], (.02, .005), ("A   High-risk controls", "B   Low-risk controls"), strict=True):
        styles = [("huber1", "online"), ("huber1", "target"), ("huber20", "online"), ("huber20", "target")]
        selected = {(r["variant"], r["readout"]): r for r in cells
                    if r["p"] == hazard and r["updates"] == final and r["arm"] == "A"}
        wrong_counts = [selected[key]["unanimous_wrong_covered"] for key in styles]
        correct_counts = [selected[key]["unanimous_correct_covered"] for key in styles]
        blocks = np.array([selected[key]["blocks"] for key in styles])
        wrong, correct = np.array(wrong_counts) / blocks, np.array(correct_counts) / blocks
        positions = (0, .78, 1.95, 2.73)
        axis.bar(positions, wrong, color=RUST, width=.65, label="Wrong unanimous")
        axis.bar(positions, correct, bottom=wrong, color=BLUE, width=.65, label="Correct unanimous")
        for x, count, n in zip(positions, np.array(wrong_counts) + correct_counts, blocks, strict=True):
            axis.text(x, count / n + .025, f"{count}/{n}", va="bottom", ha="center", fontsize=8.8)
        axis.set_xticks(positions, ["Huber 1\nOnline", "Huber 1\nTarget",
                                    "Huber 20\nOnline", "Huber 20\nTarget"])
        _axis(axis, title, "Fraction of all independent blocks")
        _rate(axis)
    ax = axes[2]
    paired = [row for row in direct if (row["kind"], row["updates"], row["readout"]) ==
              ("endpoint", final, "online") and row["direct_supported"]]
    x = (0, 1, 2, 3)
    for row in paired:
        ax.plot(x[:2], [row["standard_head_gap_mae"], row["direct_head_gap_mae"]], color=BLUE, alpha=.26, lw=.85)
        ax.plot(x[2:], [row["standard_mean_active_q_mae"], row["direct_mean_active_q_mae"]],
                color=RUST, alpha=.26, lw=.85)
    if paired:
        for i, field in enumerate(("standard_head_gap_mae", "direct_head_gap_mae",
                                    "standard_mean_active_q_mae", "direct_mean_active_q_mae")):
            ax.scatter(i, np.mean([r[field] for r in paired]), s=38, color=INK, zorder=3)
    ax.set_xticks(x, ["Start gap\nA", "Start gap\nD", "Active Q\nA", "Active Q\nD"])
    _axis(ax, f"C   Huber 1 fit error ({len(paired)} pairs)", "Mean absolute error per block")
    ax.set_xlabel("A = Double DQN   ·   D = Direct labels", fontsize=9)
    ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2)
    _headline(figure, "Agreement and value fit at the endpoint",
              f"Same fixed datasets within each low-risk or high-risk contrast · {final:,} completed updates")
    _save(figure, output, "figure_endpoints")


def _window_data(traces, first: int, final: int) -> list[dict]:
    groups = defaultdict(list)
    for (_, readout), (meta, stats) in traces.items():
        if meta["p"] == .02:
            groups[meta["arm"], meta["variant"], readout].append(stats)
    rows = []
    for (arm, variant, readout), linked in groups.items():
        quantities = ("wrong", "wrong_unanimous", "correct_unanimous", "support_votes", "head_gap_mae")
        numeric = {key: np.stack([one[key] for one in linked]) for key in quantities}
        denominators = np.isfinite(numeric["head_gap_mae"]).sum(axis=0)
        averages = {key: values.mean(axis=0, dtype=np.float64) for key, values in numeric.items()
                    if key != "head_gap_mae"}
        averages["head_gap_mae"] = np.divide(
            np.nansum(numeric["head_gap_mae"], axis=0), denominators,
            out=np.full(len(denominators), np.nan), where=denominators > 0,
        )
        for i, step in enumerate(range(first, final + 1)):
            rows.append({"arm": arm, "variant": variant, "readout": readout, "updates": step, "blocks": len(linked),
                         "head_gap_error_blocks": int(denominators[i]),
                         **{key: float(array[i]) if np.isfinite(array[i]) else None
                            for key, array in averages.items()}})
    return rows


def _draw_window(output, rows):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    panels = (
        (axes[0, 0], "huber1", "wrong_unanimous", "A   Huber 1 wrong unanimity", "Fraction of blocks"),
        (axes[0, 1], "huber20", "correct_unanimous", "B   Huber 20 correct unanimity", "Fraction of blocks"),
        (axes[1, 0], "huber1", "wrong", "C   Huber 1 wrong start actions", "Fraction of blocks"),
        (axes[1, 1], "huber1", "head_gap_mae", "D   Huber 1 per-head start-gap error", "Mean absolute error"),
    )
    for axis, variant, metric, title, ylabel in panels:
        selected = [r for r in rows if r["arm"] == "A" and r["variant"] == variant]
        for readout, (label, color, linestyle) in LINE.items():
            series = [r for r in selected if r["readout"] == readout]
            axis.plot([r["updates"] for r in series], [r[metric] for r in series],
                      color=color, linestyle=linestyle, alpha=.9, lw=1.1, label=label)
        _axis(axis, title, ylabel)
        axis.set_xlabel("Completed optimizer steps")
        if metric != "head_gap_mae":
            _rate(axis)
        axis.set_ylim(bottom=0)
        first, last = selected[0]["updates"], selected[-1]["updates"]
        if last - first > 100:
            axis.set_xticks([first, *range(((first + 99) // 100) * 100, last, 100), last])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=8.4)
    n = next(r["blocks"] for r in rows if r["arm"] == "A" and r["variant"] == "huber1")
    _headline(figure, "Agreement throughout the final training window",
              f"True hazard .020 · {n} fixed-replay blocks per line · repeated readouts after each step")
    _save(figure, output, "figure_training_window")


def render(output, traces, cells, direct):
    _style()
    final = max(r["updates"] for r in cells)
    length = len(next(iter(traces.values()))[1]["action"])
    rows = _window_data(traces, final - length + 1, final)
    write_rows(output / "figure_window.csv", rows)
    write_rows(output / "panel_sources.csv", [
        {"figure": "figure_endpoints", "panel": "A", "table": "endpoint_cells.csv",
         "selection": f"A, .020, {final}, Huber 1 and 20; counts and rates of wrong/correct unanimity"},
        {"figure": "figure_endpoints", "panel": "B", "table": "endpoint_cells.csv",
         "selection": f"A, .005, {final}, Huber 1 and 20; counts and rates of wrong/correct unanimity"},
        {"figure": "figure_endpoints", "panel": "C", "table": "direct_pairs.csv",
         "selection": f"Supported, endpoint, online, {final}; paired head-gap and all-active absolute Q errors"},
        {"figure": "figure_training_window", "panel": "A", "table": "figure_window.csv",
         "selection": "A, Huber 1; wrong_unanimous"},
        {"figure": "figure_training_window", "panel": "B", "table": "figure_window.csv",
         "selection": "A, Huber 20; correct_unanimous"},
        {"figure": "figure_training_window", "panel": "C", "table": "figure_window.csv",
         "selection": "A, Huber 1; wrong"},
        {"figure": "figure_training_window", "panel": "D", "table": "figure_window.csv",
         "selection": "A, Huber 1; head_gap_mae"},
    ])
    _draw_endpoints(output, cells, direct)
    _draw_window(output, rows)
