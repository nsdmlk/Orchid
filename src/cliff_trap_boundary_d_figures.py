"""Render the constant-loss audit from the same rows exported for review."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


INK = "#223247"
GRID = "#e4e9ee"
BLUE = "#176893"
RUST = "#a74829"
GREEN = "#287661"
GRAY = "#697684"
VARIANTS = {"huber1": ("Huber 1", RUST, "o"), "huber20": ("Huber 20", BLUE, "s"),
            "mse": ("MSE", GREEN, "D")}
SIZES = (200, 800, 3200)
UPDATES = (750, 1000, 3000, 6000, 12000)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"cannot write an empty table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def is_true(text):
    if text not in ("True", "False", "1", "0"):
        raise ValueError(f"unexpected decision flag {text!r}")
    return text in ("True", "1")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 12,
        "axes.labelsize": 10.5, "axes.labelcolor": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9c3cb",
        "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white",
        "legend.frameon": False, "legend.fontsize": 9.25, "pdf.fonttype": 42,
    })


def _figure(rows, columns, height, headline, subhead):
    figure, axes = plt.subplots(rows, columns, figsize=(12.4, height), layout="constrained")
    figure.suptitle(f"{headline}\n{subhead}", fontsize=15, fontweight="bold", ha="left", x=.06)
    for axis in axes.flat:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=.8)
    return figure, axes


def _title(axis, label, text):
    axis.set_title(f"{label}   {text}", loc="left", fontweight="semibold", pad=9)


def _save(figure, output, name):
    figure.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(output / f"{name}.png", dpi=190)
    plt.close(figure)


def _rate_axis(axis):
    axis.set_ylim(-.035, 1.13)
    axis.set_yticks(np.linspace(0, 1, 5))
    axis.yaxis.set_major_formatter(PercentFormatter(1))


def _size_axis(axis):
    axis.set_xscale("log", base=4)
    axis.set_xticks(SIZES, ["200", "800", "3,200"])
    axis.set_xlim(170, 3750)
    axis.set_xlabel("Unique hazard rows per dataset")


def _updates_axis(axis):
    axis.set_xscale("log", base=2)
    axis.set_xticks(UPDATES, ["750", "1k", "3k", "6k", "12k"])
    axis.set_xlim(650, 14100)


def _line(axis, x, y, label, color, marker, **style):
    axis.plot(x, y, label=label, color=color, marker=marker, linewidth=1.8,
              markersize=5, **style)


def figure_evidence(output: Path):
    cells = read_rows(output / "c_cells.csv")
    view = [row for row in cells if row["architecture"] == "dqn"
            and int(row["updates"]) == 3000]
    index = {(row["variant"], float(row["p"]), int(row["N"])): row for row in view}
    figure, axes = _figure(2, 2, 9.3, "01   Wrong agreement survives substantial evidence",
                           "Bootstrapped DQN at 3,000 updates  |  Constant catastrophe loss of 10")
    ax = axes[0, 0]
    _title(ax, "A", "High-risk primary comparison at N = 3,200")
    primary_series = []
    for i, (variant, (label, color, _)) in enumerate(VARIANTS.items()):
        row = index[variant, .020, 3200]
        total = int(row["blocks"])
        for off, reach, legend, hatch in ((-.18, "unanimous", "10 votes", ""),
                                          (.18, "ge9", "≥9 votes", "///")):
            wrong, covered = int(row[f"wrong_{reach}"]), int(row[f"covered_{reach}"])
            ax.bar(i + off, wrong, .33, color=color, edgecolor=color, hatch=hatch)
            ax.bar(i + off, covered - wrong, .33, bottom=wrong, facecolor="white",
                   edgecolor=color, hatch=hatch, linewidth=1.1)
            ax.text(i + off, covered + .37, f"{wrong}/{covered}", ha="center", fontsize=9)
            primary_series.append({"variant": variant, "threshold": legend,
                                   "wrong": wrong, "covered": covered, "all": total})
        ax.text(i, 23.7, f'{row["wrong"]}/{total} wrong overall', ha="center", fontsize=9.5)
    ax.set_xticks(range(3), [v[0] for v in VARIANTS.values()])
    ax.set(ylim=(0, 26), ylabel="Blocks (of 20)")
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Left bar 10 votes  ·  right bar ≥9 votes  ·  filled portion wrong")

    size_series = []
    for ax, p, letter, n in ((axes[0, 1], .020, "B", 20), (axes[1, 0], .005, "C", 10)):
        _title(ax, letter, f"True hazard {p:.3f}  ·  {n} independent blocks")
        for variant, (label, color, marker) in VARIANTS.items():
            for field, kind, style in (("wrong", "Wrong start", "-"),
                                       ("wrong_unanimous", "Wrong and unanimous", "--")):
                rates = []
                for size in SIZES:
                    row = index[variant, p, size]
                    misses, total = int(row[field]), int(row["blocks"])
                    rates.append(misses / total)
                    size_series.append({"p": p, "N": size, "variant": variant, "event": kind,
                                        "count": misses, "all": total, "rate": rates[-1],
                                        "mean_policy_loss": row["mean_policy_loss"]})
                _line(ax, SIZES, rates, label, color, marker, linestyle=style,
                      markerfacecolor="white" if style == "--" or variant == "mse" else color,
                      alpha=.78 if variant == "mse" else 1.)
        _rate_axis(ax)
        _size_axis(ax)
        ax.set_ylabel("Share of all starts")
    style_handles = [
        Line2D([], [], color=color, marker=marker, linestyle="None", label=label)
        for label, color, marker in VARIANTS.values()
    ] + [Line2D([], [], color=GRAY, label="Wrong start"),
         Line2D([], [], color=GRAY, linestyle="--", label="Wrong and unanimous")]
    figure.legend(handles=style_handles, loc="outside lower center", ncols=5)
    for ax in (axes[0, 1], axes[1, 0]):
        ax.text(.04, .67 if ax is axes[0, 1] else .84, "Huber 20 and MSE wrong-start lines coincide",
                transform=ax.transAxes, fontsize=8.8, color=GRAY)

    ax = axes[1, 1]
    _title(ax, "D", "Shared-mask ideal event at true hazard .020")
    joint = read_rows(output / "c_joint_evidence.csv")
    rows = sorted((row for row in joint if float(row["p"]) == .020), key=lambda r: int(r["N"]))
    for field, label, color, marker, style in (
        ("analytical_probability", "Analytical joint ideal probability", INK, "D", ":"),
        ("joint_ideal_rate", "Observed joint ideal event", BLUE, "s", "-"),
        ("joint_and_fitted_wrong_unanimous_rate", "Joint ideal event and fitted wrong unanimity", RUST, "o", "--"),
    ):
        _line(ax, SIZES, [float(row[field]) for row in rows], label, color, marker, linestyle=style)
    _rate_axis(ax)
    _size_axis(ax)
    ax.set_ylabel("Probability or share of 20 blocks")
    ax.legend(loc="lower right")
    write_rows(output / "figure_1_primary.csv", primary_series)
    write_rows(output / "figure_1_size.csv", size_series)
    _save(figure, output, "figure_1_evidence")


def figure_continuation(output: Path):
    source = read_rows(output / "c_continuation_endpoints.csv")
    filtered = [row for row in source if float(row["p"]) == .020 and int(row["N"]) == 3200
                and row["variant"] in ("huber1", "huber20")]
    groups = grouped(filtered, ("architecture", "variant", "updates"))
    figure, axes = _figure(3, 2, 11.4, "02   Continuing to fit changes the table more than DQN",
                           "True hazard .020  |  N = 3,200  |  Same ten long blocks at every checkpoint")
    series = []
    endpoints = []
    for col, (architecture, name) in enumerate((("dqn", "Bootstrapped DQN"), ("table", "Sampled table"))):
        for r, caption in enumerate((f"{name} signed gap", "Incorrect starts and head agreement",
                                     "True loss and distance to the fitted target")):
            _title(axes[r, col], "ABCDEF"[2 * r + col], caption)
            _updates_axis(axes[r, col])
        gap_ax, wrong_ax, loss_ax = axes[:, col]
        target_ax = loss_ax.twinx()
        target_ax.spines["right"].set_visible(True)
        gap_ax.axhline(0, color=GRAY, linewidth=1)
        _rate_axis(wrong_ax)
        for variant, (label, color, marker) in list(VARIANTS.items())[:2]:
            traces = defaultdict(list)
            for update in UPDATES:
                rows = sorted(groups[architecture, variant, str(update)], key=lambda row: int(row["base_block"]))
                if len(rows) != 10:
                    raise ValueError(f"expected ten long blocks: {architecture}, {variant}, {update}")
                summary = {"architecture": architecture, "variant": variant, "updates": update,
                           "blocks": len(rows)}
                for row in rows:
                    traces[row["base_block"]].append(float(row["gap"]))
                    endpoints.append({k: row[k] for k in ("job_id", "base_block", "architecture",
                                                           "variant", "updates", "gap")})
                for field in ("gap", "masked_gap", "policy_loss", "mean_head_abs_gap_error",
                              "max_empirical_backup_residual"):
                    summary[f"mean_{field}"] = np.mean([float(row[field]) for row in rows])
                for field in ("oracle_wrong", "wrong_ge9", "wrong_unanimous"):
                    summary[field] = sum(is_true(row[field]) for row in rows)
                series.append(summary)
            summaries = [row for row in series if row["architecture"] == architecture and row["variant"] == variant]
            if variant == "huber1":
                for values in traces.values():
                    gap_ax.plot(UPDATES, values, color=color, linewidth=.85, alpha=.26)
                _line(gap_ax, UPDATES, [s["mean_masked_gap"] for s in summaries],
                      "Huber 1 masked ideal", GRAY, "^", linestyle=":")
            _line(gap_ax, UPDATES, [s["mean_gap"] for s in summaries], label, color, marker)
            for field, wrong_label, fmt in (("oracle_wrong", "Wrong", "-"),
                                             ("wrong_ge9", "Wrong with ≥9 votes", "--"),
                                             ("wrong_unanimous", "Wrong with 10 votes", ":")):
                if variant == "huber1" or field == "oracle_wrong":
                    _line(wrong_ax, UPDATES, [s[field] / 10 for s in summaries],
                          f"{label} {wrong_label.lower()}", color, marker if field == "oracle_wrong"
                          else ("^" if field == "wrong_ge9" else "D"), linestyle=fmt,
                          markerfacecolor="white" if fmt != "-" else color)
            _line(loss_ax, UPDATES, [s["mean_policy_loss"] for s in summaries], f"{label} loss",
                  color, marker)
            _line(target_ax, UPDATES, [s["mean_mean_head_abs_gap_error"] for s in summaries],
                  f"{label} gap error", color, marker, linestyle="--", markerfacecolor="white")
        gap_ax.set_ylabel("G (advance minus safe)")
        gap_ax.set_ylim(-.20, .075)
        if col == 0:
            gap_ax.legend(loc="center right")
        wrong_ax.set_ylabel("Share of all 10 starts")
        if col == 1:
            wrong_ax.legend(loc="upper left")
        loss_ax.set_xlabel("Optimizer updates")
        loss_ax.set_ylim(-.03, .75)
        target_ax.set_ylim(-.007, .177)
        loss_ax.set_ylabel("Mean policy loss")
        target_ax.set_ylabel("Mean absolute head gap error")
        if col == 0:
            loss_ax.legend(handles=[
                Line2D([], [], color=GRAY, label="True loss (left scale)"),
                Line2D([], [], color=GRAY, linestyle="--", label="Gap error (right scale)"),
            ], loc="center left", bbox_to_anchor=(0, .29))
    write_rows(output / "figure_2_trajectories.csv", endpoints)
    write_rows(output / "figure_2_checkpoints.csv", series)
    _save(figure, output, "figure_2_continuation")


def figure_boundaries(output: Path):
    boundary = read_rows(output / "B_boundaries.csv")
    data = read_rows(output / "B_cutoff_blocks.csv")
    forecasts = sorted(read_rows(output / "B_forecast_summary.csv"), key=lambda row: row["architecture"])
    switches = read_rows(output / "B_switch_checks.csv")
    figure, axes = _figure(2, 3, 8.4, "03   Ideal boundaries explain direction better than fitted switches",
                           "04A ideal solutions and 04B constructed histories with 16 of 800 events at 3,000 updates")
    ax = axes[0, 0]
    _title(ax, "A", "Ideal start boundary")
    cutoffs = [float(row["cutoff"]) for row in boundary]
    switch = [float(row["switch_probability"]) for row in boundary]
    mse_switch = float(boundary[0]["mse_switch_probability"])
    ax.plot(cutoffs, switch, color=RUST, label="Huber ideal", linewidth=2)
    ax.axhline(mse_switch, color=INK, linestyle="--", label="Expected return")
    ax.axhline(.020, color=GRAY, linestyle=":", label="16 / 800")
    cutoff_at_p = next(float(row["analytic"]) for row in switches if row["switch_axis"] == "cutoff"
                       and float(row["fixed_cutoff_or_probability"]) == .020)
    p_at_one = next(float(row["analytic"]) for row in switches if row["switch_axis"] == "probability"
                    and row["fixed_cutoff_or_probability"] and float(row["fixed_cutoff_or_probability"]) == 1)
    ax.scatter([cutoff_at_p, 1], [.020, p_at_one], color=RUST, zorder=3, s=20)
    ax.set(xscale="log", xlim=(.2, 22), ylim=(-.01, .53), xlabel="Huber cutoff",
           ylabel="Hazard rate at switch")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    _title(ax, "D", "Decision forecast misses")
    score_series = []
    labels = (("pooled", "Pooled"), ("masked", "Own masks"), ("common", "Common"), ("always_safe", "Always safe"))
    for i, (kind, label) in enumerate(labels):
        for row, offset, color in zip(forecasts, (-.19, .19), (BLUE, GREEN), strict=True):
            misses, total = int(row[f"{kind}_misses"]), int(row["observations"])
            ax.bar(i + offset, misses, .34, color=color,
                   label=("DQN" if row["architecture"] == "dqn" else "Table") if i == 0 else "_nolegend_")
            ax.text(i + offset, misses + 2.3, misses, ha="center", fontsize=8.5)
            score_series.append({"forecast": kind, "architecture": row["architecture"],
                                 "misses": misses, "total": total})
    ax.set_xticks(range(len(labels)), [label for _, label in labels], rotation=17, ha="right")
    ax.set(ylim=(0, 120), ylabel="Mismatches (out of 120)")
    ax.legend(loc="upper right")

    gap_series = []
    for i, (arch, name) in enumerate((("dqn", "DQN"), ("table", "Table"))):
        for j, design in enumerate(("ordinary", "controlled"), 1):
            ax = axes[i, j]
            _title(ax, "ABCDEF"[3 * i + j], f"{name} · {design} masks")
            rows = [row for row in data if row["architecture"] == arch and row["mask_design"] == design]
            groups = grouped(rows, ("huber_delta",))
            positions = sorted(groups, key=lambda key: float(key[0]))
            x = [float(key[0]) for key in positions]
            for field, label, color, marker, fmt in (
                ("fitted_gap", "Fitted", BLUE if i == 0 else GREEN, "o", "-"),
                ("masked_gap", "Masked ideal", RUST, "s", "--"),
                ("pooled_gap", "Pooled ideal", INK, "D", ":"),
            ):
                means, lows, highs = [], [], []
                for key in positions:
                    subset = groups[key]
                    values = [float(row[field]) for row in subset]
                    low, high = np.quantile(values, [.1, .9])
                    means.append(np.mean(values))
                    lows.append(low)
                    highs.append(high)
                    gap_series.append({"architecture": arch, "mask_design": design,
                                       "cutoff": key[0], "blocks": len(values), "series": field,
                                       "mean": means[-1], "p10": low, "p90": high})
                _line(ax, x, means, label, color, marker, linestyle=fmt)
                if field != "pooled_gap":
                    ax.fill_between(x, lows, highs, color=color, alpha=.13, linewidth=0)
            ax.axhline(0, color=GRAY, linewidth=1, zorder=1)
            ax.set_xticks(x, [f"{v:g}" for v in x], fontsize=8.8)
            if design == "controlled":
                ax.set_xlim(5.88, 6.82)
            ax.set(xlabel="Huber cutoff", ylabel="G (advance minus safe)")
            ax.set_ylim(-.18, .079)
            if i == 0 and design == "ordinary":
                ax.legend(loc="lower left", ncols=2)
    write_rows(output / "figure_3_gaps.csv", gap_series)
    write_rows(output / "figure_3_misses.csv", score_series)
    _save(figure, output, "figure_3_boundaries")


def render(output: Path):
    _style()
    figure_evidence(output)
    figure_continuation(output)
    figure_boundaries(output)
