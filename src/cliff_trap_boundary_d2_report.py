"""Render the exploratory contrasts directly from their exported source rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_d_figures import (
    BLUE, GREEN, GRAY, INK, RUST, _figure, _save, _style, _title, read_rows, write_rows,
)


NETWORKS = ("online", "target")
VARIANTS = {"huber1": "Huber 1", "huber20": "Huber 20", "mse": "MSE"}
NET_COLORS = {"online": BLUE, "target": RUST}
FIGURE_METRICS = ("support_votes", "mean_head_abs_gap_error", "policy_loss")


def _select(rows, **values):
    return [row for row in rows if all(str(row[key]) == str(value) for key, value in values.items())]


def _one(rows, **values):
    found = _select(rows, **values)
    if len(found) != 1:
        raise ValueError(f"expected one row for {values}, got {len(found)}")
    return found[0]


def figure_data(primary, cells):
    """Materialize the panels without summing repeated checkpoints."""
    ordered = sorted(primary, key=lambda row: int(row["base_block"]))
    if [int(row["base_block"]) for row in ordered] != list(range(20)):
        raise ValueError("figure needs all 20 independent primary blocks once")
    pairs = [{
        "panel": panel, "job_id": row["job_id"], "dataset_id": row["dataset_id"],
        "base_block": int(row["base_block"]), "p": float(row["p"]), "N": int(row["N"]),
        "updates": int(row["updates"]), "metric": metric,
        "online": float(row[f"online_{metric}"]), "target": float(row[f"target_{metric}"]),
        "target_minus_online": float(row[f"target_minus_online_{metric}"]),
    } for panel, metric in zip("ABC", FIGURE_METRICS, strict=True) for row in ordered]
    for row in pairs:
        if row["target"] - row["online"] != row["target_minus_online"]:
            raise ValueError(f"figure contrast has wrong sign or value for {row['job_id']}")
    pattern = []
    for p in (.020, .005):
        for variant in VARIANTS:
            for net in NETWORKS:
                row = _one(cells, architecture="dqn", variant=variant, p=p, N=3200, updates=3000, network=net)
                result = {name: int(row[name]) for name in ("blocks", "covered_unanimous",
                                                            "wrong_unanimous", "correct_unanimous")}
                if result["correct_unanimous"] + result["wrong_unanimous"] != result["covered_unanimous"]:
                    raise ValueError("unanimous selections must partition into correct and wrong")
                pattern.append({"panel": "D", "p": p, "variant": variant, "network": net, **result})
    return pairs, pattern


def _pair_axis(axis, rows, ylabel, fmt, ylim, collapse=False):
    # A tiny horizontal offset separates overlapping pairs without altering any y values.
    offsets = np.linspace(-.10, .10, len(rows))
    for offset, row in zip(offsets, rows, strict=True):
        axis.plot([offset, 1 + offset], [row["online"], row["target"]],
                  color=GRAY, alpha=.43, linewidth=.8, zorder=1)
        for x, net in enumerate(NETWORKS):
            axis.scatter(x + offset, row[net], color=NET_COLORS[net], marker="o" if x == 0 else "D",
                         s=20, alpha=.82, zorder=2)
    for x, net in enumerate(NETWORKS):
        value = np.mean([row[net] for row in rows])
        axis.scatter(x, value, color=NET_COLORS[net], edgecolor="white", linewidth=1.2,
                     s=98, marker="o" if x == 0 else "D", zorder=3)
        dx = 19 if x == 0 else -19
        axis.annotate(fmt.format(value), (x, value), xytext=(dx, 9), textcoords="offset points",
                      ha="left" if x == 0 else "right", color=NET_COLORS[net], fontweight="bold")
    if collapse:
        axis.text(.5, .16, "All 20 pairs overlap vertically", transform=axis.transAxes,
                  ha="center", fontsize=9, color=GRAY)
    axis.set(xticks=[0, 1], xticklabels=["Online", "Target (hypothetical)"], xlim=(-.30, 1.30),
             ylabel=ylabel, ylim=ylim)


def _unanimity_axis(axis, rows):
    axis.axvline(2.5, color="#b9c3cb", linewidth=1)
    for i, j in enumerate(range(0, len(rows), 2)):
        for offset, row in zip((-.18, .18), rows[j:j + 2], strict=True):
            n, wrong, right = row["blocks"], row["wrong_unanimous"], row["correct_unanimous"]
            for count, bottom, color, label in (
                (wrong, 0, RUST, "Wrong and unanimous"),
                (right, wrong, GREEN, "Correct and unanimous"),
            ):
                axis.bar(i + offset, count / n, .31, bottom=bottom / n, color=color,
                         hatch="///" if row["network"] == "target" else "",
                         edgecolor="white", linewidth=.65, label=label if i == 0 and offset < 0 else "_nolegend_")
            axis.text(i + offset, (wrong + right) / n + .027, f"{wrong+right}/{n}",
                      fontsize=8.1, ha="center", color=INK)
    axis.set_ylim(-.025, 1.29)
    axis.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    axis.set_xticks(range(6), [*VARIANTS.values()] * 2, fontsize=9)
    axis.set_ylabel("Share of all blocks")
    axis.text(1, 1.16, "True hazard .020", ha="center", fontweight="bold")
    axis.text(4, 1.16, "True hazard .005", ha="center", fontweight="bold")
    axis.set_xlabel("Left bar online  ·  right bar target  ·  label unanimous / all blocks")
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncols=2)


def _render(output: Path, pairs, pattern):
    _style()
    figure, axes = _figure(2, 2, 8.6, "Agreement can rise without improving the decision",
                           "Saved DQN readouts at 3,000 updates and 3,200 unique hazard rows")
    for axis, settings in zip(axes.flat, (
        ("A", "Huber 1 · agreement on the wrong start", "Heads supporting chosen action",
         "{:.1f}", (4.6, 11.05), False),
        ("B", "Huber 1 · error against the masked ideal", "Mean absolute head gap error",
         "{:.5f}", None, False),
        ("C", "Huber 1 · true whole-policy loss", "Discounted value lost from start",
         "{:.6f}", (-.025, .855), True),
    )):
        panel, headline, ylabel, fmt, ylim, collapse = settings
        rows = [row for row in pairs if row["panel"] == panel]
        if ylim is None:
            ylim = (-.001, max(max(row["online"], row["target"]) for row in rows) * 1.20)
        _title(axis, panel, headline + " at .020")
        _pair_axis(axis, rows, ylabel, fmt, ylim, collapse)
    axes[0, 0].set_yticks(range(5, 11))
    _title(axes[1, 1], "D", "Unanimity can support a correct or wrong start")
    _unanimity_axis(axes[1, 1], pattern)
    _save(figure, output, "figure_04D2_readouts")


def _percent_points(value):
    return f"{100 * float(value):+.0f} pp"


def _interval(row):
    low, high = [100 * float(row[f"paired_bootstrap95_{edge}"]) for edge in ("low", "high")]
    return f"[{low:+.0f}, {high:+.0f}] pp"


def _note(output, summary, raw, pattern):
    primary = summary["paired_analysis"]["primary"]
    frozen = summary["original_04d"]["frozen_online_loss_variant_contrast"]
    error, unanimous, correct = (primary[key] for key in ("mean_head_abs_gap_error", "wrong_unanimous", "oracle_wrong"))
    votes, loss, nine = (primary[key] for key in ("advance_votes", "policy_loss", "wrong_ge9"))
    cap = summary["controls"]["capacity"]
    controls = _one(summary["controls"]["04B"]["paired_profiles_at_3000"], architecture="dqn",
                    mask_design="ordinary")
    scope = _one(summary["paired_analysis"]["huber1_dqn_repeated_readouts"], p="both")
    low_scope = _one(summary["paired_analysis"]["huber1_dqn_repeated_readouts"], p="0.005")
    cells = read_rows(output / "cell_summaries.csv")
    h20 = [_one(pattern, p=.02, variant="huber20", network=network) for network in NETWORKS]
    mse = [_one(pattern, p=.02, variant="mse", network=network) for network in NETWORKS]
    h1_low = [_one(cells, p=.005, variant="huber1", network=net, architecture="dqn", N=3200, updates=3000)
              for net in NETWORKS]
    hybrid = read_rows(output / "hybrid_cells.csv")
    at_primary = dict(architecture="dqn", variant="huber1", p=.02, N=3200, updates=3000)
    mean_only, center_only = [_one(hybrid, **at_primary, baseline="online", replaced=key)
                              for key in ("mean", "centered_gaps")]
    geometry = _one(read_rows(output / "geometry_cells.csv"), **at_primary)
    exposure = _one(read_rows(output / "primary_exposure_summary.csv"), mode="batch_normalized")
    primary_jobs = {r["job_id"] for r in raw}
    clipping = [r for r in read_rows(output / "training_diagnostics.csv")
                if r["job_id"] in primary_jobs and r["updates"] == "3000"]
    if len(clipping) != len(primary_jobs):
        raise ValueError("missing primary clipping diagnostics")
    linear = [float(r["fraction_in_linear_region"]) for r in clipping]
    grad = sum(int(r["global_gradient_norm_clipped_updates"]) for r in clipping)
    continued = read_rows(output / "matched_long_cells.csv")
    long_high = [_one(continued, **{**at_primary, "updates": step}, network=net)
                 for net in NETWORKS for step in (3000, 12000)]
    n = unanimous["blocks"]
    misses = {net: "/".join(str(controls[f"{net}_{predictor}_misses"])
                             for predictor in ("pooled", "masked", "common")) for net in NETWORKS}
    raw_losses = [r for r in raw if r["metric"] == "policy_loss"]
    same_policy_loss = sum(r["online"] == r["target"] for r in raw_losses)
    (output / "NOTE.md").write_text(f"""# 04D2 decision note for Erik and Ilya

**Stronger agreement concealed the same wrong decision.** At true hazard .020,
3,200 unique hazard rows and 3,000 updates, the Huber 1 online and target
readouts were both wrong on {correct["online_events"]}/{n} and
{correct["target_events"]}/{n} starts. Mean whole-policy loss was
{loss["online_mean"]:.6f} for each, with equal loss on {same_policy_loss}/{n}
blocks. Wrong unanimity rose from {unanimous["online_events"]}/{n} to
{unanimous["target_events"]}/{n}, a paired {_percent_points(unanimous["target_minus_online"])}
change with a 95% interval of {_interval(unanimous)}. The pairs split into
{unanimous["both_event"]} both, {unanimous["target_only_event"]} target only,
{unanimous["online_only_event"]} online only and {unanimous["neither_event"]} neither.
Advance head votes rose from {round(n * votes["online_mean"])} to
{round(n * votes["target_mean"])} out of {10*n}. Wrong starts with at least nine votes rose from
{nine["online_events"]}/{n} to {nine["target_events"]}/{n}
({_percent_points(nine["target_minus_online"])} with a 95% interval of {_interval(nine)}). Agreement counts heads supporting
the selected action. It does not estimate the probability that the action is correct.

The policy selects actions with the online network. During Double DQN training
the online heads also select the next actions, and the linked target heads estimate
their values. After each Adam step, the target trainable parameters take a 5%
step toward the updated online parameters. The prior stays fixed. The target
policy here is hypothetical. Its Q values need not equal an average of past
online Q values, and the saved checkpoints cannot tell us what happened between them.

## Agreement rose on correct starts too

At the same high hazard, correct unanimity rose from {h20[0]["correct_unanimous"]}/{n}
to {h20[1]["correct_unanimous"]}/{n} for Huber 20 and from
{mse[0]["correct_unanimous"]}/{n} to {mse[1]["correct_unanimous"]}/{n} for MSE.
At .005, advance is optimal. At the same size and budget Huber 1 chose advance
on {h1_low[0]["advance_actions"]}/{h1_low[0]["blocks"]} online and
{h1_low[1]["advance_actions"]}/{h1_low[1]["blocks"]} target starts. Across the archive,
all ten Huber 1 DQN target heads advanced at {scope["target_all_heads_advance"]}/{scope["readouts"]}
saved checkpoints, including {low_scope["target_all_heads_advance"]}/{low_scope["readouts"]}
at low risk. Those are repeated readouts of {scope["unique_datasets"]} datasets
in {scope["independent_base_blocks"]} base blocks. The continuation tables match
the same ten high-risk or five low-risk blocks. MSE has no continuation beyond 3,000.
At high risk and N=3,200 the same ten Huber 1 blocks in the long cohort had
{long_high[0]["wrong_unanimous"]}/10 then {long_high[1]["wrong_unanimous"]}/10 wrong unanimous
online readouts and {long_high[2]["wrong_unanimous"]}/10 then {long_high[3]["wrong_unanimous"]}/10 target
readouts at 3,000 and 12,000 updates.

## Closer to the empirical Huber target

Mean absolute head gap error fell from {error["online_mean"]:.6f} to
{error["target_mean"]:.6f} and was lower in {error["negative_differences"]}/{n}
blocks. Across primary blocks, the mean head-gap standard deviation changed from
{float(geometry["mean_online_head_gap_sd"]):.6f} to {float(geometry["mean_target_head_gap_sd"]):.6f}.
Mean squared head-gap error separates exactly into a squared common error and
a centered error variance. Their block means changed from
{float(geometry["mean_online_head_gap_error_mean_squared"]):.3g} and
{float(geometry["mean_online_head_gap_error_centered_variance"]):.3g} online to
{float(geometry["mean_target_head_gap_error_mean_squared"]):.3g} and
{float(geometry["mean_target_head_gap_error_centered_variance"]):.3g} target.
Replacing only the online gap mean with the target mean gave
{mean_only["hybrid_unanimous"]}/{n} unanimous arithmetic readouts. Replacing only
the centered gaps gave {center_only["hybrid_unanimous"]}/{n}. These substitutions
diagnose the observed geometry without identifying the effect of changing the
target update rule.

The batch-normalized catastrophe rates ranged from {float(exposure["min_rate"]):.3%}
to {float(exposure["max_rate"]):.3%}; {exposure["strictly_between_switches"]}/{exposure["heads"]}
were strictly between the MSE and Huber 1 population switches (.00909438 and
.11862969). Unique retained
rows, distinct used rows, replay draws and batch-normalized weights have different
denominators. The last measure weights each active head-row by the reciprocal
of its batch's global active mask count plus the original epsilon. Even this rate
omits evolving TD targets, residual-dependent Huber clipping, the later global
gradient norm clip and Adam's moment history. The archive records {grad} globally
gradient-clipped updates across the primary fits. Between {min(linear):.1%} and
{max(linear):.1%} of the sampled hazard head-row residuals reached the Huber
linear region across fits.

The original one-hot ReLU model represented the supported masked empirical tables
for {cap["entries"]} forecast entries with maximum active forward error
{cap["max_active_abs_error"]:.3g}. The construction held the frozen priors fixed and
matched all {cap["matching_defined_ensemble_actions"]} defined ensemble starts.
This rules out insufficient capacity to represent these tables. It leaves
open how the original optimizer and bootstrapped targets produce the fitted weights.

On the ordinary 04B k=16 grid, pooled, own-mask and common-cutoff misses were
{misses["online"]} online and {misses["target"]} target out of {controls["observations"]}
linked cutoff observations in {controls["blocks"]} independent blocks. Masked
mean absolute head gap error changed from
{controls["online_mean_masked_mean_abs_head_gap_error"]:.5f} to
{controls["target_mean_masked_mean_abs_head_gap_error"]:.5f}, with the same number
of own-mask decision misses. The separate outcome-balanced mask comparison is in
the [04B tables](b_readout_primary.csv).

## Decision

The primary 04D result remains the {_percent_points(frozen["difference"])} Huber 1
minus Huber 20 contrast on the **online network**. The {_percent_points(unanimous["target_minus_online"])}
exploratory contrast compares two linked readouts of **Huber 1**. Its resampling uses
20,000 complete sorted blocks. Collapsed binary intervals are shown with the
original conservative discordance bounds. Nothing was trained for this audit.

A strong alternative explanation is that a lagged readout has smaller head-to-head
error around an already biased positive gap at these saved endpoints. That would
raise agreement while preserving the wrong choice, without a general benefit of
smoothing or any change in true policy loss. The 04C table construction excludes
one simple capacity explanation. It cannot isolate representation, optimization,
moving targets and phase within the update sequence. A fresh 04D3 is worth the
cost only if separating those mechanisms will change the research decision.
A small preregistered comparison could hold data, masks and initialization fixed,
directly fit the solved head tables, and save dense paired readouts alongside the
usual TD fit. This stage stops at the archive audit.

[Primary pairs](primary_pairs.csv) · [Intervals](primary_intervals.csv) ·
[All cells](cell_summaries.csv) · [Figure data map](panel_sources.csv) ·
[Verification](verification.json)
""", encoding="utf-8")


def report(output: Path, summary: dict) -> None:
    pairs, pattern = figure_data(read_rows(output / "primary_pairs.csv"), read_rows(output / "cell_summaries.csv"))
    write_rows(output / "figure_paired_values.csv", pairs)
    write_rows(output / "figure_unanimity.csv", pattern)
    write_rows(output / "panel_sources.csv", [
        {"panel": panel, "csv": "figure_paired_values.csv", "original": "primary_pairs.csv",
         "unit": "20 paired high-risk Huber 1 DQN base blocks", "metric": metric}
        for panel, metric in zip("ABC", FIGURE_METRICS, strict=True)
    ] + [{"panel": "D", "csv": "figure_unanimity.csv", "original": "cell_summaries.csv",
          "unit": "20 high-risk or 10 low-risk blocks per loss and readout", "metric": "correct/wrong unanimity"}])
    _render(output, pairs, pattern)
    _note(output, summary, pairs, pattern)
    (output / "04D_CAPTIONS.md").write_text("""# Caption clarifications for the original 04D

**Figure 1A.** Each bar's height counts covered starts out of all 20 blocks.
The filled part counts wrong covered starts. Labels are wrong covered starts
divided by covered starts at that threshold. The left bar uses 10 of 10 head
votes and the right bar uses at least 9 of 10. The separate labels above the
bars count all wrong mean-Q starts out of 20, regardless of agreement. Coverage
is covered divided by 20 and joint error is wrong covered divided by 20.

**Figure 3B/C/E/F.** Each series point is the mean gap across its 20 blocks at
that observed cutoff. Shaded ribbons show the 10th to 90th percentiles of the
fitted and masked-ideal gaps across blocks at each cutoff. They show spread
and carry no confidence-interval interpretation. The pooled gap is a single
ideal value at each observed cutoff. The repeated use of a block across cutoffs
preserves the pairing.

**04D note.** The paired 2×2 counts 0 both, 11 Huber 1 only, 0 Huber 20 only,
and 9 neither describe wrong unanimous starts. The counts for wrong mean-Q starts
are 20/20 and 0/20, respectively. The original 04D figures, estimates and files
remain as published.
""", encoding="utf-8")
