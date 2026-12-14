"""Falsification checks and prediction curves for the Cliff-Trap start boundary."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary import BOUNDARY_ATOL, StartBoundary
from src.cliff_trap_boundary_numeric import (
    BACKUP_TOLERANCE, GREEDY_TIE_TOLERANCE, ROOT_TOLERANCE,
    enumerate_expected_return, linear_policy_values, solve_backup,
)
from src.envs.tabular_mdps import make_cliff_trap
from src.oracle import solve_mdp_value_iteration


VALUE_ATOL = 1e-8
SWITCH_ATOL = 1e-8


def _zero(function, left: float, right: float) -> float:
    left_value = function(left)
    if left_value * function(right) >= 0:
        raise ValueError("endpoints do not bracket a sign change")
    while right - left > 1e-10:
        midpoint = (left + right) / 2
        value = function(midpoint)
        if value == 0:
            return midpoint
        if value * left_value > 0:
            left = midpoint
        else:
            right = midpoint
    return (left + right) / 2


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _switch_checks(boundary: StartBoundary) -> list[dict]:
    rows = []
    for cutoff in (None, 1.0, 20.0):
        expected = boundary.switch_probability(cutoff)
        solve_gap = lambda p: solve_backup(p, cutoff).start_gap
        numeric = _zero(solve_gap, 0.0, 0.16)
        rows.append(_checked_switch("probability", cutoff, expected, numeric, solve_gap, 1e-5))

    expected = boundary.switch_cutoff(0.02).cutoff
    assert expected is not None
    solve_gap = lambda cutoff: solve_backup(0.02, cutoff).start_gap
    numeric = _zero(solve_gap, 1.0, 20.0)
    rows.append(_checked_switch("cutoff", 0.02, expected, numeric, solve_gap, 1e-4))
    np.testing.assert_allclose([row["analytic"] for row in rows],
                               [.009094384, .118629693, .009094384, 6.595247], atol=5e-7, rtol=0)
    return rows


def _checked_switch(axis, fixed, expected, numeric, solve_gap, step) -> dict:
    before, at, after = (solve_gap(value) for value in (expected - step, expected, expected + step))
    if before <= GREEDY_TIE_TOLERANCE or after >= -GREEDY_TIE_TOLERANCE or abs(at) > GREEDY_TIE_TOLERANCE:
        raise AssertionError(f"numerical gap disagrees with {axis} boundary at {expected}: {[before, at, after]}")
    np.testing.assert_allclose(numeric, expected, atol=SWITCH_ATOL, rtol=0)
    return {
        "switch_axis": axis, "fixed_cutoff_or_probability": fixed,
        "analytic": expected, "independent_numeric": numeric,
        "absolute_error": abs(expected - numeric), "side_check_step": step,
        "gap_below": before, "gap_at": at, "gap_above": after,
    }


def _plot(output: Path, cutoff_curve: list[dict], grid: list[dict], switches: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.4, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    boundary_axis, gap_axis = figure.subplots(1, 2)
    cutoff = [row["cutoff"] for row in cutoff_curve]
    hazard = [row["switch_probability"] for row in cutoff_curve]
    boundary_axis.plot(cutoff, hazard, color="#17736a", lw=2, label="Huber")
    boundary_axis.axhline(switches[0]["analytic"], color="#505965", ls="--", label="MSE")
    boundary_axis.scatter([1, switches[-1]["analytic"], 20],
                          [switches[1]["analytic"], .02, switches[2]["analytic"]],
                          color="#8c4718", s=23, zorder=3)
    boundary_axis.set(xlabel="Huber cutoff", ylabel="Switch probability", xscale="log", yscale="log")
    boundary_axis.legend(frameon=False)

    for value, color, label, linestyle in ((None, "#505965", "MSE", "--"),
                                             (1, "#17736a", "Huber 1", "-"),
                                             (20, "#8c4718", "Huber 20", ":")):
        rows = [row for row in grid if row["cutoff"] == value]
        gap_axis.plot([row["probability"] for row in rows], [row["start_gap"] for row in rows],
                      color=color, ls=linestyle, lw=1.8, label=label)
    gap_axis.axhline(0, color="#b8bec4", lw=.8)
    gap_axis.set(xlabel="Catastrophe probability", ylabel="Start Q gap (advance − safe)")
    gap_axis.legend(frameon=False)
    for axis in (boundary_axis, gap_axis):
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "boundary_curves.png", dpi=180)


def run_checks(output: Path) -> dict:
    boundary = StartBoundary.from_game(make_cliff_trap(loss_distribution="constant"))
    switches = _switch_checks(boundary)
    probabilities = np.linspace(0, .16, 321).tolist()
    cutoffs = (None, .05, boundary.success_residual, .25, 1.0, 4.0, 10.0,
               boundary.catastrophe_residual_magnitude, 20.0)
    grid = []
    max_oracle_error = max_mse_error = max_wide_error = 0.0

    for p in probabilities:
        game = make_cliff_trap(catastrophe_prob=p, loss_distribution="constant")
        oracle_q, oracle_value = enumerate_expected_return(game)
        existing = solve_mdp_value_iteration(game.P, game.R_mean, game.gamma, game.terminal_mask)
        max_oracle_error = max(max_oracle_error, float(np.max(np.abs(existing.q_star - oracle_q))))
        for cutoff in cutoffs:
            backup = solve_backup(p, cutoff, game=game)
            preference = boundary.start_preference(p, cutoff)
            numeric = ("tie" if abs(backup.start_gap) <= GREEDY_TIE_TOLERANCE else
                       "advance" if backup.start_gap > 0 else "safe")
            if numeric != preference:
                raise AssertionError(f"start preference disagrees at p={p}, cutoff={cutoff}")
            if cutoff is None:
                max_mse_error = max(max_mse_error, float(np.max(np.abs(backup.q - oracle_q))))
            elif cutoff == 20:
                max_wide_error = max(max_wide_error, float(np.max(np.abs(backup.q - oracle_q))))
            value = linear_policy_values(game, backup.policy)
            grid.append({
                "probability": p, "cutoff": cutoff, "loss": "mse" if cutoff is None else "huber",
                "analytic_switch_probability": boundary.switch_probability(cutoff),
                "tie_score": boundary.tie_score(p, cutoff), "analytic_preference": preference,
                "numeric_preference": numeric, "start_action": int(backup.policy[0]),
                "start_q_safe": float(backup.q[0, 0]), "start_q_advance": float(backup.q[0, 1]),
                "start_gap": backup.start_gap, "expected_start_gap": float(oracle_q[0, 1] - oracle_q[0, 0]),
                "expected_whole_policy_loss": max(0.0, float(oracle_value[0] - value[0])),
                "bellman_residual": backup.bellman_residual, "score_residual": backup.score_residual,
                "iterations": backup.iterations,
            })

    max_bellman = max(row["bellman_residual"] for row in grid)
    max_score = max(row["score_residual"] for row in grid)
    if max(max_bellman, max_score) > 2 * BACKUP_TOLERANCE:
        raise AssertionError("clipped backup or clipped score residual exceeds tolerance")
    if max(max_oracle_error, max_mse_error, max_wide_error) > VALUE_ATOL:
        raise AssertionError("an expected-return or wide-cutoff oracle check failed")

    cutoff_curve = [
        {"cutoff": float(d), "switch_probability": boundary.switch_probability(float(d))}
        for d in sorted({*np.geomspace(.01, 25, 250), *cutoffs[1:], switches[-1]["analytic"]})
    ]
    _write_csv(output / "switches.csv", switches)
    _write_csv(output / "probability_grid.csv", grid)
    _write_csv(output / "cutoff_curve.csv", cutoff_curve)
    _plot(output, cutoff_curve, grid, switches)
    return {
        "constants": asdict(boundary), "switches": switches,
        "fixed_point_grid": {"probabilities": len(probabilities), "max_probability": .16,
                             "cutoffs": cutoffs, "checked_solutions": len(grid),
                             "deterministic_policies_per_probability": 16},
        "max_errors": {"bellman_residual": max_bellman, "clipped_score_residual": max_score,
                       "linear_solve_vs_repository_oracle_q": max_oracle_error,
                       "mse_vs_linear_solve_q": max_mse_error, "huber20_vs_linear_solve_q": max_wide_error},
        "absolute_tolerances": {"root_bracket": ROOT_TOLERANCE, "backup_stop": BACKUP_TOLERANCE,
                                "greedy_tie": GREEDY_TIE_TOLERANCE, "analytic_tie_in_p": BOUNDARY_ATOL,
                                "oracle_q_comparison": VALUE_ATOL, "switch_comparison": SWITCH_ATOL},
    }
