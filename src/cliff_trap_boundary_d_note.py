"""Summarize the archived estimands in a short research decision note."""

from pathlib import Path

from src.cliff_trap_boundary_d_figures import read_rows


def _row(rows, **keys):
    matches = [row for row in rows if all(str(row[key]) == str(value) for key, value in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"expected one decision-note row for {keys}, got {len(matches)}")
    return matches[0]


def _pp(value):
    return f"{100 * float(value):+.2f}".rstrip("0").rstrip(".")


def _paired_interval(row):
    return f"[{_pp(row['paired_bootstrap95_low'])}, {_pp(row['paired_bootstrap95_high'])}] pp"


def write_note(output: Path, summary: dict):
    primary, = read_rows(output / "c_primary_summary.csv")
    growth = _row(read_rows(output / "c_budget_contrasts.csv"), key_growth_contrast=True)
    cells = read_rows(output / "c_cells.csv")
    h = [_row(cells, architecture="dqn", variant=v, p=.02, N=3200, updates=3000)
         for v in ("huber1", "huber20", "mse")]
    exposure = _row(read_rows(output / "c_exposure_ranges.csv"), architecture="dqn", p=.02, N=3200)
    theory = _row(read_rows(output / "c_theory.csv"), p=.02, N=3200)
    steps = read_rows(output / "c_continuation_summary.csv")
    paired = [_row(steps, architecture="dqn", variant="huber1", p=.02, N=3200, metric=metric)
              for metric in ("oracle_wrong", "wrong_ge9", "wrong_unanimous")]
    error = [_row(steps, architecture=architecture, variant="huber1", p=.02, N=3200,
                  metric="mean_head_abs_gap_error") for architecture in ("dqn", "table")]
    table = _row(steps, architecture="table", variant="huber1", p=.02, N=3200, metric="wrong_unanimous")
    table_gap = _row(steps, architecture="table", variant="huber1", p=.02, N=3200, metric="gap")
    forecast = _row(read_rows(output / "B_forecast_summary.csv"), architecture="dqn")
    response = _row(read_rows(output / "B_controlled_response_summary.csv"), architecture="dqn")
    b = summary["04A_04B_04B2"]["boundaries"]
    companion = summary["companion"]
    pilot, fixed = companion["pilot_all"], companion["fixed_mse"]
    online = companion["online_primary"]
    correction = [row for row in read_rows(output / "c_continuation_pairs.csv")
                  if all(row[key] == val for key, val in {"architecture": "dqn", "variant": "huber1", "p": "0.02",
                         "N": "3200", "first_oracle_wrong": "True", "last_oracle_wrong": "False"}.items())]
    if len(correction) == 1:
        note = f" The corrected block had {correction[0]['first_advance_votes']} then {correction[0]['last_advance_votes']} advance votes."
    else:
        note = f" There were {len(correction)} corrected blocks. Their votes are in the paired table."

    joint = read_rows(output / "c_joint_evidence.csv")
    high = sorted((row for row in joint if float(row["p"]) == .02), key=lambda row: int(row["N"]))
    observed = ", ".join(f'{r["joint_ideal"]}/{r["blocks"]}' for r in high)
    intersections = ", ".join(r["joint_and_fitted_wrong_unanimous"] for r in high)
    numbers = ", ".join(f'{float(r["analytical_probability"]):.5f}' for r in high)
    confidences = online["huber1_agreement_counts"]
    fresh = ", ".join(f"{p}: {row['mean_policy_value_loss_difference']:+.6f}"
                      for p, row in companion["online_fresh_huber1_minus_mse"].items())
    sample = int(primary["blocks"])
    continuation_counts = ", ".join(f"{round(10 * float(r['mean_first']))} to {round(10 * float(r['mean_last']))}"
                                    for r in paired)
    forecast_improvements = (
        f'{_pp(forecast["pooled_minus_masked"])} pp '
        f'[{_pp(forecast["pooled_minus_masked_lower_95"])}, {_pp(forecast["pooled_minus_masked_upper_95"])}]'
        f' versus pooled and {_pp(forecast["common_minus_masked"])} pp '
        f'[{_pp(forecast["common_minus_masked_lower_95"])}, {_pp(forecast["common_minus_masked_upper_95"])}]'
        ' versus common')
    (output / "NOTE.md").write_text(f"""# Cliff-Trap decision note for Erik and Ilya

**Same evidence, different decisions.** At true hazard .020 with 3,200 unique hazard rows and 3,000 updates, Huber 1 DQN was unanimously wrong on **{primary["left_events"]}/{sample}** blocks versus **{primary["right_events"]}/{sample}** for Huber 20. The paired difference was **{_pp(primary["difference"])} pp**, with a 95% whole-block bootstrap interval of **{_paired_interval(primary)}**. There were {primary["both_event"]} errors in both variants, {primary["left_only_event"]} in Huber 1 alone, {primary["right_only_event"]} in Huber 20 alone, and {primary["neither_event"]} in neither. Huber 1 had {h[0]["wrong"]}/{sample} wrong mean-Q starts, while Huber 20 and MSE had {h[1]["wrong"]}/{sample} and {h[2]["wrong"]}/{sample}. Their mean whole-policy losses were {float(h[0]["mean_policy_loss"]):.6f}, {float(h[1]["mean_policy_loss"]):.6f} and {float(h[2]["mean_policy_loss"]):.6f} reward units. Huber 1 was wrong on all {h[0]["covered_unanimous"]} starts covered at 10 votes and all {h[0]["covered_ge9"]} at ≥9 votes. Agreement measures how many heads support the chosen action. The exact marginal 95% intervals for wrong unanimity were [{float(primary["left_marginal_exact95_low"]):.1%}, {float(primary["left_marginal_exact95_high"]):.1%}] and [{float(primary["right_marginal_exact95_low"]):.1%}, {float(primary["right_marginal_exact95_high"]):.1%}].

## Figure 1 · Every head had seen catastrophes

The exploratory exposure audit found {exposure["dataset_events_min"]}–{exposure["dataset_events_max"]} distinct catastrophes per primary dataset and {exposure["used_events_min"]}–{exposure["used_events_max"]} actually used per Huber 1 head. All ten empirical MSE heads prefer safe and all ten empirical Huber 1 heads favor advance on the same masks in {observed} blocks at sizes 200, 800 and 3,200. Of these, {intersections} also produced wrong unanimous fitted Huber 1 DQNs. The analytical probabilities {numbers} describe the joint ideal event. They condition on the shared dataset event count before multiplying probabilities across heads. The high-precision check differs from the archived N=3,200 value by {float(theory["recomputed_minus_archived"]):+.2g}; its omitted binomial mass is bounded by {float(theory["recomputed_K_omitted_mass_upper_bound"]):.2g}. The archive is preserved.

Across the same high-risk blocks at fixed 3,000 updates, growing the dataset from 200 to 3,200 added {growth["left_only_event"]} and removed {growth["right_only_event"]} cases of wrong unanimity. The paired change was {_pp(growth["difference"])} pp ({_paired_interval(growth)}). The fixed-budget change remains uncertain. At the low-risk 3,200-row endpoint, Huber 1 made no start errors versus two in ten for each wider loss. Fixed updates also reduce expected draws per row as the dataset grows.

## Figure 2 · More updates improved the table’s fit to a biased target

On the ten high-risk long blocks at N=3,200, DQN Huber 1 counts at 3,000 and 12,000 updates were {continuation_counts} for wrong decisions, wrong starts with ≥9 votes, and wrong unanimity, respectively.{note} Across the ten DQNs, mean absolute head-gap error was {float(error[0]["mean_first"]):.5f} then {float(error[0]["mean_last"]):.5f}. The sampled table’s error fell from {float(error[1]["mean_first"]):.5f} to {float(error[1]["mean_last"]):.5f}, its mean signed gap rose from {float(table_gap["mean_first"]):+.5f} to {float(table_gap["mean_last"]):+.5f}, and its wrong unanimity went from {round(10 * float(table["mean_first"]))}/10 to {round(10 * float(table["mean_last"]))}/10. The sampled table got closer to the loss-specific target while losing more true reward. The DQN endpoints give mixed changes across agreement thresholds. The equal-draw and paired-hazard tables retain only linked blocks. At N=3,200 and 3,000 updates, the table ranked high risk below low risk in all ten pairs for each loss while choosing safe at both hazards. Huber 20 uses the same long cohorts. MSE has no 12,000-update endpoint. These are finite-budget results.

## Figure 3 · Ideal direction is easier to detect than a fitted switch

Expected return switches near probability {b["mse_probability"]:.8f}; Huber 1’s ideal switches near {b["huber1_probability"]:.8f}. At 16 of 800 events the pooled cutoff switch is near {b["pooled_cutoff_at_p020"]:.6f}. DQN misses were {forecast["pooled_misses"]}, {forecast["masked_misses"]} and {forecast["common_misses"]} of {forecast["observations"]} for pooled, own-mask and common-cutoff forecasts. Own-mask improvement was {forecast_improvements}. The exploratory pairing test yielded {float(forecast["pairing_diagonal_error"]):.2%} matched versus {float(forecast["pairing_off_diagonal_error"]):.2%} off-diagonal mismatch, with lower-tail permutation p = {float(forecast["pairing_lower_tail_p_value"]):.3f}. Always safe matches every fitted table action on this ordinary cutoff grid.

With controlled masks the DQN mean gap change from cutoff 6.5 to 6.7 was {float(response["mean_fitted_change"]):+.6f}. The ideal change was {float(response["mean_ideal_change"]):+.6f}. The mean difference was {float(response["mean_response_error"]):+.6f} with a paired 95% interval [{float(response["mean_response_error_ci95_low"]):+.6f}, {float(response["mean_response_error_ci95_high"]):+.6f}]. G fell in {response["down_when_same_action"]}/{response["same_fitted_action"]} blocks conditional on the fitted action staying the same. All 20 table gaps fell while their starts stayed safe. These results support a directional response at the tested cutoffs. The paired interval includes sizable differences relative to the tiny ideal change. The block-level errors and observed crossing brackets leave the fitted threshold unresolved. The archived tail-join amendment changed a float32 validation allowance after eight exceedances. No classifications changed.

## Companion evidence and decision

Counting was correct in {pilot["reference_correct_covered"]}/{pilot["covered"]} covered pilot histories versus {pilot["learner_correct_covered"]}/{pilot["covered"]} for the corresponding learner, with {pilot["abstentions"]} histories without visits. In natural fixed replay it was correct in {fixed["reference_correct_covered"]}/{fixed["covered"]} versus {fixed["learner_correct_covered"]}/{fixed["covered"]} for MSE. Mean policy losses were {fixed["reference_mean_policy_loss_covered"]:.5f} and {fixed["learner_mean_policy_loss_covered"]:.5f}. Counting knows the dynamics and mean penalty. The online histories depend on the learner. The fresh online Huber 1 minus MSE policy-loss changes by true hazard were {fresh}. At .020 Huber 1 was wrong on {confidences["9"]["wrong_and_covered"]}/{confidences["9"]["covered"]} covered at ≥9 votes and {confidences["10"]["wrong_and_covered"]}/{confidences["10"]["covered"]} unanimous starts. Resampling identical observed differences gives a point interval. The exact interval for switch frequency is [{online["switch_frequency_exact_ci95"][0]:.4f}, {online["switch_frequency_exact_ci95"][1]:.0f}]. Changes in online experience are part of that contrast.

The constant-loss evidence is ready for a bounded account of cutoff-induced mistakes under shared data and substantial exposure. The size trend, neural persistence, individual mask forecasting, and the cause of the fitted deviations remain open. The most informative next check would hold the per-head solved targets, inputs and frozen priors fixed and directly fit those targets with the same DQN representation. Comparing its residuals and decisions with the sampled TD fits would help distinguish approximation error from the effects of fitting with bootstrapped targets.

See [panel sources](panel_sources.csv) for the plot data, [verification](verification.json) for exclusions and summary dependencies, and [settings](settings.json) for commands and decision rules.
""", encoding="utf-8")
