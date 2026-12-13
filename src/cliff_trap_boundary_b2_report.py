"""Render the exploratory 04B2 handoff from checked audit results."""

from pathlib import Path


def _interval(values: list[float], *, scale: float = 1.0, digits: int = 2) -> str:
    return "[" + ", ".join(f"{scale * value:+.{digits}f}" for value in values) + "]"


def _loss_name(loss: str, cutoff: float | None) -> str:
    return "MSE" if loss == "mse" else f"Huber {cutoff:g}"


def write_report(path: Path, audit: dict) -> None:
    reconstruction = audit["reconstruction"]
    architectures = audit["pairing"]["architectures"]
    dqn = architectures["dqn"]
    table = architectures["table"]
    contrast = dqn["paired_improvements"]["common_minus_masked"]
    permutation = dqn["permutation"]
    responses = audit["paired_gap_responses"]
    cutoff_response = {line["architecture"]: line for line in responses["controlled_cutoff_response"]}
    d, t = (cutoff_response[k] for k in ("dqn", "table"))
    note = [
        "# 04B2 | Exploratory archive audit",
        "",
        "The fitted DQN showed no detectable advantage from using a block’s own mask forecast over a common shift. "
        "The controlled cutoff increase lowered fitted gaps on average, including cases that kept the same action. "
        "Changing the mask design gave a different result.",
        "",
        "## Which action did the fitted learner choose?",
        "",
        "Each column uses 120 fitted decisions, with six cutoffs per block. Positive paired contrasts favor masks.",
        "",
        "| Learner | Pooled misses | Own-mask misses | Common cutoff | Always safe | Always advance |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in (("DQN", dqn), ("Direct table", table)):
        misses = [result["metrics"][f"{key}_misses"] for key in
                  ("pooled", "masked", "common", "always_safe", "always_advance")]
        note.append(f"| {name} | " + " | ".join(str(x) for x in misses) + " |")
    original = dqn["paired_improvements"]["pooled_minus_masked"]
    note.extend([
        "",
        f"The frozen DQN contrast was {100 * original['estimate']:+.2f} percentage points for masking over pooled "
        f"(95% block interval {_interval(original['interval_95'], scale=100)}). At cutoffs 6 and 6.5 pooled says "
        "advance and common says safe. The total error difference on those 40 rows is 14, implying 27 fitted "
        "safe choices and 13 advances. The rows show 12/8 safe/advance at 6 and 15/5 at 6.5. Totals alone "
        "leave those splits and the specific blocks unknown. Masks won 21 and lost 10 against pooled on "
        "the 31 disagreements, and won 4 and lost 7 against common on the 11 disagreements. "
        f"The mask improvement over common was {100 * contrast['estimate']:+.2f} pp "
        f"(95% {_interval(contrast['interval_95'], scale=100)}).",
        "",
        f"Actual versus off-diagonal pairing missed {permutation['diagonal_error']:.2%} versus "
        f"{permutation['off_diagonal_error']:.2%}. The pairing gain was "
        f"{100 * permutation['off_diagonal_minus_diagonal']:+.3f} pp. The lower-tail permutation "
        f"p-value was {permutation['lower_tail_p_value']:.3f} over {permutation['permutations']:,} draws "
        f"({permutation['permuted_less']:,} lower, {permutation['permuted_equal']:,} tied, plus one). "
        "The test assumes the complete six-cutoff profiles are exchangeable under the null of no association. "
        "The common design and distinct recorded seeds support one stratum. The direct table always chose safe, "
        "so each forecast’s advance count exactly equals its miss count and re-pairing gains zero. "
        "[Randomized permutation convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)",
        "",
        "## Did the signed gap move?",
        "",
        f"With controlled masks the ideal change from cutoff 6.5 to 6.7 was {d['mean_ideal_change']:+.8f}. "
        "Intervals below resample whole blocks. Endpoint errors are mean absolute fitted-minus-ideal gaps.",
        "",
        "| Learner | Mean change [95% interval] | Median | Blocks down | Down with same action | Endpoint errors at 6.5 / 6.7 | Paired error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, row in (("DQN", d), ("Direct table", t)):
        bounds = [row[f"mean_fitted_change_ci95_{end}"] for end in ("low", "high")]
        note.append(
            f"| {label} | {row['mean_fitted_change']:+.6f} {_interval(bounds, digits=6)} | "
            f"{row['median_fitted_change']:+.6f} | {row['down']}/{row['blocks']} | "
            f"{row['down_when_same_action']}/{row['same_fitted_action']} | "
            f"{row['mean_before_absolute_gap_error']:.4f} / {row['mean_after_absolute_gap_error']:.4f} | "
            f"{row['mean_absolute_response_error']:.6f} |"
        )
    note.extend([
        "",
        "DQN switched advance to safe in 3/20 blocks. The other direction and both table switch counts were zero. "
        f"Taking the difference cancelled {d['overall_share_of_endpoint_error_cancelled']:.1%} of the DQN "
        f"absolute endpoint-error sum and {t['overall_share_of_endpoint_error_cancelled']:.1%} for the table.",
        "",
        "At cutoffs 6, 6.5 and 6.7, controlled minus ordinary predicted mean gap increases of 0.00320, "
        "0.00637 and 0.00653. The fitted mean changes were small and negative for both architectures, "
        "with every interval including zero. Regenerated pairs verified that only hazard masks changed. "
        "At 12,000 updates, mean absolute gap error and mean maximum backup residual decreased in all four "
        "architecture/design groups. The extensions cover three selected blocks per design at cutoff 6.5 only, "
        "which gives a single point on each putative long-run curve.",
        "",
        "## Handoff to 04C",
        "",
        "The anchor cells below use 3,000 updates. Each cell has ten blocks. Wrong unanimity means all ten heads "
        "backed an action with positive true-game regret. Gap error is the signed fitted-minus-masked ideal gap.",
        "",
        "| Learner | Loss | Advance .005 / .020 | Wrong unanimous .005 / .020 | Policy loss .005 / .020 | Mean gap error .005 / .020 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    anchors = {
        (row["architecture"], row["loss_type"], row["huber_delta"], row["generating_p"]): row
        for row in audit["natural"]["anchor_cells"] if row["updates"] == 3000
    }
    for arch, name in (("dqn", "DQN"), ("table", "Direct table")):
        for loss, cutoff in (("huber", 1.0), ("huber", 20.0), ("mse", None)):
            low, high = (anchors[arch, loss, cutoff, p] for p in (.005, .020))
            note.append(
                f"| {name} | {_loss_name(loss, cutoff)} | {low['advances']} / {high['advances']} | "
                f"{low['wrong_unanimous']} / {high['wrong_unanimous']} | "
                f"{low['mean_policy_value_loss']:.5f} / {high['mean_policy_value_loss']:.5f} | "
                f"{low['mean_fitted_minus_masked_gap']:+.5f} / {high['mean_fitted_minus_masked_gap']:+.5f} |"
            )
    note.extend([
        "",
        "The fitted table’s gap was lower at .020 in 10/10 paired blocks for each loss. Its greedy action stayed "
        "safe at both hazards. Keep confidence, the signed gap and the chosen action as separate 04C outcomes. "
        "Freeze its initial forecasts using development archives before inspecting any fresh 04C outcomes.",
        "",
        "Historical MSE DQN advanced in 4/5 replay orders on constructed 8/800, with the half rotation alone "
        "changing the original action. On the natural .005 replicate, DQN advanced in 3/5 orders, with the half "
        "rotation and both permutations changing the original safe action. The fitted table stayed safe "
        "throughout both final-500-update diagnostics.",
        "",
        "## Checks and reproduction",
        "",
        f"The audit reconciled {reconstruction['jobs']:,} fits, {reconstruction['endpoints']:,} endpoints, "
        f"and {audit['natural']['scores_checked']:,} independent exact natural scores. It verified both source "
        "hashes for the historical check by reconstructing the original two-line assertion in memory. "
        "The old 1e-7 absolute tolerance applied only to each historical tail’s final gap versus its archived "
        "endpoint. The revised tolerance is 2 × heads × float32 epsilon × max(1, max absolute start Q). "
        f"{reconstruction['historical_tail_endpoints_failing_original_atol']}/20 comparisons exceeded the old "
        "tolerance. The maximum difference was 9.54e-7. Every saved tail value and classification reproduced. "
        "The frozen primary estimates, intervals and actions reproduced exactly.",
        "",
        "- [Input hashes](inputs_sha256.csv) · [Audit summary](audit.json) · "
        "[Historical tolerance rows](historical_tail_tolerance.csv) · [Near-zero gaps](precision_near_zero.csv)",
        "- [Block forecast scores](pairing_blocks.csv) · [Cutoff counts](pairing_by_cutoff.csv) · "
        "[Mismatch matrix](pairing_mismatch_matrix.csv)",
        "- [Controlled cutoff pairs](controlled_cutoff_response_blocks.csv) · "
        "[Controlled minus ordinary pairs](controlled_minus_ordinary_blocks.csv) · "
        "[Continuations](continuation_response_blocks.csv)",
        "- [Full natural policy scoring](natural_policy_scores.csv) · "
        "[Paired natural anchors](natural_anchor_block_pairs.csv) · [Historical orders](historical_order_runs.csv)",
        "",
        "Run from the repository root with a fresh output path.",
        "",
        "```sh",
        audit["command"],
        "```",
        "",
    ])
    path.write_text("\n".join(note), encoding="utf-8")
