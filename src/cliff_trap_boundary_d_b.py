"""Reproduce the ideal-boundary and finite-sweep evidence for the 04D review."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from scripts.run_cliff_trap_boundary_b2 import _verify_frozen_primary
from src.cliff_trap_boundary import StartBoundary
from src.cliff_trap_boundary_b_analysis import analyze_crossings, group_rows, write_rows
from src.cliff_trap_boundary_b_inputs import assert_coupling, describe_input, generate_input
from src.cliff_trap_boundary_b2_archive import (
    ROOT, read_csv, read_json, require_equal, require_keys, sha256,
    start_decision, unique_index,
)
from src.cliff_trap_boundary_b2_handoff import audit_handoff
from src.cliff_trap_boundary_b2_pairing import audit_pairing
from src.cliff_trap_boundary_b2_responses import audit_responses
from src.cliff_trap_boundary_checks import _switch_checks
from src.cliff_trap_boundary_d_b_archive import read_relocated_archive
from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap


BLOCK_FIELDS = (
    "job_id", "dataset_id", "arm", "block", "architecture", "mask_design", "loss_type",
    "huber_delta", "order", "updates", "evaluation_probability", "generating_p", "requested_count",
    "event_count", "hazard_count", "data_seed", "model_seed", "replay_seed", "dataset_sha256",
    "mask_sha256", "schedule_sha256", "fitted_gap", "pooled_gap", "masked_gap", "fitted_action",
    "pooled_action", "masked_action", "fitted_advance_votes", "masked_advance_votes",
    "fitted_confidence", "masked_confidence", "empirical_backup_residual_max",
)
REPRODUCED_B2_TABLES = (
    ("pairing_summary", "forecast_summary"), ("pairing_blocks", "forecast_blocks"),
    ("pairing_decisions", "forecast_decisions"), ("pairing_by_cutoff", "forecast_by_cutoff"),
    ("pairing_mismatch_matrix", "forecast_mismatch_matrix"),
    ("controlled_cutoff_response_summary", "controlled_response_summary"),
    ("controlled_cutoff_response_blocks", "controlled_response_blocks"),
    ("controlled_minus_ordinary_summary", "mask_replacement_summary"),
    ("controlled_minus_ordinary_blocks", "mask_replacement_blocks"),
    ("continuation_response_blocks", "continuation_response_blocks"),
    ("continuation_response_summary", "continuation_response_summary"),
    ("historical_order_runs", "replay_order_blocks"), ("historical_order_by_case", "replay_order_cases"),
)


def _verify_sha(path: Path, expected: str) -> str:
    digest = sha256(path)
    require_equal(digest, expected, f"{path.name} SHA-256")
    return digest


def _boundary_rows(a: Path, output: Path) -> dict:
    audit = read_json(a / "audit.json")
    for source, digest in audit["source_sha256"].items():
        _verify_sha(ROOT / source, digest)
    boundary = StartBoundary.from_game(make_cliff_trap(loss_distribution="constant"))
    switches = _switch_checks(boundary)
    summary = audit["numerical_boundary"]
    require_equal(switches, summary["switches"], "04A archived analytical and numerical switches")
    require_equal(read_csv(a / "switches.csv"), [
        {key: "" if value is None else str(value) for key, value in row.items()} for row in switches
    ], "04A switch rows")
    curve = read_csv(a / "cutoff_curve.csv")
    unique_index(curve, lambda row: float(row["cutoff"]), "04A cutoff curve")
    mse_switch = boundary.switch_probability(None)
    boundary_rows = []
    for row in curve:
        cutoff, archived = float(row["cutoff"]), float(row["switch_probability"])
        predicted = boundary.switch_probability(cutoff)
        require_equal(predicted, archived, "04A analytical cutoff curve")
        boundary_rows.append({"cutoff": cutoff, "switch_probability": predicted,
                              "mse_switch_probability": mse_switch})
    write_rows(output / "B_boundaries.csv", boundary_rows)
    write_rows(output / "B_switch_checks.csv", switches)
    return {"freeze_head": audit["head"], "source_hashes_verified": len(audit["source_sha256"]),
            "mse_probability": mse_switch, "huber1_probability": boundary.switch_probability(1.0),
            "huber20_probability": boundary.switch_probability(20.0),
            "pooled_cutoff_at_p020": boundary.switch_cutoff(.020).cutoff,
            "recomputed_switches": len(switches), "curve_points": len(curve),
            "largest_numeric_switch_error": max(row["absolute_error"] for row in switches),
            "archived_grid_only": summary["fixed_point_grid"],
            "archived_grid_tolerances": summary["absolute_tolerances"]}


def _fixed_mismatches(a: Path, fixed: Path, tie_atol: float, output: Path) -> dict:
    starts = unique_index(read_csv(a / "fixed_start_comparisons.csv"),
                          lambda r: r["run_id"], "04A forecast starts")
    heads = unique_index(read_csv(a / "fixed_head_comparisons.csv"),
                         lambda r: (r["run_id"], int(r["head"])), "04A forecasts by head")
    require_keys(heads, ((run_id, head) for run_id in starts for head in range(10)), "04A ten-head support")
    games = unique_index(read_csv(fixed / "evaluations.csv"),
                         lambda r: (r["run_id"], float(r["evaluation_probability"])), "01 scoring games")
    require_keys({run_id for run_id, _ in games}, starts, "01/04A unique fit IDs")
    predictions: dict[str, list[int]] = defaultdict(list)
    with np.load(fixed / "predictions.npz", allow_pickle=False) as archive:
        keys = list(zip(archive["run_id"].tolist(), archive["evaluation_probability"].tolist(), strict=True))
        actual = unique_index(range(len(keys)), keys.__getitem__, "01 predictions by scoring game")
        require_keys(actual, games, "01 scoring tables and predictions")
        q_saved = archive["q_samples"]
        for (run_id, _), pos in actual.items():
            predictions[run_id].append(pos)
    results = []
    for run_id, row in starts.items():
        positions = predictions[run_id]
        require_equal(len(positions), 1 if row["arm"] == "natural" else 2, f"{run_id} scoring games")
        q = q_saved[positions[0]]
        np.testing.assert_array_equal(q_saved[positions], np.broadcast_to(q, q_saved[positions].shape),
                                      err_msg=f"{run_id} repeated predictions across scoring games")
        masked_q = []
        empirical_rates = []
        for head, fitted_q in enumerate(q):
            record = heads[run_id, head]
            np.testing.assert_array_equal(fitted_q, json.loads(record["learned_q"]), err_msg=run_id)
            support = np.asarray(json.loads(record["masked_coverage_by_state_action"]))
            if support.shape != (4, 2) or not (support > 0).all() or record["masked_supported"] != "True":
                raise ValueError(f"unsupported 04A head: {run_id}/{head}")
            masked_q.append(json.loads(record["masked_q"]))
            empirical_rates.append(float(record["masked_empirical_probability"]))
        fitted = start_decision(q, 0.)
        masked = start_decision(np.asarray(masked_q), tie_atol)
        pooled = start_decision(np.asarray(json.loads(row["pooled_q"])), tie_atol)
        for label, decision in (("learned", fitted), ("masked", masked), ("pooled", pooled)):
            require_equal(float(row[f"{label}_start_gap"]), decision["gap"], f"{run_id} {label} gap")
            require_equal(int(row[f"{label}_start_action"]), decision["action"], f"{run_id} {label} action")
        if fitted["action"] != masked["action"] and row["loss"] == "mse":
            fields = ("run_id", "dataset_id", "arm", "loss", "huber_delta", "unique_catastrophes",
                      "unique_hazard_visits", "true_probability", "pooled_empirical_probability",
                      "replay_catastrophe_frequency")
            results.append({**{field: row[field] for field in fields}, "scoring_games": len(positions),
                            **{f"{name}_{field}": decision[field]
                               for name, decision in (("fitted", fitted), ("masked", masked), ("pooled", pooled))
                               for field in ("action", "gap", "advance_votes")},
                            "minimum_head_empirical_rate": min(empirical_rates),
                            "maximum_head_empirical_rate": max(empirical_rates)})
    selected = {row["dataset_id"]: (row["masked_action"], row["fitted_action"]) for row in results}
    require_equal(selected, {"constructed_n800_k8": (0, 1), "natural_p0.005_n800_r4": (1, 0)},
                  "04A opposite MSE mismatches")
    write_rows(output / "B_fixed_mse_mismatches.csv", results)
    return {"prediction_units": len(starts), "head_rows": len(heads), "scoring_games": len(games),
            "multi_game_repeated_predictions_verified": len(games) - len(starts), "mismatches": results}


def _block_rows(rows: list[dict]) -> list[dict]:
    return [{**{field: row[field] for field in BLOCK_FIELDS},
             "fitted_minus_pooled_gap": row["fitted_gap"] - row["pooled_gap"],
             "fitted_minus_masked_gap": row["fitted_gap"] - row["masked_gap"]} for row in rows]


def _gap_spread(rows: list[dict]) -> dict:
    results = {"blocks": len(rows)}
    for label in ("pooled", "masked", "fitted"):
        gaps = np.asarray([row[f"{label}_gap"] for row in rows])
        lower, median, upper = np.quantile(gaps, [.10, .50, .90])
        results.update({f"{label}_advances": sum(row[f"{label}_action"] for row in rows),
                        f"{label}_gap_mean": float(gaps.mean()), f"{label}_gap_p10": float(lower),
                        f"{label}_gap_median": float(median), f"{label}_gap_p90": float(upper)})
    for label in ("pooled", "masked"):
        errors = np.asarray([row["fitted_gap"] - row[f"{label}_gap"] for row in rows])
        results.update({f"{label}_fitting_signed_error_mean": float(errors.mean()),
                        f"{label}_fitting_absolute_error_mean": float(np.abs(errors).mean())})
    return results


def _write_sweeps(rows: list[dict], rechecked_scores: Path, output: Path) -> dict:
    final = [row for row in rows if row["updates"] == 3000]
    cutoff = _block_rows([row for row in final if row["arm"] in ("primary", "controlled")])
    keys = ("architecture", "mask_design", "huber_delta")
    cells = [{**dict(zip(keys, group, strict=True)), **_gap_spread(cell)}
             for group, cell in sorted(group_rows(cutoff, keys).items())]
    require_equal(len(cutoff), 360, "04B cutoff block rows")
    require_equal(len(cells), 18, "04B cutoff cells")
    write_rows(output / "B_cutoff_blocks.csv", cutoff)
    write_rows(output / "B_cutoff_cells.csv", cells)

    events = _block_rows([row for row in final if row["arm"] == "event_count"])
    keys = ("architecture", "loss_type", "huber_delta", "requested_count")
    cells = [{**dict(zip(keys, group, strict=True)), **_gap_spread(cell)}
             for group, cell in group_rows(events, keys).items()]
    require_equal(len(events), 340, "04B event sweep rows")
    write_rows(output / "B_event_sweep_blocks.csv", events)
    write_rows(output / "B_event_sweep_cells.csv", cells)

    scored = unique_index(read_csv(rechecked_scores), lambda r: (r["job_id"], int(r["updates"]), r["estimator"]),
                          "04B rescored games")
    natural = _block_rows([row for row in final if row["arm"] == "natural"])
    for row in natural:
        for prefix, estimator in (("fitted", "learned"), ("pooled", "pooled"), ("masked", "masked")):
            game = scored[row["job_id"], row["updates"], estimator]
            require_equal(float(game["generating_p"]), row["evaluation_probability"], "04B natural evaluation game")
            for field in ("start_correct", "start_action_regret", "policy_value_loss"):
                row[f"{prefix}_{field}"] = game[field] == "True" if field == "start_correct" else float(game[field])
    keys = ("architecture", "loss_type", "huber_delta", "generating_p", "evaluation_probability")
    cells = []
    for group, cell in group_rows(natural, keys).items():
        observed = np.asarray([row["event_count"] for row in cell])
        cells.append({**dict(zip(keys, group, strict=True)), **_gap_spread(cell),
                      "minimum_observed_events": int(observed.min()), "maximum_observed_events": int(observed.max()),
                      "mean_observed_events": float(observed.mean()),
                      **{f"{prefix}_correct": sum(row[f"{prefix}_start_correct"] for row in cell)
                         for prefix in ("fitted", "pooled", "masked")},
                      **{f"{prefix}_mean_policy_loss": float(np.mean([row[f"{prefix}_policy_value_loss"] for row in cell]))
                         for prefix in ("fitted", "pooled", "masked")}})
    require_equal(len(natural), 300, "04B natural sweep rows")
    write_rows(output / "B_natural_sweep_blocks.csv", natural)
    write_rows(output / "B_natural_sweep_cells.csv", cells)
    return {"cutoff_rows": len(cutoff), "event_sweep_rows": len(events), "natural_sweep_rows": len(natural),
            "scope": "Forced counts describe training evidence only; natural predictions are scored at generating p."}


def leave_one_block_out(rows: list[dict], field: str) -> list[dict]:
    """Report mean changes on dropping one of the complete paired blocks."""
    blocks = unique_index(rows, lambda row: row["block"], "influence blocks")
    if len(blocks) < 2:
        raise ValueError("leave-one-block-out requires at least two paired blocks")
    values = np.asarray([row[field] for row in blocks.values()], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("leave-one-block-out requires finite block differences")
    mean = float(values.mean())
    dropped_means = (values.sum() - values) / (len(values) - 1)
    return [{"omitted_block": block, "metric": field, "omitted_value": float(value), "full_mean": mean,
             "mean_without_block": float(dropped), "influence_on_mean": mean - float(dropped)}
            for block, value, dropped in zip(blocks, values, dropped_means, strict=True)]


def _influence(path: Path, output: Path) -> None:
    rows = read_csv(path)
    results = []
    for architecture in ("dqn", "table"):
        subset = [row for row in rows if row["architecture"] == architecture]
        for field in ("fitted_change", "response_error"):
            scores = [{"block": int(row["block"]), field: float(row[field])} for row in subset]
            results.extend({"architecture": architecture, **result} for result in leave_one_block_out(scores, field))
    write_rows(output / "B_controlled_block_influence.csv", results)


def _verify_sweeps(protocol: dict) -> dict:
    """Reconstruct each distinct replay input before checking the sweep links."""
    fields = ("dataset_id", "mask_design", "order", "max_updates", "data_seed", "replay_seed")
    jobs = protocol["jobs"]
    datasets, schedules = {}, {}
    for group in group_rows(jobs, fields).values():
        reference = group[0]
        expected = describe_input(generate_input(reference, datasets, schedules), reference["checkpoints"])
        for job in group:
            for name, value in expected.items():
                require_equal(job[name], value, f"{job['job_id']} regenerated {name}")
    checks = assert_coupling(jobs, datasets)
    require_equal(checks, protocol["coupling_checks"], "04B reconstructed sweep coupling")
    return {**checks, "datasets_regenerated": len(datasets), "jobs_compared": len(jobs)}


def _linear_rescore(verified, b: Path, independent_scores: Path) -> float:
    """Check the natural scores by enumerating all 16 deterministic policies."""
    config = read_json(b / "resolved_config.json")["environment"]
    positions = unique_index(range(len(verified.arrays["job_id"])), lambda i: (
        str(verified.arrays["job_id"][i]), int(verified.arrays["updates"][i]),
    ), "04B linear-rescore indices")
    games, max_error = {}, 0.
    for row in read_csv(independent_scores):
        p = float(row["generating_p"])
        if p not in games:
            game = make_cliff_trap(**{**config, "catastrophe_prob": p})
            games[p] = (game, *enumerate_expected_return(game))
        game, oracle_q, oracle_values = games[p]
        fitted = row["estimator"] == "learned"
        q_field = {"learned": "q_samples", "pooled": "pooled_q", "masked": "masked_q"}[row["estimator"]]
        q = verified.arrays[q_field][positions[row["job_id"], int(row["updates"])]]
        q = q.mean(axis=0) if q.ndim == 3 else q
        atol = 0. if fitted else verified.protocol["analysis"]["ideal_tie_atol"]
        policy = (q[:4, 1] - q[:4, 0] > atol).astype(int)
        value = float(linear_policy_values(game, policy)[0])
        regret = max(0., float(oracle_values[0] - oracle_q[0, policy[0]]))
        loss = max(0., float(oracle_values[0] - value))
        require_equal(int(row["scored_start_action"]), int(policy[0]), "04B rescored first action")
        require_equal(row["start_correct"], str(regret <= 1e-8), "04B rescored correctness")
        expected = [float(row[field]) for field in ("policy_start_value", "start_action_regret", "policy_value_loss")]
        error = max(abs(old - new) for old, new in zip(expected, (value, regret, loss), strict=True))
        max_error = max(error, max_error)
    if max_error > 1e-8:
        raise ValueError(f"04B numerical natural score check exceeded frozen tolerance: {max_error}")
    return max_error


def _portable_path(path: Path, roots: dict[str, Path]) -> tuple[str, str]:
    for name, root in roots.items():
        if path.is_relative_to(root):
            return name, path.relative_to(root).as_posix()
    return "repository", path.relative_to(ROOT).as_posix()


def run_b(a: Path, b: Path, b2: Path, output: Path, *, fixed: Path | None = None) -> dict:
    """Validate 04A, 04B and 04B2 against their saved designs and source hashes."""
    a, b, b2, output = (root.resolve() for root in (a, b, b2, output))
    protocol = read_json(b / "protocol.json")
    fixed = (ROOT / protocol["fixed_archive"] if fixed is None else fixed).resolve()
    fixed_original = ROOT / protocol["fixed_archive"]
    a_original = ROOT / protocol["04a_archive"]
    linked_hashes = {}
    for name, digest in protocol["archive_sha256"].items():
        role, relative = _portable_path(ROOT / name, {"04A": a_original, "fixed": fixed_original})
        require_equal(role in {"04A", "fixed"}, True, "04B linked archive role")
        linked_hashes[name] = _verify_sha({"04A": a, "fixed": fixed}[role] / relative, digest)
    boundaries = _boundary_rows(a, output)
    fixed_mismatches = _fixed_mismatches(a, fixed, protocol["analysis"]["ideal_tie_atol"], output)

    verified = read_relocated_archive(b, fixed, linked_hashes)
    coupling = _verify_sweeps(verified.protocol)
    settings = verified.protocol["analysis"]
    primary = [row for row in verified.rows if row["arm"] == "primary" and row["updates"] == settings["primary_update"]]
    _verify_frozen_primary(primary, b, settings)
    historical_audit = read_json(b2 / "audit.json")
    require_equal(json.loads(json.dumps(verified.checks)), {
        name: historical_audit["reconstruction"][name] for name in verified.checks
    }, "04B2 reconstructed result checks")
    for source, digest in historical_audit["source_sha256"].items():
        _verify_sha(ROOT / source, digest)
    b2_manifest = b2 / historical_audit["input_fingerprints"]["list"]
    _verify_sha(b2_manifest, historical_audit["input_fingerprints"]["list_sha256"])
    historical_inputs = unique_index(read_csv(b2_manifest), lambda row: row["path"], "04B2 input checksums")
    require_equal(len(historical_inputs), historical_audit["input_fingerprints"]["files"], "04B2 historical input count")
    expected = {}
    for original, digest in verified.hashes.items():
        candidate = Path(original)
        if candidate.is_relative_to(b):
            candidate = ROOT / historical_audit["archive"] / candidate.relative_to(b)
        expected[candidate.relative_to(ROOT).as_posix()] = digest
    require_equal({name: row["sha256"] for name, row in historical_inputs.items()}, expected, "04B2 audited inputs")
    require_equal(verified.published_primary, historical_audit["frozen_primary"], "04B frozen primary results")
    require_equal(verified.checks["historical_tail_endpoints_failing_original_atol"], 8, "04B rounding exceedances")
    changed_actions = sum(row["tail_action"] != row["endpoint_action"] for row in verified.historical_checks)
    require_equal(changed_actions, 0, "04B rounding classification changes")
    write_rows(output / "B_historical_tail_tolerance.csv", verified.historical_checks)
    require_equal(read_csv(b2 / "historical_tail_tolerance.csv"), read_csv(output / "B_historical_tail_tolerance.csv"),
                  "04B2 historical rounding audit")
    copyfile(b / "analysis_provenance.json", output / "B_rounding_amendment.json")

    with TemporaryDirectory(prefix="boundary-d-b-") as folder:
        stage = Path(folder)
        pairing = audit_pairing(primary, b / "analysis/ordinary_k16_primary_blocks.csv", settings, stage)
        responses = audit_responses(verified.rows, verified.protocol, stage, archive=b)
        handoff = audit_handoff(verified.rows, verified.arrays, b, stage)
        linear_score_error = _linear_rescore(verified, b, stage / "natural_policy_scores.csv")
        crossings = analyze_crossings([{**row, "learned_gap": row["fitted_gap"]} for row in verified.rows], stage)
        for name, result in (("pairing", pairing), ("paired_gap_responses", responses), *handoff.items()):
            require_equal(result, historical_audit[name], f"04B2 {name} summary")
        for name, target in REPRODUCED_B2_TABLES:
            _verify_sha(stage / f"{name}.csv", sha256(b2 / f"{name}.csv"))
            copyfile(stage / f"{name}.csv", output / f"B_{target}.csv")
        for name in ("crossing_brackets", "crossing_groups", "crossing_summary"):
            # Order is an archive property; compare keyed rows including the original grid order.
            prior, new = read_csv(b / "analysis" / f"{name}.csv"), read_csv(stage / f"{name}.csv")
            require_equal(prior, new, f"04B archived {name}")
            copyfile(stage / f"{name}.csv", output / f"B_{name}.csv")
        sweeps = _write_sweeps(verified.rows, stage / "natural_policy_scores.csv", output)
        _influence(stage / "controlled_cutoff_response_blocks.csv", output)

    roots = {"04A": a, "04B": b, "04B2": b2, "fixed": fixed}
    input_hashes = {
        _portable_path(Path(path), {**roots, "04A": a_original, "fixed": fixed_original}): val
        for path, val in verified.hashes.items()
    }
    input_hashes["04A", "cutoff_curve.csv"] = sha256(a / "cutoff_curve.csv")
    for name in ("crossing_brackets", "crossing_groups", "crossing_summary"):
        path = f"analysis/{name}.csv"
        input_hashes["04B", path] = sha256(b / path)
    for name in ("audit.json", b2_manifest.name, "historical_tail_tolerance.csv",
                 *(f"{name}.csv" for name, _ in REPRODUCED_B2_TABLES)):
        input_hashes["04B2", name] = sha256(b2 / name)
    sources = {**read_json(a / "audit.json")["source_sha256"], **historical_audit["source_sha256"]}
    for source, digest in sources.items():
        input_hashes["repository", source] = digest
    write_rows(output / "B_input_hashes.csv", [
        {"root": role, "path": path, "sha256": digest}
        for (role, path), digest in sorted(input_hashes.items())
    ])
    return {"boundaries": boundaries, "fixed_mismatches": fixed_mismatches, "pairing": pairing,
            "controlled_response": responses, "historical": handoff["historical_order"],
            "natural_verification": {key: value for key, value in handoff["natural"].items()
                                     if key not in {"anchor_cells", "anchor_pairs"}},
            "natural_score_maximum_error_vs_linear_solve": linear_score_error,
            "crossing_rows": crossings["bracket_rows"], "crossing_groups": crossings["group_rows"],
            "sweeps": sweeps, "verification": {**verified.checks, "tail_action_changes": changed_actions,
                "freeze_head": protocol["git_head"], "protocol_sha256": sha256(b / "protocol.json"),
                "historical_b2_input_hashes_verified": len(expected), "frozen_primary_rows": len(primary),
                "sweep_coupling": coupling,
                "inputs_relied_on_summaries": ["04A numerical grid and maximum oracle discrepancies (04A audit)",
                    "04A stored ideal per-head Q and support (checked against forecast aggregates)",
                    "04B fixed common cutoff (frozen 04B protocol, simulated before outcomes)"],
            }}
