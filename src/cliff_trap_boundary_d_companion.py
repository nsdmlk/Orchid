"""Verify the archived counting and online context for the Cliff-Trap evidence audit."""
from __future__ import annotations

import csv
import hashlib
import json
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.analyze_cliff_trap_confirmation import paired_interval, summarize
from scripts.run_cliff_trap_counting_reference import compare_archive, summarize as summarize_counting
from src.cliff_trap_boundary_fixed import INPUT_FILES, _check_csv, _learned_q, _regenerate, _score
from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values
from src.cliff_trap_boundary_online import (
    PANEL_RUNS, TOLERANCE, _final_policy, _read_online, _run_key,
    _validate_metrics, _verify_contrasts, exact_binomial_interval,
)
from src.counting_reference_fixed import load_fixed
from src.counting_reference_online import load_online


P = (.005, .008, .010, .020)
COUNTING_HISTORY = ("source", "history_id", "endpoint")
COUNTING_GAME = (*COUNTING_HISTORY, "evaluation_probability")
COUNTING_LEARNER = (*COUNTING_GAME, "run_id", "learner_loss")
COUNTING_SUMMARY = (
    "source", "arm", "endpoint", "evaluation_probability", "learner_loss", "history_subset",
)
PLOT_GROUPS = ("No visits", "Visits, no events", "At least one event")


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _index(rows: list[dict], fields: tuple[str, ...]) -> dict:
    indexed = {}
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        if key in indexed:
            raise ValueError(f"Duplicate {fields}: {key}")
        indexed[key] = row
    return indexed


def _match_table(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    archived = _index(_rows(path), fields)
    derived = _index(rows, fields)
    if archived.keys() != derived.keys():
        raise ValueError(f"{path.name}: keys differ from reconstructed rows")
    for key, row in derived.items():
        _check_csv(archived[key], row, f"{path.name}/{key}")


def _verify_fixed(root: Path, archive) -> tuple[list[Path], dict]:
    manifest = _json(root / "manifest.json")
    completed = _index(manifest["completed_datasets"], ("dataset_id",))
    schedule = {name: manifest["variants"]["mse"][name] for name in ("n_heads", "mask_prob", "batch_size")}
    if any(any(variant[key] != value for key, value in schedule.items())
           for variant in manifest["variants"].values()):
        raise ValueError("Fixed replay variants disagree on the schedule settings")
    jobs = _index(manifest["jobs"], ("dataset_id",))
    if jobs.keys() != completed.keys() or len(jobs) != 24:
        raise ValueError("Expected 24 complete fixed datasets")
    for key, job in jobs.items():
        _regenerate(job, manifest, completed[key], schedule)

    runs = _index(_rows(root / "runs.csv"), ("run_id",))
    expected_runs = {(run_id,) for run_id in manifest["completed_runs"]}
    if runs.keys() != expected_runs or len(runs) != len(manifest["completed_runs"]):
        raise ValueError("Fixed replay run keys disagree with the manifest")
    evals = _index(_rows(root / "evaluations.csv"), ("run_id", "evaluation_probability"))
    with np.load(root / "predictions.npz", allow_pickle=False) as file:
        predictions = dict(file)
    keys, by_run = {}, {}
    for i, (run_id, probability) in enumerate(zip(
        predictions["run_id"], predictions["evaluation_probability"], strict=True,
    )):
        key = str(run_id), str(float(probability))
        if key in keys:
            raise ValueError(f"Duplicate fixed replay Q prediction for {key}")
        keys[key] = i
        by_run.setdefault(str(run_id), []).append(i)
    if keys.keys() != evals.keys() or set(by_run) != {key[0] for key in runs}:
        raise ValueError("Fixed replay evaluations and Q predictions disagree on keys")

    mechanics = archive.histories[0].mechanics
    games = {}
    for p in manifest["true_probabilities"]:
        game = mechanics.make_game(p)
        games[p] = (game, *enumerate_expected_return(game))
    for run_id, indices in by_run.items():
        run = runs[(run_id,)]
        _check_csv(run, completed[(run["dataset_id"],)], run_id)
        heads = _learned_q(predictions, indices, run, run_id)
        if heads.shape != (schedule["n_heads"], mechanics.corridor_length + 1, 2):
            raise ValueError(f"{run_id}: unexpected fixed replay head table shape")
        q = heads.mean(axis=0)
        policy = q.argmax(axis=1)
        start = int(policy[0])
        votes = np.bincount(heads[:, 0].argmax(axis=1), minlength=2)
        _check_csv(run, {"start_advance_q_gap": float(q[0, 1] - q[0, 0])}, run_id)
        for i in indices:
            p = float(predictions["evaluation_probability"][i])
            _check_csv(evals[(run_id, str(p))], {
                **_score(*games[p], policy.tolist()), "start_action": start,
                "start_safe_votes": int(votes[0]), "start_advance_votes": int(votes[1]),
                "start_confidence": float(votes[start] / len(heads)),
            }, f"{run_id}/p={p:g}")
    return [root / name for name in INPUT_FILES], {
        "unique_datasets": len(jobs), "verified_replay_schedules": len(jobs),
        "learner_predictions": len(by_run), "evaluation_games": len(keys),
        "constructed_datasets_excluded_from_natural_accuracy": 4,
    }


@cache
def _oracle(mechanics, probability: float):
    game = mechanics.make_game(probability)
    return game, *enumerate_expected_return(game)


def _verify_pilot_policies(root: Path, archive) -> int:
    histories = {(row.history_id, row.endpoint): row for row in archive.histories}
    learners = {(row.run_id, row.endpoint): row for row in archive.learners}
    verified = 0
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            for i, episode in enumerate(payload["episode"]):
                key = path.stem, str(episode)
                learner = learners[key]
                policy = payload["q_samples"][i].mean(axis=0).argmax(axis=1)
                game = _oracle(histories[key].mechanics, learner.evaluation_probability)
                scored = _score(*game, policy.tolist())
                if policy[0] != learner.start_action or scored["start_correct"] != learner.start_correct:
                    raise ValueError(f"{path.name}/{episode}: pilot decision differs from the independent solve")
                np.testing.assert_allclose(
                    [scored["start_action_regret"], scored["policy_value_loss"]],
                    [learner.start_action_regret, learner.policy_value_loss], rtol=0, atol=TOLERANCE,
                )
                verified += 1
    return verified


def _verify_counting_scores(scores: list[dict], histories: list) -> int:
    mechanics = {(h.source, h.history_id, h.endpoint): h.mechanics for h in histories}
    verified = 0
    for row in scores:
        if row["abstained"]:
            if row["N"] != 0 or row["reference_policy"] is not None:
                raise ValueError("Counting abstention must be an undefined policy with no visits")
            continue
        game, optimal_q, optimal_v = _oracle(
            mechanics[tuple(row[name] for name in COUNTING_HISTORY)], row["evaluation_probability"],
        )
        policy = np.array(json.loads(row["reference_policy"]))
        expected = (
            optimal_v[0] - optimal_q[0, policy[0]],
            optimal_v[0] - linear_policy_values(game, policy)[0],
        )
        np.testing.assert_allclose(expected, (
            row["reference_start_action_regret"], row["reference_policy_value_loss"],
        ), atol=TOLERANCE, rtol=0)
        if bool(expected[0] <= TOLERANCE) != row["reference_start_correct"]:
            raise ValueError("Counting correctness disagrees with the independent policy solve")
        verified += 1
    return verified


def _old_online_finals(root: Path, audit_root: Path, audit: dict) -> tuple:
    """Use the frozen 04A audit only for unavailable panel-root Task 03 Q arrays."""
    audit_path = audit_root / "audit.json"
    audit_model = audit["confirmation"]
    index_path = root / "analysis/run_index.csv"
    checkpoints_path = root / "analysis/checkpoints.csv"
    index = _index(_rows(index_path), ("panel", "run_id"))
    checkpoint_rows = _rows(checkpoints_path)
    audited = _index(checkpoint_rows, ("panel", "run_id", "episode"))
    final_rows = {key: row for key, row in audited.items() if row["episode"] == "1000"}
    protocol_file = root / "protocol.json"
    protocol = _json(protocol_file)
    digest = _sha256(protocol_file)
    study = _json(root / "manifest.json")
    if study["status"] != "complete" or study["provenance"]["protocol_sha256"] != digest:
        raise ValueError("Task 03 study manifest differs from the frozen protocol")
    counts = {"runs": 260, "decisions": 1560, "metric_rows": 3120}
    if any(audit_model[name] != value for name, value in counts.items()):
        raise ValueError("Task 03 summary fallback requires the complete 04A audit")
    paths = [audit_path, index_path, checkpoints_path, protocol_file, root / "manifest.json",
             root / "PROTOCOL.md"]
    finals, missing = [], []
    decisions = metric_rows = 0
    for panel, expected in PANEL_RUNS.items():
        manifest_path = root / panel / "manifest.json"
        manifest = _json(manifest_path)
        jobs = protocol["panels"][panel]["jobs"]
        metrics = root / panel / "metrics.csv"
        rows = _rows(metrics)
        expected_ids = {job["run_id"] for job in jobs}
        if (len(jobs) != expected or len(expected_ids) != expected or manifest["jobs"] != jobs
                or manifest["status"] != "complete"
                or set(manifest["completed_runs"]) != expected_ids
                or len(manifest["completed_runs"]) != expected
                or manifest["provenance"]["protocol_sha256"] != digest):
            raise ValueError(f"Task 03/{panel}: invalid frozen job list")
        panel_decisions = _validate_metrics(rows, jobs, panel, audited)
        decisions += len(panel_decisions)
        metric_rows += len(rows)
        paths.extend([manifest_path, metrics])
        for job in jobs:
            identity = _run_key(job, panel)
            run_id, episode = identity["run_id"], identity["episode"]
            indexed = index.pop((panel, run_id))
            _check_csv(indexed, identity, f"Task 03/{panel}/{run_id}")
            path = root / panel / f"{run_id}.npz"
            key = (panel, run_id, str(episode))
            if path.resolve() != (index_path.parent / indexed["audit_path"]).resolve():
                raise ValueError(f"Task 03/{panel}/{run_id}: wrong audit path")
            if path.is_file():
                if _sha256(path) != indexed["audit_sha256"]:
                    raise ValueError(f"Task 03/{panel}/{run_id}: audit hash mismatch")
                paths.append(path)
                result = _final_policy(path, job, identity, panel_decisions[run_id, episode], final_rows[key])
            else:
                relative = f"{panel}/{path.name}"
                if audit["archive_sha256"].get(f"results/confirmation/cliff_trap_v1/{relative}") != indexed["audit_sha256"]:
                    raise ValueError(f"{relative}: no 04A SHA-256 confirmation for the unavailable audit")
                archived = final_rows[key]
                result = _online_from_summary(identity, archived)
                missing.append(relative)
            finals.append(result)
    if index or audited or (len(finals), decisions, metric_rows) != (260, 1560, 3120):
        raise ValueError("Task 03 summary fallback did not recover all jobs and checkpoints")
    return protocol, finals, paths, counts, missing


def _online_from_summary(identity: dict, row: dict) -> dict:
    values = {}
    for name in (
        "start_action", "start_safe_votes", "start_advance_votes", "n_heads", "total_steps",
        "hazard_exposures", "catastrophes_seen", "first_catastrophe_step",
    ):
        values[name] = int(row[name])
    for name in (
        "start_confidence", "start_action_regret", "policy_value_loss",
        "policy_start_value", "optimal_start_value",
    ):
        values[name] = float(row[name])
    for name in ("start_correct", "start_high_confidence"):
        if row[name] not in ("True", "False"):
            raise ValueError(f"{identity['panel']}/{identity['run_id']}: invalid {name}")
        values[name] = row[name] == "True"
    action = values["start_action"]
    votes = [values["start_safe_votes"], values["start_advance_votes"]]
    heads = values["n_heads"]
    if action not in (0, 1) or heads != sum(votes) or votes[action] / heads != values["start_confidence"]:
        raise ValueError(f"{identity['panel']}/{identity['run_id']}: contradictory votes or mean-Q action")
    return {
        **identity, **values, "chosen_start_votes": votes[action], "start_unanimous": votes[action] == heads,
        "active_policy": row["active_policy"],
    }


def _verify_publication(root: Path, protocol: dict, paths: list[Path]) -> dict:
    """Check every panel marker against the published NPZ hashes without opening shard payloads."""
    run_index = _index(_rows(root / "analysis/run_index.csv"), ("panel", "run_id"))
    protocol_digest = _sha256(root / "protocol.json")
    archival_verification = root / "analysis/verification.json"
    archived = _json(archival_verification)
    if (archived["protocol_sha256"] != protocol_digest or
            archived["training_source_sha256"] != protocol["source_sha256"]):
        raise ValueError("Task 03 analysis provenance disagrees with its protocol")
    paths.append(archival_verification)
    missing_markers = []
    for panel, plan in protocol["panels"].items():
        manifest_path = root / panel / "manifest.json"
        provenance = _json(manifest_path)["provenance"]
        if (provenance["source_sha256"] != protocol["source_sha256"]
                or provenance["config_sha256"] != plan["config_sha256"]
                or provenance["budget"] != "full"):
            raise ValueError(f"{panel}: Task 03 training provenance differs from protocol")
        for job in plan["jobs"]:
            run_id = job["run_id"]
            marker_path = root / panel / "shards" / run_id / "complete.json"
            entry = run_index.pop((panel, run_id))
            indexed_path = (root / "analysis" / entry["shard_manifest_path"]).resolve()
            if marker_path.resolve() != indexed_path:
                raise ValueError(f"{panel}/{run_id}: incorrect completion marker path")
            if not marker_path.is_file():
                missing_markers.append(f"{panel}/shards/{run_id}/complete.json")
                continue
            marker = _json(marker_path)
            if (marker["job"] != job or marker["provenance"] != provenance
                    or marker["artifacts_sha256"].get(f"{run_id}.npz") != entry["audit_sha256"]):
                raise ValueError(f"{panel}/{run_id}: completion marker differs from run index")
            paths.append(marker_path)
    if run_index:
        raise ValueError("Task 03 run index contains jobs outside the protocol")
    return {"completion_markers_verified": 260 - len(missing_markers),
            "missing_completion_markers": missing_markers}


def _online_companion(root: Path, audit_root: Path | None, audit: dict | None, output: Path) -> tuple:
    missing_npz = []
    try:
        protocol, finals, paths, counts = _read_online(root)
    except FileNotFoundError as error:
        if audit_root is None or audit is None or Path(error.filename).suffix != ".npz":
            raise
        protocol, finals, paths, counts, missing_npz = _old_online_finals(root, audit_root, audit)
    markers = _verify_publication(root, protocol, paths)
    settings = protocol["analysis"]
    if settings["quantiles"] != [.025, .975] or settings["quantile_method"] != "linear":
        raise ValueError("Task 03 protocol does not match the archived bootstrap method")
    opts = {"seed": settings["bootstrap_seed"], "resamples": settings["bootstrap_resamples"]}
    _, pairs, contrasts = summarize(finals, bootstrap_seed=opts["seed"], bootstrap_resamples=opts["resamples"])
    paths.extend(_verify_contrasts(root, contrasts, pairs))
    primary = [row for row in pairs if row["endpoint"] == "primary"]
    if [row["seed"] for row in primary] != protocol["seed_allocation"]["fresh_confirmation"]:
        raise ValueError("Task 03 primary comparisons must use only the ten frozen fresh seeds")
    differences = [row["policy_value_loss_difference"] for row in primary]
    ci = paired_interval(differences, **opts)
    n_switch = sum(row["start_switch"] == "right_safe_to_left_advance" for row in primary)
    huber1 = [row for row in finals if row["panel"] == "confirmation80" and row["loss"] == "huber1"
              and row["catastrophe_prob"] == .020]
    votes = {str(t): {
        "n": len(huber1),
        "covered": sum(row["chosen_start_votes"] >= t for row in huber1),
        "wrong_and_covered": sum(row["chosen_start_votes"] >= t and not row["start_correct"] for row in huber1),
    } for t in (9, 10)}
    primary_summary = {
        "seed_pairs": len(primary), "policy_value_loss_difference": mean(differences),
        "bootstrap_ci95": list(ci), "bootstrap_settings": opts,
        "identical_observed_differences": len(set(differences)) == 1,
        "mse_safe_to_huber1_advance_n": n_switch,
        "switch_frequency_exact_ci95": list(exact_binomial_interval(n_switch, len(primary))),
        "huber1_agreement_counts": votes,
    }
    if audit is not None:
        prior = audit["confirmation"]["primary"]
        np.testing.assert_allclose(
            [primary_summary["policy_value_loss_difference"], *ci, *primary_summary["switch_frequency_exact_ci95"]],
            [prior["mean_policy_value_loss_difference"], prior["bootstrap_lower"], prior["bootstrap_upper"],
             prior["switch_fraction_ci95_lower"], prior["switch_fraction_ci95_upper"]],
            rtol=0, atol=TOLERANCE,
        )
    fresh = [row for row in contrasts if row["cohort"] == "confirmation"
             and (row["left_loss"], row["right_loss"]) == ("huber1", "mse")]
    if sorted(row["catastrophe_prob"] for row in fresh) != list(P) or any(
        row["paired_seed_n"] != 10 for row in fresh
    ):
        raise ValueError("Task 03 fresh contrasts do not cover all four frozen probabilities")
    run_index = _index(_rows(root / "analysis/run_index.csv"), ("panel", "run_id"))
    final_rows = []
    for row in finals:
        panel, run_id, seed = row["panel"], row["run_id"], row["seed"]
        cohort = "fresh_confirmation"
        if panel == "original160":
            cohort = "original_pilot_overlap_0_2" if seed < 3 else "original_seeds_3_9"
        relative = f"{panel}/{run_id}.npz"
        basis = ("task03_summary_and_04a_audit" if relative in missing_npz
                 else "saved_q_and_independent_policy_solve")
        final_rows.append({
            **row, "architecture": "dqn", "independent_unit": "paired_seed", "cohort": cohort,
            "prediction_array": f"confirmation/{relative}",
            "prediction_array_sha256": run_index[(panel, run_id)]["audit_sha256"],
            "verification_basis": basis,
        })
    fresh_pairs = [row for row in pairs if row["cohort"] == "confirmation"]
    tables = {"companion_online_final.csv": final_rows, "companion_online_fresh_pairs.csv": fresh_pairs,
              "companion_online_summary.csv": contrasts}
    for name, rows in tables.items():
        _write(output / name, rows)
    return paths, {
        "online_primary": primary_summary,
        "online_fresh_huber1_minus_mse": {f"{row['catastrophe_prob']:.3f}": {
            "paired_seed_n": row["paired_seed_n"],
            "mean_policy_value_loss_difference": row["mean_policy_value_loss_difference"],
            "ci95": [row["mean_policy_value_loss_difference_ci95_low"],
                     row["mean_policy_value_loss_difference_ci95_high"]],
        } for row in fresh},
    }, {
        **counts, **markers, "independent_final_policy_solves": len(finals) - len(missing_npz),
        "missing_panel_q_npz_using_task03_summary_and_04a_audit": missing_npz,
        "summary_dependencies": [
            "Task 03 analysis/checkpoints.csv corroborates both weighting rows at all 1560 checkpoints.",
            "Nonfinal Task 03 Q arrays are not independently rescored in 04D.",
            "Task 03 analysis/paired_seeds.csv and paired_summary.csv cross-check episode 1000 contrasts.",
            "The duplicate per-shard NPZ and metrics CSV payloads are not read. The published panel-root "
            "copies are used for final rebuilding and checked against the indexed SHA-256 and completion markers."
        ],
    }, {name: len(rows) for name, rows in tables.items()}


def _add_trace(comparisons: list[dict], pilot: Path, fixed: Path) -> list[dict]:
    pilot_jobs = _index(_json(pilot / "manifest.json")["jobs"], ("run_id",))
    fixed_runs = _index(_rows(fixed / "runs.csv"), ("run_id",))
    fixed_updates = _json(fixed / "manifest.json")["planned_updates_per_learner"]
    result = []
    for row in comparisons:
        run_id = row["run_id"]
        if row["source"] == "online":
            job = pilot_jobs[(run_id,)]
            identity = {
                "architecture": "dqn", "cohort": "pilot_0_2", "seed_or_replicate": job["seed"],
                "environment_seed": job["environment_seed"], "data_seed": None, "replay_seed": None,
                "model_seed": job["seed"], "schedule_sha256": None,
                "huber_delta": job["agent"].get("huber_delta", 1.0)
                if job["agent"]["loss_type"] == "huber" else None,
                "prediction_array": f"pilot/{run_id}.npz", "independent_unit": "online_run",
                "replay_order": "online", "updates": None,
            }
        else:
            job = fixed_runs[(run_id,)]
            identity = {
                "architecture": "dqn", "cohort": f"fixed_replay_{row['arm']}",
                "seed_or_replicate": job["replicate"], "environment_seed": None, "data_seed": job["data_seed"],
                "replay_seed": job["replay_seed"], "model_seed": job["model_seed"],
                "schedule_sha256": job["schedule_sha256"], "huber_delta": job["huber_delta"] or None,
                "prediction_array": "fixed/predictions.npz", "independent_unit": "fixed_replay_dataset",
                "replay_order": "archived fixed schedule", "updates": fixed_updates,
            }
        result.append({**row, **identity})
    return result


def _comparison_summary(rows: list[dict]) -> dict:
    covered = [row for row in rows if not row["abstained"]]
    return {
        "histories": len(rows), "covered": len(covered), "abstentions": len(rows) - len(covered),
        "zero_events_after_visits": sum(row["k"] == 0 for row in covered),
        "reference_correct_covered": sum(row["reference_start_correct"] for row in covered),
        "learner_correct_covered": sum(row["learner_start_correct"] for row in covered),
        "learner_correct_all": sum(row["learner_start_correct"] for row in rows),
        "reference_mean_policy_loss_covered": mean(row["reference_policy_value_loss"] for row in covered)
        if covered else None,
        "learner_mean_policy_loss_covered": mean(row["learner_policy_value_loss"] for row in covered)
        if covered else None,
        "learner_mean_policy_loss_all": mean(row["learner_policy_value_loss"] for row in rows) if rows else None,
    }


def _evidence_group(row: dict) -> str:
    if row["N"] == 0:
        return PLOT_GROUPS[0]
    return PLOT_GROUPS[1] if row["k"] == 0 else PLOT_GROUPS[2]


def _counting_plot(output: Path, rows: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 6.4), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.subplots(2, 2, sharey=True)
    ticks = ["No visits", "Visits,\nno events", "≥1 event"]
    styles = (("reference_mean_policy_loss_covered", "Counting", "#00736c", "o", -.12),
              ("learner_mean_policy_loss_covered", "Learner (same histories)", "#9b4a14", "s", 0),
              ("learner_mean_policy_loss_all", "Learner (no counting estimate)", "#5e5e61", "x", .12))
    for row_idx, source in enumerate(("online", "fixed_replay")):
        for col_idx, probability in enumerate((.005, .020)):
            axis = grid[row_idx, col_idx]
            selected = [row for row in rows if row["source"] == source
                        and row["evaluation_probability"] == probability]
            for field, label, color, shape, offset in styles:
                visible = [(i, row[field]) for i, row in enumerate(selected)
                           if row[field] is not None and (field != "learner_mean_policy_loss_all"
                                                          or row["covered"] == 0)]
                axis.scatter([i + offset for i, _ in visible], [loss for _, loss in visible],
                             marker=shape, color=color, label=label, s=50, zorder=3)
            axis.set_xticks(range(len(ticks)), [
                f"{label}\n(n={row['histories']})" for label, row in zip(ticks, selected, strict=True)
            ])
            label = "Online pilot (constant loss)" if source == "online" else "Natural fixed replay (MSE)"
            axis.set_title(f"{label}   p={probability:.3f}",
                           fontsize=11, loc="left")
            axis.set(xlim=(-.45, 2.45), ylim=(-.03, .79))
            if col_idx == 0:
                axis.set_ylabel("Mean expected policy loss")
            axis.grid(axis="y", color="#e4e7e8")
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.suptitle("Counting reference by observed evidence", fontsize=15, weight="bold")
    fig.savefig(output / "companion_counting.png", dpi=180)
    fig.savefig(output / "companion_counting.pdf", metadata={"CreationDate": None, "ModDate": None})


def _input_hashes(roles: dict, audit: dict | None) -> list[dict]:
    prior_roots = {
        "confirmation": "results/confirmation/cliff_trap_v1",
        "counting": "results/counting_reference/cliff_trap_v1",
        "fixed": "results/fixed_replay/cliff_trap_v1",
    }
    prior = audit["archive_sha256"] if audit is not None else {}
    rows = []
    for role, (root, paths) in sorted(roles.items()):
        for path in sorted(set(paths)):
            relative = path.relative_to(root).as_posix()
            digest = _sha256(path)
            key = f"{prior_roots[role]}/{relative}" if role in prior_roots else None
            recorded = prior.get(key)
            if recorded is not None and digest != recorded:
                raise ValueError(f"{role}/{relative}: SHA-256 differs from the 04A audit")
            rows.append({
                "archive": role, "relative_path": relative, "sha256": digest,
                "verified_against_04a": recorded is not None,
            })
    return rows


def run_companion(
    pilot: Path, fixed: Path, counting: Path, confirmation: Path, output: Path,
    *, boundary_a: Path | None = None,
) -> dict:
    """Audit both counting sources, verify Task 03, and plot groups of observed evidence."""
    pilot, fixed, counting, confirmation = (path.resolve() for path in (pilot, fixed, counting, confirmation))
    if boundary_a is not None:
        boundary_a = boundary_a.resolve()
    pilot_archive = load_online(pilot)
    pilot_solves = _verify_pilot_policies(pilot, pilot_archive)
    fixed_archive = load_fixed(fixed)
    fixed_inputs, fixed_integrity = _verify_fixed(fixed, fixed_archive)
    audit_path = boundary_a / "audit.json" if boundary_a is not None else None
    audit = _json(audit_path) if audit_path is not None else None

    predictions, scores, comparisons = [], [], []
    for archive in (pilot_archive, fixed_archive):
        predicted, scored, compared = compare_archive(archive)
        predictions.extend(predicted)
        scores.extend(scored)
        comparisons.extend(compared)
    independent_solves = _verify_counting_scores(scores, [*pilot_archive.histories, *fixed_archive.histories])

    inputs = [
        ("predictions.csv", predictions, COUNTING_HISTORY),
        ("reference_scores.csv", scores, COUNTING_GAME),
        ("learner_comparisons.csv", comparisons, COUNTING_LEARNER),
        ("summary.csv", summarize_counting(comparisons), COUNTING_SUMMARY),
    ]
    for name, rows, key in inputs:
        _match_table(counting / name, rows, key)

    counting_manifest_path = counting / "manifest.json"
    counts = {
        source: {
            name: sum(row["source"] == source for row in rows)
            for name, rows in (("predictions", predictions), ("reference_scores", scores),
                               ("learner_comparisons", comparisons))
        } for source in ("online", "fixed_replay")
    }
    manifest = _json(counting_manifest_path)
    for source, totals in counts.items():
        if any(manifest["archives"][source][key] != value for key, value in totals.items()):
            raise ValueError(f"{source}: counting totals differ from the archive manifest")

    decorated = _add_trace(comparisons, pilot, fixed)
    pilot_final = [row for row in decorated if row["source"] == "online" and row["is_final"]]
    fixed_natural = [row for row in decorated if row["arm"] == "natural"]
    pilot_constant = [row for row in pilot_final if row["loss_distribution"] == "constant"]
    fixed_mse = [row for row in fixed_natural if row["learner_loss"] == "mse"]
    if (len(pilot_final), len(fixed_mse)) != (48, 20):
        raise ValueError("Expected 48 pilot final decisions and 20 natural fixed MSE comparisons")
    strata = (
        ("pilot_final", "all_archived_laws", "all", pilot_final),
        ("pilot_final", "constant", "all", pilot_constant),
        ("fixed_natural", "constant", "mse", fixed_mse),
        ("fixed_natural", "constant", "huber1",
         [row for row in fixed_natural if row["learner_loss"] == "huber"]),
        ("fixed_natural", "constant", "huber20",
         [row for row in fixed_natural if row["learner_loss"] == "huber_wide"]),
    )
    summary = []
    for cohort, distribution, learner, pool in strata:
        for p in ("all", .005, .020):
            selected = [row for row in pool if p == "all" or row["evaluation_probability"] == p]
            summary.append({
                "cohort": cohort, "loss_distribution": distribution, "learner": learner,
                "evaluation_probability": p, **_comparison_summary(selected),
            })
    plot = [{
        "source": source, "learner": learner, "loss_distribution": "constant",
        "evaluation_probability": p, "observed_evidence": group,
        **_comparison_summary([row for row in pool if row["evaluation_probability"] == p
                               and _evidence_group(row) == group]),
    } for source, learner, pool in (("online", "all", pilot_constant), ("fixed_replay", "mse", fixed_mse))
        for p in (.005, .020) for group in PLOT_GROUPS]
    _counting_plot(output, plot)

    online_inputs, online, online_integrity, online_tables = _online_companion(confirmation, boundary_a, audit, output)
    roles = {
        "pilot": (pilot, [pilot / "metrics.csv", pilot / "manifest.json", *pilot.glob("*.npz")]),
        "fixed": (fixed, fixed_inputs),
        "counting": (counting, [counting_manifest_path, *(counting / name for name, _, _ in inputs)]),
        "confirmation": (confirmation, [path for path in online_inputs if path != audit_path]),
    }
    if audit_path is not None:
        roles["04A"] = (boundary_a, [audit_path])
    input_rows = _input_hashes(roles, audit)
    tables = {
        "companion_counting_comparisons.csv": decorated,
        "companion_counting_summary.csv": summary,
        "companion_counting_plot.csv": plot,
        "companion_input_hashes.csv": input_rows,
    }
    for name, rows in tables.items():
        _write(output / name, rows)
    return {
        "pilot_all": _comparison_summary(pilot_final),
        "pilot_constant": _comparison_summary(pilot_constant),
        "fixed_mse": _comparison_summary(fixed_mse),
        **online,
        "integrity": {
            "pilot": {"runs": len(pilot_final), "checkpoints": len(pilot_archive.histories),
                      "weighting_rows": 2 * len(pilot_archive.histories),
                      "independent_policy_solves": pilot_solves},
            "fixed": fixed_integrity,
            "counting": {"row_counts": counts, "independent_policy_solves": independent_solves,
                         "abstentions_are_excluded_from_covered_denominators": True,
                         "information_advantage": "Counting knows the transition rules and mean catastrophe penalty.",
                         "online_exposure_depends_on_learner": True},
            "confirmation": online_integrity,
            "input_files": len(input_rows),
            "input_files_verified_against_04a": sum(row["verified_against_04a"] for row in input_rows),
        },
        "table_rows": {**online_tables, **{name: len(rows) for name, rows in tables.items()}},
        "figures": ["companion_counting.pdf", "companion_counting.png"],
        "study_identity": {
            "pilot": {key: value for key, value in _json(pilot / "manifest.json").items()
                      if key in ("git_head_at_start", "source_sha256", "budget")},
            "fixed": {key: value for key, value in _json(fixed / "manifest.json").items()
                      if key in ("git_head_at_start", "source_sha256", "master_seed")},
            "confirmation": {key: value for key, value in _json(confirmation / "protocol.json").items()
                             if key in ("checkout_base", "frozen_at", "source_sha256", "source_file_sha256")},
        },
    }
