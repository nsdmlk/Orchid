"""Read and verify the frozen 04B data and its published decisions."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_inputs import EXPECTED_COUNTS, input_plan
from src.fixed_replay import _sha256


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_FILES = (
    "NOTE.md", "PROTOCOL.md", "protocol.json", "protocol.sha256", "run_index.csv", "verification.json",
    "completion.json", "analysis_provenance.json", "historical_reproduction.json", "forecasts.npz",
    "resolved_config.json", "analysis/endpoint_predictions.npz", "analysis/endpoints.csv",
    "analysis/ordinary_k16_primary_blocks.csv", "analysis/ordinary_k16_primary_runs.csv",
    "analysis/analysis.json", "analysis/natural_scores.csv",
    "analysis/historical_last500.csv", "analysis/historical_order_3000.csv",
)
METADATA = (
    "job_id", "dataset_id", "arm", "architecture", "block", "mask_design", "loss_type",
    "huber_delta", "generating_p", "event_count", "hazard_count", "requested_count", "order",
)
INITIAL_ARRAYS = ("initial_q_samples", "initial_target_q_samples", "initial_trainable_q_samples", "prior_q_samples")
CHECKPOINT_ARRAYS = (
    "q_samples", "target_q_samples", "backup_residuals", "backup_scores", "head_hazard_replay_count",
    "head_event_replay_count", "head_replay_count", "hazard_replay_count", "event_replay_count", "replay_count",
    "residual_linear_count", "residual_total_count", "gradient_clipped_count", "gradient_norm_max",
)
HEAD_ARRAYS = {"head_pair_support": "head_support", "head_hazard_count": "head_hazard_count",
               "head_event_count": "head_event_count"}

# The original lines are restored in memory solely to check the pre-freeze hash.
ORIGINAL_TAIL_CHECK = """            np.testing.assert_allclose(tail[-1], results[-1]["learned_gap"], rtol=0, atol=1e-7,
                                       err_msg=f"{job_id} last-update start gap")"""
REVISED_TAIL_CHECK = """            # The tail uses torch.mean on a one-state forward, while the saved
            # endpoint uses NumPy on the full Q grid. Compare at float32 scale.
            start_q = data["q_samples"][-1, :, 0, :]
            q_scale = max(1.0, float(np.abs(start_q).max()))
            reduction_atol = 2 * n_head * np.finfo(start_q.dtype).eps * q_scale
            np.testing.assert_allclose(tail[-1], results[-1]["learned_gap"], rtol=0,
                                       atol=reduction_atol, err_msg=f"{job_id} last-update start gap")"""
ORIGINAL_TAIL_ATOL = 1e-7


@dataclass
class VerifiedArchive:
    protocol: dict
    rows: list[dict]
    arrays: dict[str, np.ndarray]
    published_primary: dict
    checks: dict
    historical_checks: list[dict]
    precision_examples: list[dict]
    hashes: dict[str, str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def unique_index(rows, key, name: str) -> dict:
    """Index a join without silently overwriting repeated keys."""
    index = {}
    for row in rows:
        label = key(row)
        if label in index:
            raise ValueError(f"{name} has duplicate key {label}")
        index[label] = row
    return index


def require_keys(actual, expected, name: str) -> None:
    actual, expected = set(actual), set(expected)
    if actual != expected:
        raise ValueError(f"{name} key mismatch: {len(expected - actual)} missing, {len(actual - expected)} extra")


def require_equal(actual, expected, name: str) -> None:
    if actual != expected:
        raise ValueError(f"{name} mismatch: {actual!r} vs {expected!r}")


def _csv_check(row: dict, key: str, value, label) -> None:
    expected = "" if value is None else str(value)
    if isinstance(value, float):
        require_equal(float(row[key]), value, f"{label} {key}")
    else:
        require_equal(row[key], expected, f"{label} {key}")


def _read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def start_decision(q: np.ndarray, tie_atol: float) -> dict:
    """Use the stored dtype and normal reduction, including exact fitted ties."""
    if q.shape not in ((5, 2), (10, 5, 2)) or not np.isfinite(q).all():
        raise ValueError("expected one fully supported Q grid or ten finite head grids")
    heads = q.ndim == 3
    mean_q = q.mean(axis=0) if heads else q
    gap = float(mean_q[0, 1] - mean_q[0, 0])
    action = int(gap > tie_atol)
    votes = (q[:, 0, 1] - q[:, 0, 0] > tie_atol) if heads else None
    return {"gap": gap, "action": action,
            "advance_votes": int(votes.sum()) if heads else None,
            "safe_votes": int((~votes).sum()) if heads else None,
            "confidence": float(np.mean(votes == action)) if heads else None}


def _verify_provenance(archive: Path, protocol: dict, hashes: dict) -> dict:
    digest = hashes[str(archive / "protocol.json")]
    require_equal((archive / "protocol.sha256").read_text().split()[0], digest, "frozen protocol SHA256")
    if digest not in (archive / "PROTOCOL.md").read_text():
        raise ValueError("the protocol note lacks the archived protocol SHA256")
    require_equal(read_json(archive / "verification.json")["replay_protocol_sha256"], digest, "verification SHA256")
    require_equal(read_json(archive / "completion.json")["protocol_sha256"], digest, "completion SHA256")

    provenance = read_json(archive / "analysis_provenance.json")
    source = provenance["source"]
    require_equal(source, "src/cliff_trap_boundary_b_analysis.py", "changed analysis file")
    current = (ROOT / source).read_bytes()
    if current.count(REVISED_TAIL_CHECK.encode()) != 1:
        raise ValueError("cannot locate the documented change in the executed source")
    restored = current.replace(REVISED_TAIL_CHECK.encode(), ORIGINAL_TAIL_CHECK.encode(), 1)
    require_equal(hashlib.sha256(restored).hexdigest(), provenance["sha256_at_freeze"], "restored pre-freeze source SHA256")
    require_equal(provenance["sha256_at_freeze"], protocol["source_sha256"][source], "recorded pre-freeze source SHA256")

    recorded_files = {ROOT / name: digest for name, digest in protocol["source_sha256"].items()}
    recorded_files[ROOT / source] = provenance["sha256_executed"]
    recorded_files.update({ROOT / name: digest for name, digest in protocol["archive_sha256"].items()})
    recorded_files.update({archive / name: digest for name, digest in protocol["fixed_artifact_sha256"].items()})
    for path, digest in recorded_files.items():
        key = str(path)
        observed = hashes.get(key) or sha256(path)
        require_equal(observed, digest, f"{path} SHA256")
        hashes[key] = observed
    return provenance


def _read_design(archive: Path, protocol: dict) -> tuple[dict, dict]:
    jobs = unique_index(protocol["jobs"], lambda row: row["job_id"], "frozen jobs")
    planned = unique_index(input_plan(ROOT / protocol["fixed_archive"]), lambda row: row["job_id"], "seeded jobs")
    require_keys(jobs, planned, "frozen and seeded jobs")
    for job_id, plan in planned.items():
        for field, value in plan.items():
            require_equal(jobs[job_id][field], value, f"{job_id} seeded {field}")
    runs = unique_index(read_csv(archive / "run_index.csv"), lambda row: row["job_id"], "run index")
    require_keys(runs, jobs, "run index and protocol")
    for architecture in ("dqn", "table"):
        subset = [job for job in jobs.values() if job["architecture"] == architecture]
        require_equal(dict(Counter(job["arm"] for job in subset)), EXPECTED_COUNTS, f"{architecture} fit counts")
        extended = [job for job in subset if 12000 in job["checkpoints"]]
        require_equal({(job["arm"], job["block"], job["huber_delta"]) for job in extended},
                      {(arm, b, 6.5) for arm in ("primary", "controlled") for b in range(3)},
                      f"{architecture} continuation keys")
        require_equal(len(extended), 6, f"{architecture} continuation count")
    return jobs, runs


def _verify_shard(archive, job, index_row, arrays, ids, protocol_sha, initial_by_seed, hashes) -> dict:
    job_id = job["job_id"]
    relative = f"shards/{job_id}.npz"
    _csv_check(index_row, "shard", relative, job_id)
    shard_path = archive / relative
    meta_path = shard_path.with_suffix(".json")
    hashes[str(shard_path)] = sha256(shard_path)
    hashes[str(meta_path)] = sha256(meta_path)
    meta = read_json(meta_path)
    for field in (*METADATA, "model_seed", "data_seed", "replay_seed", "dataset_sha256",
                  "mask_sha256", "schedule_sha256", "max_updates"):
        _csv_check(index_row, field, job[field], job_id)
    for field, value in (
        ("job_id", job_id), ("protocol_sha256", protocol_sha),
        ("result_sha256", hashes[str(shard_path)]), ("dataset_sha256", job["dataset_sha256"]),
        ("schedule_sha256", job["schedule_sha256"]), ("observed_prefix_sha256", job["consumed_prefix_sha256"]),
    ):
        require_equal(meta[field], value, f"{job_id} shard {field}")
    for field in ("runtime_seconds", "result_sha256"):
        _csv_check(index_row, field, meta[field], job_id)
    _csv_check(index_row, "replay_sha256_at_primary", meta["observed_prefix_sha256"]["3000"], job_id)
    raw = _read_npz(shard_path)
    np.testing.assert_array_equal(raw["updates"], job["checkpoints"])
    digest = {key: _sha256(raw[key]) for key in INITIAL_ARRAYS}
    require_equal(digest, meta["initial_sha256"], f"{job_id} initial arrays")
    require_equal(digest, initial_by_seed.setdefault(job["model_seed"], digest), f"{job_id} paired initialization")
    np.testing.assert_array_equal(raw["initial_q_samples"], raw["initial_target_q_samples"])
    _csv_check(index_row, "initial_q_sha256", digest["initial_q_samples"], job_id)
    _csv_check(index_row, "initial_prior_sha256", digest["prior_q_samples"], job_id)
    for name in CHECKPOINT_ARRAYS:
        np.testing.assert_array_equal(raw[name], arrays[name][ids], err_msg=f"{job_id} {name}")
    for name, field in HEAD_ARRAYS.items():
        np.testing.assert_array_equal(raw[name], job[field], err_msg=f"{job_id} {name}")
        np.testing.assert_array_equal(arrays[name][ids], np.repeat(raw[name][None], len(ids), axis=0))
    return raw


def _historical_tail(job, raw, last_row, published) -> dict:
    job_id = job["job_id"]
    tail = raw["start_gap_tail"]
    if tail.shape != (500,) or not np.isfinite(tail).all():
        raise ValueError(f"{job_id} lacks the 500 finite historical tail values")
    np.testing.assert_array_equal(raw["start_gap_tail_updates"], np.arange(2501, 3001))
    for step, gap in zip(raw["start_gap_tail_updates"], tail, strict=True):
        key = (job_id, int(step))
        _csv_check(published[key], "learned_gap", float(gap), key)
        _csv_check(published[key], "learned_action", int(gap > 0.0), key)
    endpoint_gap, tail_gap = last_row["fitted_gap"], float(tail[-1])
    difference = abs(endpoint_gap - tail_gap)
    start_q = raw["q_samples"][-1, :, 0, :]
    require_equal(start_q.dtype, np.dtype(np.float32), "historical start Q dtype")
    revised = float(2 * len(start_q) * np.finfo(np.float32).eps * max(1.0, float(np.abs(start_q).max())))
    if difference > revised:
        raise ValueError(f"{job_id} exceeds the recorded revised tolerance")
    tail_action = int(tail_gap > 0.0)
    require_equal(tail_action, last_row["fitted_action"], f"{job_id} tail/endpoint classification")
    return {"job_id": job_id, "dataset_id": job["dataset_id"], "architecture": job["architecture"],
            "order": job["order"], "updates": last_row["updates"], "tail_gap": tail_gap,
            "endpoint_gap": endpoint_gap, "absolute_difference": difference, "original_atol": ORIGINAL_TAIL_ATOL,
            "revised_atol": revised, "failed_original_tolerance": difference > ORIGINAL_TAIL_ATOL,
            "passes_revised_tolerance": True, "tail_action": tail_action, "endpoint_action": last_row["fitted_action"]}


def _check_endpoint(job: dict, updates: int, index: int, arrays: dict, published: dict, tie_atol: float) -> dict:
    key = (job["job_id"], updates)
    for field in (*METADATA, "evaluation_probability"):
        _csv_check(published, field, job[field], key)
    models = {name: start_decision(arrays[q_name][index], atol) for name, q_name, atol in (
        ("learned", "q_samples", 0.0), ("masked", "masked_q", tie_atol), ("pooled", "pooled_q", tie_atol),
    )}
    for model, prediction in models.items():
        for field, value in prediction.items():
            _csv_check(published, f"{model}_{field}", value, key)
    for model, q_name, atol in (("learned", "q_samples", 0.0), ("masked", "masked_q", tie_atol)):
        heads = arrays[q_name][index, :, 0]
        head_gaps = heads[:, 1] - heads[:, 0]
        np.testing.assert_array_equal(head_gaps, arrays[f"{model}_head_start_gaps"][index])
        np.testing.assert_array_equal(head_gaps > atol, arrays[f"{model}_head_start_actions"][index])
    residual = np.max(np.abs(arrays["backup_residuals"][index]), axis=(1, 2))
    score = np.max(np.abs(arrays["backup_scores"][index]), axis=(1, 2))
    np.testing.assert_array_equal(residual, arrays["head_backup_residual_sup_norm"][index])
    np.testing.assert_array_equal(score, arrays["head_backup_score_sup_norm"][index])
    result = {**job, "updates": updates,
              "empirical_backup_residual_max": float(residual.max()),
              "empirical_backup_residual_mean_head_max": float(residual.mean()),
              "empirical_score_residual_max": float(score.max())}
    for name in ("empirical_backup_residual_max", "empirical_backup_residual_mean_head_max",
                 "empirical_score_residual_max"):
        _csv_check(published, name, result[name], key)
    require_equal(int(published["masked_undefined_heads"]), 0, f"{key} full mask support")
    for model, prediction in models.items():
        prefix = "fitted" if model == "learned" else model
        result.update({f"{prefix}_{field}": value for field, value in prediction.items()})
    for model in ("pooled", "masked"):
        _csv_check(published, f"learned_minus_{model}_gap", result["fitted_gap"] - result[f"{model}_gap"], key)
    return result


def _verify_archived_originals(archive: Path, protocol: dict, arrays: dict, endpoint_ids: dict, jobs: dict) -> int:
    source = _read_npz(ROOT / protocol["fixed_archive"] / "predictions.npz")
    saved = unique_index(read_json(archive / "historical_reproduction.json")["runs"],
                         lambda row: row["job_id"], "original replay checks")
    expected_ids = {job_id for job_id, job in jobs.items()
                    if job["arm"] == "order" and job["order"] == "original" and job["architecture"] == "dqn"}
    require_keys(saved, expected_ids, "archived original replay runs")
    for job_id, reference in saved.items():
        old_id = f"{jobs[job_id]['dataset_id']}_mse"
        require_equal(reference["archived_run_id"], old_id, "historical MSE Run ID")
        old = source["q_samples"][source["run_id"] == old_id]
        new = arrays["q_samples"][endpoint_ids[job_id, 3000]]
        require_equal(len(old), reference["archived_scores"], f"{job_id} number of original scores")
        np.testing.assert_array_equal(old, np.broadcast_to(new, old.shape), err_msg=job_id)
        require_equal(reference["max_abs_q_difference"], 0.0, f"{job_id} original Q error")
        require_equal(reference["exact_per_head_q"], True, f"{job_id} exact original Q")
    return len(saved)


def _precision_examples(rows: list[dict], arrays: dict, ids: dict, tie_atol: float) -> tuple[list[dict], dict]:
    probes, statistics = [], {}
    for name, q_name, atol in (("fitted", "q_samples", 0.0), ("pooled", "pooled_q", tie_atol),
                               ("masked", "masked_q", tie_atol)):
        errors = 0
        candidates = []
        for row in rows:
            i = ids[row["job_id"], row["updates"]]
            gap = row[f"{name}_gap"]
            action = row[f"{name}_action"]
            promoted = start_decision(arrays[q_name][i].astype(np.float64), atol)
            errors += int(promoted["action"] != action)
            candidates.append({"estimator": name, "job_id": row["job_id"], "updates": row["updates"],
                               "gap": gap, "frozen_tie_atol": atol, "action": action,
                               "float64_reduction_gap": promoted["gap"], "float64_action": promoted["action"]})
        ordered = sorted(candidates, key=lambda row: abs(row["gap"]))
        probes.extend(ordered[:12])
        statistics[name] = {"minimum_absolute_gap": abs(ordered[0]["gap"]),
                            "within_frozen_tie_atol": sum(abs(row["gap"]) <= atol for row in ordered),
                            "float64_action_differences": errors}
    return probes, statistics


def read_archive(archive: Path) -> VerifiedArchive:
    """Rebuild all endpoint decisions using the independent keyed archive views."""
    archive = archive.resolve()
    hashes = {str(archive / name): sha256(archive / name) for name in ARCHIVE_FILES}
    protocol = read_json(archive / "protocol.json")
    provenance = _verify_provenance(archive, protocol, hashes)
    jobs, index = _read_design(archive, protocol)
    for extension in ("npz", "json"):
        require_keys((path.stem for path in (archive / "shards").glob(f"*.{extension}")),
                     jobs, f"shard {extension} files")
    arrays = _read_npz(archive / "analysis/endpoint_predictions.npz")
    endpoint_ids = unique_index(
        range(len(arrays["job_id"])), lambda i: (str(arrays["job_id"][i]), int(arrays["updates"][i])),
        "endpoint arrays",
    )
    expected = {(job_id, update) for job_id, job in jobs.items() for update in job["checkpoints"]}
    metrics = unique_index(read_csv(archive / "analysis/endpoints.csv"),
                           lambda row: (row["job_id"], int(row["updates"])), "published endpoints")
    require_keys(metrics, expected, "published endpoints and protocol")
    require_keys(endpoint_ids, expected, "endpoint arrays and protocol")
    counts = dict(Counter(update for _, update in endpoint_ids))
    require_equal(counts, {1000: 1020, 3000: 1020, 12000: 12}, "checkpoint counts")
    forecasts = _read_npz(archive / "forecasts.npz")
    forecast_ids = unique_index(range(len(forecasts["job_id"])), lambda i: str(forecasts["job_id"][i]), "forecast arrays")
    require_keys(forecast_ids, jobs, "forecast and protocol jobs")
    published_tails = unique_index(read_csv(archive / "analysis/historical_last500.csv"),
                                   lambda row: (row["job_id"], int(row["updates"])), "published historical tails")
    require_keys(published_tails, ((job_id, i) for job_id, job in jobs.items() if job["arm"] == "order"
                                  for i in range(2501, 3001)), "historical tail and protocol keys")
    tie_atol = protocol["analysis"]["ideal_tie_atol"]
    require_equal(tie_atol, 1e-10, "frozen ideal tie tolerance")
    require_equal(protocol["analysis"]["fitted_tie"], "exact argmax lowest action index", "fitted tie rule")
    require_equal(arrays["q_samples"].dtype, np.dtype(np.float32), "fitted Q dtype")
    for name in ("pooled_q", "masked_q"):
        require_equal(arrays[name].dtype, np.dtype(np.float64), f"{name} dtype")
    rows, tails, initial_by_seed = [], [], {}
    protocol_sha = hashes[str(archive / "protocol.json")]
    for job_id, job in jobs.items():
        ids = [endpoint_ids[job_id, n] for n in job["checkpoints"]]
        raw = _verify_shard(archive, job, index[job_id], arrays, ids, protocol_sha, initial_by_seed, hashes)
        forecast_id = forecast_ids[job_id]
        for name in ("pooled_q", "masked_q"):
            expected_q = np.repeat(forecasts[name][forecast_id][None], len(ids), axis=0)
            np.testing.assert_array_equal(arrays[name][ids], expected_q, err_msg=f"{job_id} {name}")
        for n, i in zip(job["checkpoints"], ids, strict=True):
            rows.append(_check_endpoint(job, n, i, arrays, metrics[job_id, n], tie_atol))
        if job["arm"] == "order":
            tails.append(_historical_tail(job, raw, rows[-1], published_tails))
    original_count = _verify_archived_originals(archive, protocol, arrays, endpoint_ids, jobs)
    affected = [row for row in tails if row["failed_original_tolerance"]]
    example = provenance["observed_example"]
    observed = next(row for row in tails if row["job_id"] == example["job_id"])
    require_equal(observed["absolute_difference"], example["absolute_tail_to_endpoint_gap_difference"], "reported example error")
    require_equal(example["previous_assertion_atol"], ORIGINAL_TAIL_ATOL, "reported original tolerance")
    checks = {"jobs": len(jobs), "fits_per_architecture": 510, "continuations_per_architecture": 6,
              "endpoints": len(rows), "endpoint_counts_by_update": counts, "shard_hashes_verified": len(jobs),
              "frozen_seed_assignments_rebuilt": len(jobs), "archived_original_bitwise_reproductions": original_count,
              "historical_tail_rows_exact": len(published_tails), "tail_endpoint_checks": len(tails),
              "historical_tail_endpoints_failing_original_atol": len(affected),
              "maximum_tail_endpoint_gap_difference": max(row["absolute_difference"] for row in tails),
              "revised_tail_atol_range": [min(row["revised_atol"] for row in tails), max(row["revised_atol"] for row in tails)],
              "analysis_source_hashes_verified": {key: provenance[key] for key in ("sha256_at_freeze", "sha256_executed")},
              "tail_scope": "Historical order only, final update 3000, all 20 comparisons. Raw gap values and action classifications match.",
              "original_tail_atol": ORIGINAL_TAIL_ATOL, "revised_tail_atol_formula": provenance["validation_atol"],
              "substantive_changes_from_tail_check": False}
    examples, checks["precision"] = _precision_examples(rows, arrays, endpoint_ids, tie_atol)
    return VerifiedArchive(protocol, rows, arrays, read_json(archive / "analysis/analysis.json")["primary"],
                           checks, tails, examples, hashes)
