"""Validate relocated 04B archives using the archived 04B2 integrity checks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_inputs import EXPECTED_COUNTS, input_plan
from src.cliff_trap_boundary_b2_archive import (
    ARCHIVE_FILES, ORIGINAL_TAIL_ATOL, ROOT, VerifiedArchive, _check_endpoint,
    _historical_tail, _precision_examples, _read_npz, _verify_provenance, _verify_shard,
    read_csv, read_json, require_equal, require_keys, sha256, unique_index,
)


def _design(archive: Path, fixed: Path, protocol: dict) -> tuple[dict, dict]:
    jobs = unique_index(protocol["jobs"], lambda row: row["job_id"], "frozen 04B jobs")
    planned = unique_index(input_plan(fixed), lambda row: row["job_id"], "seeded 04B jobs")
    index = unique_index(read_csv(archive / "run_index.csv"), lambda row: row["job_id"], "04B run index")
    require_keys(index, jobs, "04B run index and protocol")
    require_keys(planned, jobs, "04B seeded and archived jobs")
    for job_id, job in planned.items():
        require_equal({field: jobs[job_id][field] for field in job}, job, f"{job_id} seeded specification")
    for architecture in ("dqn", "table"):
        cohort = [job for job in jobs.values() if job["architecture"] == architecture]
        require_equal(dict(Counter(job["arm"] for job in cohort)), EXPECTED_COUNTS, f"{architecture} fit counts")
        extended = [(job["arm"], job["block"], job["huber_delta"]) for job in cohort if 12000 in job["checkpoints"]]
        require_equal(sorted(extended), [(arm, i, 6.5) for arm in ("controlled", "primary") for i in range(3)],
                      f"{architecture} continuation keys")
    for extension in ("npz", "json"):
        require_keys((path.stem for path in (archive / "shards").glob(f"*.{extension}")), jobs,
                     f"04B shard {extension} files")
    return jobs, index


def _check_original_replays(archive: Path, fixed: Path, jobs: dict, q: np.ndarray, positions: dict) -> int:
    task01 = _read_npz(fixed / "predictions.npz")
    checks = unique_index(read_json(archive / "historical_reproduction.json")["runs"],
                          lambda row: row["job_id"], "04B original replay checks")
    require_keys(checks, (job_id for job_id, job in jobs.items()
                         if (job["arm"], job["order"], job["architecture"]) == ("order", "original", "dqn")),
                 "04B original-order historical DQN jobs")
    for job_id, check in checks.items():
        old_id = f"{jobs[job_id]['dataset_id']}_mse"
        original = task01["q_samples"][task01["run_id"] == old_id]
        require_equal((check["archived_run_id"], check["archived_scores"], check["exact_per_head_q"],
                       check["max_abs_q_difference"]), (old_id, len(original), True, 0.), job_id)
        if not len(original):
            raise ValueError(f"missing archived comparison for {job_id}")
        np.testing.assert_array_equal(original, np.broadcast_to(q[positions[job_id, 3000]], original.shape))
    return len(checks)


def read_relocated_archive(archive: Path, fixed: Path, linked_hashes: dict[str, str]) -> VerifiedArchive:
    """Verify frozen links with hashes read from the caller's explicit roots."""
    hashes = {str(archive / name): sha256(archive / name) for name in ARCHIVE_FILES}
    hashes.update({str(ROOT / name): digest for name, digest in linked_hashes.items()})
    protocol = read_json(archive / "protocol.json")
    require_keys(linked_hashes, protocol["archive_sha256"], "04B supplied linked artifacts")
    provenance = _verify_provenance(archive, protocol, hashes)
    jobs, index = _design(archive, fixed, protocol)
    arrays = _read_npz(archive / "analysis/endpoint_predictions.npz")
    endpoint_ids = unique_index(range(len(arrays["job_id"])),
                                lambda i: (str(arrays["job_id"][i]), int(arrays["updates"][i])), "04B endpoint array rows")
    endpoint_keys = {(key, n) for key, job in jobs.items() for n in job["checkpoints"]}
    require_keys(endpoint_ids, endpoint_keys, "04B saved NPZ checkpoints")
    metrics = unique_index(read_csv(archive / "analysis/endpoints.csv"),
                           lambda row: (row["job_id"], int(row["updates"])), "04B endpoint table")
    require_keys(metrics, endpoint_keys, "04B archived endpoint table")
    counts = dict(Counter(update for _, update in endpoint_ids))
    require_equal(counts, {1000: 1020, 3000: 1020, 12000: 12}, "04B endpoint counts")
    forecasts = _read_npz(archive / "forecasts.npz")
    forecast_ids = unique_index(range(len(forecasts["job_id"])), lambda i: str(forecasts["job_id"][i]), "04B forecasts")
    require_keys(forecast_ids, jobs, "04B forecasts and jobs")
    published_tails = unique_index(read_csv(archive / "analysis/historical_last500.csv"),
                                  lambda row: (row["job_id"], int(row["updates"])), "04B historical tails")
    require_keys(published_tails, ((key, i) for key, job in jobs.items() if job["arm"] == "order"
                                  for i in range(2501, 3001)), "04B archived historical tails")
    tie_atol = protocol["analysis"]["ideal_tie_atol"]
    require_equal(tie_atol, 1e-10, "04B frozen ideal ties")
    require_equal(protocol["analysis"]["fitted_tie"], "exact argmax lowest action index", "04B frozen fitted ties")
    for name, dtype in (("q_samples", np.float32), ("pooled_q", np.float64), ("masked_q", np.float64)):
        require_equal(arrays[name].dtype, np.dtype(dtype), f"04B {name} dtype")
    initial_by_seed, rows, tails = {}, [], []
    protocol_digest = hashes[str(archive / "protocol.json")]
    for job_id, job in jobs.items():
        updates = job["checkpoints"]
        ids = [endpoint_ids[job_id, n] for n in updates]
        raw = _verify_shard(archive, job, index[job_id], arrays, ids, protocol_digest, initial_by_seed, hashes)
        for name in ("pooled_q", "masked_q"):
            np.testing.assert_array_equal(arrays[name][ids],
                np.broadcast_to(forecasts[name][forecast_ids[job_id]], arrays[name][ids].shape), err_msg=job_id)
        rows.extend(_check_endpoint(job, n, pos, arrays, metrics[job_id, n], tie_atol)
                    for n, pos in zip(updates, ids, strict=True))
        if job["arm"] == "order":
            tails.append(_historical_tail(job, raw, rows[-1], published_tails))
    originals = _check_original_replays(archive, fixed, jobs, arrays["q_samples"], endpoint_ids)
    example = provenance["observed_example"]
    example_check = next(row for row in tails if row["job_id"] == example["job_id"])
    require_equal(example_check["absolute_difference"], example["absolute_tail_to_endpoint_gap_difference"],
                  "04B amendment example")
    require_equal(example["previous_assertion_atol"], ORIGINAL_TAIL_ATOL, "04B original tolerance")
    examples, precision = _precision_examples(rows, arrays, endpoint_ids, tie_atol)
    checks = {"jobs": len(jobs), "fits_per_architecture": sum(EXPECTED_COUNTS.values()),
              "continuations_per_architecture": counts[12000] // 2, "endpoints": len(rows),
              "endpoint_counts_by_update": counts, "shard_hashes_verified": len(jobs),
              "frozen_seed_assignments_rebuilt": len(jobs), "archived_original_bitwise_reproductions": originals,
              "historical_tail_rows_exact": len(published_tails), "tail_endpoint_checks": len(tails),
              "historical_tail_endpoints_failing_original_atol": sum(r["failed_original_tolerance"] for r in tails),
              "maximum_tail_endpoint_gap_difference": max(r["absolute_difference"] for r in tails),
              "revised_tail_atol_range": [min(r["revised_atol"] for r in tails), max(r["revised_atol"] for r in tails)],
              "analysis_source_hashes_verified": {key: provenance[key] for key in ("sha256_at_freeze", "sha256_executed")},
              "tail_scope": "Historical order only, final update 3000, all 20 comparisons. Raw gap values and action classifications match.",
              "original_tail_atol": ORIGINAL_TAIL_ATOL, "revised_tail_atol_formula": provenance["validation_atol"],
              "substantive_changes_from_tail_check": False, "precision": precision}
    primary = read_json(archive / "analysis/analysis.json")["primary"]
    return VerifiedArchive(protocol, rows, arrays, primary, checks, tails, examples, hashes)
