"""Freeze, run, resume and analyze the fixed-replay Cliff-Trap 04B study."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import hashlib
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import subprocess
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from src.cliff_trap_boundary_b_design import ideal_q, run_design_checks
from src.cliff_trap_boundary_b_inputs import (
    BASE_CONFIG, ENVIRONMENT, HAZARD_VISITS, IDEAL_TIE_ATOL, OTHER_VISITS,
    STREAMS, UPDATES, assert_coupling, describe_input, file_sha256, generate_input, input_plan,
)
from src.cliff_trap_boundary_numeric import _clipped_location


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXED = Path("results/fixed_replay/cliff_trap_v1")
DEFAULT_04A = Path("results/cliff_trap_boundary/04A_v1")
SOURCE_FILES = (
    "scripts/run_cliff_trap_boundary_b.py", "scripts/run_cliff_trap_boundary.py",
    "scripts/run_cliff_trap_fixed_replay.py", "src/cliff_trap_boundary.py",
    "src/cliff_trap_boundary_numeric.py", "src/cliff_trap_boundary_b_design.py",
    "src/cliff_trap_boundary_b_inputs.py", "src/cliff_trap_boundary_b_train.py",
    "src/cliff_trap_boundary_b_analysis.py", "src/fixed_replay.py", "src/fixed_replay_eval.py",
    "src/agents/bootstrapped_dqn.py", "src/oracle.py", "src/envs/tabular_mdps.py",
    "src/envs/reward_noise.py", "docs/cliff_trap.md", "pyproject.toml",
)
ARCHIVE_04A_FILES = (
    "NOTE.md", "audit.json", "switches.csv", "fixed_head_comparisons.csv",
    "fixed_start_comparisons.csv",
)
FIXED_FILES = ("manifest.json", "runs.csv", "evaluations.csv", "predictions.npz")


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".csv.tmp").replace(path)


def write_npz(path: Path, **arrays) -> None:
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def run_git(*args) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def expected_counts(jobs) -> dict:
    return {architecture: dict(Counter(job["arm"] for job in jobs
                                       if job["architecture"] == architecture))
            for architecture in ("dqn", "table")}


def _forecast(job: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    cutoff = job["huber_delta"]
    pooled = ideal_q(job["event_count"] / job["hazard_count"], cutoff)
    exposure = np.array(job["head_hazard_count"])
    valid = np.all(np.array(job["head_support"]) > 0, axis=(0, 1))
    rates = np.divide(job["head_event_count"], exposure, out=np.full(exposure.shape, np.nan),
                      where=valid)
    masked = ideal_q(rates, cutoff)
    pooled_gap = float(pooled[0, 1] - pooled[0, 0])
    head_gaps = masked[:, 0, 1] - masked[:, 0, 0]
    if valid.all():
        gap = float(masked.mean(axis=0)[0, 1] - masked.mean(axis=0)[0, 0])
        action = int(gap > IDEAL_TIE_ATOL)
        share = float(np.mean((head_gaps > IDEAL_TIE_ATOL) == action))
    else:
        gap = action = share = None
    return pooled, masked, {
        "job_id": job["job_id"], "pooled_start_gap": pooled_gap,
        "pooled_start_action": int(pooled_gap > IDEAL_TIE_ATOL),
        "masked_start_gap": gap, "masked_start_action": action, "masked_vote_share": share,
        "unsupported_heads": int((~valid).sum()),
        "head_start_gaps": json.dumps([float(g) if np.isfinite(g) else None for g in head_gaps]),
    }


def _expected_consumption(replay, checkpoints: list[int]) -> dict:
    """Build the digest independently from the ordered dataset/mask arrays."""
    digest = hashlib.sha256(b"orchid replay indices, transitions and head masks v1\n")
    indices = replay.schedule.minibatch_indices
    columns = [indices, *(column[indices] for column in replay.dataset.transitions),
               replay.schedule.masks[indices].transpose(0, 2, 1)]
    blocks = [np.ascontiguousarray(col, dtype=col.dtype.newbyteorder("<"))
              .view(np.uint8).reshape(len(indices), -1) for col in columns]
    rows = np.concatenate(blocks, axis=1)
    result = {}
    previous = 0
    for n in checkpoints:
        digest.update(rows[previous:n])
        result[str(n)] = digest.hexdigest()
        previous = n
    return result


def _save_standard_inputs(root: Path, jobs: list[dict], datasets, schedules) -> dict:
    directory = root / "inputs_04E"
    directory.mkdir()
    seen = {}
    for job in jobs:
        if (job["arm"] not in ("primary", "event_count") or job["requested_count"] not in (8, 16)
                or job["dataset_id"] in seen):
            continue
        replay = generate_input(job, datasets, schedules)
        source = replay.dataset
        name = f"{job['dataset_id']}.npz"
        write_npz(directory / name, **dict(zip(
            ("states", "actions", "rewards", "next_states", "terminated"), source.transitions,
        )), masks=replay.schedule.masks, minibatch_indices=replay.schedule.minibatch_indices[:UPDATES])
        seen[job["dataset_id"]] = {
            "path": f"inputs_04E/{name}", "file_sha256": file_sha256(directory / name),
            "dataset_sha256": job["dataset_sha256"],
            "schedule_sha256": job["replay_prefix_sha256"][str(UPDATES)],
            "data_seed": job["data_seed"], "replay_seed": job["replay_seed"],
            "model_seed": job["model_seed"], "hazard_count": job["hazard_count"],
            "event_count": job["event_count"],
        }
    return seen


def _cross_check_04a(archive: Path, design: dict) -> dict:
    audit = json.loads((archive / "audit.json").read_text(encoding="utf-8"))
    with (archive / "switches.csv").open(newline="", encoding="utf-8") as stream:
        switch = next(float(row["analytic"]) for row in csv.DictReader(stream)
                      if row["switch_axis"] == "cutoff" and float(row["fixed_cutoff_or_probability"]) == .02)
    np.testing.assert_allclose(switch, design["archived_constructed"]["pooled_switch"], rtol=0, atol=1e-9)
    with (archive / "fixed_start_comparisons.csv").open(newline="", encoding="utf-8") as stream:
        start_rows = {
            row["dataset_id"]: row for row in csv.DictReader(stream)
            if row["loss"] == "mse" and row["arm"] == "natural"
        }
    for row in design["natural_mse_rows"]:
        other = start_rows[row["dataset_id"]]
        for key in ("pooled_start_action", "masked_start_action", "learned_start_action"):
            if int(other[key]) != row[key]:
                raise ValueError(f"04A start disagrees with independently recomputed {key}")
    with (archive / "fixed_head_comparisons.csv").open(newline="", encoding="utf-8") as stream:
        head_rows = sorted(
            (int(row["head"]), int(row["masked_unique_catastrophes"]), int(row["masked_unique_hazard_visits"]))
            for row in csv.DictReader(stream)
            if row["dataset_id"] == "constructed_n800_k16" and row["loss"] == "mse"
        )
    case = design["archived_constructed"]
    expected = list(zip(range(BASE_CONFIG.n_heads), case["masked_catastrophes"], case["masked_hazard_visits"]))
    if head_rows != expected:
        raise ValueError("04A constructed masked counts disagree with the regenerated archive")
    return {"archive_head": audit["head"], "pooled_cutoff": switch,
            "natural_mse_starts_cross_checked": len(start_rows), "constructed_heads_cross_checked": len(head_rows)}


def _protocol_markdown(protocol: dict, protocol_hash: str) -> str:
    analysis = protocol["analysis"]
    return f"""# 04B Cliff-Trap frozen protocol

Frozen {protocol['frozen_at']} (Asia/Shanghai) before training for this directory. Source HEAD `{protocol['git_head']}`. The SHA256 of `protocol.json` is `{protocol_hash}`. The machine-readable protocol includes the working-tree status, resolved settings, input and source hashes, seed allocations, job keys, and hashes of the precomputed forecasts.

- Primary endpoint is 3,000 updates. In each of 20 constructed blocks, average six paired indicators for pooled minus mask-specific disagreement, at cutoffs 5, 5.5, 6, 6.5, 6.7, 7. Positive favors masks. Report both mismatch rates, predictor disagreement, and whole-block percentile 95% intervals with {analysis['bootstrap_replicates']:,} resamples and seed {analysis['bootstrap_seed']}. The DQN comparison is primary. The same calculation for the trained table is architectural context. Compare both to a common cutoff of {analysis['common_cutoff']:.10f} fixed from the separately seeded simulation.
- Ideal actions use mean Q across all ten heads, then safe if the start gap is within {analysis['ideal_tie_atol']:g} of zero. Head votes are computed separately. Fitted actions use the repository mean-Q argmax with lowest action index on exact ties. Any missing active pair makes that head undefined and therefore its masked ensemble prediction undefined. Retain all runs, report undefined predictions, and report complete-block denominators for paired inference.
- Each dataset has 800 hazard rows and 200 rows for every other active state-action pair. The environment uses discount .95, safe .2 and reset, success +1 and reset, and catastrophe −10 and terminal. Both architectures use ten heads, prior scale 1, masks with probability .5 unless controlled, batch 64, no TD weighting, and the original optimizer and MSE scaling. Report absolute mean-gap error as well as action disagreement.
- Controlled masks rank original uniform draws within the two hazard outcomes and retain 8 catastrophe rows and 392 successful rows per head. All other masks, transitions, initial Q and batches match the ordinary design. Compare paired gaps and changes at 6, 6.5, 6.7 and within-design 6.5–6.7 changes. This is an outcome-aware diagnostic.
- Event-count sweep uses the first ten constructed blocks, with nested catastrophe positions. Forced event counts describe training evidence. Natural-sample outcomes are nested by common uniforms within each of ten distinct natural blocks, while their generating probabilities remain available for evaluation. Keep all realized counts. Score natural-game start action regret and exact whole-policy loss separately from forecast agreement.
- Run the two archived original-order DQNs first and validate saved Q against Task 01. Then process all remaining jobs, including reversals, half rotations and two whole-batch permutations on each archived dataset. Preserve batch interiors and multiplicities. Record all 500 final gap samples for each historical order job.
- Save results at 1,000 and 3,000 updates; the first three blocks at 6.5 in each mask design continue uninterrupted to 12,000 updates. Report all adjacent brackets, ties, reversals and unresolved groups at the observed grid resolution. Threshold or equivalence claims require the observed fitting errors and resolution to justify them.
"""


def freeze(root: Path, fixed: Path, archived_04a: Path, smoke: bool) -> None:
    if root.exists():
        raise FileExistsError(f"freeze requires a fresh output directory: {root}")
    design = run_design_checks(fixed)
    design["04a_cross_check"] = _cross_check_04a(archived_04a, design)
    common = design["mask_simulation"]["switch_quantiles"]["0.5"]
    jobs = input_plan(fixed, smoke=smoke)
    datasets, schedules = {}, {}
    forecasts, pooled, masked = [], [], []
    consumed = {}
    for job in jobs:
        replay = generate_input(job, datasets, schedules)
        job.update(describe_input(replay, job["checkpoints"]))
        replay_key = (job["dataset_sha256"], job["schedule_sha256"])
        if replay_key not in consumed:
            consumed[replay_key] = _expected_consumption(replay, job["checkpoints"])
        job["consumed_prefix_sha256"] = consumed[replay_key]
        one_pooled, one_masked, row = _forecast(job)
        forecasts.append(row)
        pooled.append(one_pooled)
        masked.append(one_masked)
    coupling = assert_coupling(jobs, datasets)
    source_hashes = {name: file_sha256(ROOT / name) for name in SOURCE_FILES}
    archive_hashes = {str(path): file_sha256(path) for parent, names in
                      ((fixed, FIXED_FILES), (archived_04a, ARCHIVE_04A_FILES))
                      for name in names for path in (parent / name,)}
    status = run_git("status", "--porcelain=v1", "--untracked-files=normal")
    root.mkdir(parents=True)
    config = {"environment": ENVIRONMENT, "agent": asdict(BASE_CONFIG), "device": "cpu",
              "deterministic_algorithms": True, "torch_threads_per_worker": 1,
              "default_hazard_count": HAZARD_VISITS, "other_pair_count": OTHER_VISITS}
    write_json(root / "resolved_config.json", config)
    write_json(root / "development.json", design)
    if design.get("natural_mse_rows"):
        write_csv(root / "development_natural_mse.csv", design["natural_mse_rows"])
    write_npz(root / "forecasts.npz", job_id=np.array([job["job_id"] for job in jobs]),
              pooled_q=np.stack(pooled), masked_q=np.stack(masked))
    write_csv(root / "forecasts.csv", forecasts)
    standard = {} if smoke else _save_standard_inputs(root, jobs, datasets, schedules)
    protocol = {
        "schema_version": 1, "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "git_head": run_git("rev-parse", "HEAD"), "git_branch": run_git("branch", "--show-current"),
        "git_status_porcelain": status.splitlines(),
        "source_sha256": source_hashes, "archive_sha256": archive_hashes,
        "fixed_archive": str(fixed), "04a_archive": str(archived_04a),
        "fixed_artifact_sha256": {name: file_sha256(root / name) for name in (
            "resolved_config.json", "development.json", "forecasts.npz", "forecasts.csv",
        )},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": str(torch.__version__)},
        "seed_streams": STREAMS, "smoke": smoke, "counts": expected_counts(jobs),
        "coupling_checks": coupling, "standard_inputs_04E": standard,
        "analysis": {
            "bootstrap_seed": STREAMS["bootstrap"], "bootstrap_replicates": 20000,
            "bootstrap_interval": "2.5th and 97.5th percentiles of whole-block resamples",
            "common_cutoff": common, "ideal_tie_atol": IDEAL_TIE_ATOL, "primary_update": UPDATES,
            "fitted_tie": "exact argmax lowest action index", "missing_support": "undefined",
            "historical_q_atol": 1e-7,
            "common_cutoff_tie_atol": IDEAL_TIE_ATOL,
        }, "jobs": jobs,
    }
    write_json(root / "protocol.json", protocol)
    protocol_hash = file_sha256(root / "protocol.json")
    (root / "protocol.sha256").write_text(f"{protocol_hash}  protocol.json\n", encoding="utf-8")
    (root / "PROTOCOL.md").write_text(_protocol_markdown(protocol, protocol_hash), encoding="utf-8")
    print(f"Frozen {len(jobs)} fits at {root}; sha256={protocol_hash}", flush=True)


def check_protocol(root: Path, *, verify_sources: bool) -> dict:
    manifest_path = root / "protocol.json"
    protocol_hash = file_sha256(manifest_path)
    if (root / "protocol.sha256").read_text().split()[0] != protocol_hash:
        raise ValueError("the frozen protocol hash changed")
    protocol = json.loads(manifest_path.read_text())
    verified = {root / name: digest for name, digest in protocol["fixed_artifact_sha256"].items()}
    verified.update({Path(name): digest for name, digest in protocol["archive_sha256"].items()})
    if verify_sources:
        verified.update({ROOT / name: digest for name, digest in protocol["source_sha256"].items()
                         if not name.endswith("_analysis.py")})
    for path, digest in verified.items():
        if file_sha256(path) != digest:
            raise ValueError(f"frozen input changed: {path}")
    return protocol


def _empirical_residuals(q: np.ndarray, job: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed fitted-minus-backup residuals and signed clipped scores per head."""
    q = q.astype(np.float64)
    gamma = ENVIRONMENT["gamma"]
    cutoff = job["huber_delta"]
    success = 1 + gamma * q[:, 0].max(axis=-1)
    targets = np.zeros_like(q[:, :4])
    targets[:, :, 0] = (float(np.float32(ENVIRONMENT["safe_reward"])) + gamma * q[:, 0].max(axis=-1))[:, None]
    targets[:, :3, 1] = gamma * q[:, 1:4].max(axis=-1)
    scores = targets - q[:, :4]
    bound = np.inf if cutoff is None else cutoff
    scores = np.clip(scores, -bound, bound)
    for head, (event, exposure) in enumerate(zip(job["head_event_count"], job["head_hazard_count"])):
        if exposure == 0:
            continue
        probability = event / exposure
        target = ((1 - probability) * success[head] - 10 * probability if cutoff is None else
                  _clipped_location(float(success[head]), -10, 1 - probability, cutoff))
        targets[head, 3, 1] = target
        fitted = q[head, 3, 1]
        scores[head, 3, 1] = ((1 - probability) * np.clip(success[head] - fitted, -bound, bound)
                              + probability * np.clip(-10 - fitted, -bound, bound))
    unsupported = np.moveaxis(np.asarray(job["head_support"]), -1, 0) == 0
    residual = q[:, :4] - targets
    residual[unsupported] = scores[unsupported] = np.nan
    return residual, scores


_WORKER_DATASETS = {}
_WORKER_SCHEDULES = {}


def _worker_init() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def _run_one(root: Path, job: dict, protocol_hash: str) -> str:
    from src.cliff_trap_boundary_b_train import TrainCondition, train_replay_group

    job_id = job["job_id"]
    replay = generate_input(job, _WORKER_DATASETS, _WORKER_SCHEDULES)
    fingerprints = describe_input(replay, job["checkpoints"])
    if any(job[key] != value for key, value in fingerprints.items()):
        raise ValueError(f"frozen inputs failed to reproduce for {job_id}")
    condition = TrainCondition(
        job_id, job["architecture"], job["loss_type"], job["huber_delta"] or 1.0,
        tuple(job["checkpoints"]), tail_updates=500 if job["arm"] == "order" else 0,
    )
    result = train_replay_group(
        replay.dataset, replay.schedule, BASE_CONFIG, gamma=ENVIRONMENT["gamma"],
        model_seed=job["model_seed"], conditions=[condition],
    )
    training = result.results[job_id]
    snapshots = list(training.checkpoints.values())
    q_samples = np.stack([s.q_samples for s in snapshots])
    residuals, scores = zip(*(_empirical_residuals(q, job) for q in q_samples))
    arrays = {
        "updates": np.array(job["checkpoints"]), "q_samples": q_samples,
        "target_q_samples": np.stack([s.target_q_samples for s in snapshots]),
        "backup_residuals": np.stack(residuals), "backup_scores": np.stack(scores),
        "head_hazard_count": np.array(job["head_hazard_count"]),
        "head_event_count": np.array(job["head_event_count"]),
        "head_pair_support": np.array(job["head_support"]),
        "start_gap_tail": training.start_gaps, "start_gap_tail_updates": training.start_gap_updates,
        "residual_linear_count": np.array([s.linear_residuals if s.linear_residuals is not None else -1
                                           for s in snapshots]),
        "residual_total_count": np.array([s.tracked_residuals if s.tracked_residuals is not None else -1
                                          for s in snapshots]),
        "gradient_clipped_count": np.array([s.gradient_clip_updates for s in snapshots]),
        "gradient_norm_max": np.array([s.gradient_norm_max for s in snapshots]),
    }
    initial_fields = ("initial_q_samples", "initial_target_q_samples", "initial_trainable_q_samples",
                      "prior_q_samples")
    for key in initial_fields:
        arrays[key] = getattr(training, key)
    for key, worker_key in (
        ("head_hazard_replay_count", "hazard_head_draws"),
        ("head_event_replay_count", "catastrophe_head_draws"),
        ("head_replay_count", "replay_head_draws"),
        ("hazard_replay_count", "hazard_replay_draws"),
        ("event_replay_count", "catastrophe_replay_draws"),
        ("replay_count", "replay_draws"),
    ):
        arrays[key] = np.array([s.replay[worker_key] for s in snapshots])
    observed = {str(n): snap.prefix_sha256 for n, snap in training.checkpoints.items()}
    if observed != job["consumed_prefix_sha256"]:
        raise ValueError(f"actual learner batches differ from frozen input {job_id}")
    if not np.isfinite(q_samples).all():
        raise ValueError(f"nonfinite fitted Q for {job_id}")
    npz_path = root / "shards" / f"{job_id}.npz"
    write_npz(npz_path, **arrays)
    write_json(npz_path.with_suffix(".json"), {
        "job_id": job_id, "protocol_sha256": protocol_hash, "result_sha256": file_sha256(npz_path),
        "dataset_sha256": replay.dataset.sha256, "schedule_sha256": replay.schedule.sha256,
        "observed_prefix_sha256": observed,
        "initial_sha256": {key: _array_hash(arrays[key]) for key in initial_fields},
        "runtime_seconds": result.elapsed_seconds,
    })
    return job_id


def _array_hash(array: np.ndarray) -> str:
    from src.fixed_replay import _sha256

    return _sha256(array)


def load_shard(root: Path, job: dict, protocol_hash: str) -> dict | None:
    path = root / "shards" / f"{job['job_id']}.npz"
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    for field, value in (
        ("job_id", job["job_id"]), ("dataset_sha256", job["dataset_sha256"]),
        ("schedule_sha256", job["schedule_sha256"]), ("protocol_sha256", protocol_hash),
        ("observed_prefix_sha256", job["consumed_prefix_sha256"]),
        ("result_sha256", file_sha256(path)),
    ):
        if meta[field] != value:
            raise ValueError(f"completed shard failed {field} validation: {path}")
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["updates"], job["checkpoints"])
        expected = (len(job["checkpoints"]), BASE_CONFIG.n_heads, 5, 2)
        if raw["q_samples"].shape != expected or not np.isfinite(raw["q_samples"]).all():
            raise ValueError(f"invalid prediction data in {path}")
        for key, expected_hash in meta["initial_sha256"].items():
            if _array_hash(raw[key]) != expected_hash:
                raise ValueError(f"initialization hash changed for {key} in {path}")
    return meta


def verify_historical_originals(root: Path, protocol: dict) -> list[dict]:
    original_jobs = [job for job in protocol["jobs"] if job["arm"] == "order"
                     and job["order"] == "original" and job["architecture"] == "dqn"]
    if not original_jobs:
        return []
    checks = []
    with np.load(Path(protocol["fixed_archive"]) / "predictions.npz", allow_pickle=False) as archive:
        for job in original_jobs:
            archived_id = f"{job['dataset_id']}_mse"
            original = archive["q_samples"][archive["run_id"] == archived_id]
            if not original.size:
                raise ValueError(f"archived original {archived_id} is missing")
            with np.load(root / "shards" / f"{job['job_id']}.npz", allow_pickle=False) as fitted:
                q = fitted["q_samples"][-1]
                error = float(np.max(np.abs(original - q)))
                np.testing.assert_allclose(original, np.broadcast_to(q, original.shape), rtol=0,
                                           atol=protocol["analysis"]["historical_q_atol"])
                checks.append({
                    "job_id": job["job_id"], "archived_run_id": archived_id,
                    "archived_scores": len(original), "max_abs_q_difference": error,
                    "exact_per_head_q": bool(error == 0),
                })
    write_json(root / "historical_reproduction.json", {"runs": checks})
    return checks


def finalize_index(root: Path, protocol: dict, completed: dict) -> None:
    rows = []
    initial_by_seed = {}
    for job in protocol["jobs"]:
        meta = completed[job["job_id"]]
        reference = initial_by_seed.setdefault(job["model_seed"], meta["initial_sha256"])
        if meta["initial_sha256"] != reference:
            raise ValueError(f"broken paired initialization/prior for {job['job_id']}")
        row = {key: job[key] for key in (
            "job_id", "arm", "block", "architecture", "mask_design", "loss_type", "huber_delta",
            "generating_p", "requested_count", "event_count", "hazard_count", "order", "dataset_id",
            "model_seed", "data_seed", "replay_seed", "dataset_sha256", "mask_sha256", "schedule_sha256",
        )}
        row.update({
            "max_updates": job["max_updates"], "runtime_seconds": meta["runtime_seconds"],
            "result_sha256": meta["result_sha256"], "shard": f"shards/{job['job_id']}.npz",
            "replay_sha256_at_primary": meta["observed_prefix_sha256"].get(str(UPDATES)),
            "initial_q_sha256": meta["initial_sha256"]["initial_q_samples"],
            "initial_prior_sha256": meta["initial_sha256"]["prior_q_samples"],
        })
        rows.append(row)
    write_csv(root / "run_index.csv", rows)
    print(f"Validated {len(rows)} results, initializations, priors and consumed batch prefixes.", flush=True)


def train(root: Path, workers: int) -> None:
    protocol = check_protocol(root, verify_sources=True)
    protocol_hash = file_sha256(root / "protocol.json")
    (root / "shards").mkdir(exist_ok=True)
    completed = {job["job_id"]: metadata for job in protocol["jobs"]
                 if (metadata := load_shard(root, job, protocol_hash)) is not None}
    print(f"Validated {len(completed)} existing shards; {len(protocol['jobs']) - len(completed)} to fit.",
          flush=True)
    jobs = [job for job in protocol["jobs"] if job["job_id"] not in completed]
    originals = [job for job in jobs if job["arm"] == "order" and job["order"] == "original"
                 and job["architecture"] == "dqn"]
    started = time.monotonic()

    def accept(job, job_id):
        if job_id != job["job_id"]:
            raise ValueError(f"worker returned unexpected ID {job_id}")
        metadata = load_shard(root, job, protocol_hash)
        if metadata is None:
            raise ValueError(f"worker returned before committing {job_id}")
        completed[job_id] = metadata
        n = len(completed)
        if n <= 6 or n % 20 == 0 or n == len(protocol["jobs"]):
            print(f"[{n}/{len(protocol['jobs'])}] {job_id} ({time.monotonic() - started:.1f}s)",
                  flush=True)

    if jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_worker_init) as pool:
            original_futures = {pool.submit(_run_one, root, job, protocol_hash): job for job in originals}
            for future in as_completed(original_futures):
                accept(original_futures[future], future.result())
            verify_historical_originals(root, protocol)
            # Shorter table fits run alongside DQNs. Long continuations enter the queue early.
            rest = sorted((job for job in jobs if job not in originals),
                          key=lambda job: (job["arm"] != "order", -job["max_updates"]))
            futures = {pool.submit(_run_one, root, job, protocol_hash): job for job in rest}
            for future in as_completed(futures):
                accept(futures[future], future.result())
    else:
        verify_historical_originals(root, protocol)
    finalize_index(root, protocol, completed)
    write_json(root / "completion.json", {
        "protocol_sha256": protocol_hash, "validated_results": len(completed),
        "workers": workers, "elapsed_seconds": time.monotonic() - started,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "freeze", "train", "analyze"))
    parser.add_argument("--output", type=Path, default=Path("results/cliff_trap_boundary/04B_v1"))
    parser.add_argument("--fixed", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--archived-04a", type=Path, default=DEFAULT_04A)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "dry-run":
        jobs = input_plan(args.fixed, smoke=args.smoke)
        print(json.dumps({
            "grid_by_architecture": expected_counts(jobs), "total_fits": len(jobs),
            "continuations": dict(Counter(job["architecture"] for job in jobs if job["max_updates"] > UPDATES)),
            "total_updates": sum(job["max_updates"] for job in jobs), "output": str(args.output),
        }, indent=2))
    elif args.stage == "freeze":
        freeze(args.output, args.fixed, args.archived_04a, args.smoke)
    elif args.stage == "train":
        if not 1 <= args.workers <= 16:
            parser.error("--workers must be between 1 and 16")
        train(args.output, args.workers)
    else:
        from src.cliff_trap_boundary_b_analysis import analyze

        check_protocol(args.output, verify_sources=True)
        analyze(args.output)


if __name__ == "__main__":
    main()
