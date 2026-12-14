"""Freeze, run, and analyze the paired Cliff-Trap 04C study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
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

from scripts.run_cliff_trap_boundary_b import (
    _empirical_residuals, _expected_consumption, _worker_init, file_sha256, write_csv, write_json, write_npz,
)
from src.cliff_trap_boundary_b_design import ideal_q
from src.cliff_trap_boundary_b_train import TrainCondition, train_replay_group
from src.cliff_trap_boundary_c_inputs import (
    ARCHITECTURES, BASE_CONFIG, ENVIRONMENT, SEED_FIELDS, SIZES, STREAMS, VARIANTS,
    describe, plan, replay, verify_design,
)
from src.fixed_replay import _sha256


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/cliff_trap_boundary/04C_v1")
TRAINING_FILES = (
    "scripts/run_cliff_trap_boundary_c.py", "src/cliff_trap_boundary_c_inputs.py",
    "scripts/run_cliff_trap_boundary_b.py", "scripts/run_cliff_trap_fixed_replay.py",
    "src/cliff_trap_boundary_b_train.py", "src/cliff_trap_boundary_b_design.py",
    "src/agents/bootstrapped_dqn.py", "src/fixed_replay.py", "src/fixed_replay_eval.py",
    "src/cliff_trap_boundary_numeric.py", "src/cliff_trap_boundary.py",
    "src/oracle.py", "src/envs/tabular_mdps.py", "src/envs/reward_noise.py",
    "src/cliff_trap_boundary_c_theory.py", "requirements.txt", "pyproject.toml",
)
PRIOR_FILES = (
    "results/fixed_replay/cliff_trap_v1/manifest.json",
    "results/confirmation/cliff_trap_v1/protocol.json",
    "results/cliff_trap_boundary/04A_v1/audit.json",
    "results/cliff_trap_boundary/04B_v1/protocol.json",
    "results/cliff_trap_boundary/04B_v1/PROTOCOL.md",
    "results/cliff_trap_boundary/04B_v1/analysis_provenance.json",
    "results/cliff_trap_boundary/04B2_v1/audit.json",
    "results/cliff_trap_boundary/04B2_v1/README.md",
    "results/cliff_trap_boundary/04B2_v1/pairing_blocks.csv",
    "results/cliff_trap_boundary/04B2_v1/controlled_cutoff_response_blocks.csv",
    "results/cliff_trap_boundary/04B2_v1/controlled_minus_ordinary_blocks.csv",
    "results/cliff_trap_boundary/04B2_v1/historical_tail_tolerance.csv",
    "results/cliff_trap_boundary/04B2_v1/controlled_cutoff_response_summary.csv",
)
INITIAL = ("prior_q_samples", "initial_trainable_q_samples", "initial_q_samples", "initial_target_q_samples")


def _seeds(obj):
    if isinstance(obj, list):
        for item in obj:
            yield from _seeds(item)
    elif isinstance(obj, dict):
        for name, value in obj.items():
            if ("seed" in name and type(value) is int):
                yield value
            elif isinstance(value, (list, dict)):
                yield from _seeds(value)


def _verify_fresh_seeds(datasets):
    former = set(range(1010))
    checked = []
    for name in PRIOR_FILES:
        path = ROOT / name
        if path.is_file() and path.suffix == ".json":
            former.update(_seeds(json.loads(path.read_text())))
            checked.append(name)
    fresh = set(STREAMS.values())
    fresh.update(d[key] for d in datasets for key in SEED_FIELDS)
    overlap = fresh & former
    if overlap:
        raise ValueError(f"04C numeric seed collision with earlier recorded streams: {sorted(overlap)}")
    per_role = {key: {row[key] for row in datasets} for key in SEED_FIELDS}
    if set.intersection(*per_role.values()) or len(set.union(*per_role.values())) != sum(map(len, per_role.values())):
        raise ValueError("04C seed roles overlap")
    return {"distinct_fresh_seed_values": len(fresh), "compared_previous_seed_values": len(former),
            "previous_seed_sources": checked}


def _checkpoints_for(record, job_list):
    return sorted({update for job in job_list if job["dataset_id"] == record["dataset_id"]
                   for update in job["checkpoints"]})


def _prepare(record, checkpoints):
    source = replay(record)
    return source, {
        **describe(source),
        "batch_prefix_sha256": {str(n): _sha256(source.schedule.minibatch_indices[:n]) for n in checkpoints},
        "consumed_prefix_sha256": _expected_consumption(source, checkpoints),
    }


def _write_plan(root, protocol, digest):
    text = f"""# 04C frozen protocol

Frozen {protocol['frozen_at']} in Asia/Shanghai before any production learner was fit. HEAD `{protocol['git_head']}`. Protocol SHA-256 `{digest}`. The JSON includes the dirty source hashes, seed streams, fits, unique data counts, within-block pair IDs and replay-prefix hashes. Source checkout and earlier archives are retained.

- Four-state Cliff-Trap, gamma .95, safe reward .2, success +1, terminal catastrophe −10. Twenty independent .020 blocks. The first ten share hazard uniforms, row order, masks, initialization, priors and replay indices with .005. Only hazard outcomes can differ. Keep every draw, including identical pairs and zero events. Dataset sizes 550, 2200, 8800 use nested prefixes per state-action pair with independently shuffled orders. Ten independent Bernoulli(.5) masks are attached to original rows. Outcome-balanced masks are used only in the archived 04B2 diagnostic.
- Within each replay fit Huber 1, Huber 20 and MSE with the original DQN and finite sampled table. Match initial online/target Q and frozen priors. Both architectures preserve the original Double-DQN update, Adam, batch 64, global gradient norm and TD-loss scaling. The 12,000 endpoints are uninterrupted continuations through 750, 1000, 3000 and 6000. Fit outputs use atomic NPZ plus a hashed completion marker. Resume refits only unfinished jobs.
- Primary estimand is the paired DQN Huber 1 minus Huber 20 difference in wrong unanimity at .020, N=3200, 3000 updates over all 20 base blocks. Report the raw differences, paired 2×2, whole-block percentile 95% interval (20,000 draws, seed {STREAMS['bootstrap']}) and two-sided exact 95% marginal intervals. If the paired bootstrap collapses, difference the opposite endpoints of two 97.5% exact directional-discordance intervals for a conservative 95% bound.
- Growth contrasts use .020 Huber 1 at N=200 and N=3200, with N=800, Huber 20, MSE, .005 and both architectures displayed. Compare 3000 to 12000 at fixed N within the selected long cohort. Compare (N,updates) = (200,750), (800,3000), (3200,12000) in the same long cohort for equal expected draws per row. Neither an uncertain nor a small change alone establishes persistence. Link losses, hazards, sizes and checkpoints at the base-block level for all resampling.
- Signed gap is mean Q(advance) minus mean Q(safe) at the start. Use the archived float32 reduction and safe on exact fitted ties. Ideal float64 Q uses safe if the advantage is at most 1e-10. If any active pair is unsupported, retain the fitted result and mark the relevant ideal output undefined. True games are used in generation and scoring, with oracle regret tolerance 1e-8 and independent active-policy solves. Confidence is the vote share for the mean-Q action. Report ≥9 and 10 head coverage and joint and conditional wrong rates, with undefined empty conditionals. Baselines choose consistently safe or advance at every active state.
- Hazard sensitivity uses actual paired IDs and actual empirical ideal tables. Retain all 10 pairs at 3000 and the 5 paired long blocks where both hazards continue. Report high minus low gaps, signed changes and ties, switching directions and joint low-advance/high-safe choices. Report conditional diagnostics separately from complete pairs.
- Evidence in every head is the strict joint action prediction from the supported MSE and Huber 1 ideal heads on the same masks. At .020 report dataset rates, intersections and conditional errors with all denominators, plus paired Huber 20 outcomes. Count unique retained and unique actually consumed hazard and event rows separately from replay draws. Exact theoretical integrals condition on K and use independent mask retention conditional on the same realized dataset. The design simulation uses separate seed {STREAMS['theory']} and no trained outcomes.
- Record planned analyses before production starts. Analysis source can be finalized while workers run, before reading their results. Record its hashes and any corrections or additions in the amendment log.
"""
    (root / "PROTOCOL.md").write_text(text, encoding="utf-8")


def freeze(root: Path, smoke: bool) -> None:
    if root.exists():
        raise FileExistsError(f"choose a fresh directory: {root}")
    datasets, jobs = plan(smoke)
    design = {**verify_design(datasets), **_verify_fresh_seeds(datasets)}
    pooled, masked, keys = [], [], []
    for record in datasets:
        source, details = _prepare(record, _checkpoints_for(record, jobs))
        record.update(details)
        p_hat = record["event_count"] / record["hazard_count"]
        support = np.all(np.asarray(record["head_support"]) > 0, axis=(0, 1))
        rates = np.divide(record["head_event_count"], record["head_hazard_count"],
                          out=np.full(BASE_CONFIG.n_heads, np.nan), where=support)
        for variant, cutoff in VARIANTS.items():
            keys.append((record["dataset_id"], variant))
            pooled.append(ideal_q(p_hat, cutoff))
            masked.append(ideal_q(rates, cutoff))
    root.mkdir(parents=True)
    settings = {
        "environment": ENVIRONMENT, "agent": asdict(BASE_CONFIG), "variants": VARIANTS,
        "device": "cpu", "threads_per_worker": 1, "deterministic_algorithms": True,
        "hazard_sizes": list(SIZES), "hazard_share": 4/11,
        "move_order": "row identities attach to shared uniform draws and independent per-head masks",
    }
    write_json(root / "resolved_config.json", settings)
    write_npz(root / "forecasts.npz", dataset_id=np.asarray(keys)[:, 0], variant=np.asarray(keys)[:, 1],
              pooled_q=np.stack(pooled), masked_q=np.stack(masked))
    seed_columns = ("dataset_id", "base_block", "p", "N", "pair_id", *SEED_FIELDS, "event_count",
                    "hazard_count", "dataset_sha256", "mask_sha256", "row_order_sha256", "batch_indices_sha256")
    write_csv(root / "seed_index.csv", [{k: row[k] for k in seed_columns} for row in datasets])
    protocol = {
        "schema_version": 1, "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status_porcelain": subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT, text=True,
        ).splitlines(),
        "source_sha256": {p: file_sha256(ROOT / p) for p in TRAINING_FILES},
        "development_sha256": {p: file_sha256(ROOT / p) for p in PRIOR_FILES if (ROOT / p).is_file()},
        "missing_development_files": [p for p in PRIOR_FILES if not (ROOT / p).is_file()],
        "configuration_sha256": {p: file_sha256(root / p) for p in
                                 ("resolved_config.json", "forecasts.npz", "seed_index.csv")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)},
        "environment": ENVIRONMENT, "smoke": smoke, "seed_streams": STREAMS, "design_verification": design,
        "analysis": {"bootstrap_seed": STREAMS["bootstrap"], "bootstrap_replicates": 20000,
                     "ideal_tie_atol": 1e-10, "oracle_atol": 1e-8,
                     "fitted_tie": "float32 exact, safe on tie", "bootstrap_unit": "base_block"},
        "datasets": datasets, "jobs": jobs,
    }
    write_json(root / "protocol.json", protocol)
    digest = file_sha256(root / "protocol.json")
    (root / "protocol.sha256").write_text(f"{digest}  protocol.json\n", encoding="utf-8")
    _write_plan(root, protocol, digest)
    print(f"Frozen {len(datasets)} datasets and {len(jobs)} fits at {root}. SHA256 {digest}", flush=True)


def load_protocol(root):
    path = root / "protocol.json"
    digest = file_sha256(path)
    if (root / "protocol.sha256").read_text().split()[0] != digest:
        raise ValueError("frozen protocol hash changed")
    protocol = json.loads(path.read_text())
    paths = {root / p: h for p, h in protocol["configuration_sha256"].items()}
    for key in ("source_sha256", "development_sha256"):
        paths.update({ROOT / p: h for p, h in protocol[key].items()})
    for p, h in paths.items():
        if file_sha256(p) != h:
            raise ValueError(f"changed frozen input: {p}")
    observed = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}
    if protocol["versions"] != observed:
        raise ValueError(f"frozen environment differs: {observed}")
    return protocol, digest


def _unique_used(source, updates):
    ids = np.unique(source.schedule.minibatch_indices[:updates])
    ds = source.dataset
    mask = source.schedule.masks
    h, c = ids[ds.hazard_mask[ids]], ids[ds.catastrophe_mask[ids]]
    return mask[h].sum(axis=0, dtype=np.int64), mask[c].sum(axis=0, dtype=np.int64)


def _fit(root, job, record, digest):
    begun = time.monotonic()
    source, details = _prepare(record, sorted(int(n) for n in record["consumed_prefix_sha256"]))
    if any(value != record[k] for k, value in details.items()):
        raise ValueError(f"regenerated input differs for {record['dataset_id']}")
    cutoff = VARIANTS[job["variant"]]
    condition = TrainCondition(job["job_id"], job["architecture"], "mse" if cutoff is None else "huber",
                               cutoff or 1.0, tuple(job["checkpoints"]))
    group = train_replay_group(source.dataset, source.schedule, BASE_CONFIG, gamma=ENVIRONMENT["gamma"],
                               model_seed=record["model_seed"], conditions=[condition])
    result = group.results[job["job_id"]]
    updates = list(result.checkpoints)
    observed = {str(n): snap.prefix_sha256 for n, snap in result.checkpoints.items()}
    if observed != {str(n): record["consumed_prefix_sha256"][str(n)] for n in updates}:
        raise ValueError(f"actual batches differ for {job['job_id']}")
    snapshots = list(result.checkpoints.values())
    q = np.stack([s.q_samples for s in snapshots])
    residuals, scores = zip(*(_empirical_residuals(x, {**record, "huber_delta": cutoff}) for x in q), strict=True)
    hazard_used, event_used = zip(*(_unique_used(source, n) for n in updates), strict=True)
    if not np.isfinite(q).all():
        raise ValueError(f"nonfinite Q for {job['job_id']}")
    arrays = {
        "updates": np.asarray(updates), "q_samples": q,
        "target_q_samples": np.stack([s.target_q_samples for s in snapshots]),
        "backup_residuals": np.stack(residuals), "backup_scores": np.stack(scores),
        "head_unique_hazard_trained": np.stack(hazard_used), "head_unique_event_trained": np.stack(event_used),
        "head_hazard_count": np.asarray(record["head_hazard_count"]),
        "head_event_count": np.asarray(record["head_event_count"]),
        "head_pair_support": np.asarray(record["head_support"]),
        "residual_linear_count": np.asarray([s.linear_residuals if s.linear_residuals is not None else -1 for s in snapshots]),
        "residual_total_count": np.asarray([s.tracked_residuals if s.tracked_residuals is not None else -1 for s in snapshots]),
        "gradient_clipped_count": np.asarray([s.gradient_clip_updates for s in snapshots]),
        "gradient_norm_max": np.asarray([s.gradient_norm_max for s in snapshots]),
        **{key: getattr(result, key) for key in INITIAL},
    }
    for key, replay_key in (
        ("head_hazard_replay_count", "hazard_head_draws"), ("head_event_replay_count", "catastrophe_head_draws"),
        ("head_replay_count", "replay_head_draws"), ("hazard_replay_count", "hazard_replay_draws"),
        ("event_replay_count", "catastrophe_replay_draws"), ("replay_count", "replay_draws"),
    ):
        arrays[key] = np.asarray([s.replay[replay_key] for s in snapshots])
    path = root / "shards" / f"{job['job_id']}.npz"
    write_npz(path, **arrays)
    write_json(path.with_suffix(".json"), {
        "job_id": job["job_id"], "dataset_id": record["dataset_id"], "protocol_sha256": digest,
        "result_sha256": file_sha256(path), "observed_prefix_sha256": observed,
        "dataset_sha256": record["dataset_sha256"], "schedule_sha256": record["replay_sha256"],
        "initial_sha256": {key: _sha256(arrays[key]) for key in INITIAL},
        "runtime_seconds": time.monotonic() - begun, "optimizer_steps": updates[-1],
        "optimizer_runs": 1,
    })
    return job["job_id"]


def _validated_shard(root, job, record, digest):
    path = root / "shards" / f"{job['job_id']}.npz"
    marker = path.with_suffix(".json")
    if not marker.exists():
        return None
    meta = json.loads(marker.read_text())
    values = {
        "job_id": job["job_id"], "dataset_id": record["dataset_id"], "protocol_sha256": digest,
        "result_sha256": file_sha256(path), "dataset_sha256": record["dataset_sha256"],
        "schedule_sha256": record["replay_sha256"], "optimizer_steps": job["checkpoints"][-1],
        "optimizer_runs": 1, "observed_prefix_sha256": {
            str(n): record["consumed_prefix_sha256"][str(n)] for n in job["checkpoints"]},
    }
    if any(meta[k] != v for k, v in values.items()):
        raise ValueError(f"completed shard is inconsistent: {path}")
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["updates"], job["checkpoints"])
        np.testing.assert_array_equal(raw["initial_q_samples"], raw["initial_target_q_samples"])
        if raw["q_samples"].shape != (len(raw["updates"]), 10, 5, 2) or not np.isfinite(raw["q_samples"]).all():
            raise ValueError(f"invalid shard predictions: {path}")
        if meta["initial_sha256"] != {key: _sha256(raw[key]) for key in INITIAL}:
            raise ValueError(f"invalid initialization: {path}")
    return meta


def train(root: Path, workers: int) -> None:
    protocol, digest = load_protocol(root)
    jobs = {job["job_id"]: job for job in protocol["jobs"]}
    datasets = {r["dataset_id"]: r for r in protocol["datasets"]}
    (root / "shards").mkdir(exist_ok=True)
    complete = {}
    for key, job in jobs.items():
        marker = _validated_shard(root, job, datasets[job["dataset_id"]], digest)
        if marker is not None:
            complete[key] = marker
    print(f"Validated {len(complete)} existing shards; {len(jobs) - len(complete)} to fit.", flush=True)
    pending = [job for key, job in jobs.items() if key not in complete]
    # Mix long DQN and table jobs and submit the longest matched cohorts early.
    pending.sort(key=lambda job: -job["checkpoints"][-1])
    started = time.monotonic()
    if pending:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_worker_init) as pool:
            futures = {pool.submit(_fit, root, job, datasets[job["dataset_id"]], digest): job for job in pending}
            for future in as_completed(futures):
                job = futures[future]
                key = future.result()
                if key != job["job_id"]:
                    raise ValueError("unexpected worker result")
                complete[key] = _validated_shard(root, job, datasets[job["dataset_id"]], digest)
                n = len(complete)
                if n <= 6 or n % 20 == 0 or n == len(jobs):
                    print(f"[{n}/{len(jobs)}] {key} ({time.monotonic()-started:.1f}s)", flush=True)
    initial_by_seed, index = {}, []
    for key, job in jobs.items():
        record, row = datasets[job["dataset_id"]], complete[key]
        seed = record["model_seed"]
        if row["initial_sha256"] != initial_by_seed.setdefault(seed, row["initial_sha256"]):
            raise ValueError(f"paired initialization diverged: {key}")
        fields = ("base_block", "pair_id", "p", "N", *SEED_FIELDS, "event_count", "hazard_count", "dataset_sha256")
        index.append({**job, **{k: record[k] for k in fields},
                      **{k: row[k] for k in ("result_sha256", "schedule_sha256", "runtime_seconds", "optimizer_steps")},
                      "initial_q_sha256": row["initial_sha256"]["initial_q_samples"],
                      "prior_q_sha256": row["initial_sha256"]["prior_q_samples"],
                      "shard": f"shards/{key}.npz"})
    write_csv(root / "run_index.csv", index)
    if pending or not (root / "completion.json").exists():
        write_json(root / "completion.json", {
            "protocol_sha256": digest, "fits": len(index), "optimizer_steps": sum(i["optimizer_steps"] for i in index),
            "workers": workers, "elapsed_seconds": time.monotonic() - started,
            "paired_initializations_verified": len(initial_by_seed), "optimizer_runs_per_fit": 1,
        })
    print(f"Validated {len(index)} paired fits, each using one optimizer across its checkpoints.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "freeze", "train", "theory", "analyze"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "dry-run":
        datasets, jobs = plan(args.smoke)
        counts = {}
        for arch in ARCHITECTURES:
            group = [j for j in jobs if j["architecture"] == arch]
            counts[arch] = {"datasets": len(datasets), "fits": len(group),
                            "continuations": sum(j["checkpoints"][-1] == 12000 for j in group),
                            "optimizer_steps": sum(j["checkpoints"][-1] for j in group)}
        print(json.dumps(counts, indent=2))
    elif args.stage == "freeze":
        freeze(args.output, args.smoke)
    elif args.stage == "train":
        if not 1 <= args.workers <= 16:
            parser.error("worker count must be between 1 and 16")
        train(args.output, args.workers)
    elif args.stage == "theory":
        from src.cliff_trap_boundary_c_theory import run_theory

        load_protocol(args.output)
        run_theory(args.output)
    else:
        from src.cliff_trap_boundary_c_report import analyze

        protocol, digest = load_protocol(args.output)
        analyze(args.output, protocol, digest)


if __name__ == "__main__":
    main()
