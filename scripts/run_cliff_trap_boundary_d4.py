"""Plan, freeze, run, and regenerate the paired 04D4 Cliff-Trap study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import mkdtemp
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

from scripts.run_cliff_trap_boundary_b import _worker_init, file_sha256, write_json, write_npz
from src.cliff_trap_boundary_d4_inputs import (
    ARCHIVE, BASELINE_KEYS, BOUNDARY, CHECKPOINTS, PIN, PLAN_FILES, ROOT, THREAD_ENV, TRACE_START,
    archived_design, checked_pair, create_protocol, git, load_protocol, read_json, rebuilt_pair, runtime,
)


DEFAULT_ROOT = ROOT / BOUNDARY / "04D4_v1"


def dry_run() -> dict:
    blocks, _, archive = archived_design()
    return {
        "archive": archive, "mechanism_check_is_secondary": True, "hazard_probability": .005,
        "blocks": [{key: row[key] for key in ("base_block", "dataset_id", "archive_job_id", "event_count")}
                   for row in blocks],
        "paired_cutoffs": [1, 64], "costs": [10, 40], "checkpoints": list(CHECKPOINTS),
        "trace_start": TRACE_START, "fitted_updates": 0, "planned_pairs": 20, "planned_fits": 40,
        "traced_baseline_fits": 10, "new_fits": 30, "planned_updates": 120000,
    }


def _freeze_commit(directory: Path, protocol: dict, commit: str, digest: str) -> None:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None or git("rev-parse", f"{commit}^{{commit}}") != commit:
        raise ValueError("pass the full SHA of the committed freeze")
    subprocess.run(["git", "merge-base", "--is-ancestor", PIN, commit], cwd=ROOT, check=True)
    if git("rev-parse", f"{commit}^") != protocol["base_revision"]:
        raise ValueError("freeze commit parent differs from the pre-freeze checkout")
    for name, expected in {
        **protocol["source_sha256"],
        **{f"{BOUNDARY}/04D4_v1/{name}": h for name, h in protocol["files_sha256"].items()},
        f"{BOUNDARY}/04D4_v1/protocol.json": digest,
        f"{BOUNDARY}/04D4_v1/protocol.sha256": file_sha256(directory / "protocol.sha256"),
    }.items():
        actual = hashlib.sha256(subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)).hexdigest()
        if actual != expected:
            raise ValueError(f"freeze commit does not contain the intended inputs: {name}")


def _run_pair(root: Path, pair: dict, record: dict, protocol_sha: str, commit: str | None) -> dict:
    from src.cliff_trap_boundary_d4_trace import compare_archive, train_pair

    started = perf_counter()
    checkpoints = tuple(pair["checkpoints"])
    before, after, checks = rebuilt_pair(record, checkpoints, archived=commit is not None)
    if checks != record["checks"]:
        raise ValueError(f"frozen input did not reproduce for {pair['pair_id']}")
    arrays, trace = train_pair(before, after, record["model_seed"], pair["cutoff"],
                               checkpoints=checkpoints, trace_start=pair["trace_start"])
    if trace["initial_sha256"] != record["initial_sha256"]:
        raise ValueError("actual initial outputs differ from the frozen initialization")
    complete = trace["status"] == "completed"
    keys = (("observed_prefix_sha256", "expected_prefix_sha256"),
            ("observed_reward_independent_sha256", "expected_reward_independent_sha256"))
    for observed_key, expected_key in keys:
        observed, expected = trace[observed_key], checks[expected_key]
        if complete and observed != expected:
            raise ValueError(f"actual consumed prefixes differ from frozen arrays: {observed_key}")
        if any(value != expected[cost][step] for cost, prefixes in observed.items()
               for step, value in prefixes.items()):
            raise ValueError(f"actual consumed prefix differs before failure: {observed_key}")

    parity = None
    if commit and pair["cutoff"] == 1:
        with np.load(root / "archive_baselines.npz", allow_pickle=False) as packed:
            index = packed["job_id"].tolist().index(record["archive_job_id"])
            archive = {name: packed[name][index] for name in BASELINE_KEYS}
        parity = compare_archive(arrays, archive)
    result = {
        **trace, **pair, "input_checks": checks, "input_checks_verified": True,
        "expected_initial_sha256": record["initial_sha256"],
        "dataset_id": record["dataset_id"], "archive_job_id": record.get("archive_job_id"),
        "baseline_parity": parity, "wall_seconds": perf_counter() - started,
    }

    pairs = root / "pairs"
    staging = Path(mkdtemp(prefix=f".{pair['pair_id']}-", dir=pairs))
    try:
        write_npz(staging / "trace.npz", **arrays)
        write_json(staging / "metadata.json", result)
        write_json(staging / "receipt.json", {
            "schema_version": 1, "pair_id": pair["pair_id"], "protocol_sha256": protocol_sha,
            "freeze_commit": commit, "trace_sha256": file_sha256(staging / "trace.npz"),
            "metadata_sha256": file_sha256(staging / "metadata.json"),
        })
        staging.rename(pairs / pair["pair_id"])
        checked_pair(pairs / pair["pair_id"], protocol_sha256=protocol_sha, freeze_commit=commit, input_check=checks)
    except BaseException:
        if staging.is_dir():
            shutil.rmtree(staging)
        raise
    return {"pair_id": pair["pair_id"], "status": result["status"], "wall_seconds": result["wall_seconds"]}


def _run_all(root: Path, protocol: dict, digest: str, commit: str | None, workers: int) -> dict:
    blocks = {row["base_block"]: row for row in protocol["blocks"]}
    pairs = root / "pairs"
    pairs.mkdir(exist_ok=True)
    jobs, status = [], {}
    started = perf_counter()
    with (root / ".training.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        known = {pair["pair_id"] for pair in protocol["pairs"]}
        if any(path.name not in known and not path.name.startswith(".") for path in pairs.iterdir()):
            raise ValueError("unexpected pair evidence directory")
        for pair in protocol["pairs"]:
            pair_id = pair["pair_id"]
            block = blocks[pair["base_block"]]
            location = pairs / pair_id
            if location.exists():
                saved = checked_pair(location, protocol_sha256=digest, freeze_commit=commit,
                                     input_check=block["checks"])
                if any(saved.get(key) != value for key, value in pair.items()):
                    raise ValueError(f"saved pair conditions changed: {pair_id}")
                status[pair_id] = {"pair_id": pair_id, "status": saved["status"], "checked_resume": True,
                                   "wall_seconds": saved["wall_seconds"]}
            else:
                jobs.append((pair, block))

        provenance = {
            "freeze_commit": commit, "protocol_sha256": digest,
            "archive_commit": PIN, "archive_relative_path": ARCHIVE.as_posix(),
        }
        pre_training = root / "PRE_TRAINING_REVISION.json"
        if pre_training.exists():
            if read_json(pre_training) != provenance:
                raise ValueError("existing training provenance does not match the checked freeze")
        else:
            write_json(pre_training, provenance)

        if jobs:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn"),
                                     initializer=_worker_init) as pool:
                pending = {pool.submit(_run_pair, root, pair, block, digest, commit): pair["pair_id"]
                           for pair, block in jobs}
                for future in as_completed(pending):
                    pair_id = pending[future]
                    try:
                        status[pair_id] = future.result()
                    except Exception as error:
                        status[pair_id] = {"pair_id": pair_id, "status": "execution_failure",
                                           "error_type": type(error).__name__, "message": str(error)}
                    print(json.dumps(status[pair_id]), flush=True)
        report = {
            "invocation_time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "workers": workers,
            "seconds": perf_counter() - started, "pairs": [status[key] for key in sorted(status)],
        }
        if jobs or not (root / "training_status.json").exists():
            write_json(root / "training_status.json", report)
    return report


def train(root: Path, freeze_commit: str | None, workers: int) -> dict:
    protocol, digest = load_protocol(root)
    current = runtime()
    if any(current[key] != protocol["runtime"][key] for key in (
        "python", "numpy", "pyyaml", "torch", "machine", "cpu", "from_environment",
        "torch_threads_at_freeze", "torch_interop_threads", "deterministic_algorithms",
    )):
        raise ValueError("runtime differs from the pre-training freeze")
    if not 1 <= workers <= min(12, current["visible_cpus"]):
        raise ValueError("worker count exceeds the frozen execution limits")
    if protocol["smoke"] != (freeze_commit is None):
        raise ValueError("production needs a freeze commit and the disjoint fixture uses no commit")
    if freeze_commit:
        _freeze_commit(root, protocol, freeze_commit, digest)
        if archived_design()[2] != protocol["archive"]:
            raise ValueError("verified 04D3 archive changed since freeze")
    return _run_all(root, protocol, digest, freeze_commit, workers)


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("dry-run")
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--root", type=Path, required=True, help="fresh directory outside the checkout")
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--root", type=Path, required=True, help="fresh directory for the disjoint fixture")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    train_parser.add_argument("--freeze-commit", required=True)
    train_parser.add_argument("--workers", type=int, default=8)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.command == "analyze":
        from src.cliff_trap_boundary_d4_analysis import regenerate

        report = regenerate(args.root.resolve(), args.output.resolve(), compare=args.compare)
        print(json.dumps(report, indent=2))
        return
    if any(os.environ.get(key) != "1" for key in THREAD_ENV):
        parser.error("set OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS and NUMEXPR_NUM_THREADS to 1")
    _worker_init()
    if args.command == "dry-run":
        print(json.dumps(dry_run(), indent=2))
        return
    directory = args.root.resolve()
    if args.command == "freeze":
        protocol = create_protocol(directory, DEFAULT_ROOT)
        for name in PLAN_FILES:
            shutil.copyfile(DEFAULT_ROOT / name, directory / name)
        _, digest = load_protocol(directory)
        print(json.dumps({"blocks": len(protocol["blocks"]), "pairs": len(protocol["pairs"]),
                          "protocol_sha256": digest, "optimizer_steps": 0}))
        return
    if args.command == "smoke":
        create_protocol(directory, DEFAULT_ROOT, smoke=True)
        report = train(directory, None, 1)
    else:
        report = train(directory, args.freeze_commit, args.workers)
    if any(row["status"] == "execution_failure" for row in report["pairs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    _cli()
