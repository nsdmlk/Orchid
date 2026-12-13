"""Freeze, run, verify and analyze the prospective Cliff-Trap readout study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile


ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = Path("results/cliff_trap_boundary")
OUTPUT = BOUNDARY / "04D3_v1"
MODULE = "scripts.run_cliff_trap_boundary_d3"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def atomic_json(path: Path, payload: dict) -> None:
    scratch = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        scratch.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _blob_digest(revision: str, path: str) -> str:
    return hashlib.sha256(git("show", f"{revision}:{path}")).hexdigest()


def verify_freeze_commit(root: Path, protocol: dict, revision: str) -> dict:
    """Check the local pre-training revision against the actual frozen implementation."""
    resolved = git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", resolved, "HEAD")
    name = (root / "protocol.json").resolve().relative_to(ROOT).as_posix()
    digest = hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest()
    if _blob_digest(resolved, name) != digest:
        raise ValueError("the supplied commit does not contain this frozen protocol")
    for filename, expected in protocol["config_sha256"].items():
        path = (root / filename).resolve().relative_to(ROOT).as_posix()
        if _blob_digest(resolved, path) != expected:
            raise ValueError(f"the supplied commit does not contain the frozen input: {filename}")
    for path, expected in protocol["source_sha256"].items():
        if _blob_digest(resolved, path) != expected:
            raise ValueError(f"the supplied commit does not contain the frozen source: {path}")
    return {"pre_training_commit": resolved, "protocol_sha256": digest,
            "local_prospective_commit": True, "public_preregistration": False}


@contextmanager
def exclusive_run(root: Path):
    with (root / ".train.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another runner holds the study lock") from error
        yield


def _quarantine(root: Path, job: dict, paths: tuple[Path, ...], error: Exception) -> None:
    damaged = root / "diagnostics" / f"{job['job_id']}-{time.time_ns()}"
    damaged.mkdir(parents=True)
    for path in paths:
        if path.is_file():
            path.replace(damaged / path.name)
    atomic_json(damaged / "reason.json", {"job_id": job["job_id"], "error": str(error)})
    print(f"Preserved invalid shard for {job['job_id']}; retrying its original inputs.", flush=True)


def run(root: Path, workers: int, revision: str | None) -> dict:
    from src.cliff_trap_boundary_d3_design import _versions, load_protocol
    from src.cliff_trap_boundary_d3_train import files, fit, inspect, worker_init

    if not 1 <= workers <= min(os.cpu_count() or 1, 16):
        raise ValueError("workers must be between one and the smaller of 16 or the local CPU count")
    protocol = load_protocol(root)
    current = _versions()
    for field in ("python", "numpy", "torch", "machine", "cpu"):
        if current[field] != protocol["runtime"][field]:
            raise ValueError(f"training {field} differs from the frozen environment")
    datasets = {row["dataset_id"]: row for row in protocol["datasets"]}
    jobs = protocol["jobs"]
    digest = hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest()
    with exclusive_run(root):
        if not protocol["smoke"]:
            if revision is None:
                raise ValueError("production training requires --freeze-commit")
            receipt = verify_freeze_commit(root, protocol, revision)
            sidecar = root / "PRE_TRAINING_REVISION.json"
            if sidecar.exists():
                if json.loads(sidecar.read_text(encoding="utf-8")) != receipt:
                    raise ValueError("existing work has a different pre-training receipt")
            elif any((root / "shards").glob("*")):
                raise ValueError("production shards exist without a pre-training receipt")
            else:
                atomic_json(sidecar, receipt)
        (root / "shards").mkdir(exist_ok=True)
        pending, done = [], {}
        for job in jobs:
            dataset = datasets[job["dataset_id"]]
            try:
                record = inspect(root, job, dataset, digest)
            except (ValueError, OSError, KeyError, TypeError, AssertionError, BadZipFile) as error:
                _quarantine(root, job, files(root, job), error)
                record = None
            if record is None:
                partial = files(root, job)
                if any(p.exists() for p in partial):
                    _quarantine(root, job, partial, ValueError("partial shard without a valid marker"))
                pending.append((root, job, dataset, digest))
            else:
                done[job["job_id"]] = record
        resumed = len(done)
        started = time.perf_counter()
        print(f"{resumed} verified; {len(pending)} pending on {workers} workers.", flush=True)
        failures = []
        if pending:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=worker_init) as pool:
                futures = {pool.submit(fit, *args): args[1:] for args in pending}
                for future in as_completed(futures):
                    job, dataset, _ = futures[future]
                    name = job["job_id"]
                    try:
                        future.result()
                        record = inspect(root, job, dataset, digest)
                        if record is None:
                            raise ValueError("completed worker left no validated shard")
                        done[name] = record
                        if len(done) % 5 == 0 or len(done) == len(jobs):
                            print(f"{len(done)}/{len(jobs)} fits validated.", flush=True)
                    except Exception as error:
                        failure = {"job_id": name, "type": type(error).__name__, "message": str(error)}
                        failures.append(failure)
                        diagnostics = root / "diagnostics"
                        diagnostics.mkdir(exist_ok=True)
                        atomic_json(diagnostics / f"{name}-{time.time_ns()}.json", failure)
                        print(f"{name} failed: {error}", file=sys.stderr, flush=True)
        report = {"planned_fits": len(jobs), "verified_fits": len(done), "reused_fits": resumed,
                  "workers": workers, "invocation_wall_seconds": time.perf_counter() - started,
                  "failures": failures, "jobs": [done[key] for key in sorted(done)]}
        atomic_json(root / "training_status.json", report)
        if failures or len(done) != len(jobs):
            raise RuntimeError("incomplete study; see training_status.json and resume the same frozen inputs")
    return {key: val for key, val in report.items() if key != "jobs"}


def compare_outputs(output: Path, reference: Path) -> dict:
    """Compare independently rebuilt tables and numeric archives byte for byte."""
    kinds = {".csv", ".npz", ".json", ".png", ".pdf"}
    paths = {path.relative_to(output) for path in output.rglob("*") if path.suffix in kinds}
    expected = {path.relative_to(reference) for path in reference.rglob("*") if path.suffix in kinds}
    if not paths or paths != expected:
        raise ValueError(f"regeneration members differ: {sorted(paths ^ expected)}")
    differences = [str(path) for path in sorted(paths) if (output / path).read_bytes() != (reference / path).read_bytes()]
    if differences:
        raise ValueError(f"regenerated outputs differ: {differences}")
    return {"verified_outputs": len(paths), "byte_identical": True,
            "members": {str(path): hashlib.sha256((output / path).read_bytes()).hexdigest()
                        for path in sorted(paths)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dry = commands.add_parser("dry-run")
    dry.add_argument("--smoke", action="store_true")
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--root", type=Path, default=OUTPUT)
    freeze.add_argument("--smoke", action="store_true")
    train = commands.add_parser("train", aliases=["resume"])
    train.add_argument("--root", type=Path, default=OUTPUT)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--freeze-commit")
    check = commands.add_parser("historical-parity")
    check.add_argument("--archive", type=Path, default=BOUNDARY / "04C_v1")
    check.add_argument("--report", type=Path)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--root", type=Path, default=OUTPUT)
    analyze.add_argument("--output", type=Path)
    analyze.add_argument("--compare", type=Path)
    analyze.add_argument("--comparison-report", type=Path)
    package = commands.add_parser("package")
    package.add_argument("--root", type=Path, default=OUTPUT)
    package.add_argument("--review", type=Path, default=BOUNDARY / "04D3_review_v1")
    package.add_argument("--github-status", type=Path, required=True)
    args = parser.parse_args()
    for name in THREADS:
        os.environ[name] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.command == "package":
        from scripts.package_cliff_trap_boundary_d3 import build

        result = build(args.root, args.review, args.github_status)
    elif args.command == "historical-parity":
        from src.cliff_trap_boundary_d3_train import historical_parity

        result = historical_parity(args.archive)
        if args.report:
            atomic_json(args.report, result)
    elif args.command in {"train", "resume"}:
        result = run(args.root, args.workers, args.freeze_commit)
    else:
        from src.cliff_trap_boundary_d3_design import dry_run, load_protocol
        from src.cliff_trap_boundary_d3_design import freeze as freeze_study

        if args.command == "dry-run":
            result = dry_run(smoke=args.smoke)
        elif args.command == "freeze":
            protocol = freeze_study(args.root, smoke=args.smoke)
            result = {"smoke": args.smoke, "datasets": len(protocol["datasets"]),
                      "jobs": len(protocol["jobs"]), "root": str(args.root)}
        else:
            from src.cliff_trap_boundary_d3_analysis import analyze as analyze_study

            output = args.output or args.root / "analysis"
            if output.exists():
                raise FileExistsError(f"choose a fresh analysis output: {output}")
            result = analyze_study(args.root, output, load_protocol(args.root))
            if args.compare:
                result = compare_outputs(output, args.compare)
                if args.comparison_report:
                    atomic_json(args.comparison_report, result)
    print(json.dumps(result, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
