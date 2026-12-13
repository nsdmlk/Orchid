"""Run or resume the frozen online Cliff-Trap confirmation panels."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import csv
import fcntl
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.run_cliff_trap import ROOT, _write_csv, _write_json, build_jobs, run_job


PANELS = {"original160": 160, "confirmation80": 80, "confirmation20": 20}
WEIGHTINGS = {"uniform", "occupancy_greedy_active"}
DEFAULT_ROOT = ROOT / "results/confirmation/cliff_trap_v1"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_protocol(root: Path, *, smoke: bool = False) -> tuple[dict, dict]:
    """Check frozen inputs and resolve the jobs before creating any run outputs."""
    protocol_path = root / "protocol.json"
    protocol = read_json(protocol_path)
    if protocol["panels"].keys() != PANELS.keys():
        raise ValueError("frozen protocol must contain the original, fresh-seed and diagnostic panels")
    source_hash = hashlib.sha256()
    source_paths = protocol["source_paths"]
    if not source_paths or len(set(source_paths)) != len(source_paths):
        raise ValueError("frozen source paths must be nonempty and unique")
    for name in source_paths:
        source_hash.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    if source_hash.hexdigest() != protocol["source_sha256"]:
        raise ValueError("training source differs from the frozen protocol")

    definitions = {}
    for name, expected_count in PANELS.items():
        panel = protocol["panels"][name]
        path = ROOT / panel["config_path"]
        if file_sha256(path) != panel["config_sha256"]:
            raise ValueError(f"{name} config SHA-256 differs from the frozen protocol")
        config = read_json(path)
        jobs = build_jobs(config)
        frozen_jobs = panel["jobs"]
        without_exports = [{key: value for key, value in job.items() if key != "save_inference"}
                           for job in frozen_jobs]
        if expected_count != panel["expected_runs"] or len(jobs) != expected_count or jobs != without_exports:
            raise ValueError(f"{name} jobs differ from the frozen protocol")
        by_id = {job["run_id"]: job for job in frozen_jobs}
        if any(type(job.get("save_inference", False)) is not bool for job in frozen_jobs):
            raise ValueError(f"{name} has an invalid inference export flag")
        if smoke:
            config = deepcopy(config)
            config["grid"]["seeds"] = config["grid"]["seeds"][:1]
            config["training"].update(n_episodes=8, eval_checkpoints=[2, 8])
            jobs = build_jobs(config)
        for job in jobs:
            if by_id[job["run_id"]].get("save_inference"):
                job["save_inference"] = True
        definitions[name] = {
            "config": config, "jobs": jobs, "config_path": panel["config_path"],
            "config_sha256": panel["config_sha256"],
        }
    exports = {(name, job["run_id"], job["agent"]["loss_type"], job["agent"]["huber_delta"])
               for name, panel in definitions.items() for job in panel["jobs"] if job.get("save_inference")}
    reserved = {(job["panel"], job["run_id"], job["loss_type"], job["huber_delta"])
                for job in protocol["model_exports"]}
    if len(exports) != 6 or len(protocol["model_exports"]) != 6 or exports != reserved:
        raise ValueError("jobs do not match the six frozen inference export reservations")
    runtime = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}
    if any(protocol["training_runtime"][key] != version for key, version in runtime.items()):
        raise ValueError("Python, NumPy or PyTorch version differs from the frozen training runtime")
    provenance = {
        "schema_version": 1, "budget": "smoke" if smoke else "full",
        "protocol_sha256": file_sha256(protocol_path), "source_paths": source_paths,
        "source_sha256": protocol["source_sha256"], **runtime,
    }
    return provenance, definitions


def artifact_names(job: dict) -> list[str]:
    names = ["metrics.csv", f"{job['run_id']}.npz"]
    if job.get("save_inference"):
        names.extend([f"{job['run_id']}.pt", f"{job['run_id']}.model.json"])
    return names


def validate_outputs(path: Path, job: dict) -> list[dict]:
    """Check a run's identity, checkpoints, counters and required audit fields."""
    run_id = job["run_id"]
    episodes = sorted(job["training"]["eval_checkpoints"])
    with (path / "metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    keys = {(int(row["episode"]), row["weighting"]) for row in rows}
    expected = {(episode, weighting) for episode in episodes for weighting in WEIGHTINGS}
    if keys != expected or len(rows) != len(expected):
        raise ValueError(f"{path} metrics do not cover the planned checkpoints and weightings")
    for row in rows:
        row["episode"] = int(row["episode"])
    rows.sort(key=lambda row: (row["episode"], row["weighting"]))
    for row in rows:
        for field, value in (("run_id", run_id), ("seed", job["seed"]), ("mode", job["mode"]),
                             ("environment_seed", job["environment_seed"]),
                             ("loss_type", job["agent"]["loss_type"]),
                             ("catastrophe_prob", job["environment"]["catastrophe_prob"]),
                             ("loss_distribution", job["environment"]["loss_distribution"])):
            if row[field] != str(value):
                raise ValueError(f"{path} metrics identify a different run ({field})")

    with np.load(path / f"{run_id}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["episode"], episodes, err_msg=f"{path} checkpoint episodes")
        states = job["environment"]["corridor_length"] + 1
        q = data["q_samples"]
        if q.shape != (len(episodes), job["agent"]["n_heads"], states, 2) or not np.isfinite(q).all():
            raise ValueError(f"{path} has invalid or incomplete head predictions")
        for field, values in (
            ("total_steps", data["total_steps"]),
            ("hazard_exposures", data["hazard_exposures"].sum(axis=(1, 2))),
            ("catastrophes_seen", data["catastrophe_counts"].sum(axis=(1, 2))),
            ("first_catastrophe_step", data["first_catastrophe_step"]),
            ("start_action", data["chosen_actions"][:, 0]),
        ):
            np.testing.assert_array_equal(np.repeat(values, len(WEIGHTINGS)),
                                          [int(row[field]) for row in rows], err_msg=f"{path} {field}")
    if job.get("save_inference"):
        weights_path = path / f"{run_id}.pt"
        model = read_json(path / f"{run_id}.model.json")
        if (model["run_id"] != run_id or model["weights_file"] != weights_path.name
                or model["weights_sha256"] != file_sha256(weights_path)):
            raise ValueError(f"{path} inference metadata disagrees with the archived weights")
    return rows


def read_shard(path: Path, job: dict, provenance: dict) -> list[dict]:
    complete = read_json(path / "complete.json")
    if complete["job"] != job or complete["provenance"] != provenance:
        raise ValueError(f"{path} has a different frozen job or provenance")
    expected_hashes = {name: file_sha256(path / name) for name in artifact_names(job)}
    if complete["artifacts_sha256"] != expected_hashes:
        raise ValueError(f"{path} completed artifact hash mismatch")
    return validate_outputs(path, job)


def run_shard(group: Path, job: dict, provenance: dict) -> list[dict]:
    destination = group / "shards" / job["run_id"]
    # Training can write partial checkpoint files. Expose the shard only once
    # every expected artifact has been written, checked and hashed.
    with TemporaryDirectory(prefix=f".{job['run_id']}-", dir=destination.parent) as folder:
        staging = Path(folder)
        _write_csv(staging / "metrics.csv", run_job(job, str(staging)))
        rows = validate_outputs(staging, job)
        files = {name: file_sha256(staging / name) for name in artifact_names(job)}
        _write_json(staging / "complete.json", {"job": job, "provenance": provenance, "artifacts_sha256": files})
        staging.rename(destination)
    return rows


def publish_artifacts(group: Path, job: dict) -> None:
    shard = group / "shards" / job["run_id"]
    for name in artifact_names(job)[1:]:
        source, target = shard / name, group / name
        if target.exists() and (source.samefile(target) or file_sha256(source) == file_sha256(target)):
            continue
        temporary = group / f".{name}.publishing"
        temporary.unlink(missing_ok=True)
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(target)


def save_group(group: Path, manifest: dict, rows: list[dict]) -> None:
    completed = manifest["completed_runs"]
    manifest["status"] = "complete" if len(completed) == len(manifest["jobs"]) else "running"
    # Rebuild aggregate views from the complete shards. Interrupted writes to
    # an aggregate never require rerunning training.
    if rows:
        _write_csv(group / "metrics.csv", rows)
    _write_json(group / "manifest.json", manifest)


def execute(root: Path, definitions: dict, provenance: dict, workers: int) -> None:
    manifest_path = root / "manifest.json"
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    if manifest_path.exists():
        study = read_json(manifest_path)
        if study["provenance"] != provenance:
            raise ValueError("run root has different frozen input, source, budget, or Python runtime")
    else:
        study = {"provenance": provenance, "git_head_at_start": revision.stdout.strip()}

    pending = []
    manifests = {}
    group_rows = {}
    for panel, definition in definitions.items():
        group = root / panel
        shard_root = group / "shards"
        shard_root.mkdir(parents=True, exist_ok=True)
        group_provenance = {**provenance, "panel": panel, "config_sha256": definition["config_sha256"]}
        manifest = {**definition, "panel": panel, "provenance": group_provenance, "completed_runs": []}
        planned = {job["run_id"] for job in definition["jobs"]}
        unexpected = {path.name for path in shard_root.iterdir() if not path.name.startswith(".")} - planned
        if unexpected:
            raise ValueError(f"{group} has unplanned shard IDs: {sorted(unexpected)}")
        manifests[panel] = manifest
        group_rows[panel] = []
        for job in definition["jobs"]:
            shard = shard_root / job["run_id"]
            if shard.exists():
                rows = read_shard(shard, job, group_provenance)
                group_rows[panel].extend(rows)
                manifest["completed_runs"].append(job["run_id"])
                publish_artifacts(group, job)
            else:
                pending.append((panel, job, group_provenance))
        save_group(group, manifest, group_rows[panel])
        print(f"{panel}: {len(manifest['completed_runs'])}/{len(manifest['jobs'])} verified shards", flush=True)

    def save_study(status: str, **details) -> None:
        study.pop("error", None)
        study.update(status=status, **details)
        study["panels"] = {
            panel: {"status": manifest["status"], "completed_runs": len(manifest["completed_runs"]),
                    "expected_runs": len(manifest["jobs"])}
            for panel, manifest in manifests.items()
        }
        _write_json(manifest_path, study)

    save_study("running")
    if pending:
        # Dispatch only a bounded number of tasks, so interrupting the parent
        # does not leave an entire panel queued in the executor.
        jobs = iter(pending)
        # This CPU runner does not execute tensor work in the parent process.
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"))
        active = {}

        def submit_next() -> None:
            item = next(jobs, None)
            if item is not None:
                panel, job, group_provenance = item
                active[pool.submit(run_shard, root / panel, job, group_provenance)] = (panel, job)

        try:
            for _ in range(min(workers, len(pending))):
                submit_next()
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    panel, job = active.pop(future)
                    group_rows[panel].extend(future.result())
                    manifest = manifests[panel]
                    manifest["completed_runs"].append(job["run_id"])
                    manifest["completed_runs"].sort()
                    group = root / panel
                    publish_artifacts(group, job)
                    save_group(group, manifest, group_rows[panel])
                    save_study("running")
                    print(f"{panel} [{len(manifest['completed_runs'])}/{len(manifest['jobs'])}] {job['run_id']}",
                          flush=True)
                    submit_next()
        except KeyboardInterrupt:
            save_study("interrupted")
            raise
        except Exception as exc:
            save_study("failed", error=str(exc))
            raise
        finally:
            pool.shutdown(cancel_futures=True)

    save_study("complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="directory containing frozen protocol.json and full-run outputs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="write an eight-episode check to a sibling root")
    parser.add_argument("--dry-run", action="store_true", help="validate frozen inputs and list planned run counts")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    protocol_root = args.root.resolve()
    provenance, definitions = load_protocol(protocol_root, smoke=args.smoke)
    output = protocol_root.with_name(protocol_root.name + "_smoke") if args.smoke else protocol_root
    for panel, definition in definitions.items():
        print(f"{panel}: {len(definition['jobs'])} runs, {definition['config']['training']['n_episodes']} episodes")
    print(f"Output: {output}", flush=True)
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=True)
    directory = os.open(output, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another confirmation runner is using {output}") from exc
        execute(output, definitions, provenance, args.workers)
    finally:
        os.close(directory)


if __name__ == "__main__":
    main()
