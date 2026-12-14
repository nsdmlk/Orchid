"""Freeze and verify the paired 04D4 inputs and compact receipts."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
from zoneinfo import ZoneInfo

import numpy as np
import torch

from scripts.run_cliff_trap_boundary_b import _expected_consumption, file_sha256, write_json, write_npz
from src.cliff_trap_boundary_b_train import TrainCondition, _build_agent
from src.cliff_trap_boundary_c_inputs import BASE_CONFIG, CReplay, ENVIRONMENT, SEED_FIELDS, describe, replay
from src.cliff_trap_boundary_d3_design import _versions, load_protocol as load_d3_protocol
from src.fixed_replay import FixedReplayDataset, _sha256


ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = Path("results/cliff_trap_boundary")
ARCHIVE = BOUNDARY / "04D3_v1"
PIN = "b70b9da1338792179b0c50fa1878df5393774c85"
ARCHIVE_PROTOCOL = "05479518dfead665bab5bf3fbf78e92f892773ec11299782156bfab687b04f53"
ARCHIVE_PREDICTIONS = "0fddf11027f02a1963d6f146ad6509098199c900e296db46a7c553bff507876e"
REWARD_INDEPENDENT_HEADER = b"orchid replay indices, transitions and head masks excluding rewards v1\n"
COSTS = (10, 40)
CUTOFFS = (1, 64)
CHECKPOINTS = (750, 1000, 3000)
TRACE_START = 2501
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
INITIAL_KEYS = ("prior_q_samples", "initial_trainable_q_samples", "initial_q_samples", "initial_target_q_samples")
BASELINE_KEYS = (
    *INITIAL_KEYS, "updates", "trace_updates", "q_samples", "target_q_samples",
    "online_start_q", "target_start_q",
)
ARCHIVE_MEMBERS = {
    BOUNDARY / "04A_v1/NOTE.md",
    *(ARCHIVE / name for name in (
        "NOTE.md", "protocol.json", "protocol.sha256", "resolved_config.json", "TESTS.json",
        "analysis/run_index.csv", "analysis/verification.json", "analysis/predictions.npz",
    )),
}
METHOD_FILES = (
    "scripts/run_cliff_trap_boundary_d4.py",
    "scripts/package_cliff_trap_boundary_d4.py",
    "src/cliff_trap_boundary_d4_inputs.py",
    "src/cliff_trap_boundary_d4_oracle.py",
    "src/cliff_trap_boundary_d4_trace.py",
    "src/cliff_trap_boundary_d4_analysis.py",
    "tests/test_cliff_trap_boundary_d4_inputs.py",
    "tests/test_cliff_trap_boundary_d4_analysis.py",
    "tests/test_cliff_trap_boundary_d4_oracle.py",
    "tests/test_cliff_trap_boundary_d4_trace.py",
)
PLAN_FILES = ("PROTOCOL.md", "PROOF.md", "TESTS.json")
PAIR_MEMBERS = frozenset({"trace.npz", "metadata.json", "receipt.json"})


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_blob(path: Path) -> str:
    return hashlib.sha256(subprocess.check_output(["git", "show", f"{PIN}:{path.as_posix()}"], cwd=ROOT)).hexdigest()


def runtime() -> dict:
    return {
        **_versions(),
        "device": "cpu",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "visible_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "platform": platform.system(),
        "git": git("--version"),
        "ruff": "0.15.7",
    }


def archived_design() -> tuple[list[dict], dict[str, np.ndarray], dict]:
    """Authenticate the pinned 04D3 files and extract exactly the ten low-hazard jobs."""
    if git("remote", "get-url", "origin").rstrip("/") != "https://github.com/nsdmlk/Orchid.git":
        raise ValueError("origin differs from nsdmlk/Orchid")
    pinned = {path.as_posix(): _git_blob(path) for path in sorted(ARCHIVE_MEMBERS)}
    if any(file_sha256(ROOT / path) != digest for path, digest in pinned.items()):
        raise ValueError("archival inputs differ from the pinned 04D3 blobs")
    if (pinned[f"{ARCHIVE}/protocol.json"], pinned[f"{ARCHIVE}/analysis/predictions.npz"]) != (
        ARCHIVE_PROTOCOL, ARCHIVE_PREDICTIONS,
    ):
        raise ValueError("pinned 04D3 protocol or compact predictions checksum changed")
    if (ROOT / "pyproject.toml").read_bytes() != b".":
        raise ValueError("root pyproject.toml differs from the archived one-byte period")

    directory = ROOT / ARCHIVE
    # This checks 04D3's frozen config inputs and every inventoried source file.
    historic = load_d3_protocol(directory)
    # Also honor the recorded glob inventory for the historical study.
    from src.cliff_trap_boundary_d3_design import source_inventory

    if {p.as_posix() for p in source_inventory()} != set(historic["source_sha256"]):
        raise ValueError("04D3 source inventory differs from the frozen study")
    proof = read_json(directory / "analysis/verification.json")
    run_file = directory / "analysis/run_index.csv"
    if (proof["protocol_sha256"], proof["predictions_sha256"], proof["table_sha256"]["run_index.csv"]) != (
        ARCHIVE_PROTOCOL, ARCHIVE_PREDICTIONS, file_sha256(run_file),
    ):
        raise ValueError("04D3 analysis verification differs from archive")
    with run_file.open(newline="", encoding="utf-8") as handle:
        runs = {row["job_id"]: row for row in csv.DictReader(handle)}
    jobs = {job["dataset_id"]: job for job in historic["jobs"] if job["arm"] == "A" and job["variant"] == "huber1"}
    blocks = sorted((record.copy() for record in historic["datasets"] if record["p"] == .005),
                    key=lambda row: row["base_block"])
    if [row["base_block"] for row in blocks] != list(range(10)):
        raise ValueError("low-hazard blocks differ from the frozen cohort")
    for block in blocks:
        job = jobs[block["dataset_id"]]
        run = runs[job["job_id"]]
        if (job["architecture"], job["checkpoints"], job["trace_start"]) != ("dqn", list(CHECKPOINTS), TRACE_START):
            raise ValueError("unexpected 04D3 learner or archive timing")
        fields = ("dataset_sha256", "mask_sha256", "dataset_id")
        if any(run[field] != block[field] for field in fields) or (
            run["schedule_sha256"] != block["replay_sha256"]
            or run["last_consumed_prefix_sha256"] != block["consumed_prefix_sha256"]["3000"]
            or run["status"] != "completed" or run["optimizer_steps"] != "3000"
            or block["N"] != 3200
        ):
            raise ValueError("04D3 run index differs from frozen record")
        block["archive_job_id"] = job["job_id"]
        block["archive_shard_sha256"] = run["result_sha256"]
    job_ids = [block["archive_job_id"] for block in blocks]
    with np.load(directory / "analysis/predictions.npz", allow_pickle=False) as saved:
        positions = {job_id: index for index, job_id in enumerate(saved["job_id"].tolist())}
        if len(positions) != 120 or saved["protocol_sha256"].item() != ARCHIVE_PROTOCOL:
            raise ValueError("04D3 compact prediction inventory or embedded checksum differs")
        selected = [positions[job_id] for job_id in job_ids]
        baseline = {key: saved[key][selected] for key in BASELINE_KEYS}
    baseline["job_id"] = np.asarray(job_ids)
    return blocks, baseline, {"revision": PIN, "files_sha256": pinned, "runtime": historic["runtime"]}


def substitute(source: CReplay, old: int, new: int) -> CReplay:
    """Replace only terminal rewards on a copy with the original dtype."""
    ds = source.dataset
    events = ds.catastrophe_mask
    if (not np.all(ds.rewards[events] == old)
            or np.any(events & ~ds.hazard_mask)
            or not np.array_equal(ds.next_states == ds.corridor_length, events)
            or not np.all((ds.terminated == 0) | (ds.terminated == 1))):
        raise ValueError("input is not the expected constant-loss terminal path")
    rewards = ds.rewards.copy()
    rewards[events] = new
    return CReplay(
        FixedReplayDataset(ds.states, ds.actions, rewards, ds.next_states, ds.terminated, ds.corridor_length),
        source.schedule, source.row_ids,
    )


def _independent_consumption(source: CReplay, steps: tuple[int, ...]) -> dict:
    draws = source.schedule.minibatch_indices[:steps[-1]]
    ds = source.dataset
    columns = (draws, ds.states[draws], ds.actions[draws], ds.next_states[draws], ds.terminated[draws],
               source.schedule.masks[draws].transpose(0, 2, 1))
    packed = np.concatenate([
        np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")).view(np.uint8).reshape(len(draws), -1)
        for a in columns
    ], axis=1)
    digest, previous, result = hashlib.sha256(REWARD_INDEPENDENT_HEADER), 0, {}
    for step in steps:
        digest.update(packed[previous:step])
        result[str(step)] = digest.hexdigest()
        previous = step
    return result


def _independent_input(source: CReplay) -> str:
    ds = source.dataset
    return _sha256(ds.states, ds.actions, ds.next_states, ds.terminated, source.row_ids,
                   source.schedule.masks, source.schedule.minibatch_indices)


def rebuilt_pair(record: dict, steps: tuple[int, ...], *, archived: bool) -> tuple[CReplay, CReplay, dict]:
    before = replay(record)
    before.row_ids.setflags(write=False)
    ds = before.dataset
    n = record["N"]
    np.testing.assert_array_equal(ds.coverage, [[n // 4, n // 4]] * 3 + [[n // 4, n]])
    if len(set(before.row_ids.tolist())) != ds.size or np.any(ds.next_states[ds.actions == 0] != 0):
        raise ValueError("invalid canonical row IDs or safe reset states")
    success = ds.hazard_mask & ~ds.catastrophe_mask
    if np.any(ds.next_states[success] != 0) or np.any(ds.rewards[success] != np.float32(1)):
        raise ValueError("invalid nonterminal success reset")
    advance = (ds.actions == 1) & ~ds.hazard_mask
    if not (np.array_equal(ds.next_states[advance], ds.states[advance] + 1)
            and np.all(ds.rewards[advance] == 0)
            and np.all(ds.rewards[ds.actions == 0] == np.float32(.2))):
        raise ValueError("invalid deterministic corridor transitions")
    details = describe(before)
    original_hash = ds.sha256
    after = substitute(before, -10, -40)
    reverted = substitute(after, -40, -10)
    if ds.sha256 != original_hash or reverted.dataset.sha256 != original_hash:
        raise ValueError("reversing penalty did not recover immutable transitions")
    if not all(x is y for x, y in zip((ds.states, ds.actions, ds.next_states, ds.terminated),
                                    (after.dataset.states, after.dataset.actions,
                                     after.dataset.next_states, after.dataset.terminated), strict=True)):
        raise ValueError("penalty intervention changed transition structure")
    if any(array.flags.writeable for source in (before, after, reverted) for array in (
        *source.dataset.transitions, source.row_ids, source.schedule.masks, source.schedule.minibatch_indices,
    )):
        raise ValueError("replay arrays must be read-only")
    if np.shares_memory(ds.rewards, after.dataset.rewards) or after.dataset.rewards.dtype != ds.rewards.dtype:
        raise ValueError("reward substitution aliases the baseline or changes its dtype")
    if not np.array_equal(ds.rewards != after.dataset.rewards, ds.catastrophe_mask):
        raise ValueError("the intervention did not affect exactly the event rows")
    expected = {str(cost): _expected_consumption(source, list(steps))
                for cost, source in zip(COSTS, (before, after), strict=True)}
    if _expected_consumption(reverted, list(steps)) != expected["10"]:
        raise ValueError("reversing penalty did not recover consumed prefixes")
    reward_free = _independent_input(before)
    reward_free_steps = _independent_consumption(before, steps)
    if any(_independent_input(source) != reward_free
           or _independent_consumption(source, steps) != reward_free_steps for source in (after, reverted)):
        raise ValueError("reward-independent inputs or consumed prefixes changed")
    if (after.dataset.sha256 != original_hash) != bool(ds.catastrophe_mask.any()):
        raise ValueError("transition checksums differ without corresponding reward intervention")
    prefixes = {str(k): _sha256(before.schedule.minibatch_indices[:k]) for k in steps}
    event_draws = ds.catastrophe_mask[before.schedule.minibatch_indices]
    if any((expected["10"][str(k)] != expected["40"][str(k)]) != bool(event_draws[:k].any()) for k in steps):
        raise ValueError("full consumption hashes do not track reward intervention")
    if archived and (any(record[key] != value for key, value in details.items())
                     or prefixes != record["batch_prefix_sha256"]
                     or expected["10"] != record["consumed_prefix_sha256"]):
        raise ValueError(f"archived replay failed to reproduce for {record['dataset_id']}")
    return before, after, {
        **details,
        "full_transition_sha256": {"10": original_hash, "40": after.dataset.sha256},
        "reward_independent_input_sha256": reward_free,
        "batch_prefix_sha256": prefixes,
        "expected_prefix_sha256": expected,
        "expected_reward_independent_sha256": {str(cost): reward_free_steps for cost in COSTS},
        "event_rows_drawn": {str(step): int(event_draws[:step].sum()) for step in steps},
        "catastrophe_row_ids": before.row_ids[ds.catastrophe_mask].tolist(),
        "reward_dtype": ds.rewards.dtype.str,
        "reverse_substitution_verified": True,
    }


def initial_hashes(record: dict, steps: tuple[int, ...], baseline: dict | None = None) -> dict:
    initial = []
    for cutoff in CUTOFFS:
        condition = TrainCondition("freeze-initialization", "dqn", "huber", cutoff, steps)
        _, values = _build_agent(5, ENVIRONMENT["gamma"], BASE_CONFIG, condition, record["model_seed"])
        initial.append(values)
    hashes = [{key: _sha256(arr) for key, arr in values.items()} for values in initial]
    if hashes[0] != hashes[1]:
        raise ValueError("initial outputs differ by cutoff")
    if baseline is not None and (
        hashes[0] != record["initial_sha256"]
        or any(_sha256(baseline[key]) != digest for key, digest in hashes[0].items())
    ):
        raise ValueError("initial outputs differ from 04D3")
    return hashes[0]


def smoke_record(archived: list[dict]) -> dict:
    seeds = dict(zip(SEED_FIELDS, map(int, np.random.SeedSequence(202612140404).generate_state(5)), strict=True))
    archived_seeds = {row[field] for row in archived for field in SEED_FIELDS}
    if archived_seeds.intersection(seeds.values()):
        raise ValueError("smoke seed overlaps an archived seed")
    return {"base_block": 99, "p": .05, "N": 200, "max_updates": 40, "dataset_id": "fixture-only", **seeds}


def pair_plan(blocks: list[dict], steps: tuple[int, ...], trace_start: int) -> list[dict]:
    return [
        {"pair_id": f"block{row['base_block']:02d}-d{cutoff:02d}", "base_block": row["base_block"],
         "cutoff": cutoff, "costs": list(COSTS), "checkpoints": list(steps), "trace_start": trace_start}
        for row in blocks for cutoff in CUTOFFS
    ]


def create_protocol(directory: Path, plan_directory: Path, *, smoke: bool = False) -> dict:
    """Run design checks and analytic forecasts without a fitted update."""
    from src.cliff_trap_boundary_d4_oracle import write_oracle_evidence

    archived, baseline, archive = archived_design()
    directory.mkdir(parents=True, exist_ok=False)
    steps, trace_start = ((12, 24, 40), 31) if smoke else (CHECKPOINTS, TRACE_START)
    blocks = [smoke_record(archived)] if smoke else archived
    if not smoke:
        write_npz(directory / "archive_baselines.npz", **baseline)
    sources = {}
    for index, row in enumerate(blocks):
        first, _, checks = rebuilt_pair(row, steps, archived=not smoke)
        sources[row["base_block"]] = first
        expected = None if smoke else {key: baseline[key][index] for key in INITIAL_KEYS}
        row["checks"] = checks
        row["initial_sha256"] = initial_hashes(row, steps, expected)
    write_oracle_evidence(directory, sources, production=not smoke)
    archive_config = read_json(ROOT / ARCHIVE / "resolved_config.json")
    if archive_config["agent"] != asdict(BASE_CONFIG) or archive_config["environment"] != ENVIRONMENT:
        raise ValueError("original Arm A settings have changed")
    settings = {**archive_config, "variants": {"huber1": 1.0, "huber64": 64.0},
                "costs": list(COSTS), "checkpoints": list(steps), "trace_start": trace_start}
    write_json(directory / "resolved_config.json", settings)
    plan_hashes = {} if smoke else {name: file_sha256(plan_directory / name) for name in PLAN_FILES}
    files = {p.name: file_sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}
    machine = runtime()
    for key in ("python", "numpy", "torch", "pyyaml"):
        if machine[key] != archive["runtime"][key]:
            raise ValueError(f"runtime does not match 04D3 for {key}")
    protocol = {
        "schema_version": 1, "study": "04D4 paired catastrophe penalties", "smoke": smoke,
        "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "base_revision": git("rev-parse", "HEAD"), "archive": archive, "runtime": machine,
        "blocks": blocks, "pairs": pair_plan(blocks, steps, trace_start),
        "source_sha256": {name: file_sha256(ROOT / name) for name in METHOD_FILES},
        "files_sha256": {**files, **plan_hashes},
        "analysis": {
            "primary": "Per Huber 1 block, finite bitwise equality at every paired update of raw and post-clip "
                       "gradients, online, every Adam tensor and step, target, frozen parameters, and all-state "
                       "online/target Q. Requires verified inputs and at least one masked-in catastrophe.",
            "derivatives": "Report active derivative equality separately, including weighted contributions.",
            "fitted_tie": "Float32 mean then first argmax. Safe on exact ties.",
            "ideal_tie_atol": 1e-10,
            "missing_or_nonfinite": "Keep every block; incomplete or nonfinite trajectories cannot meet the criterion.",
            "inference": "Descriptive paired secondary mechanism check on reused blocks.",
        },
    }
    write_json(directory / "protocol.json", protocol)
    (directory / "protocol.sha256").write_text(f"{file_sha256(directory / 'protocol.json')}  protocol.json\n")
    return protocol


def load_protocol(directory: Path, *, verify_source: bool = True) -> tuple[dict, str]:
    digest = file_sha256(directory / "protocol.json")
    if (directory / "protocol.sha256").read_text().split() != [digest, "protocol.json"]:
        raise ValueError("04D4 frozen protocol checksum mismatch")
    protocol = read_json(directory / "protocol.json")
    if protocol["schema_version"] != 1 or type(protocol["smoke"]) is not bool:
        raise ValueError("unrecognized 04D4 protocol")
    files = protocol["files_sha256"]
    for name, expected in files.items():
        path = PurePosixPath(name)
        if len(path.parts) != 1 or path.is_absolute() or path.name != name or name in (".", ".."):
            raise ValueError("invalid frozen evidence path")
        if file_sha256(directory / name) != expected:
            raise ValueError(f"frozen evidence changed: {name}")
    if verify_source and (
        set(protocol["source_sha256"]) != set(METHOD_FILES)
        or any(file_sha256(ROOT / name) != protocol["source_sha256"][name] for name in METHOD_FILES)
    ):
        raise ValueError("frozen implementation changed")
    steps, trace_start = ((12, 24, 40), 31) if protocol["smoke"] else (CHECKPOINTS, TRACE_START)
    if ([block["base_block"] for block in protocol["blocks"]] != ([99] if protocol["smoke"] else list(range(10)))
            or protocol["pairs"] != pair_plan(protocol["blocks"], steps, trace_start)):
        raise ValueError("frozen study inventory differs")
    return protocol, digest


def checked_pair(directory: Path, *, protocol_sha256: str, freeze_commit: str | None,
                 input_check: dict | None = None) -> dict:
    """Validate a complete atomic receipt before resuming or analyzing."""
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != PAIR_MEMBERS:
        raise ValueError(f"pair member inventory differs: {directory.name}")
    if any((directory / name).is_symlink() for name in PAIR_MEMBERS):
        raise ValueError(f"pair member is a symlink: {directory.name}")
    receipt = read_json(directory / "receipt.json")
    metadata = read_json(directory / "metadata.json")
    if (receipt.get("pair_id") != directory.name or metadata.get("pair_id") != directory.name
            or receipt.get("protocol_sha256") != protocol_sha256
            or receipt.get("freeze_commit") != freeze_commit
            or receipt.get("trace_sha256") != file_sha256(directory / "trace.npz")
            or receipt.get("metadata_sha256") != file_sha256(directory / "metadata.json")
            or (input_check is not None and metadata.get("input_checks") != input_check)):
        raise ValueError(f"pair receipt or frozen inputs differ: {directory.name}")
    return metadata
