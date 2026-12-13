"""Prospective 04D3 replay design, seed provenance and immutable protocol."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
import json
from math import comb
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import torch

from scripts.run_cliff_trap_boundary_b import _expected_consumption, file_sha256, write_csv, write_json, write_npz
from scripts.run_cliff_trap_boundary_c import TRAINING_FILES
from src.cliff_trap_boundary_b_design import ideal_q
from src.cliff_trap_boundary_b_train import TrainCondition, _build_agent
from src.cliff_trap_boundary_c_inputs import (
    BASE_CONFIG, ENVIRONMENT, P_HIGH, P_LOW, SEED_FIELDS, CReplay, describe, replay, verify_design,
)
from src.fixed_replay import _sha256

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("results/cliff_trap_boundary")
PRODUCTION_ROOT_SEED = 0x53FCCBBE68C2ECF0F192E5D1D82DAD32
NAMESPACES = {"production": 1, "development": 2, "bootstrap": 3}
SEED_DOMAINS = {name: i for i, name in enumerate(SEED_FIELDS, start=1)}
CUTOFFS = {"huber1": 1.0, "huber20": 20.0}
CHECKPOINTS = (750, 1000, 3000)
TRACE_START = 2501
HAZARD_ROWS = 3200
LABEL_SCORE_ATOL = 5e-9
BOOTSTRAP_REPLICATES = 20_000
SOURCE_PATTERNS = (
    "src/cliff_trap_boundary_d3*.py", "scripts/*cliff_trap_boundary_d3.py",
    "tests/test_cliff_trap_boundary_d3*.py", "docs/cliff_trap_boundary_d3.md",
)
CONFIG_FILES = ("resolved_config.json", "forecasts.npz", "seed_index.csv", "planned_jobs.csv", "planning.json")
PRIOR_FILES = (
    Path("results/cliff_trap_pilot/manifest.json"),
    Path("results/cliff_trap_pilot/metrics.csv"),
    Path("results/fixed_replay/cliff_trap_v1/manifest.json"),
    Path("results/fixed_replay/cliff_trap_v1/runs.csv"),
    Path("results/counting_reference/cliff_trap_v1/reference_scores.csv"),
    Path("results/confirmation/cliff_trap_v1/protocol.json"),
    Path("results/confirmation/cliff_trap_v1/analysis/run_index.csv"),
    ARCHIVE / "04A_v1/audit.json",
    ARCHIVE / "04B_v1/protocol.json",
    ARCHIVE / "04B_v1/run_index.csv",
    ARCHIVE / "04B2_v1/audit.json",
    ARCHIVE / "04C_v1/PROTOCOL.md",
    ARCHIVE / "04C_v1/protocol.json",
    ARCHIVE / "04C_v1/resolved_config.json",
    ARCHIVE / "04C_v1/run_index.csv",
    ARCHIVE / "04D_v1/NOTE.md",
    ARCHIVE / "04D_v1/settings.json",
    ARCHIVE / "04D2_v1/NOTE.md",
    ARCHIVE / "04D2_v1/settings.json",
    ARCHIVE / "04D2_v1/verification.json",
)
PINNED_ARTIFACTS = {
    ARCHIVE / "04C_v1/PROTOCOL.md": "fda53af6693243c0e98b2939af4e0330db50199f",
    ARCHIVE / "04C_v1/protocol.json": "fda53af6693243c0e98b2939af4e0330db50199f",
    ARCHIVE / "04C_v1/resolved_config.json": "fda53af6693243c0e98b2939af4e0330db50199f",
    ARCHIVE / "04C_v1/run_index.csv": "fda53af6693243c0e98b2939af4e0330db50199f",
    ARCHIVE / "04D_v1/NOTE.md": "f54d948b09fc8cad9cf0cadbe6f1f6bcd87c1f5c",
    ARCHIVE / "04D2_v1/NOTE.md": "519e30f7ca66839009efa2b8b277b505dfdb9817",
    ARCHIVE / "04D2_v1/settings.json": "519e30f7ca66839009efa2b8b277b505dfdb9817",
}
POWER_SCENARIOS = ((.35, .05), (.45, 0), (.30, .05), (.25, .05))


def p_mcnemar(target_only: int, online_only: int) -> float:
    """Two-sided exact conditional McNemar test; no approximation or mid-p."""
    if min(target_only, online_only) < 0:
        raise ValueError("negative discordance count")
    n = target_only + online_only
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(target_only, online_only) + 1)) / 2**n)


def planning_power(n: int, target_only: float, online_only: float, alpha: float = .05) -> float:
    """Enumerate all paired discordance counts under the illustrative probabilities."""
    discordance = target_only + online_only
    if n < 0 or min(target_only, online_only) < 0 or discordance > 1:
        raise ValueError("invalid paired-binary planning scenario")
    if discordance == 0:
        return 0.0
    conditional = target_only / discordance
    return sum(
        comb(n, d) * discordance**d * (1 - discordance)**(n - d)
        * comb(d, k) * conditional**k * (1 - conditional)**(d - k)
        for d in range(n + 1)
        for k in range(d + 1)
        if p_mcnemar(k, d - k) <= alpha
    )


def _seed(namespace: str, block: int, domain: int) -> int:
    ss = np.random.SeedSequence(PRODUCTION_ROOT_SEED, spawn_key=(NAMESPACES[namespace], block, domain))
    return int(ss.generate_state(1, dtype=np.uint64)[0])


def plan(smoke: bool = False) -> tuple[list[dict], list[dict]]:
    """Use stable namespace, block and role IDs, independent of enumeration and workers."""
    datasets, jobs = [], []
    namespace = "development" if smoke else "production"
    checkpoints = (7, 20, 40) if smoke else CHECKPOINTS
    trace_start = 21 if smoke else TRACE_START
    count = 1 if smoke else 40
    for block in range(count):
        seeds = {name: _seed(namespace, block, domain) for name, domain in SEED_DOMAINS.items()}
        for p in ((P_HIGH, P_LOW) if block < 10 else (P_HIGH,)):
            dataset_id = f"{'smoke-' if smoke else ''}d3-b{block:02d}-p{p:.3f}-n{HAZARD_ROWS}"
            datasets.append({
                "dataset_id": dataset_id, "base_block": block, "p": p, "N": HAZARD_ROWS,
                "pair_id": f"d3-{namespace}-b{block:02d}" if block < 10 else None,
                "max_updates": checkpoints[-1], **seeds,
            })
            arms = [("A", variant) for variant in CUTOFFS]
            if p == P_HIGH and block < 20:
                arms.append(("D", "huber1"))
            for arm, variant in arms:
                jobs.append({
                    "job_id": f"{dataset_id}__{arm}__{variant}", "dataset_id": dataset_id,
                    "base_block": block, "architecture": "dqn", "arm": arm, "variant": variant,
                    "checkpoints": list(checkpoints), "trace_start": trace_start,
                })
    if len(datasets) != (2 if smoke else 50) or len(jobs) != (5 if smoke else 120):
        raise ValueError("prospective study count mismatch")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate job key")
    if not smoke and sum(job["checkpoints"][-1] for job in jobs) != 360_000:
        raise ValueError("production optimizer budget mismatch")
    return datasets, jobs


def dry_run(smoke: bool = False) -> dict:
    datasets, jobs = plan(smoke)
    planning = [
        {"target_only": p, "online_only": q, "power_20": planning_power(20, p, q),
         "power_40": planning_power(40, p, q)}
        for p, q in POWER_SCENARIOS
    ]
    if abs(planning[0]["power_20"] - .455) > .001 or abs(planning[0]["power_40"] - .863) > .001:
        raise ValueError("independent planning check failed")
    return {
        "smoke": smoke, "datasets": len(datasets), "jobs": len(jobs),
        "standard_fits": sum(j["arm"] == "A" for j in jobs),
        "direct_fits": sum(j["arm"] == "D" for j in jobs),
        "optimizer_steps": sum(j["checkpoints"][-1] for j in jobs),
        "planning_alpha": .05, "planning_power": planning,
        "resources": {
            "cpu_only": True, "threads_per_worker": 1, "rows_per_dataset": 8800,
            "raw_trace_bytes": sum(
                (j["checkpoints"][-1] - j["trace_start"] + 1) * 10 * 2 * 4 * 4 for j in jobs
            ),
            "fit_seconds_estimate_04C_basis": _historical_cost(len(jobs), jobs[0]["checkpoints"][-1]),
        },
    }


def _historical_cost(fits: int, updates: int) -> dict:
    """Estimate CPU cost from archived 3,000-update DQN jobs before tracing."""
    path = ROOT / ARCHIVE / "04C_v1/run_index.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        values = [
            float(row["runtime_seconds"]) for row in csv.DictReader(handle)
            if row["architecture"] == "dqn" and int(row["N"]) == HAZARD_ROWS
            and int(row["optimizer_steps"]) == CHECKPOINTS[-1]
        ]
    if not values:
        raise ValueError("no matching archived 04C 3,000-update DQN costs")
    median = float(np.median(values))
    summed_seconds = median * fits * updates / CHECKPOINTS[-1]
    return {
        "matching_archive_fits": len(values), "median_wall_seconds_per_fit": median,
        "summed_fit_seconds_at_prior_rate": summed_seconds,
        "idealized_wall_seconds_at_8_workers": summed_seconds / 8,
        "limitations": "Archived wall time includes prior worker contention and excludes new trace overhead. "
                       "Short development fits also incur process startup costs.",
    }


def labels(source: CReplay, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Solve each empirical head game. A missing pair leaves that head undefined."""
    details = describe(source)
    supported = np.all(np.asarray(details["head_support"]) > 0, axis=(0, 1))
    counts = np.asarray(details["head_event_count"])
    rate = np.divide(counts, details["head_hazard_count"], out=np.full(len(counts), np.nan), where=supported)
    return ideal_q(rate, CUTOFFS[variant])[:, :4], supported


def label_score_residuals(source: CReplay, q: np.ndarray, supported: np.ndarray, cutoff: float) -> np.ndarray:
    """Verify empirical first-order scores directly on each head's retained transition rows."""
    ds, masks = source.dataset, source.schedule.masks
    if q.shape != (10, 4, 2) or supported.shape != (10,):
        raise ValueError("unexpected Q label shape or support")
    updates = np.full_like(q, np.nan)
    for head in np.flatnonzero(supported):
        v = q[head].max(axis=1)
        # Terminal targets equal reward; their next state is the out-of-corridor trap.
        target = ds.rewards.astype(np.float64)
        alive = ds.terminated == 0
        target[alive] += ENVIRONMENT["gamma"] * v[ds.next_states[alive]]
        score = np.clip(target - q[head, ds.states, ds.actions], -cutoff, cutoff)
        retained = masks[:, head] == 1
        pair = ds.states[retained] * 2 + ds.actions[retained]
        counts = np.bincount(pair, minlength=8)
        if not np.all(counts):
            raise ValueError("label declared supported with a missing pair")
        sums = np.bincount(pair, weights=score[retained], minlength=8)
        updates[head] = (sums / counts).reshape(4, 2)
    if np.any(np.abs(updates[supported]) > LABEL_SCORE_ATOL) or not np.isfinite(updates[supported]).all():
        raise ValueError("empirical label failed the independent clipped-score check")
    return updates


def _tokens(value, name: str = ""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _tokens(item, f"{name}.{key}")
    elif isinstance(value, list):
        for item in value:
            yield from _tokens(item, name)
    elif "seed" in name and type(value) in (int, str):
        if type(value) is int or value.isdecimal():
            yield "seed", int(value)
    if "sha256" in name and isinstance(value, str) and len(value) == 64:
        yield "hash", value


def _prior_inventory() -> tuple[dict, set[int], dict[str, set[str]], list[str]]:
    sources, former_seeds, former_hashes, missing = {}, set(range(1010)), {}, []
    for name in PRIOR_FILES:
        path = ROOT / name
        if not path.is_file():
            missing.append(str(name))
            continue
        sources[str(name)] = file_sha256(path)
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle:
                payload = list(csv.DictReader(handle))
        elif path.suffix == ".json":
            payload = json.loads(path.read_text())
        else:
            continue
        for kind, value in _tokens(payload):
            if kind == "seed":
                former_seeds.add(value)
            else:
                former_hashes.setdefault(value, set()).add(str(name))
    for name, revision in PINNED_ARTIFACTS.items():
        content = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)
        if content != (ROOT / name).read_bytes():
            raise ValueError(f"prior artifact differs from {revision}: {name}")
    return sources, former_seeds, former_hashes, missing


def _verify_seeds(former_seeds: set[int]) -> dict:
    # Include both namespaces in each comparison, even when freezing only one of them.
    all_blocks = plan(False)[0] + plan(True)[0]
    seeds = {
        (r["dataset_id"].startswith("smoke-"), r["base_block"], role): r[role]
        for r in all_blocks for role in SEED_FIELDS
    }
    bootstrap = _seed("bootstrap", 0, 0)
    values = {*seeds.values(), PRODUCTION_ROOT_SEED, bootstrap}
    if len(values) != len(seeds) + 2 or values & former_seeds:
        raise ValueError("numeric seed reuse across experiment namespaces, roles or prior manifests")
    # CPU PyTorch initialization can depend only on the low 32 bits of the seed.
    prior_low = {seed % 2**32 for seed in former_seeds}
    model_low = [seed % 2**32 for (*_, role), seed in seeds.items() if role == "model_seed"]
    if len(set(model_low)) != len(model_low) or prior_low.intersection(model_low):
        raise ValueError("possible PyTorch initialization seed alias with current or prior blocks")
    return {
        "distinct_fresh_seed_values": len(values), "compared_previous_seed_values": len(former_seeds),
        "fresh_cpu_model_seed_low32_values": len(model_low),
        "bootstrap_seed": bootstrap,
    }


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def _versions() -> dict:
    return {
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "matplotlib": version("matplotlib"), "pyyaml": version("PyYAML"),
        "cpu": _cpu_model(), "machine": platform.machine(),
        "from_environment": {name: os.environ.get(name) for name in
                             ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "torch_threads_at_freeze": torch.get_num_threads(),
    }


def _settings() -> dict:
    previous = json.loads((ROOT / ARCHIVE / "04C_v1/resolved_config.json").read_text())
    agent = asdict(BASE_CONFIG)
    if previous["environment"] != ENVIRONMENT or previous["agent"] != agent:
        raise ValueError("current CPU DQN configuration differs from frozen 04C")
    return {
        "environment": ENVIRONMENT, "agent": agent, "variants": CUTOFFS, "device": "cpu",
        "threads_per_worker": 1, "deterministic_algorithms": True, "hazard_rows": HAZARD_ROWS,
        "other_rows_per_pair": HAZARD_ROWS // 4, "hazard_share": 4 / 11,
        "target_update": "parameter EMA, after optimizer step", "diagnostic_q_ema_weight": .05,
        "diagnostic_lag": 19, "mask_denominator": "all active head-row entries in the batch plus 1e-8",
        "ideal_label": "masked empirical fixed-point total Q, before prior subtraction",
    }


def source_inventory() -> list[Path]:
    sources = {Path(p) for p in TRAINING_FILES}
    sources.update({
        Path("src/cliff_trap_boundary_d3_design.py"),
        Path("src/cliff_trap_boundary_c_metrics.py"),
        Path("src/cliff_trap_boundary_c_inputs.py"),
        Path("src/cliff_trap_boundary_c_stats.py"),
        Path("src/cliff_trap_boundary_online.py"),
        Path("src/cliff_trap_boundary_d2_readouts.py"),
    })
    for pattern in SOURCE_PATTERNS:
        sources.update(path.relative_to(ROOT) for path in ROOT.glob(pattern))
    return sorted(sources)


def _publish_freeze(
    root: Path, protocol: dict, settings: dict, keys: list[tuple[str, str]],
    forecasts: list[np.ndarray], support: list[np.ndarray], residuals: np.ndarray,
) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as directory:
        staging = Path(directory) / "frozen"
        staging.mkdir()
        write_json(staging / "resolved_config.json", settings)
        write_npz(staging / "forecasts.npz", dataset_id=np.asarray(keys)[:, 0], variant=np.asarray(keys)[:, 1],
                  masked_q=np.stack(forecasts), supported=np.stack(support), score_residual=residuals)
        seed_columns = (
            "dataset_id", "base_block", "p", "N", "pair_id", *SEED_FIELDS, "event_count", "hazard_count",
            "dataset_sha256", "mask_sha256", "row_order_sha256", "batch_indices_sha256", "replay_sha256",
        )
        write_csv(staging / "seed_index.csv", [{name: row[name] for name in seed_columns} for row in protocol["datasets"]])
        write_csv(staging / "planned_jobs.csv", protocol["jobs"])
        write_json(staging / "planning.json", dry_run(protocol["smoke"]))
        protocol["config_sha256"] = {p: file_sha256(staging / p) for p in CONFIG_FILES}
        write_json(staging / "protocol.json", protocol)
        digest = file_sha256(staging / "protocol.json")
        (staging / "protocol.sha256").write_text(f"{digest}  protocol.json\n", encoding="utf-8")
        if root.exists():
            raise FileExistsError(f"choose a fresh location: {root}")
        # Rename within the same filesystem. Another valid freeze is always a nonempty directory.
        staging.rename(root)


def freeze(root: Path, smoke: bool = False) -> dict:
    """Create the immutable inputs and protocol without fitting any learner."""
    root = Path(root)
    if root.exists():
        raise FileExistsError(f"choose a fresh location: {root}")
    datasets, jobs = plan(smoke)
    settings = _settings()
    sources, former_seeds, former_hashes, missing = _prior_inventory()
    design = {**verify_design(datasets), **_verify_seeds(former_seeds)}
    design["sizes"] = [HAZARD_ROWS * 11 // 4]
    digest_matches = []
    fitted_initials = {}
    scores, forecasts, support, keys = [], [], [], []
    for record in datasets:
        source = replay(record)
        observations = describe(source)
        for field in ("dataset_sha256", "mask_sha256", "replay_sha256", "batch_indices_sha256"):
            same = former_hashes.get(observations[field])
            if same:
                digest_matches.append({"dataset_id": record["dataset_id"], "kind": field, "prior_files": sorted(same)})
        steps = next(j["checkpoints"] for j in jobs if j["dataset_id"] == record["dataset_id"])
        record.update(observations)
        record["batch_prefix_sha256"] = {str(k): _sha256(source.schedule.minibatch_indices[:k]) for k in steps}
        record["consumed_prefix_sha256"] = _expected_consumption(source, steps)
        if record["model_seed"] not in fitted_initials:
            condition = TrainCondition("freeze-initialization", "dqn", "huber", 1., tuple(steps))
            _, initial = _build_agent(5, ENVIRONMENT["gamma"], BASE_CONFIG, condition, record["model_seed"])
            fitted_initials[record["model_seed"]] = {name: _sha256(array) for name, array in initial.items()}
        record["initial_sha256"] = fitted_initials[record["model_seed"]]
        for variant, cutoff in CUTOFFS.items():
            q, valid = labels(source, variant)
            scores.append(label_score_residuals(source, q, valid, cutoff))
            forecasts.append(q)
            support.append(valid)
            keys.append((record["dataset_id"], variant))
    if len({h["initial_q_samples"] for h in fitted_initials.values()}) != len(fitted_initials):
        raise ValueError("independent blocks have identical starting network outputs")
    design["previous_hash_matches_retained"] = digest_matches
    design["previous_hash_values_compared"] = len(former_hashes)
    design["unique_initialization_count"] = len(fitted_initials)
    residuals = np.stack(scores)
    design["max_supported_label_score_residual"] = (
        float(np.max(np.abs(residuals[np.isfinite(residuals)]))) if np.isfinite(residuals).any() else None
    )
    design["supported_label_head_count"] = int(np.asarray(support).sum())
    protocol = {
        "schema_version": 1, "study": "04D3 fresh confirmation informed by exploratory 04D2",
        "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "smoke": smoke,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {str(p): file_sha256(ROOT / p) for p in source_inventory()},
        "prior_sha256": sources, "prior_missing_files": missing,
        "runtime": _versions(), "environment": ENVIRONMENT, "seed_root": PRODUCTION_ROOT_SEED,
        "seed_streams": NAMESPACES, "seed_domains": SEED_DOMAINS, "design_verification": design,
        "analysis": {
            "primary": "A, huber1, .020, update 3000, wrong unanimity target minus online over all 40 blocks",
            "primary_alpha": .05, "primary_test": "two-sided exact McNemar on discordant pairs, p=1 without discordance",
            "bootstrap_seed": design["bootstrap_seed"], "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_unit": "sorted complete base blocks", "interval": "two-sided percentile .025 and .975",
            "collapsed_interval": "subtract opposite endpoints of two 97.5% exact discordance intervals",
            "marginal_interval": "two-sided 95% exact Clopper-Pearson",
            "ideal_tie_atol": 1e-10, "oracle_atol": 1e-8, "label_score_atol": LABEL_SCORE_ATOL,
            "fitted_tie": "average float32 Q then first argmax; safe on exact ties",
            "coverage": "Use thresholds 10/10 and >=9/10 over all blocks. An empty conditional error is undefined.",
            "missing_data": "incomplete standard fit blocks primary analysis until recovered on the original inputs",
            "unsupported": "Retain A. One unsupported head leaves D unavailable and the D comparison undefined.",
            "windows": "Use post-update rows 2501 through 3000 and resample linked blocks.",
            "secondary": "unanimity decomposition, paired loss and hazard controls, window and diagnostics, and paired A/D",
            "contrasts": {
                "endpoint_readouts": "target minus online, within fit and checkpoint",
                "cutoff_agreement": "(target minus online for Huber 1) minus (target minus online for Huber 20)",
                "cross_hazard": ".020 minus .005 within the ten concurrent pairs",
                "window_readouts": "target or diagnostic minus online on per-fit window averages",
                "checkpoint_timing": "step 3000 minus the matching readout's window average",
                "fixed_labels": "D minus A on the first 20 high-risk Huber 1 blocks with supported D.",
            },
            "inference_scope": "One confirmatory test. Secondary intervals use 04D3 blocks only.",
        },
        "datasets": datasets, "jobs": jobs,
    }
    _publish_freeze(root, protocol, settings, keys, forecasts, support, residuals)
    return protocol


def load_protocol(root: Path, verify_source: bool = True) -> dict:
    """Read the frozen design, rejecting malformed, changed or incomplete inputs."""
    root = Path(root)
    path = root / "protocol.json"
    checksum = (root / "protocol.sha256").read_text(encoding="utf-8").split()
    if checksum != [file_sha256(path), "protocol.json"]:
        raise ValueError("frozen protocol checksum mismatch")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol["schema_version"] != 1 or type(protocol["smoke"]) is not bool:
        raise ValueError("unrecognized frozen study design")
    datasets, jobs = plan(protocol["smoke"])
    observed = protocol["datasets"]
    if jobs != protocol["jobs"] or len(observed) != len(datasets) or any(
        candidate.get(key) != value
        for expected, candidate in zip(datasets, observed, strict=True) for key, value in expected.items()
    ):
        raise ValueError("frozen cohort, jobs or seed streams differ from the design")
    if set(protocol["config_sha256"]) != set(CONFIG_FILES):
        raise ValueError("frozen configuration inventory differs")
    for name, expected in protocol["config_sha256"].items():
        if file_sha256(root / name) != expected:
            raise ValueError(f"frozen input changed: {name}")
    if verify_source:
        if not {str(p) for p in source_inventory()} <= protocol["source_sha256"].keys():
            raise ValueError("frozen source inventory is incomplete")
        for name, expected in protocol["source_sha256"].items():
            parts = PurePosixPath(name)
            if parts.is_absolute() or str(parts) != name or ".." in parts.parts:
                raise ValueError(f"nonportable frozen source path: {name}")
            if file_sha256(ROOT / name) != expected:
                raise ValueError(f"frozen source changed: {name}")
    return protocol
