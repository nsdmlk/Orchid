"""Reload the six reserved Cliff-Trap models and index their verification and timing."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from scripts.run_cliff_trap_confirmation import file_sha256, read_json, read_shard
from src.agents.bootstrapped_dqn import BootstrappedQNet


def _benchmark_start_forward(model: BootstrappedQNet) -> dict:
    if torch.get_num_threads() != 1:
        raise ValueError("inference timing requires one PyTorch CPU thread")
    warmup_forwards, blocks, forwards_per_block = 100, 30, 100
    start_state = torch.zeros(1, dtype=torch.long, device="cpu")
    microseconds_per_forward = []
    with torch.inference_mode():
        for _ in range(warmup_forwards):
            model(start_state)
        for _ in range(blocks):
            started = perf_counter_ns()
            for _ in range(forwards_per_block):
                model(start_state)
            elapsed_ns = perf_counter_ns() - started
            microseconds_per_forward.append(elapsed_ns / forwards_per_block / 1_000)
    return {
        "inference_device": "cpu",
        "inference_torch_threads": 1,
        "inference_warmup_forwards": warmup_forwards,
        "inference_blocks": blocks,
        "inference_forwards_per_block": forwards_per_block,
        "inference_median_microseconds_per_forward": float(np.median(microseconds_per_forward)),
        "inference_p95_microseconds_per_forward": float(np.quantile(microseconds_per_forward, 0.95)),
        "inference_timing_scope": (
            "perf_counter_ns elapsed wall time for an all-head online-network forward on one "
            "preallocated state-0 input under torch.inference_mode. Median and p95 summarize "
            "block-average microseconds per forward, including Python call overhead."
        ),
    }


def verify_model_artifact(
    directory: Path, job: dict, device: str = "cpu", *, benchmark: bool = False,
) -> dict:
    """Check a final state_dict against the frozen job and final audit snapshot."""
    run_id = job["run_id"]
    weights = directory / f"{run_id}.pt"
    metadata_path = directory / f"{run_id}.model.json"
    audit_path = directory / f"{run_id}.npz"
    model_info = read_json(metadata_path)
    architecture = {
        "n_heads": job["agent"]["n_heads"],
        "n_states": job["environment"]["corridor_length"] + 1,
        "n_actions": 2,
        "hidden_dim": job["agent"]["hidden_dim"],
        "prior_scale": job["agent"]["prior_scale"],
    }
    expected = {key: job[key] for key in (
        "run_id", "agent", "environment", "training", "mode", "seed", "environment_seed",
    )}
    expected.update(
        schema_version=1, architecture=architecture, training_device=device,
        model_class="src.agents.bootstrapped_dqn.BootstrappedQNet",
        weights_file=weights.name, weights_sha256=file_sha256(weights),
    )
    for field, value in expected.items():
        if model_info.get(field) != value:
            raise ValueError(f"{metadata_path} disagrees with the archive or frozen job on {field}")

    timing = model_info["timing"]
    online_seconds = timing["online_training_wall_seconds"]
    run_seconds = timing["run_wall_seconds_before_model_export"]
    if not math.isfinite(run_seconds) or not 0 < online_seconds <= run_seconds:
        raise ValueError(f"{metadata_path} has invalid training or worker wall time")

    weights_only = torch.load(weights, map_location="cpu", weights_only=True)
    model = BootstrappedQNet(**architecture).eval()
    model.load_state_dict(weights_only, strict=True)
    with torch.inference_mode():
        predictions = model(torch.arange(architecture["n_states"])).numpy()
    with np.load(audit_path, allow_pickle=False) as audit:
        n_episodes = int(audit["episode"][-1])
        if n_episodes != job["training"]["n_episodes"]:
            raise ValueError(f"{audit_path} does not include the final episode")
        expected_q = audit["q_samples"][-1]
        if not np.isfinite(predictions).all() or not np.isfinite(expected_q).all():
            raise ValueError(f"{audit_path} has nonfinite recorded or restored head predictions")
        np.testing.assert_allclose(predictions, expected_q, atol=1e-6, rtol=1e-6, err_msg=run_id)
        np.testing.assert_array_equal(predictions.argmax(axis=2), expected_q.argmax(axis=2))
        np.testing.assert_array_equal(predictions.mean(axis=0).argmax(axis=1), audit["chosen_actions"][-1])
        result = {
            "run_id": run_id,
            "loss_type": job["agent"]["loss_type"],
            "huber_delta": job["agent"]["huber_delta"] if job["agent"]["loss_type"] == "huber" else None,
            "catastrophe_prob": job["environment"]["catastrophe_prob"],
            "loss_distribution": job["environment"]["loss_distribution"],
            "exploration_mode": job["mode"],
            "seed": job["seed"],
            "environment_seed": job["environment_seed"],
            "training_device": device,
            "episodes": n_episodes,
            "total_steps": int(audit["total_steps"][-1]),
            "hazard_exposures": int(audit["hazard_exposures"][-1].sum()),
            "catastrophes_seen": int(audit["catastrophe_counts"][-1].sum()),
            "online_training_wall_seconds": online_seconds,
            "run_wall_seconds_before_model_export": run_seconds,
            "weights_bytes": weights.stat().st_size,
            "weights_sha256": expected["weights_sha256"],
            "q_bitwise_equal": predictions.dtype == expected_q.dtype and predictions.tobytes() == expected_q.tobytes(),
            "q_max_abs_difference": float(np.max(np.abs(predictions - expected_q))),
        }
    if benchmark:
        result.update(_benchmark_start_forward(model))
    return result


def verify_reserved_models(
    protocol_path: Path, output_directory: Path, *, benchmark: bool = False,
) -> list[dict]:
    protocol = read_json(protocol_path)
    exports = protocol["model_exports"]
    reserved = {(entry["panel"], entry["run_id"]) for entry in exports}
    expected = {
        (panel, job["run_id"]): job
        for panel, detail in protocol["panels"].items()
        for job in detail["jobs"] if job.get("save_inference")
    }
    if len(exports) != 6 or len(reserved) != 6 or reserved != expected.keys():
        raise ValueError("model export reservations do not match the six flagged frozen jobs")

    torch.set_num_threads(1 if benchmark else protocol["training_runtime"]["torch_threads_per_worker"])
    protocol_hash = file_sha256(protocol_path)
    rows = []
    for entry in exports:
        panel, run_id = entry["panel"], entry["run_id"]
        job = expected[(panel, run_id)]
        if any(entry[field] != job["agent"][field] for field in ("loss_type", "huber_delta")):
            raise ValueError(f"{panel}/{run_id} disagrees with the loss in the export reservation")
        group = protocol_path.parent / panel
        manifest = read_json(group / "manifest.json")
        provenance = manifest["provenance"]
        if (
            provenance["budget"] != "full"
            or provenance["protocol_sha256"] != protocol_hash
            or provenance["source_sha256"] != protocol["source_sha256"]
            or run_id not in manifest["completed_runs"]
        ):
            raise ValueError(f"{panel}/{run_id} is missing or from a different protocol")
        shard = group / "shards" / run_id
        read_shard(shard, job, provenance)
        row = verify_model_artifact(
            group, job, protocol["training_runtime"]["device"], benchmark=benchmark,
        )
        expected_hashes = read_json(shard / "complete.json")["artifacts_sha256"]
        artifacts = {"weights": ".pt", "metadata": ".model.json", "audit": ".npz"}
        for key, suffix in artifacts.items():
            artifact = group / f"{run_id}{suffix}"
            if file_sha256(artifact) != expected_hashes[artifact.name]:
                raise ValueError(f"{artifact} differs from the complete shard")
            row[f"{key}_path"] = os.path.relpath(artifact, output_directory)
        rows.append({"panel": panel, **row})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--benchmark", action="store_true",
                        help="include warmed-up single-thread CPU latency for the start-state forward")
    args = parser.parse_args()
    output = args.output or args.protocol.parent / "analysis" / "task_05_models.csv"
    rows = verify_reserved_models(args.protocol, output.parent, benchmark=args.benchmark)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"Verified {len(rows)} inference artifacts and wrote {output}")


if __name__ == "__main__":
    main()
