"""Training-free 04B readout controls and 04C representational construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

from src.agents.bootstrapped_dqn import BootstrappedQNet
from src.cliff_trap_boundary_b2_archive import (
    _check_endpoint,
    _verify_shard,
    read_csv,
    read_json,
    require_equal,
    require_keys,
    sha256,
    start_decision,
    unique_index,
)
from src.cliff_trap_boundary_c_metrics import _read_forecasts
from src.cliff_trap_boundary_d_figures import grouped, write_rows
from src.fixed_replay import _sha256


CONTROL_GRIDS = {"primary": (5.0, 5.5, 6.0, 6.5, 6.7, 7.0), "controlled": (6.0, 6.5, 6.7)}
READOUTS = {"online": "q_samples", "target": "target_q_samples"}
FORECASTS = ("pooled", "masked", "common")
CAPACITY_ATOL = 5e-7


@torch.no_grad()
def route_empirical_values(
    network: BootstrappedQNet, desired: np.ndarray, active: int, supported: np.ndarray
) -> tuple[np.ndarray, str]:
    """Represent a finite supported head table while retaining the actual frozen prior."""
    hidden = network.trainable
    heads, states, width = hidden.w1.shape
    if (desired.shape != (heads, states, hidden.w3.shape[-1]) or supported.shape != (heads,)
            or supported.dtype.kind != "b" or not 0 < active <= min(states, width)):
        raise ValueError("invalid dimensions for one-hot routing")
    if not np.isfinite(desired[supported, :active, :]).all():
        raise ValueError("supported empirical values must be finite on active states")
    if any(parameter.requires_grad for parameter in network.prior.parameters()):
        raise ValueError("capacity construction requires a frozen prior")
    prior_parameters = tuple(network.prior.parameters())
    before = _sha256(*(p.detach().cpu().numpy() for p in prior_parameters))
    states_tensor = torch.arange(states, device=hidden.w1.device)
    channels = states_tensor[:active]
    prior = network.prior_scale * network.prior(one_hot(states_tensor, states).to(hidden.w1.dtype))
    for parameter in hidden.parameters():
        parameter.zero_()
    hidden.w1[:, channels, channels] = 1
    hidden.w2[:, channels, channels] = 1
    supported_heads = torch.as_tensor(supported, device=hidden.w1.device)
    values = torch.as_tensor(desired[supported, :active, :], device=hidden.w1.device, dtype=torch.float64)
    offset = prior[supported_heads, :active, :]
    weight = (values - offset.double()).to(hidden.w1.dtype)
    # The final prior addition is float32. Among the nearest representable
    # weights, choose the sum closest to the desired float64 tabular value.
    candidates = torch.stack((weight, torch.nextafter(weight, torch.full_like(weight, -torch.inf)),
                              torch.nextafter(weight, torch.full_like(weight, torch.inf))))
    error = ((candidates + offset).double() - values).abs()
    hidden.w3[supported_heads, :active, :] = candidates.gather(0, error.argmin(0, keepdim=True)).squeeze(0)
    table = network(states_tensor)
    after = _sha256(*(p.detach().cpu().numpy() for p in prior_parameters))
    require_equal(after, before, "frozen prior parameters after constructive assignment")
    return table.detach().cpu().numpy(), after


@torch.no_grad()
def _seeded_net(config: dict, states: int, model_seed: int) -> tuple[BootstrappedQNet, np.ndarray]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        network = BootstrappedQNet(config["n_heads"], states, 2, config["hidden_dim"], config["prior_scale"])
    prior = network.prior_scale * network.prior(torch.eye(states, dtype=torch.float32))
    return network, prior.numpy()


def _capacity(c: Path) -> tuple[list[dict], dict]:
    protocol = read_json(c / "protocol.json")
    config = read_json(c / "resolved_config.json")
    datasets = unique_index(protocol["datasets"], lambda row: row["dataset_id"], "04C capacity datasets")
    index = unique_index(read_csv(c / "run_index.csv"), lambda row: row["job_id"], "04C capacity index")
    forecast = _read_forecasts(c, datasets)
    jobs = unique_index((row for row in protocol["jobs"] if row["architecture"] == "dqn"),
                        lambda row: (row["dataset_id"], row["variant"]), "04C DQN forecast jobs")
    require_keys(jobs, forecast, "04C capacity forecast keys")
    require_equal(len(jobs), 270, "04C DQN forecast install count")
    active = config["environment"]["corridor_length"]
    ideal_tol = protocol["analysis"]["ideal_tie_atol"]
    require_equal(ideal_tol, 1e-10, "04C ideal tolerance")
    nets, rows = {}, []
    for (key, variant), job in sorted(jobs.items()):
        record = datasets[key]
        job_id = job["job_id"]
        note = index[job_id]
        seed = record["model_seed"]
        if seed not in nets:
            nets[seed] = _seeded_net(config["agent"], active + 1, seed)
        network, prior = nets[seed]
        require_equal(note["prior_q_sha256"], _sha256(prior), f"{job_id} seeded frozen prior output")
        _, _, desired = forecast[key, variant]
        supported = np.all(np.asarray(record["head_support"]) > 0, axis=(0, 1))
        require_equal(desired.dtype, np.dtype("float64"), f"{job_id} forecast precision")
        np.testing.assert_array_equal(np.isfinite(desired[:, :active, :]).all(axis=(1, 2)), supported)
        actual, prior_parameter_sha = route_empirical_values(network, desired, active, supported)
        require_equal(actual.dtype, np.dtype("float32"), f"{job_id} constructed precision")
        error = actual[supported, :active] - desired[supported, :active]
        maximum = float(np.abs(error).max()) if error.size else None
        if maximum is not None and maximum > CAPACITY_ATOL:
            raise ValueError(f"{job_id} active error {maximum} exceeds float32 tolerance {CAPACITY_ATOL}")
        start_ideal = desired[supported, 0, 1] - desired[supported, 0, 0] > ideal_tol
        start_actual = actual[supported, 0].argmax(axis=-1)
        if start_actual.size:
            np.testing.assert_array_equal(start_actual, start_ideal, err_msg=f"{job_id} supported head actions")
        ideal_ensemble = start_decision(desired, ideal_tol)["action"] if supported.all() else None
        actual_ensemble = start_decision(actual, 0.0)["action"] if supported.all() else None
        require_equal(actual_ensemble, ideal_ensemble, f"{job_id} ensemble start action")
        rows.append({
            "job_id": job_id, "dataset_id": key, "variant": variant, "base_block": record["base_block"],
            "p": record["p"], "N": record["N"], "model_seed": seed, "active_states": active,
            "supported_heads": int(supported.sum()), "verified_active_values": int(error.size),
            "max_active_abs_error": maximum,
            "rms_active_error": float(np.sqrt(np.mean(error ** 2))) if error.size else None,
            "ideal_advance_heads": int(start_ideal.sum()),
            "constructed_advance_heads": int(start_actual.sum()),
            "heads_with_matching_start_action": int(np.count_nonzero(start_actual == start_ideal)),
            "ideal_ensemble_action": ideal_ensemble, "constructed_ensemble_action": actual_ensemble,
            "prior_parameters_sha256_before_and_after": prior_parameter_sha,
            "prior_output_sha256_matching_archive": note["prior_q_sha256"],
        })
    return rows, {
        "entries": len(rows), "distinct_prior_seeds": len(nets),
        "verified_active_values": sum(row["verified_active_values"] for row in rows),
        "unsupported_heads": sum(config["agent"]["n_heads"] - row["supported_heads"] for row in rows),
        "matching_head_start_actions": sum(row["heads_with_matching_start_action"] for row in rows),
        "matching_defined_ensemble_actions": sum(row["ideal_ensemble_action"] is not None for row in rows),
        "max_active_abs_error": max(row["max_active_abs_error"] for row in rows
                                    if row["max_active_abs_error"] is not None),
        "weight_assignment": "Subtract the frozen prior in float64, then choose the closest forward sum "
                             "from the float32 weight and its two immediate neighbors.",
        "verification_atol": CAPACITY_ATOL, "terminal_values_excluded": True, "training_updates": 0,
        "prior_frozen_and_parameters_bitwise_unchanged": True,
    }


def _verified_b(b: Path) -> tuple[list[dict], dict[str, str]]:
    protocol = read_json(b / "protocol.json")
    files = (
        "protocol.json", "protocol.sha256", "resolved_config.json", "run_index.csv", "forecasts.npz",
        "analysis/endpoints.csv", "analysis/endpoint_predictions.npz", "analysis/ordinary_k16_primary_runs.csv",
    )
    hashes = {str(b / name): sha256(b / name) for name in files}
    rules = protocol["analysis"]
    require_equal(rules["ideal_tie_atol"], 1e-10, "04B ideal tolerance")
    require_equal(rules["fitted_tie"], "exact argmax lowest action index", "04B fitted ties")
    declared = (b / "protocol.sha256").read_text().split()[0]
    protocol_digest = hashes[str(b / "protocol.json")]
    require_equal(declared, protocol_digest, "04B protocol hash")
    jobs = unique_index(protocol["jobs"], lambda row: row["job_id"], "04B frozen jobs")
    selected = {key: row for key, row in jobs.items() if row["arm"] in CONTROL_GRIDS}
    expected = {(arm, architecture, block, d)
                for arm, cutoffs in CONTROL_GRIDS.items() for architecture in ("dqn", "table")
                for block in range(20) for d in cutoffs}
    def key(row):
        return row["arm"], row["architecture"], row["block"], row["huber_delta"]

    require_keys(unique_index(selected.values(), key, "04B constructed fit grid"), expected,
                 "04B expected grid")
    index = unique_index(read_csv(b / "run_index.csv"), lambda row: row["job_id"], "04B run index")
    require_keys(index, jobs, "04B run index and frozen jobs")
    reference = unique_index(read_csv(b / "analysis/ordinary_k16_primary_runs.csv"),
                             lambda row: row["job_id"], "04B archived ordinary outcomes")
    require_keys(reference, (key for key, job in selected.items() if job["arm"] == "primary"),
                 "04B published ordinary grid")
    metrics = unique_index(read_csv(b / "analysis/endpoints.csv"),
                           lambda row: (row["job_id"], int(row["updates"])), "04B archived endpoint table")
    expected_keys = {(key, update) for key, job in jobs.items() for update in job["checkpoints"]}
    require_keys(metrics, expected_keys, "04B frozen endpoint table")
    with np.load(b / "analysis/endpoint_predictions.npz", allow_pickle=False) as raw:
        arrays = {name: raw[name] for name in raw.files}
    endpoints = unique_index(enumerate(zip(arrays["job_id"], arrays["updates"], strict=True)),
                             lambda row: (str(row[1][0]), int(row[1][1])), "04B saved endpoint Q")
    require_keys(endpoints, metrics, "04B saved endpoint Q and table")
    for name, kind in ((*[(name, "float32") for name in READOUTS.values()],
                        ("pooled_q", "float64"), ("masked_q", "float64"))):
        require_equal(arrays[name].dtype, np.dtype(kind), f"04B {name} archive precision")
    with np.load(b / "forecasts.npz", allow_pickle=False) as forecasts:
        forecast_ids = unique_index(enumerate(map(str, forecasts["job_id"])), lambda row: row[1], "04B forecasts")
        require_keys(forecast_ids, jobs, "04B masked and pooled forecasts")
        pooled_q, masked_q = forecasts["pooled_q"], forecasts["masked_q"]
    rows, initial_by_seed = [], {}
    for job_id, job in sorted(selected.items()):
        require_equal((job["event_count"], job["hazard_count"], job["evaluation_probability"]),
                      (16, 800, None), f"{job_id} constructed evidence")
        updates = job["checkpoints"]
        ids = [endpoints[job_id, update][0] for update in updates]
        shard = _verify_shard(b, job, index[job_id], arrays, ids, protocol_digest, initial_by_seed, hashes)
        support = (shard["head_pair_support"] > 0).all(axis=(0, 1))
        require_equal(int(support.sum()), 10, f"{job_id} constructed head coverage")
        pos = forecast_ids[job_id][0]
        np.testing.assert_array_equal(arrays["pooled_q"][ids], np.broadcast_to(pooled_q[pos], (len(ids), 5, 2)))
        np.testing.assert_array_equal(arrays["masked_q"][ids], np.broadcast_to(masked_q[pos], (len(ids), 10, 5, 2)))
        ideal_head_gaps = masked_q[pos, :, 0, 1] - masked_q[pos, :, 0, 0]
        for update, i in zip(updates, ids, strict=True):
            record = _check_endpoint(job, update, i, arrays, metrics[job_id, update], rules["ideal_tie_atol"])
            common = int(rules["common_cutoff"] - job["huber_delta"] > rules["common_cutoff_tie_atol"])
            row = {k: record[k] for k in (
                "job_id", "dataset_id", "architecture", "block", "mask_design", "huber_delta",
                "updates", "pooled_gap", "pooled_action", "masked_gap", "masked_action",
            )}
            row.update(common_cutoff=rules["common_cutoff"], common_action=common)
            for name, field in READOUTS.items():
                q = arrays[field][i]
                readout = start_decision(q, 0.0)
                head_gaps = q[:, 0, 1] - q[:, 0, 0]
                label = {f"{name}_{k}": readout[k] for k in ("gap", "action", "advance_votes", "confidence")}
                row.update(label, **{
                    f"{name}_masked_abs_ensemble_gap_error": abs(readout["gap"] - record["masked_gap"]),
                    f"{name}_pooled_abs_ensemble_gap_error": abs(readout["gap"] - record["pooled_gap"]),
                    f"{name}_masked_mean_abs_head_gap_error": float(np.mean(np.abs(head_gaps - ideal_head_gaps))),
                })
                for fore in FORECASTS:
                    row[f"{name}_{fore}_miss"] = int(readout["action"] != row[f"{fore}_action"])
            if job["arm"] == "primary" and update == rules["primary_update"]:
                published = reference[job_id]
                for field in (*[f"{x}_miss" for x in FORECASTS], "common_action", "common_cutoff"):
                    stored = row.get(field, row.get(f"online_{field}"))
                    require_equal(float(published[field]), float(stored), f"{job_id} archived ordinary {field}")
            rows.append(row)
    return rows, {Path(name).relative_to(b).as_posix(): digest for name, digest in sorted(hashes.items())}


def _b_summary(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    summaries = []
    for key, items in sorted(grouped(rows, keys).items()):
        result = dict(zip(keys, key, strict=True))
        result.update(observations=len(items), blocks=len({row["block"] for row in items}))
        for fore in FORECASTS:
            first = np.array([row[f"online_{fore}_miss"] for row in items])
            second = np.array([row[f"target_{fore}_miss"] for row in items])
            result.update({
                f"online_{fore}_misses": int(first.sum()),
                f"target_{fore}_misses": int(second.sum()),
                f"{fore}_both_miss": int((first & second).sum()),
                f"{fore}_online_only_miss": int(((first == 1) & (second == 0)).sum()),
                f"{fore}_target_only_miss": int(((second == 1) & (first == 0)).sum()),
                f"{fore}_neither_miss": int(((first == 0) & (second == 0)).sum()),
            })
        for name in READOUTS:
            for field in ("action", "advance_votes", "confidence", "masked_abs_ensemble_gap_error",
                          "pooled_abs_ensemble_gap_error", "masked_mean_abs_head_gap_error"):
                result[f"{name}_mean_{field}"] = float(np.mean([row[f"{name}_{field}"] for row in items]))
        for field in ("masked_abs_ensemble_gap_error", "pooled_abs_ensemble_gap_error", "masked_mean_abs_head_gap_error"):
            result[f"target_minus_online_mean_{field}"] = float(
                np.mean([r[f"target_{field}"] - r[f"online_{field}"] for r in items])
            )
        summaries.append(result)
    return summaries


def run_controls(b: Path, c: Path, out: Path) -> dict:
    capacity, capacity_summary = _capacity(c)
    rows, b_hashes = _verified_b(b)
    cells = _b_summary(rows, ("mask_design", "architecture", "updates", "huber_delta"))
    profiles = _b_summary(rows, ("mask_design", "architecture", "updates", "block"))
    primary = [row for row in rows if row["updates"] == 3000]
    primary_summary = _b_summary(primary, ("mask_design", "architecture"))
    for row in profiles:
        if row["updates"] == 3000:
            expected = CONTROL_GRIDS["primary" if row["mask_design"] == "ordinary" else "controlled"]
            require_equal(row["observations"], len(expected), "04B complete cutoff profile")
    for name, table in (
        ("capacity.csv", capacity), ("b_readout_blocks.csv", rows), ("b_readout_cells.csv", cells),
        ("b_readout_profiles.csv", profiles), ("b_readout_primary.csv", primary_summary),
        ("b_readout_input_hashes.csv", [{"relative_file": path, "sha256": digest}
                                         for path, digest in b_hashes.items()]),
    ):
        write_rows(out / name, table)
    return {
        "capacity": capacity_summary,
        "04B": {"shards_independently_verified": sum(key.endswith(".npz") and key.startswith("shards/")
                                                   for key in b_hashes),
                "saved_endpoints_scored": len(rows),
                "paired_profiles_at_3000": [row for row in primary_summary],
                "constructed_game_quality_scored": False,
                "forecast_description": "Original pooled, own-mask, and frozen common-cutoff predictors."},
    }
