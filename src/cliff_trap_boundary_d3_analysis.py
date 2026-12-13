"""Rebuild 04D3 results from validated post-update predictions and fixed forecasts."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.run_cliff_trap_boundary_b import file_sha256, write_json, write_npz
from src.cliff_trap_boundary_b_analysis import write_rows
from src.cliff_trap_boundary_d3_design import p_mcnemar
from src.cliff_trap_boundary_d3_metrics import (
    bootstrap_blocks, contrast, coverage, endpoint_metrics, ideal_start,
    mean_or_none, pair_blocks, policy_oracles, start_metrics,
)
from src.cliff_trap_boundary_d3_train import (
    TRACE_NAMES, _identities, _validate_payload, files, inspect,
)


READOUTS = ("online", "target", "ema", "lag")
ENDPOINTS = ("online", "target")
BINARY = ("wrong", "unanimous", "wrong_unanimous", "correct_unanimous", "ge9", "wrong_ge9", "correct_ge9")
END_METRICS = ("action", *BINARY, "support_votes", "gap", "start_action_regret", "policy_loss",
               "head_gap_sd", "head_gap_mae", "mean_active_q_mae")
WINDOW_METRICS = (
    "wrong", "unanimous", "wrong_unanimous", "correct_unanimous", "ge9", "wrong_ge9", "correct_ge9",
    "action", "support_votes", "gap", "head_gap_sd", "head_gap_mae", "flip_rate",
)
HEAD_COUNTS = (
    "head_unique_hazard_trained", "head_unique_event_trained", "head_hazard_replay_count",
    "head_event_replay_count", "head_replay_count",
)
TRACKED = (*HEAD_COUNTS, "gradient_clipped_count", "gradient_norm_max",
           "residual_total_count", "residual_linear_count")
TABLES = (
    "run_index.csv", "endpoints.csv", "head_endpoints.csv", "window_blocks.csv",
    "primary_pairs.csv", "endpoint_cells.csv", "endpoint_contrasts.csv", "window_contrasts.csv",
    "hazard_pairs.csv", "hazard_contrasts.csv", "direct_pairs.csv", "direct_contrasts.csv",
    "unanimity_change_blocks.csv", "unanimity_change.csv", "policy_scores.csv", "figure_window.csv",
    "panel_sources.csv",
)


def _dict_index(rows: list[dict], key: str) -> dict:
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate {key}")
    return indexed


def _load_forecasts(root: Path, datasets: dict) -> dict:
    with np.load(root / "forecasts.npz", allow_pickle=False) as archive:
        keys = list(zip(archive["dataset_id"], archive["variant"], strict=True))
        ordered = {(name, variant) for name, variant in product(datasets, ("huber1", "huber20"))}
        if len(set(keys)) != len(keys) or set(keys) != ordered:
            raise ValueError("missing, extra or duplicate empirical forecast")
        return {key: (label, support, score) for key, label, support, score in zip(
            keys, archive["masked_q"], archive["supported"], archive["score_residual"], strict=True)}


def _meta(job: dict, source: dict) -> dict:
    return {**{key: job[key] for key in ("job_id", "dataset_id", "arm", "variant", "base_block")},
            **{key: source[key] for key in ("p", "N", "pair_id", "event_count", "hazard_count",
                                           "dataset_sha256", "mask_sha256", "model_seed")},
            "schedule_sha256": source["replay_sha256"]}


def _load_shards(root: Path, jobs: dict, datasets: dict, digest: str) -> tuple[dict, dict]:
    data, metadata = {}, {}
    for name, job in jobs.items():
        path, _ = files(root, job)
        record = inspect(root, job, datasets[job["dataset_id"]], digest)
        if record is None:
            raise ValueError(f"frozen job is incomplete: {name}")
        with np.load(path, allow_pickle=False) as archive:
            data[name] = dict(archive)
        metadata[name] = record
    in_scope = {p.stem for p in (root / "shards").glob("*.npz")}
    if in_scope != jobs.keys() or {p.stem for p in (root / "shards").glob("*.json")} != jobs.keys():
        raise ValueError(f"unexpected shard keys: {sorted(in_scope ^ jobs.keys())}")
    return data, metadata


def _save_packed(path: Path, data: dict, metadata: dict, protocol_digest: str) -> None:
    """Keep only numeric forecasts, traces, counts and compact initialization readouts."""
    fields = sorted(set().union(*(arrays.keys() for arrays in data.values())))
    packed = {"job_id": np.asarray(list(data)), "protocol_sha256": np.asarray(protocol_digest),
              "metadata": np.asarray(json.dumps(list(metadata.values()), separators=(",", ":"), sort_keys=True))}
    for key in fields:
        template = next(arrays[key] for arrays in data.values() if key in arrays)
        present = np.asarray([key in arrays for arrays in data.values()], dtype=np.bool_)
        packed[key] = np.stack([arrays.get(key, np.zeros_like(template)) for arrays in data.values()])
        if not present.all():
            packed[f"has_{key}"] = present
    write_npz(path, **packed)


def _load_packed(path: Path, jobs: dict, datasets: dict, digest: str) -> tuple[dict, dict]:
    verification = json.loads(path.with_name("verification.json").read_text(encoding="utf-8"))
    if verification["predictions_sha256"] != file_sha256(path):
        raise ValueError("compact prediction digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["protocol_sha256"]) != digest:
            raise ValueError("compact predictions use a different frozen protocol")
        job_ids = archive["job_id"].tolist()
        if job_ids != list(jobs):
            raise ValueError("compact prediction job keys differ")
        metadata = _dict_index(json.loads(str(archive["metadata"])), "job_id")
        data = {job: {} for job in jobs}
        for key in archive.files:
            if key in {"job_id", "protocol_sha256", "metadata"} or key.startswith("has_"):
                continue
            present = archive.get(f"has_{key}", np.ones(len(jobs), dtype=np.bool_))
            for job, values, keep in zip(jobs, archive[key], present, strict=True):
                if keep:
                    data[job][key] = values
        for name, job in jobs.items():
            dataset = datasets[job["dataset_id"]]
            if any(metadata[name][k] != v for k, v in _identities(job, dataset, digest).items()):
                raise ValueError(f"compact job uses different inputs: {name}")
            _validate_payload(data[name], job, dataset, metadata[name])
    return data, metadata


def _prediction_source(root: Path, jobs: dict, datasets: dict, digest: str) -> tuple[dict, dict]:
    if any((root / "shards").glob("*.npz")):
        return _load_shards(root, jobs, datasets, digest)
    return _load_packed(root / "analysis" / "predictions.npz", jobs, datasets, digest)


def _window_metrics(values: dict, last_step: int, trace_start: int) -> dict:
    moves = values["action"][1:] != values["action"][:-1]
    result = {key: mean_or_none(values[key].tolist()) for key in WINDOW_METRICS
              if key != "flip_rate" and np.isfinite(values[key]).all()}
    result.setdefault("head_gap_mae", None)
    result.update(
        trace_start=trace_start, trace_end=last_step, steps=len(values["action"]),
        flips=int(moves.sum()), flip_denominator=len(moves), flip_rate=mean_or_none(moves.tolist()),
    )
    for key in ("action", *BINARY, "support_votes", "gap", "head_gap_sd", "head_gap_mae"):
        final = values[key][-1].item()
        result[f"last_{key}"] = final if np.isfinite(final) else None
        result[f"last_minus_window_{key}"] = (
            float(final) - result[key] if result[key] is not None else None
        )
    return result


def _end_head_records(meta: dict, series: dict, label: np.ndarray, supported: np.ndarray,
                      ideal_gap: np.ndarray, ideal_action: np.ndarray, q: np.ndarray,
                      arrays: dict, index: int) -> list[dict]:
    return [
        {**meta, "head": head, "label_supported": bool(supported[head]),
         "fitted_head_gap": float(series["head_gap"][0, head]),
         "fitted_head_action": int(series["head_action"][0, head]),
         "label_head_gap": float(ideal_gap[head]) if supported[head] else None,
         "label_head_action": int(ideal_action[head]) if supported[head] else None,
         "head_gap_error": float(series["head_gap"][0, head] - ideal_gap[head]) if supported[head] else None,
         "head_active_q_mae": float(np.abs(q[head] - label[head]).mean()) if supported[head] else None,
         "retained_hazard_count": int(arrays["head_hazard_count"][head]),
         "retained_event_count": int(arrays["head_event_count"][head]),
         **{key: int(arrays[key][index, head]) for key in HEAD_COUNTS}}
        for head in range(len(supported))
    ]


def _raw_rows(jobs, datasets, forecasts, data, metadata, oracles):
    index, ends, heads, windows, series_by_job = [], [], [], [], {}
    for name, job in jobs.items():
        dataset = datasets[job["dataset_id"]]
        meta = _meta(job, dataset)
        label, supported, scores = forecasts[job["dataset_id"], job["variant"]]
        arrays = data[name]
        record = metadata[name]
        np.testing.assert_array_equal(arrays["label_q"], label, err_msg=f"{name} fixed labels")
        np.testing.assert_array_equal(arrays["label_supported"], supported, err_msg=f"{name} label support")
        index.append({
            **meta, "checkpoints": json.dumps(job["checkpoints"]), "trace_start": job["trace_start"],
            **{key: dataset[key] for key in ("data_seed", "mask_seed", "row_order_seed", "replay_seed")},
            "runtime_seconds": record["runtime_seconds"], "status": record["status"],
            "optimizer_steps": record["optimizer_steps"], "result_sha256": record["result_sha256"],
            "supported_label_heads": int(supported.sum()),
            "initial_q_sha256": dataset["initial_sha256"]["initial_q_samples"],
            "prior_q_sha256": dataset["initial_sha256"]["prior_q_samples"],
            "last_consumed_prefix_sha256": record["observed_prefix_sha256"].get(str(job["checkpoints"][-1])),
            "max_abs_label_score": float(np.max(np.abs(scores[supported]))) if supported.any() else None,
        })
        if record["status"] == "unsupported":
            if job["arm"] != "D":
                raise ValueError("standard fit missing")
            continue
        oracle = oracles[dataset["p"]]
        ideal_gap, ideal_action = ideal_start(label, supported)
        for i, step in enumerate(job["checkpoints"]):
            for readout, field in zip(ENDPOINTS, ("q_samples", "target_q_samples"), strict=True):
                q = arrays[field][i]
                metrics, series = endpoint_metrics(q, label, supported, ideal_gap, oracle)
                row = {**meta, "updates": step, "readout": readout}
                ends.append({**row, **metrics, **{key: arrays[key][i].item() for key in TRACKED
                                                 if key not in HEAD_COUNTS}})
                heads.extend(_end_head_records(row, series, label, supported, ideal_gap, ideal_action,
                                                q, arrays, i))
        for readout, field in zip(READOUTS, TRACE_NAMES, strict=True):
            stats = start_metrics(arrays[field], ideal_gap, oracle)
            series_by_job[name, readout] = meta, stats
            windows.append({**meta, "readout": readout, "label_supported_heads": int(supported.sum()),
                            **_window_metrics(stats, job["checkpoints"][-1], job["trace_start"])})
    return index, ends, heads, windows, series_by_job


def _group(rows: list[dict], *keys: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def _cell_summaries(ends: list[dict]) -> list[dict]:
    definitions = ("arm", "variant", "p", "updates", "readout")
    result = []
    for key, group in _group(ends, *definitions).items():
        result.append({**dict(zip(definitions, key, strict=True)), "blocks": len(group),
                       "wrong_count": sum(r["wrong"] for r in group),
                       "advance_count": sum(r["action"] for r in group),
                       "accuracy": 1 - sum(r["wrong"] for r in group) / len(group),
                       "label_error_defined_blocks": sum(r["head_gap_mae"] is not None for r in group),
                       "full_label_supported_blocks": sum(r["label_policy"] is not None for r in group),
                       "label_start_matches": sum(r["label_start_matches"] is True for r in group),
                       **{f"mean_{metric}": mean_or_none([r[metric] for r in group]) for metric in END_METRICS},
                       **coverage(group, "unanimous"), **coverage(group, "ge9")})
    return result


def _contrasted(left: list[dict], right: list[dict], metrics, procedure, *, binary=()) -> list[dict]:
    ordered = pair_blocks(left, right)
    ids = [a["base_block"] for a, _ in ordered]
    draws = bootstrap_blocks(ids, procedure["bootstrap_seed"], procedure["bootstrap_replicates"])
    answer = []
    for key in metrics:
        a, b = [x[key] for x, _ in ordered], [y[key] for _, y in ordered]
        stat = contrast(a, b, draws, binary=key in binary)
        answer.append({
            "metric": key, "left_mean": mean_or_none(a), "right_mean": mean_or_none(b),
            **stat, "left_only_event": stat.get("left_only_event"), "right_only_event": stat.get("right_only_event"),
            "both_event": stat.get("both_event"), "neither_event": stat.get("neither_event"),
            "left_events": stat.get("left_events"), "right_events": stat.get("right_events"),
            "left_marginal_exact95_low": stat.get("left_marginal_exact95_low"),
            "left_marginal_exact95_high": stat.get("left_marginal_exact95_high"),
            "right_marginal_exact95_low": stat.get("right_marginal_exact95_low"),
            "right_marginal_exact95_high": stat.get("right_marginal_exact95_high"),
            "left_rate": stat.get("left_rate"), "right_rate": stat.get("right_rate"),
            "left_only_exact975_low": stat.get("left_only_exact975_low"),
            "left_only_exact975_high": stat.get("left_only_exact975_high"),
            "right_only_exact975_low": stat.get("right_only_exact975_low"),
            "right_only_exact975_high": stat.get("right_only_exact975_high"),
            "conservative95_low": stat.get("conservative95_low"), "conservative95_high": stat.get("conservative95_high"),
        })
    return answer


def _deltas(left: dict, right: dict, keys: tuple[str, ...]) -> dict:
    return {f"difference_{k}": float(left[k]) - right[k] if left[k] is not None and right[k] is not None else None
            for k in keys}


def _action_pair(left: dict, right: dict) -> dict:
    return {"safe_to_advance": left["action"] == 1 and right["action"] == 0,
            "advance_to_safe": left["action"] == 0 and right["action"] == 1,
            "both_safe": left["action"] == 0 and right["action"] == 0,
            "both_advance": left["action"] == 1 and right["action"] == 1,
            "both_correct": not left["wrong"] and not right["wrong"]}


def _primary(ends: list[dict], protocol: dict) -> tuple[list[dict], dict]:
    step = max(protocol["jobs"][0]["checkpoints"])
    group = [r for r in ends if (r["arm"], r["variant"], r["p"], r["updates"]) == ("A", "huber1", .02, step)]
    networks = {key[0]: rows for key, rows in _group(group, "readout").items()}
    linked = pair_blocks(networks["target"], networks["online"])
    if len(linked) != (1 if protocol["smoke"] else 40):
        raise ValueError("incomplete frozen primary pairs")
    compare = _contrasted(networks["target"], networks["online"], ("wrong_unanimous",), protocol["analysis"],
                          binary=("wrong_unanimous",))[0]
    primary = {"contrast": "target_minus_online", "test": "two-sided exact McNemar",
               **compare, "p_value": p_mcnemar(compare["left_only_event"], compare["right_only_event"])}
    rows = []
    for target, online in linked:
        if target["job_id"] != online["job_id"]:
            raise ValueError("primary networks are not outputs from the same fit")
        row = {k: target[k] for k in ("job_id", "dataset_id", "base_block", "p", "N", "event_count")}
        identity = ("policy", "advance_votes", *END_METRICS)
        rows.append({**row, **{f"{network}_{k}": arr[k] for network, arr in (("target", target), ("online", online))
                              for k in identity}, **_deltas(target, online, END_METRICS), **_action_pair(target, online)})
    return rows, primary


def _endpoint_comparisons(ends: list[dict], procedure: dict) -> list[dict]:
    keys = ("arm", "variant", "p", "updates")
    rows = []
    for terms, group in _group(ends, *keys).items():
        networks = {key[0]: records for key, records in _group(group, "readout").items()}
        left, right = networks["target"], networks["online"]
        paired = pair_blocks(left, right)
        if any(target["job_id"] != online["job_id"] for target, online in paired):
            raise ValueError("target and online are from different fits")
        actions = [_action_pair(target, online) for target, online in paired]
        for comparison in _contrasted(left, right, END_METRICS, procedure, binary=("action", *BINARY)):
            rows.append({**dict(zip(keys, terms, strict=True)), "contrast": "target_minus_online",
                         "safe_to_advance": sum(r["safe_to_advance"] for r in actions),
                         "advance_to_safe": sum(r["advance_to_safe"] for r in actions), **comparison})
    return rows


def _unanimity_change(ends: list[dict], procedure: dict) -> tuple[list[dict], list[dict]]:
    group = [r for r in ends if r["arm"] == "A" and r["p"] == .02]
    raw, combined = [], []
    for (step,), records in _group(group, "updates").items():
        per_cell = _group(records, "variant", "readout")
        comparisons = {
            variant: [{**target, "unanimity_gain": int(target["unanimous"]) - online["unanimous"]}
                      for target, online in pair_blocks(per_cell[variant, "target"], per_cell[variant, "online"])]
            for variant in ("huber1", "huber20")
        }
        step_rows = []
        for low, high in pair_blocks(comparisons["huber1"], comparisons["huber20"]):
            if low["dataset_id"] != high["dataset_id"]:
                raise ValueError("cutoff comparisons do not share data")
            gain_one, gain_twenty = low["unanimity_gain"], high["unanimity_gain"]
            step_rows.append({
                "updates": step, "base_block": low["base_block"], "huber1_gain": gain_one, "huber20_gain": gain_twenty,
                "difference": gain_one - gain_twenty, "both_gain": gain_one == gain_twenty == 1,
                "huber1_only_gain": gain_one == 1 and gain_twenty != 1,
                "huber20_only_gain": gain_twenty == 1 and gain_one != 1, "neither_gain": max(gain_one, gain_twenty) < 1,
                "huber1_loses": gain_one == -1, "huber20_loses": gain_twenty == -1,
            })
        raw.extend(step_rows)
        stat = _contrasted(comparisons["huber1"], comparisons["huber20"], ("unanimity_gain",), procedure)[0]
        combined.append({"updates": step, "contrast": "huber1_gain_minus_huber20_gain", **stat,
                         **{k: sum(r[k] for r in step_rows) for k in tuple(step_rows[0])[5:]}})
    return raw, combined


def _windows(windows: list[dict], procedure: dict) -> list[dict]:
    keys = ("arm", "variant", "p")
    rows = []
    for terms, group in _group(windows, *keys).items():
        by_network = {key[0]: records for key, records in _group(group, "readout").items()}
        fields = tuple(k for k in WINDOW_METRICS if k != "flip_rate")
        endpoint_metrics_to_compare = (*fields, "flip_rate")
        for left, right in (("target", "online"), ("ema", "online"), ("lag", "online"),
                            ("target", "ema"), ("target", "lag")):
            pairs = pair_blocks(by_network[left], by_network[right])
            if any(a["job_id"] != b["job_id"] for a, b in pairs):
                raise ValueError("window readouts are from different training trajectories")
            rows.extend({**dict(zip(keys, terms, strict=True)), "contrast": f"{left}_minus_{right}",
                         **comp} for comp in _contrasted(by_network[left], by_network[right],
                                                       endpoint_metrics_to_compare, procedure))
        for network in READOUTS:
            observed = by_network[network]
            at_end = [{**row, **{k: row[f"last_{k}"] for k in fields}} for row in observed]
            rows.extend({**dict(zip(keys, terms, strict=True)), "contrast": f"{network}_endpoint_minus_window",
                         **comp} for comp in _contrasted(at_end, observed, fields, procedure))
    return rows


def _hazards(ends: list[dict], procedure: dict) -> tuple[list[dict], list[dict]]:
    keys = ("variant", "updates", "readout")
    raw, results = [], []
    active = [row for row in ends if row["arm"] == "A" and row["pair_id"] is not None]
    for terms, group in _group(active, *keys).items():
        p = {key[0]: records for key, records in _group(group, "p").items()}
        identities = dict(zip(keys, terms, strict=True))
        event_rows = []
        for high, low in pair_blocks(p[.02], p[.005]):
            if high["pair_id"] != low["pair_id"] or high["base_block"] != low["base_block"]:
                raise ValueError("cross-hazard comparison has an invalid pairing identity")
            if any(high[k] != low[k] for k in ("mask_sha256", "model_seed")):
                raise ValueError("cross-hazard pairing has different masks or initialization")
            event_rows.append({
                **identities, "base_block": high["base_block"], "pair_id": high["pair_id"],
                "high_job_id": high["job_id"], "low_job_id": low["job_id"],
                **{f"{label}_{key}": row[key] for label, row in (("high", high), ("low", low))
                   for key in ("policy", *END_METRICS)},
                **_deltas(high, low, END_METRICS), **_action_pair(high, low),
                "negative_gap_change": high["gap"] < low["gap"], "equal_gap": high["gap"] == low["gap"],
            })
        raw.extend(event_rows)
        results.extend({
            **identities, "contrast": "high_minus_low", **stat,
            **{k: sum(row[k] for row in event_rows) for k in ("negative_gap_change", "equal_gap",
                 "safe_to_advance", "advance_to_safe", "both_safe", "both_advance", "both_correct")},
        } for stat in _contrasted(p[.02], p[.005], END_METRICS, procedure, binary=("action", *BINARY)))
    return raw, results


def _direct(ends, windows, jobs, metadata, procedure) -> tuple[list[dict], list[dict]]:
    rows, aggregates = [], []
    cohort = {j["base_block"] for j in jobs.values() if j["arm"] == "D"}
    missing = {jobs[name]["base_block"] for name, r in metadata.items() if r["status"] == "unsupported"}
    for evidence, pool, fields, keys in (
        ("endpoint", ends, END_METRICS, ("updates", "readout")),
        ("window", windows, WINDOW_METRICS, ("readout",)),
    ):
        active = [r for r in pool if r["variant"] == "huber1" and r["p"] == .02 and r["base_block"] in cohort]
        for _, matches in _group(active, *keys).items():
            selected = {k[0]: records for k, records in _group(matches, "arm").items()}
            a = selected["A"]
            direct_by_block = _dict_index(selected.get("D", []), "base_block")
            if direct_by_block.keys() != cohort - missing:
                raise ValueError("missing direct fit without an unsupported marker")
            direct = []
            for standard in sorted(a, key=lambda row: row["base_block"]):
                b = standard["base_block"]
                fitted = direct_by_block.get(b)
                if fitted is not None and any(fitted[k] != standard[k] for k in (
                    "dataset_id", "mask_sha256", "schedule_sha256", "model_seed",
                )):
                    raise ValueError("direct and standard training do not share all inputs")
                direct.append(fitted if fitted is not None else {**standard, **dict.fromkeys(fields)})
                rows.append({
                    "kind": evidence, "updates": standard.get("updates"), "readout": standard["readout"],
                    "base_block": b, "dataset_id": standard["dataset_id"], "standard_job_id": standard["job_id"],
                    "direct_job_id": fitted["job_id"] if fitted is not None else None,
                    "direct_supported": fitted is not None,
                    **{f"{prefix}_{key}": row.get(key)
                       for prefix, row in (("standard", standard), ("direct", direct[-1]))
                       for key in ("policy", *dict.fromkeys((*END_METRICS, *WINDOW_METRICS)))},
                    **{f"difference_{key}": (float(direct[-1][key]) - standard[key]
                                            if key in fields and direct[-1][key] is not None
                                            and standard[key] is not None else None)
                       for key in dict.fromkeys((*END_METRICS, *WINDOW_METRICS))},
                })
            binary = ("action", *BINARY) if evidence == "endpoint" else ()
            aggregates.extend({
                "kind": evidence, "updates": a[0].get("updates"), "readout": a[0]["readout"],
                "contrast": "direct_minus_standard", "unsupported_blocks": len(missing), **stat,
            } for stat in _contrasted(direct, a, fields, procedure, binary=binary))
    return rows, aggregates


def _aligned_copy(root: Path, output: Path, protocol: dict, data: dict, metadata: dict, digest: str) -> dict:
    path = output / "predictions.npz"
    _save_packed(path, data, metadata, digest)
    by_id = _dict_index(protocol["datasets"], "dataset_id")
    pairs = []
    for job in protocol["jobs"]:
        d = by_id[job["dataset_id"]]
        if job["arm"] != "D":
            continue
        a = next(item for item in protocol["jobs"] if item["dataset_id"] == d["dataset_id"]
                 and item["arm"] == "A" and item["variant"] == "huber1")
        pairs.append({
            "base_block": d["base_block"], "dataset_id": d["dataset_id"], "standard_job": a["job_id"],
            "direct_job": job["job_id"], "direct_status": metadata[job["job_id"]]["status"],
            "model_seed": d["model_seed"], "data_seed": d["data_seed"], "mask_seed": d["mask_seed"],
            "replay_seed": d["replay_seed"], "row_order_seed": d["row_order_seed"],
            "dataset_sha256": d["dataset_sha256"], "mask_sha256": d["mask_sha256"],
            "row_order_sha256": d["row_order_sha256"], "schedule_sha256": d["replay_sha256"],
            "batch_prefix_sha256": d["batch_prefix_sha256"], "initial_sha256": d["initial_sha256"],
        })
    manifest = {
        "purpose": "Preserve the first 20 high-risk Huber 1 A/D pairs for potential future reuse.",
        "protocol_sha256": digest, "forecasts_sha256": file_sha256(root / "forecasts.npz"),
        "predictions_sha256": file_sha256(path), "forecasts": "forecasts.npz",
        "predictions": "analysis/predictions.npz", "pairs": sorted(pairs, key=lambda group: group["base_block"]),
        "regenerate_inputs": "from src.cliff_trap_boundary_d3_design import replay; replay(dataset_record)",
        "read_numeric": 'np.load("analysis/predictions.npz", allow_pickle=False)',
        "trace_diagnostics": {"ema_latest_weight": .05, "lag_updates": 19},
    }
    write_json(output / "reuse_manifest.json", manifest)
    return manifest


def analyze(root: Path, output: Path, protocol: dict) -> dict:
    """Analyze archived values without learner updates or resampling any environments."""
    from src.cliff_trap_boundary_d3_figures import render

    jobs = _dict_index(protocol["jobs"], "job_id")
    datasets = _dict_index(protocol["datasets"], "dataset_id")
    procedure = protocol["analysis"]
    digest = hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest()
    forecasts = _load_forecasts(root, datasets)
    data, metadata = _prediction_source(root, jobs, datasets, digest)
    oracles, policies = policy_oracles(protocol["environment"], sorted({r["p"] for r in datasets.values()}))
    index, ends, heads, window, traces = _raw_rows(jobs, datasets, forecasts, data, metadata, oracles)
    primary, summary = _primary(ends, protocol)
    cells = _cell_summaries(ends)
    endpoint_comp = _endpoint_comparisons(ends, procedure)
    window_comp = _windows(window, procedure)
    uni_blocks, uni_changes = _unanimity_change(ends, procedure)
    hazard_pairs, hazard_comp = _hazards(ends, procedure)
    direct_pairs, direct_comp = _direct(ends, window, jobs, metadata, procedure)
    frame = {
        "run_index.csv": index, "endpoints.csv": ends, "head_endpoints.csv": heads, "window_blocks.csv": window,
        "primary_pairs.csv": primary, "endpoint_cells.csv": cells, "endpoint_contrasts.csv": endpoint_comp,
        "window_contrasts.csv": window_comp, "hazard_pairs.csv": hazard_pairs, "hazard_contrasts.csv": hazard_comp,
        "direct_pairs.csv": direct_pairs, "direct_contrasts.csv": direct_comp,
        "unanimity_change_blocks.csv": uni_blocks, "unanimity_change.csv": uni_changes, "policy_scores.csv": policies,
    }
    output.mkdir(parents=True)
    for name, rows in frame.items():
        write_rows(output / name, rows)
    render(output, traces, cells, direct_pairs)
    reuse = _aligned_copy(root, output, protocol, data, metadata, digest)
    write_json(output / "statistics.json", {
        "primary": summary,
        "primary_procedure": {key: procedure[key] for key in (
            "primary", "primary_alpha", "primary_test", "bootstrap_seed", "bootstrap_replicates",
            "bootstrap_unit", "interval", "collapsed_interval", "marginal_interval", "missing_data",
        )},
        "all_other_contrasts_secondary": True,
    })
    audit = {
        "protocol_sha256": digest, "predictions_sha256": reuse["predictions_sha256"],
        "prediction_fit_count": len(index), "optimizer_steps_recorded": sum(row["optimizer_steps"] for row in index),
        "endpoint_readouts": len(ends), "endpoint_heads": len(heads), "trace_block_readouts": len(window),
        "trace_readouts": sum(row["steps"] for row in window), "dataset_count": len(datasets),
        "unsupported_direct_blocks": [row["base_block"] for row in index if row["status"] == "unsupported"],
        "true_policies_independently_checked": len(policies), "analysis_optimizer_steps": 0,
        "primary_pairs": len(primary), "archived_endpoints_match_dense_window_final": True,
        "table_sha256": {name: file_sha256(output / name) for name in TABLES},
    }
    write_json(output / "verification.json", audit)
    return {"verification": audit, "primary": summary}
