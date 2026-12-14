"""Validate and rescore the completed 04C archive without fitting."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
from itertools import accumulate, product
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from scripts.run_cliff_trap_boundary_c import ROOT, _prepare
from src.cliff_trap_boundary import StartBoundary
from src.cliff_trap_boundary_b_analysis import group_rows, write_rows
from src.cliff_trap_boundary_b2_archive import read_csv, read_json, require_equal, sha256, unique_index
from src.cliff_trap_boundary_b_design import ideal_q
from src.cliff_trap_boundary_c_inputs import (
    BASE_CONFIG, ENVIRONMENT, EXTENDED_CHECKPOINTS, SEED_FIELDS, STREAMS, VARIANTS, plan, verify_design,
)
from src.cliff_trap_boundary_c_metrics import HEADS, IDEAL_ATOL, ORACLE_ATOL, _read_forecasts, analyze_metrics
from src.cliff_trap_boundary_c_report import _verify_run
from src.cliff_trap_boundary_c_stats import (
    BASE_BLOCKS, HIGH, LONG_BLOCKS, LOW, SIZES, _paired_bootstrap, analyze_contrasts, paired_binary_interval,
)
from src.cliff_trap_boundary_numeric import linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap


LANDED_IN = "fda53af"
CELL = ("architecture", "variant", "p", "N", "updates")
IDENTITY = ("dataset_id", "base_block", "pair_id", "p", "N", "event_count")
RATES = (
    ("retained", "retained_catastrophes", "retained_hazard"),
    ("used", "trained_unique_catastrophes", "trained_unique_hazard"),
    ("replay", "catastrophe_draws", "hazard_draws"),
)


def _confirm_revision(root: Path, protocol: dict, digest: str, development_roots: dict) -> dict:
    amendment = read_json(root / "AMENDMENTS.json")
    require_equal(amendment["protocol_sha256"], digest, "04C amendment protocol")
    require_equal(amendment["changes_to_frozen_design_or_analyses"], [], "04C freeze changes")
    sources = {**protocol["source_sha256"], **amendment["analysis_source_sha256"]}
    for name, expected in sources.items():
        require_equal(sha256(ROOT / name), expected, f"04C current source {name}")
    tracked = set(subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", LANDED_IN], cwd=ROOT, text=True,
    ).splitlines())
    landed = {}
    archive_prefix = "results/cliff_trap_boundary/04C_v1/"
    archival_inputs = ("run_index.csv", "seed_index.csv", "protocol.json", "PROTOCOL.md",
                       "AMENDMENTS.json", "analysis/endpoints.csv", "analysis/per_head_start.csv")
    archival_hashes = {archive_prefix + name: sha256(root / name) for name in archival_inputs}
    require_equal(archival_hashes[archive_prefix + "protocol.json"], digest, "04C protocol revision")
    for name, expected in {**sources, **archival_hashes}.items():
        if name not in tracked:
            raise ValueError(f"04C audited input is absent at {LANDED_IN}: {name}")
        contents = subprocess.check_output(["git", "show", f"{LANDED_IN}:{name}"], cwd=ROOT)
        require_equal(hashlib.sha256(contents).hexdigest(), expected, f"04C {LANDED_IN} blob {name}")
        landed[name] = expected
    dependencies = {}
    missing = []
    for name, expected in protocol["development_sha256"].items():
        relative = Path(name)
        study = relative.parent.name.removesuffix("_v1")
        if study == "cliff_trap":
            study = relative.parent.parent.name
        path = development_roots.get(study, (ROOT / relative).parent) / relative.name
        if not path.is_file():
            missing.append(name)
            continue
        require_equal(sha256(path), expected, f"04C development input {name}")
        dependencies[name] = expected
    return {
        "freeze_head": protocol["git_head"], "freeze_dirty_record": protocol["git_status_porcelain"],
        "landed_commit": subprocess.check_output(
            ["git", "rev-parse", LANDED_IN], cwd=ROOT, text=True
        ).strip(),
        "current_and_landed_blob_sha256": landed, "matched_development_sha256": dependencies,
        "missing_development_inputs": sorted(set(missing + protocol["missing_development_files"])),
        "reporting_addenda": amendment["reporting_addenda"],
    }


def _validate_inputs(root: Path, protocol: dict) -> tuple[dict, list[dict], list[dict]]:
    require_equal(protocol["analysis"], {
        "bootstrap_seed": STREAMS["bootstrap"], "bootstrap_replicates": 20000,
        "ideal_tie_atol": IDEAL_ATOL, "oracle_atol": ORACLE_ATOL,
        "fitted_tie": "float32 exact, safe on tie", "bootstrap_unit": "base_block",
    }, "04C frozen analysis rules")
    planned_datasets, jobs = plan()
    require_equal(protocol["jobs"], jobs, "04C frozen job grid")
    datasets = protocol["datasets"]
    definitions = [{key: item[key] for key in planned_datasets[0]} for item in datasets]
    require_equal(definitions, planned_datasets, "04C datasets, cohorts and seeds")
    require_equal(protocol["seed_streams"], STREAMS, "04C seed streams")
    require_equal(protocol["environment"], ENVIRONMENT, "04C frozen mechanics")
    design = verify_design(datasets)
    require_equal(design, {k: protocol["design_verification"][k] for k in design}, "04C dataset design")
    forecast = _read_forecasts(root, {row["dataset_id"]: row for row in datasets})
    source_index = unique_index(read_csv(root / "seed_index.csv"), lambda r: r["dataset_id"], "04C seeds")
    require_equal(set(source_index), {d["dataset_id"] for d in datasets}, "04C seed index keys")
    dataset_columns, consumptions = [], []
    for dataset in datasets:
        key = dataset["dataset_id"]
        index_row = source_index[key]
        for field, text in index_row.items():
            value = dataset[field]
            require_equal(text, "" if value is None else str(value), f"{key} seed index {field}")
        checkpoints = sorted(int(update) for update in dataset["consumed_prefix_sha256"])
        source, rebuilt = _prepare(dataset, checkpoints)
        for field, actual in rebuilt.items():
            require_equal(actual, dataset[field], f"{key} rebuilt {field}")
        support = np.all(np.asarray(rebuilt["head_support"]) > 0, axis=(0, 1))
        visits = np.asarray(rebuilt["head_hazard_count"])
        rates = np.divide(rebuilt["head_event_count"], visits, out=np.full(HEADS, np.nan), where=support)
        empirical = rebuilt["event_count"] / rebuilt["hazard_count"]
        for variant, cutoff in VARIANTS.items():
            _, pooled, masked = forecast[key, variant]
            np.testing.assert_array_equal(pooled, ideal_q(empirical, cutoff), err_msg=f"{key} pooled {variant}")
            np.testing.assert_array_equal(masked, ideal_q(rates, cutoff), err_msg=f"{key} masked {variant}")
        dataset_columns.append({
            **index_row, "replay_sha256": rebuilt["replay_sha256"],
            "rows": source.dataset.size, "fully_supported_heads": int(support.sum()),
            "consumed_prefix_sha256": json.dumps(rebuilt["consumed_prefix_sha256"], sort_keys=True),
        })
        dataset_arrays, schedule = source.dataset, source.schedule
        for update in checkpoints:
            seen = np.bincount(schedule.minibatch_indices[:update].ravel(), minlength=dataset_arrays.size) > 0
            per_head = schedule.masks[seen].sum(axis=0, dtype=int)
            consumptions.append({
                **{key: dataset[key] for key in IDENTITY}, "updates": update, "dataset_rows": dataset_arrays.size,
                "unique_rows": int(seen.sum()), "unique_hazard_rows": int((seen & dataset_arrays.hazard_mask).sum()),
                "unique_catastrophe_rows": int((seen & dataset_arrays.catastrophe_mask).sum()),
                "unique_rows_per_head": json.dumps(per_head.tolist()),
                "replay_draws": update * BASE_CONFIG.batch_size,
                "batch_prefix_sha256": rebuilt["batch_prefix_sha256"][str(update)],
                "consumed_prefix_sha256": rebuilt["consumed_prefix_sha256"][str(update)],
            })
    return design, dataset_columns, consumptions


def _validate_run_metadata(root: Path, protocol: dict, digest: str) -> tuple[dict, list[dict]]:
    verification = _verify_run(root, protocol, digest)
    datasets = {record["dataset_id"]: record for record in protocol["datasets"]}
    jobs = {job["job_id"]: job for job in protocol["jobs"]}
    run_index = read_csv(root / "run_index.csv")
    for row in run_index:
        key = row["job_id"]
        record = datasets[row["dataset_id"]]
        for field in (*SEED_FIELDS, "event_count", "hazard_count"):
            require_equal(row[field], str(record[field]), f"{key} run index {field}")
        require_equal(json.loads(row["checkpoints"]), jobs[key]["checkpoints"], f"{key} checkpoints")
        require_equal(row["shard"], f"shards/{key}.npz", f"{key} shard path")
        with np.load(root / row["shard"], allow_pickle=False) as archive:
            for field in ("q_samples", "target_q_samples"):
                values = archive[field]
                require_equal(values.dtype, np.dtype("float32"), f"{key} {field} precision")
                require_equal(values.shape, archive["q_samples"].shape, f"{key} {field} shape")
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite {field} at {key}")
    return verification, run_index


def _compare_csv(original: Path, regenerated: Path, keys: tuple[str, ...]) -> int:
    original_rows, rebuilt_rows = read_csv(original), read_csv(regenerated)

    def indexed(rows, label):
        return unique_index(rows, lambda r: tuple(r[key] for key in keys), label)

    saved = indexed(original_rows, original.name)
    rebuilt = indexed(rebuilt_rows, f"regenerated {original.name}")
    require_equal(set(rebuilt), set(saved), f"04C {original.name} keys")
    for key, row in rebuilt.items():
        other = saved[key]
        require_equal(set(row), set(other), f"04C {original.name} columns")
        for field, value in row.items():
            require_equal(value, other[field], f"04C {original.name} {key} {field}")
    return len(rebuilt)


def _policy_lattice(endpoints: list[dict], settings: dict) -> list[dict]:
    """Compare each fitted decision with all 16 policies and the best first move."""
    records = []
    for p, rows in group_rows(endpoints, ("p",)).items():
        game = make_cliff_trap(**{**settings["environment"], "catastrophe_prob": p[0]})
        policy_values = {
            "".join(map(str, actions)): linear_policy_values(game, np.asarray(actions))
            for actions in product((0, 1), repeat=4)
        }
        oracle_value = np.stack(tuple(policy_values.values())).max(axis=0)
        action_values = game.R_mean[0] + game.gamma * (game.P[0] @ oracle_value)
        best = int(action_values[1] > action_values[0])
        for row in rows:
            policy = row["policy"]
            if int(policy[0]) != row["action"]:
                raise ValueError(f"policy and start action disagree: {row['job_id']} at {row['updates']}")
            value = float(policy_values[policy][0])
            regret = max(0.0, float(oracle_value[0] - action_values[row["action"]]))
            loss = max(0.0, float(oracle_value[0] - value))
            np.testing.assert_allclose(
                [row["policy_start_value"], row["one_action_regret"], row["policy_loss"]],
                [value, regret, loss], rtol=0, atol=ORACLE_ATOL,
                err_msg=f"{row['job_id']} at {row['updates']} linear true-game scoring",
            )
            require_equal(row["oracle_wrong"], bool(regret > ORACLE_ATOL), "04C true-game correctness")
        for policy, values in policy_values.items():
            records.append({"p": p[0], "policy_safe0_advance1": policy, "start_value": float(values[0]),
                            "whole_policy_loss": max(0.0, float(oracle_value[0] - values[0])),
                            "oracle_start_action": best, "oracle_Q_safe": float(action_values[0]),
                            "oracle_Q_advance": float(action_values[1])})
    return records


def _summarize_cells(endpoints: list[dict]) -> tuple[list[dict], list[dict]]:
    cells, votes = [], []
    for key, rows in group_rows(endpoints, CELL).items():
        n = len(rows)
        cell = dict(zip(CELL, key, strict=True))
        entry = {
            **cell, "blocks": n, "wrong": sum(row["oracle_wrong"] for row in rows),
            "advance": sum(row["action"] for row in rows),
            "masked_action_disagreement": sum(row["action"] != row["masked_action"] for row in rows
                                              if row["masked_action"] is not None),
            "masked_action_defined": sum(row["masked_action"] is not None for row in rows),
        }
        for field in ("gap", "policy_loss", "one_action_regret", "mean_head_abs_gap_error",
                      "max_empirical_backup_residual", "max_empirical_score_residual", "confidence"):
            values = [row[field] for row in rows if row[field] is not None]
            name = field if field.startswith("mean_") else f"mean_{field}"
            entry[name] = float(np.mean(values)) if values else None
        for suffix in ("unanimous", "ge9"):
            covered = sum(row[f"covered_{suffix}"] for row in rows)
            wrong = sum(row[f"wrong_{suffix}"] for row in rows)
            entry.update({
                f"covered_{suffix}": covered, f"wrong_{suffix}": wrong, f"coverage_{suffix}": covered / n,
                f"wrong_and_covered_{suffix}": wrong / n,
                f"wrong_among_covered_{suffix}": wrong / covered if covered else None,
            })
        cells.append(entry)
        for measure in ("support_votes", "advance_votes"):
            for count in range(HEADS + 1):
                at_level = [row for row in rows if row[measure] == count]
                votes.append({
                    **cell, "measure": measure, "votes_of_10": count, "blocks": n,
                    "count": len(at_level), "advance": sum(row["action"] for row in at_level),
                    "wrong": sum(row["oracle_wrong"] for row in at_level),
                })
    return cells, votes


def _exposure_audit(heads: list[dict], selected: dict, settings: dict) -> tuple[list[dict], list[dict]]:
    mechanics = make_cliff_trap(**{**settings["environment"], "catastrophe_prob": HIGH})
    boundary = StartBoundary.from_game(mechanics)
    lower, upper = boundary.switch_probability(None), boundary.switch_probability(1.)
    records = []
    for h in heads:
        row = selected.get((h["job_id"], int(h["updates"])))
        if row is None:
            continue
        record = {**{key: row[key] for key in (*IDENTITY, "architecture", "variant")},
                  "dataset_event_rate": row["event_count"] / row["N"], **h,
                  "mse_switch": lower, "huber1_switch": upper}
        for prefix, event_key, visits_key in RATES:
            events, visits = int(h[event_key]), int(h[visits_key])
            rate = events / visits if visits else None
            record[f"{prefix}_rate"] = rate
            record[f"{prefix}_between_switches"] = None if rate is None else lower < rate < upper
        records.append(record)
    summaries = []
    for key, rows in group_rows(records, ("architecture", "p", "N")).items():
        datasets = {row["dataset_id"]: row["event_count"] for row in rows}
        summary = {
            **dict(zip(("architecture", "p", "N"), key, strict=True)), "datasets": len(datasets),
            "heads": len(rows), "dataset_events_min": min(datasets.values()),
            "dataset_events_max": max(datasets.values()), "unsupported_heads": sum(
                row["fully_supported"] == "False" for row in rows
            ),
        }
        for prefix, event_key, visits_key in RATES:
            rates = [row[f"{prefix}_rate"] for row in rows if row[f"{prefix}_rate"] is not None]
            counts = [int(row[event_key]) for row in rows]
            denominator = [int(row[visits_key]) for row in rows]
            summary.update({
                f"{prefix}_events_min": min(counts), f"{prefix}_events_max": max(counts),
                f"{prefix}_visits_min": min(denominator), f"{prefix}_visits_max": max(denominator),
                f"{prefix}_zero_events_after_visits": sum(k == 0 and n > 0 for k, n in zip(counts, denominator)),
                f"{prefix}_zero_visits": denominator.count(0),
                f"{prefix}_rate_min": min(rates) if rates else None,
                f"{prefix}_rate_max": max(rates) if rates else None,
                f"{prefix}_below_or_at_mse": sum(rate <= lower for rate in rates),
                f"{prefix}_above_or_at_huber1": sum(rate >= upper for rate in rates),
                f"{prefix}_between_switches": sum(row[f"{prefix}_between_switches"] is True for row in rows),
            })
        summaries.append(summary)
    return records, summaries


def _continuation(endpoints: list[dict], protocol: dict) -> tuple[list[dict], list[dict], list[dict]]:
    extended = [row for row in endpoints if row["variant"] != "mse" and row["base_block"] in LONG_BLOCKS[row["p"]]]
    comparisons, summaries = [], []
    settings = protocol["analysis"]
    rng = np.random.default_rng(settings["bootstrap_seed"])
    draws = {size: rng.integers(0, size, size=(settings["bootstrap_replicates"], size))
             for size in (20, 10, 5)}
    binary = ("oracle_wrong", "wrong_ge9", "wrong_unanimous", "masked_disagreement")
    signals = (*binary, "gap", "policy_loss", "mean_head_abs_gap_error",
               "max_empirical_backup_residual", "max_empirical_score_residual")
    for key, rows in group_rows(extended, ("architecture", "variant", "p", "N")).items():
        cell = dict(zip(("architecture", "variant", "p", "N"), key, strict=True))
        group = []
        for (block,), trajectory in group_rows(rows, ("base_block",)).items():
            checkpoints = unique_index(trajectory, lambda r: r["updates"], "04C continuation endpoint")
            require_equal(set(checkpoints), set(EXTENDED_CHECKPOINTS), f"04C {key} continuation {block}")
            start, end = checkpoints[3000], checkpoints[12000]
            require_equal(start["job_id"], end["job_id"], f"04C {key} continuation pairing")
            start, end = ({
                **row, "masked_disagreement": (row["action"] != row["masked_action"]
                                               if row["masked_action"] is not None else None),
            } for row in (start, end))
            group.append({
                **cell, "base_block": block, "job_id": start["job_id"], "pair_id": start["pair_id"],
                "dataset_id": start["dataset_id"], "first_updates": start["updates"], "last_updates": end["updates"],
                **{f"first_{field}": start[field] for field in (
                    *signals, "action", "advance_votes", "support_votes", "masked_action",
                )},
                **{f"last_{field}": end[field] for field in (
                    *signals, "action", "advance_votes", "support_votes", "masked_action",
                )},
            })
        require_equal(tuple(row["base_block"] for row in group), LONG_BLOCKS[cell["p"]], "04C long block IDs")
        comparisons.extend(group)
        n = len(group)
        for field in signals:
            pairs = [(row[f"first_{field}"], row[f"last_{field}"]) for row in group]
            valid = [(first, last) for first, last in pairs if first is not None and last is not None]
            before, after = (np.asarray([pair[i] for pair in valid]) for i in (0, 1))
            differences = after.astype(float) - before
            common = {
                **cell, "blocks": n, "metric": field, "first_updates": 3000, "last_updates": 12000,
                "defined_pairs": len(valid), "mean_first": float(before.mean()) if valid else None,
                "mean_last": float(after.mean()) if valid else None,
                "median_change": float(np.median(differences)) if valid else None,
            }
            if len(valid) < n:
                stats = {"difference": float(differences.mean()) if valid else None,
                         "paired_bootstrap95_low": None, "paired_bootstrap95_high": None}
            elif field in binary:
                stats = paired_binary_interval(after, before, draws[n])
            else:
                lo, hi = _paired_bootstrap(differences, draws[n])
                stats = {"difference": float(differences.mean()), "paired_bootstrap95_low": lo,
                         "paired_bootstrap95_high": hi}
            summaries.append({**common, **stats})
    return extended, comparisons, summaries


def _fair_counts(n: int):
    """Integer weights for all fair-coin counts before division by 2**n."""
    weight = 1
    yield weight
    for k in range(n):
        weight = weight * (n - k) // (k + 1)
        yield weight


def _joint_head_masks(n: int, k: int, lower: Fraction, upper: Fraction) -> int:
    """Count hazard masks with lower < X/(X+Y) < upper using integers."""
    cumulative = list(accumulate(_fair_counts(n - k), initial=0))
    count = 0
    for x, event_masks in enumerate(_fair_counts(k)):
        # x / (x + y) < upper is y > x (1 - upper) / upper.
        y_min = max(1 if x == 0 else 0, int(x * (1 - upper) // upper) + 1)
        y_limit = min(n - k + 1, -int(-x * (1 - lower) // lower))
        if y_min < y_limit:
            count += event_masks * (cumulative[y_limit] - cumulative[y_min])
    return count


def _exact_switches(environment: dict) -> tuple[Fraction, Fraction]:
    gamma, safe, success, penalty = (
        Fraction(str(environment[field])) for field in ("gamma", "safe_reward", "success_reward", "catastrophe_mean")
    )
    value = safe / (1 - gamma)
    tied = value / gamma**3
    a, b = success + gamma * value - tied, penalty + tied
    return a / (a + b), min(a, 1) / (min(a, 1) + min(b, 1))


def _binomial_decimal(n: int, p: Decimal):
    mass = (1 - p)**n
    odds = p / (1 - p)
    yield mass
    for k in range(n):
        mass *= odds * (n - k) / (k + 1)
        yield mass


def _check_theory(root: Path, settings: dict, evidence: list[dict]) -> list[dict]:
    """Replicate the joint event using integer mask counts and decimal K masses."""
    lower, upper = _exact_switches(settings["environment"])
    archived = unique_index(read_csv(root / "theory_probabilities.csv"),
                            lambda r: (float(r["generating_p"]), int(r["hazard_visits"])), "04C theory")
    require_equal(set(archived), {(p, n) for p in BASE_BLOCKS for n in SIZES}, "04C theory cells")
    observed = group_rows(evidence, ("p", "N"))
    result = []
    with localcontext() as context:
        context.prec = 60
        floor = Decimal("1e-50")
        for n in SIZES:
            support = (1 - Decimal(2) ** -(n // 4)) ** 7
            exponent = HEADS
            denominator = Decimal(2**n)
            conditional: dict[int, Decimal] = {}
            for p in (LOW, HIGH):
                mask_probability = Decimal(0)
                skipped = Decimal(0)
                for k, mass in enumerate(_binomial_decimal(n, Decimal(str(p)))):
                    if mass < floor:
                        skipped += mass
                        continue
                    if k not in conditional:
                        hazard_supported = Decimal(_joint_head_masks(n, k, lower, upper)) / denominator
                        conditional[k] = (support * hazard_supported) ** exponent
                    mask_probability += mass * conditional[k]
                prior = archived[p, n]
                reported = Decimal(prior["joint_mse_safe_huber_1_advance"])
                rows = observed.get((p, n), ())
                result.append({
                    "p": p, "N": n, "mse_switch": float(lower), "huber1_switch": float(upper),
                    "joint_ideal_probability": float(mask_probability),
                    "archived_joint_ideal_probability": float(reported),
                    "recomputed_minus_archived": float(mask_probability - reported),
                    "recomputed_K_omitted_mass_upper_bound": float((n + 1) * floor),
                    "recomputed_K_omitted_mass": float(skipped),
                    "archived_omitted_mass_upper_bound": float(prior["omitted_mass_upper_bound"]),
                    "recomputed_decimal_significant_digits": context.prec,
                    "observed_dqn_datasets": len(rows) if rows else None,
                    "observed_dqn_joint_ideal": sum(row["all_ten_strict_joint_ideal"] for row in rows) if rows else None,
                    "observed_dqn_joint_ideal_and_wrong_unanimous": sum(
                        row["all_ten_strict_joint_ideal"] and row["fitted_huber1_wrong_unanimous"] for row in rows
                    ) if rows else None,
                })
    return result


def _read_bools(rows: list[dict], columns: tuple[str, ...]) -> list[dict]:
    decoded = []
    for row in rows:
        converted = {field: {"True": True, "False": False}[row[field]] for field in columns}
        decoded.append({**row, **converted})
    return decoded


def _hazard_extra(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    extra = _read_bools(rows, ("advance_to_safe", "safe_to_advance", "same_action", "equal_realized_datasets"))
    for row in extra:
        low, high = int(row["low_fitted_action"]), int(row["high_fitted_action"])
        row.update(both_correct=low == 1 and high == 0, both_safe=low == high == 0,
                   both_advance=low == high == 1, high_gap_below_low=float(row["fitted_gap_change"]) < 0)
    fields = ("architecture", "variant", "N", "updates")
    grouped = group_rows(extra, fields)
    summary = [{**dict(zip(fields, key, strict=True)), "blocks": len(group),
                **{field: sum(row[field] for row in group) for field in
                   ("both_correct", "both_safe", "both_advance", "high_gap_below_low")}}
               for key, group in grouped.items()]
    return extra, summary


def run_c(root: Path, output: Path, development_roots: dict | None = None) -> dict:
    """Rebuild the archived 04C endpoints and produce Figure 1/2 source tables."""
    root = root.resolve()
    protocol = read_json(root / "protocol.json")
    digest = sha256(root / "protocol.json")
    require_equal((root / "protocol.sha256").read_text().split()[0], digest, "04C protocol digest")
    for name, expected in protocol["configuration_sha256"].items():
        require_equal(sha256(root / name), expected, f"04C config {name}")
    revision = _confirm_revision(root, protocol, digest, development_roots or {})
    design, datasets, consumption = _validate_inputs(root, protocol)
    run_checks, runs = _validate_run_metadata(root, protocol, digest)
    settings = read_json(root / "resolved_config.json")
    require_equal(settings["agent"]["batch_size"], BASE_CONFIG.batch_size, "04C batch size")

    # Reuse the original archive reader without writing into the archived study.
    with TemporaryDirectory(prefix="orchid-04d-rescore-") as name:
        regenerated = Path(name)
        filenames = ("protocol.json", "resolved_config.json", "forecasts.npz", "shards")
        for filepath in filenames:
            (regenerated / filepath).symlink_to(root / filepath)
        endpoints, metrics = analyze_metrics(regenerated)
        contrasts = analyze_contrasts(endpoints, protocol, regenerated / "analysis")
        archive_tables = root / "analysis"
        rebuilt_tables = regenerated / "analysis"
        table_counts = {
            filename: _compare_csv(archive_tables / filename, rebuilt_tables / filename, keys)
            for filename, keys in (
                ("endpoints.csv", ("job_id", "updates")),
                ("per_head_start.csv", ("job_id", "updates", "head")),
                ("primary_blocks.csv", ("base_block",)),
                ("primary_summary.csv", ("N", "updates")),
                ("budget_cells.csv", ("view", *CELL)),
                ("budget_contrasts.csv", ("view", "architecture", "variant", "p", "left_N", "left_updates",
                                          "right_N", "right_updates")),
                ("hazard_pairs.csv", ("pair_id", "architecture", "variant", "updates")),
                ("hazard_sensitivity.csv", ("architecture", "variant", "N", "updates")),
                ("evidence_endpoints.csv", ("fitted_huber1_job_id", "updates")),
                ("ideal_cells.csv", ("method", "variant", "p", "N")),
            )
        }
        for source, destination in (
            ("primary_blocks.csv", "c_primary_blocks.csv"), ("primary_summary.csv", "c_primary_summary.csv"),
            ("budget_contrasts.csv", "c_budget_contrasts.csv"), ("hazard_sensitivity.csv", "c_hazard_sensitivity.csv"),
            ("ideal_cells.csv", "c_ideal_and_baseline_cells.csv"),
        ):
            shutil.copyfile(rebuilt_tables / source, output / destination)
        head_rows = read_csv(rebuilt_tables / "per_head_start.csv")
        exposure_endpoints = {(row["job_id"], row["updates"]): row for row in endpoints
                              if row["updates"] == 3000 and row["variant"] == "huber1"}
        exposure, exposure_ranges = _exposure_audit(head_rows, exposure_endpoints, settings)
        evidence = _read_bools(
            read_csv(rebuilt_tables / "evidence_endpoints.csv"),
            ("all_ten_strict_joint_ideal", "fitted_huber1_wrong_unanimous"),
        )
        # Theory uses one independent high-risk dataset per block and size.
        evidence = [{**row, "p": float(row["p"]), "N": int(row["N"])} for row in evidence
                    if row["architecture"] == "dqn" and row["updates"] == "3000"]
        growth = [row for row in read_csv(rebuilt_tables / "budget_contrast_blocks.csv")
                  if row["key_growth_contrast"] == "True"]
        hazard_pairs, hazard_counts = _hazard_extra(read_csv(rebuilt_tables / "hazard_pairs.csv"))

    require_equal((len(datasets), len(runs), len(endpoints), len(head_rows)), (90, 540, 1980, 19_800),
                  "04C archive cardinality")
    policies = _policy_lattice(endpoints, settings)
    cells, votes = _summarize_cells(endpoints)
    trajectories, changed, continued = _continuation(endpoints, protocol)
    trajectory_cells, _ = _summarize_cells(trajectories)
    theory = _check_theory(root, settings, evidence)
    joint = [{
        "p": row["p"], "N": row["N"], "blocks": row["observed_dqn_datasets"],
        "analytical_probability": row["joint_ideal_probability"],
        "joint_ideal": row["observed_dqn_joint_ideal"],
        "joint_ideal_rate": row["observed_dqn_joint_ideal"] / row["observed_dqn_datasets"],
        "joint_and_fitted_wrong_unanimous": row["observed_dqn_joint_ideal_and_wrong_unanimous"],
        "joint_and_fitted_wrong_unanimous_rate": (
            row["observed_dqn_joint_ideal_and_wrong_unanimous"] / row["observed_dqn_datasets"]
        ),
    } for row in theory if row["observed_dqn_datasets"] is not None]
    equal_draws = [row for row in contrasts["budget_cells"] if row["view"] == "equal_expected_draws"]
    primary = [row for row in endpoints if (row["architecture"], row["p"], row["N"], row["updates"])
               == ("dqn", HIGH, 3200, 3000)]
    for filename, rows in (
        ("c_cells", cells), ("c_vote_counts", votes), ("c_primary_endpoints", primary),
        ("c_growth_blocks", growth), ("c_continuation_endpoints", trajectories),
        ("c_continuation_cells", trajectory_cells), ("c_continuation_pairs", changed),
        ("c_continuation_summary", continued), ("c_exposure_heads", exposure),
        ("c_exposure_ranges", exposure_ranges), ("c_evidence_blocks", evidence), ("c_theory", theory),
        ("c_joint_evidence", joint),
        ("c_equal_draws", equal_draws), ("c_hazard_pairs", hazard_pairs), ("c_hazard_counts", hazard_counts),
        ("c_run_index", runs), ("c_dataset_index", datasets), ("c_policy_lattice", policies),
        ("c_consumption_coverage", consumption),
    ):
        write_rows(output / f"{filename}.csv", rows)

    input_files = (
        "AMENDMENTS.json", "PROTOCOL.md", "protocol.json", "protocol.sha256", "README.md", "resolved_config.json",
        "completion.json", "forecasts.npz", "run_index.csv", "seed_index.csv", "theory_probabilities.csv",
        "verification.json", *(f"analysis/{filename}" for filename in table_counts),
    )
    verification = {
        "provenance": revision, "input_sha256": {name: sha256(root / name) for name in input_files},
        "design": design, "shards": run_checks, "metrics": metrics["verification"],
        "matched_archive_csv_rows": table_counts, "policy_lattice_solves": len(policies),
        "unique_physical_dataset_prefixes": len(consumption),
        "npz_allow_pickle": False, "summaries_used_without_underlying_04C_rows": [],
        "missing_fitted_endpoints": 0, "duplicate_fitted_endpoints": 0, "excluded_fitted_endpoints": 0,
        "actual_consumption": "Validation used regenerated transitions, masks, ordered minibatch prefixes and "
                              "archived consumed-prefix digests. Head exposures were rebuilt from row multiplicities.",
        "optimizer_continuity": "Verified one-run markers and ordered consumed-prefix digests for extended fits. "
                                "Optimizer states are absent from the archive.",
    }
    (output / "c_verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    return {
        "verification": verification, "primary": contrasts["primary"], "growth": contrasts["key_growth"],
        "continuation_focus": [row for row in continued if (row["p"], row["N"]) == (HIGH, 3200)],
        "theory": theory,
        "exposure_focus": next(row for row in exposure_ranges if (row["architecture"], row["p"], row["N"])
                               == ("dqn", HIGH, 3200)),
    }
