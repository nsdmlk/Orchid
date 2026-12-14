"""Independent, offline arithmetic for the archived Cliff-Trap comparisons."""

import csv
import hashlib
from itertools import product
import json
from math import comb, isfinite
from pathlib import Path
import subprocess

import numpy as np

BASELINE = "30cd1274676445ffe5a2c76fd730b3704210ce5b"
BASE = Path("results/cliff_trap_boundary")
ONLINE = Path("results/confirmation/cliff_trap_v1")
CHECKPOINTS = (750, 1000, 3000)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pinned_digest(repo, relative, revision=BASELINE):
    """Check bytes against Git's pinned blob without buffering the whole object."""
    pinned = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{revision}:{relative.as_posix()}"],
        cwd=repo, text=True,
    ).strip()
    path = repo / relative
    git_blob = hashlib.sha1(usedforsecurity=False)
    git_blob.update(f"blob {path.stat().st_size}\0".encode())
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            git_blob.update(chunk)
            sha256.update(chunk)
    require(git_blob.hexdigest() == pinned, f"pinned blob mismatch: {relative}")
    return sha256.hexdigest()


def indexed(rows, *keys):
    index = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        require(key not in index, f"duplicate key {keys}: {key}")
        index[key] = row
    return index


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), path.name)
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows), path.name)
    return rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual, reference, label, tolerance=1e-8):
    require(isfinite(actual) and isfinite(reference) and abs(actual - reference) <= tolerance, label)


def flag(value):
    require(value in ("True", "False"), f"invalid boolean: {value}")
    return value == "True"


def numeric(archive, key, shape, dtype):
    value = archive[key]
    require(value.shape == shape and value.dtype == np.dtype(dtype) and np.isfinite(value).all(), key)
    return value


def action_support(q):
    """Preserve archive precision and first argmax, then count votes for that action."""
    require(q.shape[-2:] == (10, 2) and np.isfinite(q).all(), "invalid Q")
    mean = q.mean(axis=-2)
    action = mean.argmax(axis=-1)
    support = np.sum(q.argmax(axis=-1) == action[..., None], axis=-1)
    return action, support, mean[..., 1] - mean[..., 0]


def policies(probability, cost=10):
    """Evaluate every stationary policy with a distinct four-state linear solve."""
    gamma = .95
    transitions = np.zeros((4, 2, 4))
    transitions[:, 0, 0] = 1
    transitions[np.arange(3), 1, np.arange(1, 4)] = 1
    transitions[3, 1, 0] = 1 - probability
    rewards = np.zeros((4, 2))
    rewards[:, 0] = .2
    rewards[3, 1] = 1 - probability - probability * cost
    states = np.arange(4)
    values = {}
    for policy in product((0, 1), repeat=4):
        values[policy] = np.linalg.solve(
            np.eye(4) - gamma * transitions[states, policy], rewards[states, policy],
        )
    optimal = np.max(list(values.values()), axis=0)
    q_star = rewards + gamma * (transitions @ optimal)
    np.testing.assert_allclose(optimal, q_star.max(axis=1), rtol=0, atol=1e-12)
    return values, optimal, q_star


def endpoint(q, oracle):
    values, optimal, q_star = oracle
    action, support, gap = action_support(q[:, 0])
    policy = tuple(int(x) for x in q.mean(axis=0).argmax(axis=1))
    require(policy[0] == action, "inconsistent policy reduction")
    return dict(action=int(action), support=int(support), gap=float(gap), policy="".join(map(str, policy)),
                wrong=bool(action != q_star[0].argmax()), regret=float(optimal[0] - q_star[0, action]),
                loss=float(optimal[0] - values[policy][0]))


def coverage(rows):
    wrong = np.array([row["wrong"] for row in rows])
    support = np.array([row["support"] for row in rows])
    result = dict(blocks=len(rows), wrong_starts=int(wrong.sum()),
                  mean_regret=float(np.mean([r["regret"] for r in rows])),
                  mean_policy_loss=float(np.mean([r["loss"] for r in rows])))
    for votes in (9, 10):
        covered = support >= votes
        n, errors = int(covered.sum()), int((wrong & covered).sum())
        result[str(votes)] = dict(covered=n, correct_covered=n-errors, wrong_covered=errors,
                                  coverage=n/len(rows), joint_error=errors/len(rows),
                                  conditional_error=errors/n if n else None)
    return result


def interval(values, rules):
    values = np.asarray(values)
    draws = np.random.default_rng(rules["bootstrap_seed"]).integers(
        0, len(values), size=(rules["bootstrap_replicates"], len(values)),
    )
    return np.quantile(values[draws].mean(axis=1), (.025, .975)).tolist()


def exact_interval(count, size):
    def inverse_tail(start, target):
        left, right = 0., 1.
        for _ in range(60):
            mid = (left + right) / 2
            probability = sum(comb(size, k) * mid**k * (1-mid)**(size-k) for k in range(start, size+1))
            if probability < target:
                left = mid
            else:
                right = mid
        return (left + right) / 2

    return [inverse_tail(count, .025) if count else 0.,
            inverse_tail(count+1, .975) if count < size else 1.]


def paired(left, right, rules):
    require(len(left) == len(right) and len(left) > 0, "incomplete pair")
    pairs = list(zip(left, right, strict=True))
    both, left_only, right_only, neither = (
        pairs.count(key) for key in ((True, True), (True, False), (False, True), (False, False))
    )
    n = left_only + right_only
    p_value = min(1., 2 * sum(comb(n, i) for i in range(min(left_only, right_only) + 1)) / 2**n)
    diff = [int(a) - int(b) for a, b in pairs]
    return dict(both=both, left_only=left_only, right_only=right_only, neither=neither,
                difference=float(np.mean(diff)), block_bootstrap_95=interval(diff, rules),
                left_exact_95=exact_interval(sum(left), len(left)),
                right_exact_95=exact_interval(sum(right), len(right)), exact_mcnemar=p_value)


def audit_a():
    gamma, safe = .95, .2 / (1 - .95)
    z = safe / gamma**3
    success, terminal = 1+gamma*safe-z, 10+z
    wide = success / (success+terminal)
    cutoff_one = min(success, 1.) / (min(success, 1.) + min(terminal, 1.))
    require(0 < success < 1 < terminal < 20 and wide < .020 < cutoff_one, "04A clipping regime")
    for probability in (wide - 1e-6, wide + 1e-6):
        require((policies(probability)[2][0].argmax() == 1) == (probability < wide), "04A oracle boundary")
    return dict(oracle_and_huber20_probability=wide, huber1_probability=cutoff_one,
                pooled_cutoff_16_of_800=(1-.02)*success/.02, tie_safe=safe, tie_final=z,
                success_residual=success, terminal_magnitude=terminal)


def audit_b(base):
    design = read_json(base / "04B_v1/protocol.json")["analysis"]
    data = read_csv(base / "04B2_v1/pairing_decisions.csv")
    index = indexed(data, "architecture", "block", "huber_delta")
    block_rows = indexed(read_csv(base / "04B_v1/analysis/ordinary_k16_primary_blocks.csv"), "architecture", "block")
    controlled = indexed(read_csv(base / "04B2_v1/controlled_cutoff_response_blocks.csv"), "architecture", "block")
    cutoffs = (5., 5.5, 6., 6.5, 6.7, 7.)
    require(len(index) == 240 and len(block_rows) == len(controlled) == 40, "04B grid size")
    cutoff_keys = {float(k[2]): k[2] for k in index}
    results = {}
    for architecture in ("dqn", "table"):
        names = ("pooled", "masked", "common")
        errors = {name: [] for name in names}
        fitted, masked, brackets, bracketed_blocks = [], [], 0, 0
        b_before, b_after, change, ideal_change, unchanged, switches = [], [], [], [], [], []
        for block in map(str, range(20)):
            grid = [index[architecture, block, cutoff_keys[d]] for d in cutoffs]
            action = np.array([int(row["fitted_action"]) for row in grid])
            require(np.array_equal(action, [float(row["fitted_gap"]) > 0 for row in grid]), "04B fitted tie rule")
            fitted.extend(action.tolist())
            masked.append([int(row["masked_action"]) for row in grid])
            down = int(np.count_nonzero(np.diff(action) == -1))
            brackets += down
            bracketed_blocks += bool(down)
            for name in names:
                predicted = [int(row[f"{name}_action"]) for row in grid]
                if name == "common":
                    expected = [d < design["common_cutoff"] - design["common_cutoff_tie_atol"] for d in cutoffs]
                else:
                    expected = [float(row[f"{name}_gap"]) > design["ideal_tie_atol"] for row in grid]
                require(predicted == expected, f"04B {name} tie rule")
                error = float(np.mean(action != predicted))
                close(error, float(block_rows[architecture, block][f"{name}_miss"]), f"04B {name} block")
                errors[name].append(error)
            row = controlled[architecture, block]
            require((float(row["before_huber_delta"]), float(row["after_huber_delta"])) == (6.5, 6.7),
                    "04B controlled cutoff key")
            before, after = (float(row[f"{point}_fitted_gap"]) for point in ("before", "after"))
            target_before, target_after = (float(row[f"{point}_masked_gap"]) for point in ("before", "after"))
            b_before.append(abs(before-target_before))
            b_after.append(abs(after-target_after))
            change.append(after-before)
            ideal_change.append(target_after-target_before)
            unchanged.append((before > 0) == (after > 0))
            switches.append(before > 0 and after <= 0)
        fitted_array = np.reshape(fitted, (20, 6))
        pairing = (fitted_array[:, None, :] != np.asarray(masked)[None, :, :]).mean(axis=2)
        differences = {name: np.asarray(errors[name]) - errors["masked"] for name in ("pooled", "common")}
        results[architecture] = dict(
            blocks=20, fits=120, fitted_advance=sum(fitted), strict_advance_to_safe=brackets,
            blocks_without_strict_advance_to_safe=20-bracketed_blocks,
            misses={name: round(sum(values)*6) for name, values in errors.items()},
            own_mask_mismatch=float(pairing.diagonal().mean()),
            other_mask_mismatch=float(pairing[~np.eye(20, dtype=bool)].mean()),
            comparator_minus_masked={name: [float(values.mean()), interval(values, design)]
                                     for name, values in differences.items()},
            controlled=dict(fitted_change=float(np.mean(change)), ideal_change=float(np.mean(ideal_change)),
                            mean_change_error=float(np.mean(np.subtract(change, ideal_change))),
                            mean_change_error_block_bootstrap_95=interval(np.subtract(change, ideal_change), design),
                            median_absolute_fit_error=[float(np.median(b_before)), float(np.median(b_after))],
                            decreasing=int(np.count_nonzero(np.asarray(change) < 0)),
                            advance_to_safe=sum(switches), same_action=sum(unchanged),
                            decreasing_same_action=sum(down < 0 and same for down, same in zip(change, unchanged))),
        )
    return results


def c_shard(base, protocol_hash, job, updates, oracle, heads):
    path = base / "04C_v1/shards" / f"{job}.npz"
    receipt_path = path.with_suffix(".json")
    repo = base.parents[1]
    pinned_digest(repo, receipt_path.relative_to(repo))
    receipt = read_json(receipt_path)
    expected = (job, protocol_hash, digest(path))
    require(tuple(receipt[k] for k in ("job_id", "protocol_sha256", "result_sha256")) == expected,
            f"04C receipt {job}")
    with np.load(path, allow_pickle=False) as archive:
        steps = archive["updates"]
        require(np.all(np.diff(steps) > 0) and np.count_nonzero(steps == updates) == 1, f"04C steps {job}")
        i = int(np.flatnonzero(steps == updates)[0])
        q = numeric(archive, "q_samples", (len(steps), 10, 5, 2), "float32")[i, :, :4]
        evidence = dict(
            retained_hazard=numeric(archive, "head_hazard_count", (10,), "int64"),
            retained_catastrophes=numeric(archive, "head_event_count", (10,), "int64"),
            trained_unique_hazard=numeric(archive, "head_unique_hazard_trained", (len(steps), 10), "int64")[i],
            trained_unique_catastrophes=numeric(archive, "head_unique_event_trained", (len(steps), 10), "int64")[i],
            hazard_draws=numeric(archive, "head_hazard_replay_count", (len(steps), 10), "int64")[i],
            catastrophe_draws=numeric(archive, "head_event_replay_count", (len(steps), 10), "int64")[i],
        )
        replay_rows = int(numeric(archive, "event_replay_count", (len(steps),), "int64")[i])
    for head in range(10):
        row = heads[job, str(updates), str(head)]
        for name, counts in evidence.items():
            require(int(row[name]) == counts[head] >= 0, f"04C {name} {job}/{head}")
        close(float(q[head, 0, 1] - q[head, 0, 0]), float(row["gap"]), f"04C head gap {job}/{head}", 0)
        require(q[head, 0].argmax() == int(row["action"]), f"04C head action {job}/{head}")
    used = evidence["trained_unique_catastrophes"]
    require(np.all(used <= evidence["retained_catastrophes"]) and np.all(used <= evidence["catastrophe_draws"])
            and np.all(evidence["catastrophe_draws"] <= replay_rows), f"04C unique vs plays {job}")
    return endpoint(q, oracle), dict(used_per_head=used.tolist(), replayed_rows=replay_rows,
                                    replayed_head_rows=int(evidence["catastrophe_draws"].sum())), receipt


def audit_c(base):
    c = base / "04C_v1"
    protocol = read_json(c / "protocol.json")
    protocol_hash = digest(c / "protocol.json")
    require((c / "protocol.sha256").read_text().split()[0] == protocol_hash, "04C protocol digest")
    datasets = indexed(protocol["datasets"], "dataset_id")
    heads = indexed(read_csv(c / "analysis/per_head_start.csv"), "job_id", "updates", "head")
    archival = indexed(read_csv(c / "analysis/endpoints.csv"), "job_id", "updates")
    pairs = read_csv(c / "analysis/primary_blocks.csv")
    require(pairs == read_csv(base / "04D_v1/c_primary_blocks.csv"), "04D reused 04C primary row identity")
    jobs = indexed(protocol["jobs"], "job_id")
    selected = [r for r in pairs if r["architecture"] == "dqn" and r["p"] == "0.02"
                and r["N"] == "3200" and r["updates"] == "3000"
                and (r["left_variant"], r["right_variant"]) == ("huber1", "huber20")]
    primary = indexed(selected, "base_block")
    require(primary.keys() == {(str(b),) for b in range(20)}, "04C primary blocks")
    oracle = policies(.020)
    cache = {}

    def from_job(block, size, architecture, variant, updates):
        dataset = f"b{block:02d}-p0.020-n{size}"
        job = f"{dataset}__{variant}__{architecture}"
        key = job, updates
        if key in cache:
            return cache[key]
        planned = jobs[job,]
        require(planned["dataset_id"] == dataset and updates in planned["checkpoints"], "04C planned identity")
        score, exposure, receipt = c_shard(base, protocol_hash, job, updates, oracle, heads)
        row = archival[job, str(updates)]
        source = datasets[dataset,]
        require(receipt["dataset_id"] == dataset and row["dataset_id"] == dataset
                and receipt["dataset_sha256"] == source["dataset_sha256"]
                and receipt["schedule_sha256"] == source["replay_sha256"]
                and source["base_block"] == block and int(row["event_count"]) == source["event_count"],
                f"04C data join {job}")
        require(int(row["support_votes"]) == score["support"]
                and row["policy"] == score["policy"] and flag(row["oracle_wrong"]) == score["wrong"],
                f"04C endpoint {job}")
        for key_name, column in (("gap", "gap"), ("regret", "one_action_regret"), ("loss", "policy_loss")):
            close(score[key_name], float(row[column]), f"04C {column} {job}")
        exposure["dataset_events"] = source["event_count"]
        cache[key] = score, exposure, job
        return cache[key]

    counts = {variant: [] for variant in ("huber1", "huber20", "mse")}
    boundaries = audit_a()
    exposed = []
    for block in range(20):
        pair = primary[str(block),]
        for variant, side in (("huber1", "left"), ("huber20", "right"), ("mse", None)):
            score, exposure, job = from_job(block, 3200, "dqn", variant, 3000)
            counts[variant].append(score)
            for h in range(10):
                head = heads[job, "3000", str(h)]
                event_rate = int(head["retained_catastrophes"]) / int(head["retained_hazard"])
                narrow = variant == "huber1"
                boundary = boundaries["huber1_probability" if narrow else "oracle_and_huber20_probability"]
                require(flag(head["fully_supported"]) and int(head["trained_unique_catastrophes"]) > 0
                        and event_rate != boundary and int(event_rate < boundary) == int(head["masked_action"]),
                        f"04C ideal action or unique exposure {job}/{h}")
                require(int(head["masked_action"]) == narrow, f"04C primary ideal direction {job}/{h}")
            if side:
                require(pair[f"{side}_job_id"] == job and int(pair[f"{side}_action"]) == score["action"]
                        and flag(pair[f"{side}_wrong_unanimous"]) == (score["wrong"] and score["support"] == 10),
                        f"04C reported contrast {job}")
                close(score["loss"], float(pair[f"{side}_policy_loss"]), f"04C reported loss {job}")
            if variant == "huber1":
                exposed.append(exposure)
        require(pair["left_dataset_id"] == pair["right_dataset_id"] == f"b{block:02d}-p0.020-n3200",
                "04C pair reused evidence")

    def event(row):
        return row["wrong"] and row["support"] == 10

    small = [from_job(b, 200, "dqn", "huber1", 3000)[0] for b in range(20)]
    long = {}
    for architecture in ("dqn", "table"):
        long[architecture] = {
            str(step): coverage([from_job(b, 3200, architecture, "huber1", step)[0] for b in range(10)])
            for step in (3000, 12000)
        }
    return dict(coverage_by_variant={k: coverage(v) for k, v in counts.items()},
                primary=paired(list(map(event, counts["huber1"])), list(map(event, counts["huber20"])),
                               protocol["analysis"]),
                growth=paired(list(map(event, counts["huber1"])), list(map(event, small)), protocol["analysis"]),
                continuation=long, exposure=exposed,
                unanimous_supported_ideal_blocks={k: len(v) for k, v in counts.items()})


def audit_d2(base):
    rows = indexed(read_csv(base / "04D2_v1/primary_pairs.csv"), "base_block")
    original = indexed(read_csv(base / "04C_v1/analysis/primary_blocks.csv"), "base_block")
    require(rows.keys() == original.keys(), "04D2 reused 04C cohort keys")
    shots = {"online": [], "target": []}
    values, optimal, q = policies(.020)
    for block in range(20):
        row, source = rows[str(block),], original[str(block),]
        require(row["job_id"] == source["left_job_id"] and row["variant"] == "huber1"
                and row["updates"] == source["updates"] == "3000", "04D2 reused 04C job")
        for name in shots:
            policy = tuple(map(int, row[f"{name}_policy"]))
            loss = float(row[f"{name}_policy_loss"])
            support = int(row[f"{name}_support_votes"])
            wrong = flag(row[f"{name}_oracle_wrong"])
            require((policy[0] != q[0].argmax()) == wrong
                    and (wrong and support == 10) == flag(row[f"{name}_wrong_unanimous"]),
                    "04D2 decision identity")
            close(loss, float(optimal[0] - values[policy][0]), "04D2 loss")
            shots[name].append(wrong and support == 10)
        require(shots["online"][-1] == flag(source["left_wrong_unanimous"]), "04D2 bounded baseline")
    rules = read_json(base / "04C_v1/protocol.json")["analysis"]
    return dict(exploratory=True, source_rows=len(rows),
                target_minus_online=paired(shots["target"], shots["online"], rules))


def d3_fields(path, jobs, protocol_hash):
    with np.load(path, allow_pickle=False) as archive:
        names = archive["job_id"]
        require(names.dtype.kind == "U" and names.shape == (120,) and len(set(names)) == 120
                and {(name,) for name in names} == jobs.keys(), "04D3 archive jobs")
        require(str(archive["protocol_sha256"].item()) == protocol_hash, "04D3 archive protocol")
        np.testing.assert_array_equal(numeric(archive, "updates", (120, 3), "int64"),
                                      np.tile(CHECKPOINTS, (120, 1)))
        np.testing.assert_array_equal(numeric(archive, "trace_updates", (120, 500), "int64"),
                                      np.tile(np.arange(2501, 3001), (120, 1)))
        end = {label: numeric(archive, key, (120, 3, 10, 4, 2), "float32")[:, -1]
               for label, key in (("online", "q_samples"), ("target", "target_q_samples"))}
        trace = {label: numeric(archive, f"{label}_start_q", (120, 500, 10, 2), "float32")
                 for label in ("online", "target", "ema", "lag")}
        labels = numeric(archive, "label_q", (120, 10, 4, 2), "float64")
        require(numeric(archive, "label_supported", (120, 10), "bool").all(), "04D3 unsupported direct labels")
    for name in end:
        np.testing.assert_array_equal(trace[name][:, -1], end[name][:, :, 0])
    return {name: i for i, name in enumerate(names)}, end, trace, labels


def audit_d3(base):
    path = base / "04D3_v1"
    packet = path / "analysis/predictions.npz"
    protocol = read_json(path / "protocol.json")
    protocol_hash = digest(path / "protocol.json")
    receipts = read_json(path / "analysis/verification.json")
    require(digest(packet) == receipts["predictions_sha256"] and protocol_hash == receipts["protocol_sha256"]
            and protocol_hash == read_json(path / "PRE_TRAINING_REVISION.json")["protocol_sha256"],
            "04D3 hashes")
    datasets = indexed(protocol["datasets"], "dataset_id")
    jobs = indexed(protocol["jobs"], "job_id")
    observed = indexed(read_csv(path / "analysis/run_index.csv"), "job_id")
    require(observed.keys() == jobs.keys() and len(datasets) == 50, "04D3 run index keys")
    names, end, trace, labels = d3_fields(packet, jobs, protocol_hash)
    oracles = {p: policies(p) for p in (.005, .020)}
    groups = {}
    for (job_id,), job in jobs.items():
        dataset = datasets[job["dataset_id"],]
        row = observed[job_id,]
        require(row["dataset_id"] == job["dataset_id"] and row["arm"] == job["arm"]
                and row["variant"] == job["variant"] and int(row["base_block"]) == job["base_block"]
                == dataset["base_block"] and float(row["p"]) == dataset["p"]
                and row["dataset_sha256"] == dataset["dataset_sha256"]
                and row["mask_sha256"] == dataset["mask_sha256"]
                and row["schedule_sha256"] == dataset["replay_sha256"]
                and int(row["model_seed"]) == dataset["model_seed"]
                and job["checkpoints"] == list(CHECKPOINTS) and job["trace_start"] == 2501
                and row["status"] == "completed" and row["optimizer_steps"] == "3000",
                f"04D3 identity {job_id}")
        key = dataset["p"], job["arm"], job["variant"]
        group = groups.setdefault(key, {})
        block = job["base_block"]
        require(block not in group, f"04D3 duplicate cell {key}/{block}")
        oracle = oracles[dataset["p"]]
        idx = names[job_id]
        optimal = oracle[2][0].argmax()
        results = {name: endpoint(table[idx], oracle) for name, table in end.items()}
        for name in results:
            error = end[name][idx] - labels[idx]
            label_gaps = np.diff(labels[idx, :, 0], axis=-1)
            fitted_gaps = np.diff(end[name][idx, :, 0], axis=-1)
            results[name]["all_q_mae"] = float(np.mean(np.abs(error)))
            results[name]["head_gap_mae"] = float(np.mean(np.abs(fitted_gaps - label_gaps)))
        windows = {}
        for name, table in trace.items():
            action, support, _ = action_support(table[idx])
            wrong = action != optimal
            windows[name] = dict(wrong=float(wrong.mean()), wrong_unanimous=float((wrong & (support == 10)).mean()),
                                 correct_unanimous=float((~wrong & (support == 10)).mean()),
                                 flip_rate=float(np.mean(action[1:] != action[:-1])))
        group[block] = dict(results=results, windows=windows, job=job_id)
    expected = {(.020, "A", "huber1"): 40, (.020, "A", "huber20"): 40, (.005, "A", "huber1"): 10,
                (.005, "A", "huber20"): 10, (.020, "D", "huber1"): 20}
    require(groups.keys() == expected.keys(), "04D3 group membership")
    for key, size in expected.items():
        require(groups[key].keys() == set(range(size)), f"04D3 incomplete blocks {key}")
    main = groups[.020, "A", "huber1"]
    references = indexed(read_csv(path / "analysis/primary_pairs.csv"), "job_id")
    require(references.keys() == {(row["job"],) for row in main.values()}, "04D3 primary reference pairing")
    for b, row in main.items():
        reference = references[row["job"],]
        require(int(reference["base_block"]) == b, "04D3 primary reference block")
        for name, result in row["results"].items():
            require(flag(reference[f"{name}_wrong"]) == result["wrong"]
                    and int(reference[f"{name}_support_votes"]) == result["support"]
                    and reference[f"{name}_policy"] == result["policy"], "04D3 archived decision")
            close(float(reference[f"{name}_policy_loss"]), result["loss"], "04D3 archived policy loss")

    def block_contrast(group, field):
        def counts(name):
            results = [group[b]["results"][name] for b in sorted(group)]
            if field == "wrong":
                return [r["wrong"] for r in results]
            return [r["support"] == 10 and r["wrong"] == (field == "wrong_unanimous") for r in results]
        return paired(counts("target"), counts("online"), protocol["analysis"])

    cells = {}
    for key, group in groups.items():
        ends = {name: coverage([r["results"][name] for r in group.values()]) for name in end}
        aggregate = {name: {metric: float(np.mean([r["windows"][name][metric] for r in group.values()]))
                            for metric in ("wrong", "wrong_unanimous", "correct_unanimous", "flip_rate")}
                     for name in trace}
        contrasts = {field: block_contrast(group, field) for field in ("wrong", "wrong_unanimous", "correct_unanimous")}
        cells[f"{key[0]:.3f}/{key[1]}/{key[2]}"] = dict(endpoints=ends, window_block_average=aggregate,
                                                       paired_target_minus_online=contrasts)
    direct = groups[.020, "D", "huber1"]
    id_to_dataset = {job["job_id"]: job["dataset_id"] for job in protocol["jobs"]}
    require(all(id_to_dataset[main[b]["job"]] == id_to_dataset[direct[b]["job"]] for b in direct), "04D3 A/D join")
    standard = [main[b] for b in sorted(direct)]
    direct = [direct[b] for b in sorted(direct)]
    label_comparison = {}
    for name, group in (("td", standard), ("direct", direct)):
        results = [r["results"]["online"] for r in group]
        label_comparison[name] = dict(endpoints=coverage(results),
                                      window_wrong_unanimous=float(np.mean([r["windows"]["online"]["wrong_unanimous"]
                                                                           for r in group])),
                                      head_gap_mae=float(np.mean([r["head_gap_mae"] for r in results])),
                                      all_q_mae=float(np.mean([r["all_q_mae"] for r in results])))
    window_difference = [main[b]["windows"]["target"]["wrong_unanimous"]
                         - main[b]["windows"]["online"]["wrong_unanimous"] for b in sorted(main)]
    wide = groups[.020, "A", "huber20"]
    unanimity_gain_difference = []
    for b in sorted(main):
        narrow_gain = (main[b]["results"]["target"]["support"] == 10) - (main[b]["results"]["online"]["support"] == 10)
        wide_gain = (wide[b]["results"]["target"]["support"] == 10) - (wide[b]["results"]["online"]["support"] == 10)
        unanimity_gain_difference.append(narrow_gain - wide_gain)
    return dict(cells=cells, primary_window_bootstrap_95=interval(window_difference, protocol["analysis"]),
                narrow_minus_wide_unanimity_gain=float(np.mean(unanimity_gain_difference)),
                narrow_minus_wide_unanimity_gain_bootstrap_95=interval(unanimity_gain_difference, protocol["analysis"]),
                direct_label_pairs=label_comparison)


def audit_online(repo):
    root = repo / ONLINE
    chosen = {}
    manifests = {}
    inputs = {}
    history = indexed(read_csv(root / "analysis/checkpoints.csv"), "panel", "run_id", "episode")
    require(len(history) == 1560, "online checkpoint census")
    expected_steps = (50, 100, 200, 400, 600, 1000)
    for panel, variants in (("confirmation80", ("huber1", "mse")), ("confirmation20", ("huber20",))):
        manifest = read_json(root / panel / "manifest.json")
        planned = indexed(manifest["jobs"], "run_id")
        require(len(planned) == (80 if panel == "confirmation80" else 20)
                and set(manifest["completed_runs"]) == {key[0] for key in planned}, "online cohort census")
        manifests[panel] = len(planned)
        for (run_id,), job in planned.items():
            game = job["environment"]
            p = game["catastrophe_prob"]
            seed = job["seed"]
            require(seed in range(1000, 1010) and game["loss_distribution"] == "constant"
                    and job["mode"] == "passive" and job["training"]["n_episodes"] == 1000
                    and job["training"]["max_steps"] == 30
                    and tuple(job["training"]["eval_checkpoints"]) == expected_steps, "online planned budget")
            row = history[panel, run_id, "1000"]
            variant = row["loss_type"] if "loss_type" in row else row["loss"]
            if variant == "huber":
                variant = f"huber{int(float(row['huber_delta']))}"
            require(variant in variants and float(row["catastrophe_prob"]) == p
                    and int(row["seed"]) == seed and int(row["environment_seed"]) == job["environment_seed"],
                    "online planned identity")
            key = p, variant, seed
            require(key not in chosen, "online duplicate pair")
            relative = ONLINE / panel / f"{run_id}.npz"
            inputs[relative.as_posix()] = pinned_digest(repo, relative)
            with np.load(repo / relative, allow_pickle=False) as archive:
                np.testing.assert_array_equal(numeric(archive, "episode", (6,), "int64"), expected_steps)
                q = numeric(archive, "q_samples", (6, 10, 5, 2), "float32")
                counts = [numeric(archive, name, (6, 5, 2), "int64") for name in
                          ("catastrophe_counts", "hazard_exposures", "visit_counts")]
            events, hazards, visits = counts
            require(np.all((0 <= events) & (events <= hazards) & (hazards <= visits))
                    and all(np.all(np.diff(values, axis=0) >= 0) for values in counts), "online cumulative counts")
            oracle = policies(p)
            for i, step in enumerate(expected_steps):
                reference = history[panel, run_id, str(step)]
                score = endpoint(q[i, :, :4], oracle)
                require(score["action"] == int(reference["start_action"])
                        and score["support"] / 10 == float(reference["start_confidence"])
                        and score["wrong"] != flag(reference["start_correct"])
                        and visits[i].sum() == int(reference["total_steps"])
                        and events[i].sum() == int(reference["catastrophes_seen"])
                        and hazards[i].sum() == int(reference["hazard_exposures"]), "online checkpoints")
                close(score["loss"], float(reference["policy_value_loss"]), "online reference loss")
                close(score["regret"], float(reference["start_action_regret"]), "online reference first regret")
            chosen[key] = score, job["environment_seed"], int(hazards[-1].sum()), int(events[-1].sum())
    protocol = read_json(root / "protocol.json")
    rules = dict(bootstrap_seed=protocol["analysis"]["bootstrap_seed"],
                 bootstrap_replicates=protocol["analysis"]["bootstrap_resamples"])
    cohorts = {}
    for p in (.005, .008, .010, .020):
        h1, mse, h20 = [], [], []
        differing = []
        for seed in range(1000, 1010):
            left, right = chosen[p, "huber1", seed], chosen[p, "mse", seed]
            require(left[1] == right[1], "online seed pairing")
            differing.append(left[2:] != right[2:])
            h1.append(left[0])
            mse.append(right[0])
            if p in (.005, .020):
                control = chosen[p, "huber20", seed]
                require(control[1] == left[1], "online cutoff seed pairing")
                h20.append(control[0])
        deltas = [a["loss"] - b["loss"] for a, b in zip(h1, mse)]
        directional = sum(a["action"] == 1 and b["action"] == 0 for a, b in zip(h1, mse))
        cohorts[f"{p:.3f}"] = {
            "huber1": coverage(h1), "mse": coverage(mse), **({"huber20": coverage(h20)} if h20 else {}),
            "policy_loss_difference": float(np.mean(deltas)), "loss_bootstrap_95": interval(deltas, rules),
            "mse_safe_to_huber1_advance": directional, "directional_exact_95": exact_interval(directional, 10),
            "mse_advance_to_huber1_safe": sum(a["action"] == 0 and b["action"] == 1 for a, b in zip(h1, mse)),
            "pairs_with_different_final_hazard_or_event_totals": sum(differing),
        }
    original = [int(r["seed"]) for key, r in history.items() if key[0] == "original160" and key[2] == "1000"]
    require(len(original) == 160 and set(original) == set(range(10)), "online original cohort membership")
    return dict(fresh_fits=manifests, original_panel_seeds=sorted(set(original)),
                checkpoint_decisions=6*len(chosen), cohorts=cohorts, source_sha256=inputs)
