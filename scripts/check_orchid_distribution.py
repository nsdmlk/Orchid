"""Check the archived 04E cell using deterministic scores and count arithmetic."""

from fractions import Fraction
from itertools import product
import json
from math import fsum, isfinite, prod, sqrt
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b2_archive import (
    read_csv, read_json, require_equal, require_keys, sha256, unique_index,
)
from src.fixed_replay import _sha256, generate_cliff_trap_dataset, make_replay_schedule


BASE = Path("results/cliff_trap_boundary")
PRODUCER = "9e3e1a78384f08b372331e6ba40b8e29d7b14e7a"
PROTOCOL_HASH = "96fb8ca3936adcebd01828d81e8ea894d821aa4b9d32e020a31072c8e360a961"
EXPORT_HASH = "e47ebd018cba697272d58da2fb98faeac07308dec9554a9b5ab76132f554934f"
GAMMA = .95
SAFE_REWARD = .2
SAFE_VALUE = 4.
TIE_Q = SAFE_VALUE / GAMMA**3
C_MIN = 20 / 3
P = .01
D = 14.
TIE_ATOL = 1e-10
SCORE_ATOL = 2e-12
BLOCKS = range(10)
ESTIMATORS = ("pooled", "masked")


def concordant(actual, target, label, atol=SCORE_ATOL):
    np.testing.assert_allclose(actual, target, rtol=0, atol=atol, equal_nan=False, err_msg=label)


def scalar(row, field):
    value = float(row[field])
    if not isfinite(value):
        raise ValueError(f"nonfinite 04E field {field}")
    return value


def average(values):
    return fsum(values) / len(values)


def terminal_cap(q, cutoff, law):
    """Expected clipped terminal magnitude in the positive-q regime."""
    if law == "constant":
        return min(10. + q, cutoff)
    if law == "pareto":
        if cutoff <= C_MIN + q:
            return cutoff
        return 10. + q - C_MIN**3 / (2 * (cutoff - q)**2)
    return fsum(min(c + q, cutoff) * mass for c, mass in law)


def bisect_score(score, hi):
    lo = 0.
    if score(lo) <= 0 or score(hi) > 0:
        raise ValueError("score bracket invalid")
    for _ in range(60):
        mid = (lo + hi) / 2
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2)


def corridor_q(q):
    safe = SAFE_REWARD + GAMMA * max(SAFE_VALUE, GAMMA**3 * q)
    values = np.empty((4, 2))
    values[:, 0] = safe
    values[-1, 1] = q
    for state in range(2, -1, -1):
        values[state, 1] = GAMMA * max(values[state + 1])
    return values


def gap(values):
    return float(values[0, 1] - values[0, 0])


def policy(values):
    return "".join(str(int(g > TIE_ATOL)) for g in values[:, 1] - values[:, 0])


def ideal(cutoff, cap, p):
    a = 1 + GAMMA * SAFE_VALUE - TIE_Q
    tie_cap = cap(TIE_Q)
    win = min(a, cutoff)
    tie_score = (1 - p) * win - p * tie_cap

    def score(q):
        success = 1 + GAMMA * max(SAFE_VALUE, GAMMA**3 * q) - q
        return (1 - p) * min(success, cutoff) - p * cap(q)

    top = 1 / (1 - GAMMA**4)
    # The upper endpoint is algebraically zero for the success residual.
    q = bisect_score(score, np.nextafter(top, np.inf))
    concordant(score(q), 0., "solved population score")
    result = corridor_q(q)
    return {"tie_score": tie_score, "boundary": win / (win + tie_cap),
            "q_final_advance": q, "gap": gap(result), "policy": policy(result)}


def game_values(mean_cost, p=P):
    """Enumerate stationary policies via independent expected-return linear solves."""
    values = {}
    for actions in product((0, 1), repeat=4):
        transition = np.zeros((4, 4))
        reward = np.zeros(4)
        for state, action in enumerate(actions):
            if action == 0:
                transition[state, 0], reward[state] = 1., SAFE_REWARD
            elif state < 3:
                transition[state, state + 1] = 1.
            else:
                transition[state, 0], reward[state] = 1 - p, 1 - p - p * mean_cost
        value = np.linalg.solve(np.eye(4) - GAMMA * transition, reward)
        concordant(value - GAMMA * transition @ value, reward, "true policy Bellman residual")
        values["".join(map(str, actions))] = value.tolist()
    return values


def cutoff_endpoints(q):
    success = 1 + GAMMA * max(SAFE_VALUE, GAMMA**3 * q) - q
    lower = (1 - P) / P * success
    if not C_MIN + q < lower < 10 + q:
        raise ValueError("cutoff endpoint formula outside its asserted cap regimes")
    upper = q + sqrt(C_MIN**3 / (2 * (10 + q - lower)))
    return [lower, upper]


def population(directory):
    law_names = ("constant", "pareto")
    rows = unique_index(read_csv(directory / "population.csv"),
                        lambda r: (scalar(r, "probability"), r["cutoff"], r["law"]), "04E population")
    true_values = game_values(10.)
    oracle_start = max(v[0] for k, v in true_values.items() if k.startswith("0"))
    if max(v[0] for k, v in true_values.items() if k.startswith("1")) >= oracle_start:
        raise ValueError("the expected-return oracle does not have a unique safe start")
    answers = {}
    for law in law_names:
        result = ideal(D, lambda q: terminal_cap(q, D, law), P)
        row = rows[P, str(D), law]
        for field, source in (("tie_score", "candidate_tie_score"), ("boundary", "switch_probability"),
                              ("gap", "start_gap")):
            concordant(result[field], scalar(row, source), f"04E {law} {field}")
        require_equal(result["policy"], row["ideal_policy"], f"04E {law} policy")
        true_start = true_values[result["policy"]][0]
        concordant(true_start, scalar(row, "true_game_start_value"), f"04E {law} policy value")
        result.update(true_start_value=true_start, true_policy_loss=oracle_start - true_start)
        answers[law] = result
    lower, upper = cutoff_endpoints(TIE_Q)
    nearby_scores = []
    for edge in (lower, upper):
        for cutoff in (edge - .001, edge, edge + .001):
            scores = [ideal(cutoff, lambda q: terminal_cap(q, cutoff, law), P) for law in law_names]
            nearby_scores.append({"cutoff": cutoff, **dict(zip(law_names, scores, strict=True))})
    concordant([nearby_scores[1]["constant"]["gap"], nearby_scores[4]["pareto"]["gap"]],
               [0., 0.], "exact mathematical cutoff ties")
    signs = [(int(item["constant"]["gap"] > TIE_ATOL), int(item["pareto"]["gap"] > TIE_ATOL))
             for index, item in enumerate(nearby_scores) if index not in (1, 4)]
    require_equal(signs, [(1, 1), (0, 1), (0, 1), (0, 0)], "decisions around cutoff ties")
    q_at_readout_tie = (SAFE_VALUE + TIE_ATOL / (1 - GAMMA)) / GAMMA**3
    archive_values = unique_index(read_csv(directory / "true_policy_values.csv"),
                                  lambda r: (scalar(r, "probability"), r["policy"]), "04E true values")
    require_keys({name for (p, name) in archive_values if p == P}, true_values, "04E true policies")
    for name, value in true_values.items():
        row = archive_values[P, name]
        for law in law_names:
            accord = np.asarray(json_cell(row, f"{law}_values"), dtype=float)
            require_equal(accord.shape, (4,), "true value vector")
            concordant(value, accord, f"04E true {law} policy {name}")
    a = 1 + GAMMA * SAFE_VALUE - TIE_Q
    return {
        "tie_q": TIE_Q, "tie_success_residual": a,
        "p": P, "cutoff": D, "laws": answers, "oracle_start_value": oracle_start,
        "expected_return_boundary": a / (a + 10. + TIE_Q),
        "true_policy_values": true_values, "opposite_strict_start_cutoffs_open": [lower, upper],
        "safe_vs_advance_cutoffs_at_readout_tolerance_left_closed": cutoff_endpoints(q_at_readout_tie),
        "cutoff_neighborhoods": nearby_scores,
        "pareto_h20_clip_probability_at_tie": (C_MIN / (20 - TIE_Q))**3,
        "pareto_h20_cap_excess_at_tie": C_MIN**3 / (2 * (20 - TIE_Q)**2),
    }


def json_cell(row, field):
    return json.loads(row[field])


def saved_masks(protocol, saved, block):
    key = f"constructed-b{block:02d}-k8"
    standard = protocol["standard_inputs_04E"][key]
    require_equal((standard["hazard_count"], standard["event_count"]), (800, 8), key)
    require_equal(standard["path"], f"inputs_04E/{key}.npz", key)
    require_equal(json_cell(saved, "standard_input"),
                  {k: v for k, v in standard.items() if k != "file_sha256"}, key)
    data_seed = standard["data_seed"]
    dataset = generate_cliff_trap_dataset(
        {"corridor_length": 4, "safe_reward": SAFE_REWARD, "gamma": GAMMA, "catastrophe_mean": 10.,
         "loss_distribution": "constant", "success_reward": 1.},
        other_visits=200, hazard_visits=800, data_seed=data_seed, catastrophe_count=8,
    )
    schedule = make_replay_schedule(dataset.size, replay_seed=standard["replay_seed"],
                                    n_heads=10, mask_prob=.5, batch_size=64, updates=3000)
    require_equal(dataset.sha256, standard["dataset_sha256"], f"{key} data hash")
    require_equal(schedule.sha256, standard["schedule_sha256"], f"{key} schedule hash")
    require_equal(schedule.masks.shape, (2200, 10), f"{key} masks shape")
    require_equal(schedule.minibatch_indices.shape, (3000, 64), f"{key} batch shape")

    outcomes, shuffle = np.random.SeedSequence(data_seed).spawn(2)
    ordered = np.random.default_rng(outcomes).permutation(np.arange(1400, 2200))[:8]
    row_order = np.random.default_rng(shuffle).permutation(2200)
    positions = np.argsort(row_order)[ordered]
    np.testing.assert_array_equal(np.sort(positions), np.flatnonzero(dataset.catastrophe_mask))
    np.testing.assert_array_equal(dataset.rewards[positions], -10.)
    events = schedule.masks[positions].T.astype(bool)
    heads = events.sum(axis=1, dtype=np.int64)
    hazard = schedule.masks[dataset.hazard_mask].sum(axis=0, dtype=np.int64)
    require_equal(json_cell(saved, "ordered_events_outcome_stream_positions"), ordered.tolist(), key)
    require_equal(json_cell(saved, "ordered_events_shuffled_positions"), positions.tolist(), key)
    require_equal(json_cell(saved, "head_event_count"), heads.tolist(), key)
    require_equal(json_cell(saved, "head_hazard_count"), hazard.tolist(), key)
    require_equal(saved["event_mask_content_sha256"], _sha256(events), key)
    require_equal(saved["mask_content_sha256"], _sha256(schedule.masks), key)
    support = [schedule.masks[2 * dataset.states + dataset.actions == pair].sum(axis=0, dtype=np.int64)
               for pair in range(8)]
    np.testing.assert_array_equal(np.array(support).reshape(4, 2, 10), json_cell(saved, "head_support"))
    if np.any(np.array(support) == 0):
        raise ValueError(f"{key} missing pair coverage")
    return {
        "block": block, "dataset_key": key, "event_outcome_rows": ordered.tolist(),
        "event_shuffled_rows": positions.tolist(), "head_event_incidence": events.astype(int).tolist(),
        "head_event_counts": heads.tolist(), "head_success_counts": (hazard - heads).tolist(),
    }


def head_comparison(counts, successes):
    ratio = np.array(counts) / np.array(successes)
    x = GAMMA**3 * (1 + GAMMA * SAFE_VALUE - D * ratio) - SAFE_VALUE
    pooled_x = GAMMA**3 * (1 + GAMMA * SAFE_VALUE - D * 8 / 792) - SAFE_VALUE
    all_advance_factor = (1 - GAMMA) / (1 - GAMMA**4)

    def algebra(value):
        return np.minimum(value, value * all_advance_factor)

    constant_q = np.where(x <= 0, (x + SAFE_VALUE) / GAMMA**3,
                          (1 - D * ratio) / (1 - GAMMA**4))
    success_residual = 1 + GAMMA * np.maximum(SAFE_VALUE, GAMMA**3 * constant_q) - constant_q
    if not (np.all((success_residual >= 0) & (success_residual < D))
            and np.all(10 + constant_q >= D)
            and np.all(GAMMA**3 * constant_q > GAMMA * SAFE_VALUE)):
        raise ValueError("constant head scores outside the f(x) regimes")
    head_tables = np.asarray([corridor_q(q) for q in constant_q])
    concordant(head_tables[:, 0, 1] - head_tables[:, 0, 0], algebra(x), "head gap identity")
    masked = gap(head_tables.mean(axis=0))
    jensen = float(average(algebra(x)) - algebra(average(x)))
    ratio_term = float(algebra(average(x)) - algebra(pooled_x))
    if jensen > SCORE_ATOL:
        raise ValueError("the branch function should be concave")
    concordant(jensen + ratio_term, masked - algebra(pooled_x), "within-block decomposition")
    return {
        "head_q_constant": constant_q.tolist(), "head_x": x.tolist(),
        "masked_constant_gap": masked, "pooled_constant_gap": float(algebra(pooled_x)),
        "jensen_term": jensen, "ratio_term": ratio_term,
        "head_sign_counts": [int(np.sum(x < 0)), int(np.sum(x == 0)), int(np.sum(x > 0))],
    }


def poisson_binomial(rates):
    mass = [1.]
    for rate in rates:
        if not 0 <= rate <= 1:
            raise ValueError("invalid Bernoulli rate")
        updated = [0.] * (len(mass) + 1)
        for count, old in enumerate(mass):
            updated[count] += old * (1 - rate)
            updated[count + 1] += old * rate
        mass = updated
    concordant(fsum(mass), 1., "probability mass")
    concordant(fsum(k * mass[k] for k in range(len(mass))), fsum(rates), "expected count")
    return mass


def counts(row):
    names = ("total_count", "defined_count", "undefined_count", "constant_safe_count", "constant_advance_count",
             "safe_to_advance_count", "advance_to_safe_count", "delta_gap_positive", "delta_gap_zero",
             "delta_gap_negative", "event_mean_minus_10_negative", "event_mean_minus_10_positive",
             "event_mean_minus_10_zero", "event_mean_minus_10_defined", "zero_realized_count")
    out = {name: int(row[name]) for name in names}
    if any(value < 0 for value in out.values()):
        raise ValueError("negative 04E count")
    require_equal(out["defined_count"] + out["undefined_count"], out["total_count"], "04E total count")
    require_equal(out["event_mean_minus_10_defined"] + out["zero_realized_count"], out["total_count"],
                  "04E lists with a defined event mean")
    require_equal(sum(out[f"event_mean_minus_10_{sign}"] for sign in ("negative", "positive", "zero")),
                  out["event_mean_minus_10_defined"], "04E event mean signs")
    for fields in (("constant_safe_count", "constant_advance_count"),
                   ("delta_gap_positive", "delta_gap_zero", "delta_gap_negative")):
        require_equal(sum(out[name] for name in fields), out["defined_count"], "04E defined count")
    algebra = {"safe_to_advance": "constant_safe_count", "advance_to_safe": "constant_advance_count"}
    for direction, base in algebra.items():
        denom = out[base]
        numerator = out[f"{direction}_count"]
        if numerator > denom:
            raise ValueError(f"{direction} above eligible denominator")
        require_equal(int(row[f"{direction}_conditional_n"]), denom, "04E conditional denominator")
        if denom:
            concordant(scalar(row, f"{direction}_conditional_rate"), numerator / denom, direction)
        else:
            require_equal(row[f"{direction}_conditional_rate"], "", f"{direction} undefined")
        concordant(scalar(row, f"{direction}_all_draw_rate"), numerator / out["total_count"], direction)
    return out



def switch_standard_error_numerators(count_rows, direction, base, conditional_rate):
    unconditional, conditional = [], []
    for row in count_rows:
        n, count, eligible = row["total_count"], row[f"{direction}_count"], row[base]
        r = count / n
        unconditional.append(n**2 * r * (1 - r) / (n - 1))
        if conditional_rate is not None:
            r = conditional_rate
            total = count - r * eligible
            squares = count * (1 - r)**2 + (eligible - count) * r**2
            conditional.append(n * (squares - total**2 / n) / (n - 1))
    return sqrt(fsum(unconditional)), sqrt(fsum(conditional))


def read_simulation(rows, summary):
    by_block = [counts(row) for row in rows]
    combined = {name: sum(b[name] for b in by_block) for name in by_block[0]}
    for name, value in combined.items():
        if name in summary:
            require_equal(value, int(summary[name]), name)
    for direction, base in (("safe_to_advance", "constant_safe_count"),
                            ("advance_to_safe", "constant_advance_count")):
        switches = combined[f"{direction}_count"]
        combined[f"{direction}_rate"] = switches / combined["total_count"]
        combined[f"{direction}_conditional_rate"] = switches / combined[base] if combined[base] else None
    for field in ("delta_gap_mean", "constant_gap_mean", "pareto_gap_mean",
                  "retained_mean_shift_mean", "variation_at_retained_mean_mean"):
        value = fsum(scalar(r, field) * c["defined_count"] for r, c in zip(rows, by_block, strict=True))
        combined[field] = value / combined["defined_count"]
        concordant(combined[field], scalar(summary, field), field)
    error_mass = fsum(scalar(r, "delta_gap_mcse")**2 * c["defined_count"]**2
                      for r, c in zip(rows, by_block, strict=True))
    combined["delta_gap_mcse"] = sqrt(error_mass) / combined["defined_count"]
    for direction, base in (("safe_to_advance", "constant_safe_count"),
                            ("advance_to_safe", "constant_advance_count")):
        n = combined["total_count"]
        sampler = switch_standard_error_numerators(by_block, direction, base, combined[f"{direction}_conditional_rate"])
        combined[f"{direction}_all_draw_mcse"] = sampler[0] / n
        combined[f"{direction}_conditional_mcse"] = sampler[1] / combined[base] if combined[base] else None
    for field in ("delta_gap_mcse", "safe_to_advance_all_draw_mcse", "safe_to_advance_conditional_mcse"):
        concordant(combined[field], scalar(summary, field), field)
    return combined


def bounded_challenge():
    levels = tuple(Fraction(k, 8) for k in (53, 71, 89, 107))
    results = []
    for occurrences in ((1, 4, 1, 2), (2, 1, 4, 1)):
        weights = tuple(Fraction(k, sum(occurrences)) for k in occurrences)
        mean = sum(c * mass for c, mass in zip(levels, weights, strict=True))
        variance = sum((c - mean)**2 * mass for c, mass in zip(levels, weights, strict=True))
        law = tuple((float(c), float(mass)) for c, mass in zip(levels, weights, strict=True))
        result = ideal(D, lambda q: terminal_cap(q, D, law), P)
        values = game_values(float(mean))
        oracle = max(v[0] for v in values.values())
        result.update(counts=list(occurrences), mean=str(mean), variance=str(variance),
                      true_policy_start=values[result["policy"]][0], true_oracle_start=oracle,
                      true_oracle_start_actions=sorted({k[0] for k, v in values.items() if v[0] >= oracle - SCORE_ATOL}))
        result["true_policy_loss"] = oracle - result["true_policy_start"]
        results.append(result)
    require_equal(results[0]["mean"], results[1]["mean"], "bounded challenge mean")
    require_equal(results[0]["variance"], results[1]["variance"], "bounded challenge variance")
    require_equal([r["policy"][0] for r in results], ["0", "1"], "bounded challenge start reversal")
    require_equal([r["true_oracle_start_actions"] for r in results], [["0"], ["0"]], "bounded challenge oracle starts")
    return {"levels": list(map(str, levels)), "laws": results}


def no_shift_probability(thresholds, minimum=C_MIN):
    return prod((minimum / threshold)**3 if threshold > minimum else 1. for threshold in thresholds)


def block_analysis(protocol, inputs, rows, plot_data):
    result = []
    for block in BLOCKS:
        recovered = saved_masks(protocol, inputs[block, 8], block)
        incidence = np.asarray(recovered["head_event_incidence"], dtype=bool)
        h, m = recovered["head_event_counts"], recovered["head_success_counts"]
        comparison = head_comparison(h, m)
        q = np.asarray(comparison["head_q_constant"])
        thresholds = np.maximum(0., np.where(incidence, (D - q)[:, None], 0.).max(axis=0))
        p_no_shift = no_shift_probability(thresholds)
        if not np.all(q > 0) or not np.all(GAMMA**3 * q > GAMMA * SAFE_VALUE):
            raise ValueError("strict increase regime fails")
        if not np.all(4.8 * np.asarray(m) > D * np.asarray(h)):
            raise ValueError("even fully saturated terminal entries must bracket the root away from zero")
        recovered.update(comparison, no_shift_thresholds=thresholds.tolist(), no_shift_probability=p_no_shift)
        items = {}
        for estimator in ESTIMATORS:
            row = rows[block, estimator]
            require_equal((int(row["k"]), scalar(row, "p"), scalar(row, "cutoff")), (8, P, D), "04E reference cell")
            constant_gap = comparison[f"{estimator}_constant_gap"]
            concordant(constant_gap, scalar(row, "constant_gap"), "04E reference constant gap")
            use_counts = [(8, 792)] if estimator == "pooled" else list(zip(h, m, strict=True))
            maximum_q = [ideal(D, lambda q: min(C_MIN + q, D), n / (n + s))["q_final_advance"]
                         for n, s in use_counts]
            upper = gap(np.asarray([corridor_q(q) for q in maximum_q]).mean(axis=0))
            concordant(upper, scalar(row, "upper_gap"), "04E all-minimum bound")
            count = counts(row)
            impossible = upper <= TIE_ATOL
            require_equal(str(impossible), row["analytically_impossible"], "04E impossibility")
            require_equal(count["constant_safe_count"], count["total_count"], "04E reference fully eligible")
            if impossible and count["safe_to_advance_count"] != 0:
                raise ValueError("switch in an impossible block")
            rate = count["safe_to_advance_count"] / count["total_count"]
            item = {"constant_gap": constant_gap, "upper_gap": upper,
                    "safe_to_advance_count": count["safe_to_advance_count"],
                    "n": count["total_count"], "switch_rate": rate, "impossible": impossible,
                    "mean_delta": scalar(row, "delta_gap_mean"),
                    "mean_pareto_gap": scalar(row, "pareto_gap_mean")}
            if estimator == "masked":
                figure = plot_data[block]
                concordant([constant_gap, upper, rate, item["mean_pareto_gap"]],
                           [scalar(figure, field) for field in
                            ("constant_gap", "upper_gap", "safe_to_advance_conditional_rate", "pareto_gap_mean")],
                           "04E decision-resolution keys")
                require_equal(figure["analytically_impossible"], str(impossible), "04E figure block bound")
                if count["safe_to_advance_count"] == 0:
                    n = count["total_count"]
                    bounds = [0., 0.] if impossible else [1 - alpha**(1 / n) for alpha in (.05, .005)]
                    item.update(zero_upper_95=bounds[0], zero_upper_95_familywise=bounds[1])
                    concordant(bounds[0], scalar(figure, "zero_upper_95"), "one-sided zero count bound")
                    concordant(bounds[1], scalar(row, "zero_upper_95_familywise"), "simultaneous zero count bound")
            items[estimator] = item
        result.append({**recovered, **items})
    return result



def random_key(row):
    return row["design"], row["k"], scalar(row, "p"), row["cutoff"], row["estimator"]


def audit(repo: Path) -> dict:
    e = repo / BASE / "04E_v1"
    b = repo / BASE / "04B_v1"
    require_equal(sha256(b / "protocol.json"), PROTOCOL_HASH, "04B protocol")
    require_equal((b / "protocol.sha256").read_text().split(), [PROTOCOL_HASH, "protocol.json"], "04B protocol receipt")
    receipt = e / "export_sha256.json"
    require_equal(sha256(receipt), EXPORT_HASH, "04E export receipt")
    hashes = read_json(receipt)
    needed = ("population.csv", "true_policy_values.csv", "input_datasets.csv", "reference_blocks.csv",
              "reference_summary.json", "decision_resolution.csv", "random_designs.csv", "random_blocks.csv")
    for name in needed:
        require_equal(sha256(e / name), hashes[name], f"04E source {name}")

    protocol = read_json(b / "protocol.json")
    inputs = unique_index(read_csv(e / "input_datasets.csv"), lambda r: (int(r["block"]), int(r["k"])), "04E inputs")
    require_keys(inputs, product(BLOCKS, (8, 16)), "04E input design")
    rows = unique_index(read_csv(e / "reference_blocks.csv"), lambda r: (int(r["block"]), r["estimator"]),
                        "04E reference blocks")
    require_keys(rows, product(BLOCKS, ESTIMATORS), "04E reference blocks")
    figure = unique_index(read_csv(e / "decision_resolution.csv"), lambda r: int(r["block"]), "04E resolution")
    require_keys(figure, BLOCKS, "04E resolution blocks")
    blocks = block_analysis(protocol, inputs, rows, figure)
    archived = read_json(e / "reference_summary.json")
    reference = {estimator: read_simulation([rows[i, estimator] for i in BLOCKS], archived[estimator])
                 for estimator in ESTIMATORS}
    for estimator in ESTIMATORS:
        rates = [block[estimator]["switch_rate"] for block in blocks]
        mass = poisson_binomial(rates)
        concordant(mass, archived[estimator]["poisson_binomial"]["pmf"], "04E Poisson-binomial mass")
        leave_out = [average(rates[:i] + rates[i + 1:]) for i in BLOCKS]
        reference[estimator].update(pmf=mass, at_most_one=fsum(mass[:2]), expected_count=fsum(rates),
                                    block5_expected_switch_share=rates[5] / fsum(rates),
                                    leave_one_out_rate_range=[min(leave_out), max(leave_out)])
    box = [json_cell(rows[i, "masked"], "simultaneous_rate_limits") for i in BLOCKS]
    mass_at_vertices = [poisson_binomial(vertex) for vertex in product(*box)]
    prob_at_most_one = [fsum(mass[:2]) for mass in mass_at_vertices]
    reference["masked"]["at_most_one_simultaneous_mc_bounds"] = [min(prob_at_most_one), max(prob_at_most_one)]
    tie_expectation = fsum(block["no_shift_probability"] * block["masked"]["n"] for block in blocks)
    tie_variance = fsum(block["masked"]["n"] * block["no_shift_probability"] * (1 - block["no_shift_probability"])
                        for block in blocks)
    designs = unique_index(read_csv(e / "random_designs.csv"), random_key, "04E random designs")
    strata = unique_index(read_csv(e / "random_blocks.csv"), lambda r: (*random_key(r), int(r["block"])),
                          "04E random strata")
    random = {}
    for design, k in (("natural", ""), ("fixed_list", "8"), ("random_list", "8")):
        natural_key = design, k, P, "14", "masked"
        summary = designs[natural_key]
        random[design] = read_simulation([strata[*natural_key, i] for i in BLOCKS], summary)
        for field in ("gap_sign_reversals", "joint_replicates", "joint_defined", "delta_opposite_to_design_mean"):
            random[design][field] = int(summary[field])
    return {
        "archive_sources": {str(e.relative_to(repo) / name): hashes[name] for name in needed}
        | {str(b.relative_to(repo) / "protocol.json"): PROTOCOL_HASH},
        "producer_revision": PRODUCER, "reference_blocks": blocks, "population": population(e),
        "reference": reference, "random_mask_counts": random, "bounded_challenge": bounded_challenge(),
        "no_shift": {"expected_mathematical_ties": tie_expectation, "sd_mathematical_ties": sqrt(tie_variance),
                     "recorded_tolerance_ties": reference["masked"]["delta_gap_zero"]},
    }
