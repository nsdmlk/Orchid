"""Solved-table probabilities for independent Bernoulli masks in Cliff-Trap."""

from __future__ import annotations

import csv
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary import StartBoundary
from src.cliff_trap_boundary_b_design import TIE_TOLERANCE, mean_start_switch, start_gaps
from src.cliff_trap_boundary_numeric import solve_backup
from src.envs.tabular_mdps import make_cliff_trap


THEORY_SEED = 2026121403
SIMULATION_ENSEMBLES = 200_000
SWITCH_ENSEMBLES = 20_000
HAZARDS = (.005, .020)
SIZES = (200, 800, 3200)
N_HEADS = 10
LOSS_CUTOFFS = {"huber_1": 1.0, "huber_20": 20.0, "mse": None}
SWITCH_BRACKET = (1.0, 20.0)
LOG_MASS_FLOOR = -700.0
GAME = make_cliff_trap(loss_distribution="constant")
BOUNDARY = StartBoundary.from_game(GAME)


def _binomial_weights(n: int, probability: float, log_factorials: np.ndarray) -> np.ndarray:
    """Stable binomial PMF, with an explicit bound for unused tiny masses."""
    k = np.arange(n + 1)
    log_mass = (log_factorials[n] - log_factorials[k] - log_factorials[n - k]
                + k * math.log(probability) + (n - k) * math.log1p(-probability))
    return np.exp(np.maximum(log_mass, LOG_MASS_FLOOR)) * (log_mass >= LOG_MASS_FLOOR)


def _interval_mass(weights: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Mass for integer inclusive intervals, using either side of the CDF."""
    n = len(weights) - 1
    a = np.clip(lower, 0, n + 1)
    b = np.clip(upper + 1, 0, n + 1)
    cdf = np.r_[0., weights.cumsum()]
    sf = np.r_[weights[::-1].cumsum()[::-1], 0.]
    on_left = cdf[b] - cdf[a]
    on_right = sf[a] - sf[b]
    return np.where(b > a, np.where(cdf[a] < 0.5, on_left, on_right), 0.)


def one_head_conditions(
    n: int, k: int, log_factorials: np.ndarray,
) -> dict[str, float]:
    """Conditional probabilities for a single head given exactly k events.

    The seven deterministic pair masks are independent of the hazard mask.
    A strict rate below a switch requires Y > X * (1-p_switch) / p_switch.
    A strict rate above it requires Y < the same expression.
    """
    if n < 4 or n % 4 or not 0 <= k <= n:
        raise ValueError("expected a positive multiple of four and 0 <= k <= n")
    x = np.arange(k + 1, dtype=np.int64)
    m = n - k
    event_mass = _binomial_weights(k, .5, log_factorials)
    success_mass = _binomial_weights(m, .5, log_factorials)
    deterministic_support = (1 - 2.0 ** -(n // 4)) ** 7

    def upper(cutoff: float | None) -> np.ndarray:
        p_switch = BOUNDARY.switch_probability(cutoff)
        return np.ceil(x * (1 - p_switch) / p_switch).astype(np.int64) - 1

    def lower(cutoff: float | None) -> np.ndarray:
        p_switch = BOUNDARY.switch_probability(cutoff)
        return np.floor(x * (1 - p_switch) / p_switch).astype(np.int64) + 1

    def weighted(a, b):
        # Exclude the unsupported X=Y=0 before applying deterministic support.
        a = np.maximum(a, x == 0)
        return float(deterministic_support * (event_mass @ _interval_mass(success_mass, a, np.asarray(b))))

    result = {"joint_mse_safe_huber_1_advance": weighted(lower(1.), upper(None))}
    for loss, cutoff in LOSS_CUTOFFS.items():
        result[f"{loss}_advance"] = weighted(lower(cutoff), m)
        # The supported lattice has no numerical ties, verified separately.
        result[f"{loss}_safe"] = weighted(0, upper(cutoff))
    result["retains_event_and_supported"] = float(deterministic_support * event_mass[1:].sum() * success_mass.sum())
    return result


def _verify_decision_lattice(max_exposure: int) -> dict:
    """Check the nearest attainable rates on both sides of each switch."""
    denominators = np.arange(1, max_exposure + 1, dtype=np.int64)
    result = {}
    for loss, cutoff in LOSS_CUTOFFS.items():
        switch = BOUNDARY.switch_probability(cutoff)
        grid = np.stack((np.floor(switch * denominators), np.ceil(switch * denominators))) / denominators
        gap = start_gaps(grid, cutoff)
        if not ((gap[0] > TIE_TOLERANCE).all() and (gap[1] < -TIE_TOLERANCE).all()):
            raise ValueError(f"a retained rate can hit the numerical tie band for {loss}")
        result[loss] = {"probability_switch": switch,
                        "nearest_lattice_probability_distance": float(np.abs(grid - switch).min()),
                        "smallest_adjacent_lattice_absolute_gap": float(np.abs(gap).min())}
    return result


def _enumeration_check() -> dict:
    """Verify the optimized conditional sums by enumerating every hazard mask."""
    max_error = 0.
    cases = 0
    for n in (4, 8, 12):
        log_factorials = np.r_[0., np.log(np.arange(1, n + 1)).cumsum()]
        masks = np.array(list(product((False, True), repeat=n)))
        m = n // 4
        deterministic_masks = tuple(product((False, True), repeat=m))
        support = (sum(any(mask) for mask in deterministic_masks) / 2**m) ** 7
        for k in range(n + 1):
            expected = one_head_conditions(n, k, log_factorials)
            events = masks[:, :k].sum(axis=1)
            exposure = masks.sum(axis=1)
            rates = np.divide(events, exposure, where=exposure > 0, out=np.full(len(masks), np.nan))
            safe = {}
            for loss, cutoff in LOSS_CUTOFFS.items():
                gap = start_gaps(rates, cutoff)
                safe[loss] = (exposure > 0) & (gap <= TIE_TOLERANCE)
                advance = (exposure > 0) & (gap > TIE_TOLERANCE)
                max_error = max(max_error, abs(expected[f"{loss}_safe"] - safe[loss].mean() * support),
                                abs(expected[f"{loss}_advance"] - advance.mean() * support))
            joint = safe["mse"] & ~safe["huber_1"]
            max_error = max(max_error, abs(expected["joint_mse_safe_huber_1_advance"] - joint.mean() * support),
                            abs(expected["retains_event_and_supported"] - (events > 0).mean() * support))
            cases += 1
    if max_error > 1e-12:
        raise ValueError(f"independent mask enumeration disagrees by {max_error:g}")

    # At study sizes, enumerate every pair of retained counts at several K
    # values and use integer binomial coefficients for an independent PMF.
    actual_error = 0.
    actual_cases = 0
    for n in SIZES:
        log_factorials = np.r_[0., np.log(np.arange(1, n + 1)).cumsum()]
        support = ((2 ** (n // 4) - 1) / (2 ** (n // 4))) ** 7
        for k in sorted({0, 1, n // 200, n // 50, n // 50 + 1}):
            expected = one_head_conditions(n, k, log_factorials)
            x = np.arange(k + 1)[:, None]
            y = np.arange(n - k + 1)[None, :]
            n_kept = x + y
            rates = np.divide(x, n_kept, where=n_kept > 0, out=np.full(n_kept.shape, np.nan))
            event_mass = np.array([math.comb(k, j) / (1 << k) for j in range(k + 1)])
            success_mass = np.array([math.comb(n - k, j) / (1 << (n - k)) for j in range(n - k + 1)])
            joint_mass = (event_mass[:, None] * success_mass[None, :]) * support
            safe, advance = {}, {}
            for loss, cutoff in LOSS_CUTOFFS.items():
                gap = start_gaps(rates, cutoff)
                safe[loss] = (n_kept > 0) & (gap <= TIE_TOLERANCE)
                advance[loss] = (n_kept > 0) & (gap > TIE_TOLERANCE)
            exact = {
                f"{loss}_{side}": float(joint_mass[decisions[loss]].sum())
                for loss in LOSS_CUTOFFS for side, decisions in (("safe", safe), ("advance", advance))
            }
            exact["joint_mse_safe_huber_1_advance"] = float(joint_mass[safe["mse"] & advance["huber_1"]].sum())
            exact["retains_event_and_supported"] = float(joint_mass[1:].sum())
            actual_error = max(actual_error, *(abs(exact[key] - expected[key]) for key in exact))
            actual_cases += 1
    if actual_error > 1e-10:
        raise ValueError(f"study-size enumeration disagrees by {actual_error:g}")
    return {"conditional_cases": cases, "maximum_absolute_error": max_error,
            "actual_size_conditional_cases": actual_cases, "actual_size_maximum_absolute_error": actual_error,
            "method": ("Enumerate all hazard mask bit patterns and each deterministic pair's bit patterns with N=4,8,12. "
                       "At study sizes, enumerate retained count pairs for representative K using integer binomial coefficients.")}


def _simulate_probability(n: int, p: float, rng: np.random.Generator) -> dict:
    k = rng.binomial(n, p, SIMULATION_ENSEMBLES)[:, None]
    shape = (SIMULATION_ENSEMBLES, N_HEADS)
    events = rng.binomial(k, .5, shape)
    successes = rng.binomial(n - k, .5, shape)
    exposures = events + successes
    # The seven disjoint pairs need one or more retained rows each. Each mask
    # bit is independent of the hazard rows and all other heads' bits.
    deterministic = np.all(rng.random((*shape, 7)) >= 2.0 ** -(n // 4), axis=-1)
    supported = deterministic & (exposures > 0)
    rates = np.divide(events, exposures, where=supported, out=np.full(shape, np.nan))
    per_loss = {loss: start_gaps(rates, cutoff) for loss, cutoff in LOSS_CUTOFFS.items()}
    safe = {loss: supported & (gap <= TIE_TOLERANCE) for loss, gap in per_loss.items()}
    advance = {loss: supported & (gap > TIE_TOLERANCE) for loss, gap in per_loss.items()}
    truth_advances = float(start_gaps(p, None)) > TIE_TOLERANCE
    wrong = safe if truth_advances else advance
    counts = {f"{loss}_wrong_unanimity": int(wrong[loss].all(axis=1).sum()) for loss in LOSS_CUTOFFS}
    counts["joint_mse_safe_huber_1_advance"] = int((safe["mse"] & advance["huber_1"]).all(axis=1).sum())
    counts["all_retain_event_and_supported"] = int((supported & (events > 0)).all(axis=1).sum())
    counts["all_heads_supported"] = int(supported.all(axis=1).sum())
    return counts


def _probability_checks(random: np.random.SeedSequence) -> list[dict]:
    rows = []
    children = random.spawn(len(SIZES) * len(HAZARDS))
    for size_index, n in enumerate(SIZES):
        log_factorials = np.r_[0., np.log(np.arange(1, n + 1)).cumsum()]
        # Compute each one-head measure once for both population hazards.
        conditions = [one_head_conditions(n, k, log_factorials) for k in range(n + 1)]
        conditional = {key: np.array([row[key] for row in conditions]) for key in conditions[0]}
        # One head requires support in all seven other pairs and the hazard.
        missing_deterministic = -math.expm1(7 * math.log1p(-2.0 ** -(n // 4)))
        all_support = (1 - missing_deterministic) ** N_HEADS * (1 - 2.0 ** -n) ** N_HEADS
        # At most (n+1) small terms are omitted from each of K, X, Y.
        # Use a union bound over K and the twenty per-head binomial counts.
        omitted_mass_bound = (1 + 2 * N_HEADS) * (n + 1) * math.exp(LOG_MASS_FLOOR)
        for p_index, p in enumerate(HAZARDS):
            k_weights = _binomial_weights(n, p, log_factorials)
            truth_advances = float(start_gaps(p, None)) > TIE_TOLERANCE
            wrong = "safe" if truth_advances else "advance"
            analytic = {
                f"{loss}_wrong_unanimity": float(k_weights @ conditional[f"{loss}_{wrong}"] ** N_HEADS)
                for loss in LOSS_CUTOFFS
            }
            analytic["joint_mse_safe_huber_1_advance"] = float(
                k_weights @ conditional["joint_mse_safe_huber_1_advance"] ** N_HEADS)
            analytic["all_retain_event_and_supported"] = float(
                k_weights @ conditional["retains_event_and_supported"] ** N_HEADS)
            analytic["all_heads_supported"] = all_support
            index = size_index * len(HAZARDS) + p_index
            sampled = _simulate_probability(n, p, np.random.default_rng(children[index]))
            row = {"hazard_visits": n, "generating_p": p, "true_start_action": int(truth_advances),
                   "simulation_ensembles": SIMULATION_ENSEMBLES, "omitted_mass_upper_bound": omitted_mass_bound,
                   "probability_k_mass_sum": float(k_weights.sum())}
            for name, value in analytic.items():
                value = min(1., max(0., value))
                count = sampled[name]
                simulated = count / SIMULATION_ENSEMBLES
                difference = simulated - value
                tolerance = max(6 / SIMULATION_ENSEMBLES, 6 * math.sqrt(value * (1 - value) / SIMULATION_ENSEMBLES))
                if abs(difference) > tolerance:
                    raise ValueError(f"simulation disagrees with {name}: N={n}, p={p}, difference {difference:g}")
                row[name] = value
                row[f"{name}_sim_count"] = count
                row[f"{name}_sim_rate"] = simulated
                row[f"{name}_simulation_minus_exact"] = difference
            rows.append(row)
    return rows


def _switch_checks(random: np.random.SeedSequence) -> list[dict]:
    rows = []
    lower, upper = SWITCH_BRACKET
    for n, child in zip(SIZES, random.spawn(len(SIZES)), strict=True):
        rng = np.random.default_rng(child)
        shape = (SWITCH_ENSEMBLES, N_HEADS)
        k = n // 50
        x = rng.binomial(k, .5, shape)
        y = rng.binomial(n - k, .5, shape)
        exposure = x + y
        deterministic_support = np.all(rng.random((*shape, 7)) >= 2.0 ** -(n // 4), axis=-1)
        supported = deterministic_support & (exposure > 0)
        rates = np.divide(x, exposure, where=supported, out=np.full(shape, np.nan))
        switches = mean_start_switch(rates, lower=lower, upper=upper)
        defined = np.isfinite(switches)
        all_supported = supported.all(axis=1)
        lo_gap = start_gaps(rates, lower).mean(axis=1)
        hi_gap = start_gaps(rates, upper).mean(axis=1)
        lower_censored = all_supported & (lo_gap < 0)
        upper_censored = all_supported & (hi_gap > 0)
        bracket_tie = all_supported & ((lo_gap == 0) | (hi_gap == 0))
        categorized = (defined.astype(int) + lower_censored + upper_censored + bracket_tie + ~all_supported)
        if not np.all(categorized == 1):
            raise ValueError("switch simulation did not classify each ensemble once")
        quantiles = np.quantile(switches[defined], (.05, .50, .95)).tolist()
        # When edge censoring does not overlap the requested ranks, report
        # interval ranks for the full supported sample as well.
        imputed = np.where(lower_censored, -np.inf, np.where(upper_censored, np.inf, switches))
        full_quantiles = [None] * 3
        if not bracket_tie.any():
            sorted_values = np.sort(imputed[all_supported])
            full = np.quantile(sorted_values, (.05, .50, .95), method="nearest")
            full_quantiles = [float(x) if np.isfinite(x) else None for x in full]
        rows.append({
            "hazard_visits": n, "fixed_catastrophes": k, "fixed_frequency": .020,
            "ensemble_count": SWITCH_ENSEMBLES, "lower_cutoff": lower, "upper_cutoff": upper,
            "defined_switches": int(defined.sum()), "censored_below": int(lower_censored.sum()),
            "censored_above": int(upper_censored.sum()), "exact_bracket_ties": int(bracket_tie.sum()),
            "unsupported_ensembles": int((~all_supported).sum()),
            "zero_hazard_exposure_heads": int((exposure == 0).sum()),
            "root_conditional_p05": quantiles[0], "root_conditional_median": quantiles[1],
            "root_conditional_p95": quantiles[2], "supported_p05": full_quantiles[0],
            "supported_median": full_quantiles[1], "supported_p95": full_quantiles[2],
        })
    return rows


def _population_gaps() -> list[dict]:
    rows = []
    for loss, cutoff in LOSS_CUTOFFS.items():
        low, high = map(float, start_gaps(HAZARDS, cutoff))
        numerical = [solve_backup(p, cutoff).start_gap for p in HAZARDS]
        max_error = max(abs(a - b) for a, b in zip((low, high), numerical, strict=True))
        if max_error > 3e-10:
            raise ValueError(f"numerical check disagrees with {loss} population gaps")
        rows.append({"loss": loss, "huber_cutoff": cutoff, "gap_p005": low, "gap_p020": high,
                     "p020_minus_p005": high - low, "numeric_max_abs_error": max_error})
    return rows


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_theory(output: Path) -> dict:
    """Run training-free theory, cross-checks, and switch simulation."""
    empirical, fixed = np.random.SeedSequence(THEORY_SEED).spawn(2)
    enumeration = _enumeration_check()
    lattice = _verify_decision_lattice(max(SIZES))
    probabilities = _probability_checks(empirical)
    switch_rows = _switch_checks(fixed)
    gaps = _population_gaps()
    report = {
        "seed": THEORY_SEED, "enumeration": enumeration, "tie_check": lattice,
        "probabilities": probabilities, "fixed_frequency_switches": switch_rows, "population_gaps": gaps,
        "binomial_method": (
            "For each K independently integrate over retained X and Y. Include support of each of the seven "
            "other pairs. Raise the resulting conditional per-head probability to the tenth power before "
            "averaging over every K. The joint rate uses strictly interior rates. The bounded tail omission "
            "excludes individual binomial masses below exp(-700). A separate enumeration and Monte Carlo check "
            "verify the conditional and unconditional calculations."
        ),
        "switch_reporting": (
            "Roots use the 04B bracket [1,20]. Conditional percentiles use interior roots. "
            "Supported-sample percentile ranks include censoring, and are undefined when that rank "
            "lands among censored cases."
        ),
        "limit": (
            "With fixed p, finitely many heads, independent Bernoulli(1/2) row masks, growing support for all "
            "state-action pairs and population preferences away from ties, each retained hazard "
            "rate converges to p. At p=.020 each empirical MSE/Huber-20 head then favors safe and each ideal "
            "Huber-1 head favors advance, so the joint probability tends to one. The mask-specific cutoff "
            "concentrates at the population cutoff at fixed .020 frequency. This limit describes solved backups."
        ),
    }
    for filename, rows in (("theory_probabilities.csv", probabilities), ("theory_switches.csv", switch_rows),
                           ("theory_population_gaps.csv", gaps)):
        _write_rows(output / filename, rows)
    (output / "theory.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
