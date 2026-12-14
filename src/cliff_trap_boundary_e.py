"""Population and finite-list Cliff-Trap backups for the 04E comparison."""

from __future__ import annotations

from itertools import product
import math

import numpy as np

from src.cliff_trap_boundary_b_inputs import IDEAL_TIE_ATOL
from src.cliff_trap_boundary_numeric import linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap


GAMMA = .95
SAFE_REWARD = .2
SUCCESS_REWARD = 1.
COST = 10.
SHAPE = 3.
MINIMUM = 20. / 3.
CYCLE = GAMMA**4
DELAY = GAMMA**3
S = SAFE_REWARD / (1. - GAMMA)
Z = S / DELAY
A = SUCCESS_REWARD + GAMMA * S - Z
Q_MAX = SUCCESS_REWARD / (1. - CYCLE)
LAWS = ("constant", "pareto")


def _check_cutoff(cutoff: float) -> None:
    if not cutoff > 0.:
        raise ValueError("cutoff must be positive, with positive infinity for MSE")


def _check_population(probability: float, law: str) -> None:
    if law not in LAWS or not 0. <= probability <= 1.:
        raise ValueError("expected a probability in [0, 1] and a known severity law")


def pareto_cap(shift: float, cutoff: float) -> float:
    """E[min(C + shift, cutoff)], including the mean when cutoff is infinite."""
    if cutoff <= MINIMUM + shift:
        return cutoff
    return shift + COST - (MINIMUM / (cutoff - shift))**2 * MINIMUM / 2.


def quadrature_cap(shift: float, cutoff: float, *, signed: bool = False) -> float:
    """Integrate after transforming U=minimum/C, with density 3 U**2."""
    edges = [0., 1.]
    thresholds = (cutoff, -cutoff) if signed else (cutoff,)
    for threshold in thresholds:
        if threshold - shift > MINIMUM:
            edges.append(MINIMUM / (threshold - shift))
    edges.sort()
    integral = []
    for left, right in zip(edges, edges[1:]):
        half = (right - left) / 2.
        if half == 0.:
            continue
        center = left + half
        offset = half / math.sqrt(3.)
        for u in (center - offset, center + offset):
            # Integrate the density-weighted value directly to avoid C overflow.
            density = 3. * u**2
            term = 3. * MINIMUM * u + shift * density
            bounded = min(term, cutoff * density)
            if signed:
                bounded = max(bounded, -cutoff * density)
            integral.append(bounded * half)
    return math.fsum(integral)


def _signed_cap(shift: float, cutoff: float, law: str) -> float:
    if law == "constant":
        return min(cutoff, max(-cutoff, COST + shift))
    capped = pareto_cap(shift, cutoff)
    if -cutoff <= MINIMUM + shift:
        return capped
    return capped - (pareto_cap(shift, -cutoff) + cutoff)


def tie_score(probability: float, cutoff: float, law: str) -> float:
    """The target-minus-Q score at the candidate start tie."""
    _check_population(probability, law)
    _check_cutoff(cutoff)
    return (1. - probability) * min(A, cutoff) - probability * _signed_cap(Z, cutoff, law)


def switch_probability(cutoff: float, law: str) -> float:
    """Probability with zero candidate-tie score, subject to root uniqueness."""
    _check_population(0., law)
    _check_cutoff(cutoff)
    success = min(A, cutoff)
    return success / (success + _signed_cap(Z, cutoff, law))


def advances(gap):
    """Use the archived ideal mean-Q tie rule. Check support before classifying."""
    return np.asarray(gap) > IDEAL_TIE_ATOL


def head_q(final_q, *, safe_reward: float = SAFE_REWARD) -> np.ndarray:
    """Reconstruct all eight active Q entries from the final advance value."""
    final_q = np.asarray(final_q, dtype=np.float64)
    value = np.maximum(float(safe_reward) / (1. - GAMMA), DELAY * final_q)
    q = np.empty((*final_q.shape, 4, 2))
    q[..., :, 0] = (float(safe_reward) + GAMMA * value)[..., None]
    q[..., 3, 1] = final_q
    for state in (2, 1, 0):
        q[..., state, 1] = GAMMA * q[..., state + 1, :].max(axis=-1)
    return q


def ensemble_gap(final_q, *, safe_reward: float = SAFE_REWARD, q_dtype=None) -> np.ndarray:
    """Average head Q entries before taking the start advance-minus-safe gap."""
    delayed = DELAY * np.asarray(final_q, dtype=np.float64)
    safe = float(safe_reward) + GAMMA * np.maximum(float(safe_reward) / (1. - GAMMA), delayed)
    start = np.stack((safe, np.maximum(GAMMA * safe, delayed)), axis=-1)
    if q_dtype is not None:
        start = start.astype(q_dtype)
    average = start.mean(axis=-2)
    return average[..., 1] - average[..., 0]


def _clip(value: float, cutoff: float) -> float:
    return min(cutoff, max(-cutoff, value))


def _bisect(score, low: float, high: float) -> float:
    while high - low > 5e-14:
        mid = low / 2. + high / 2.
        if mid == low or mid == high:
            break
        value = score(mid)
        if value == 0.:
            return mid
        if value > 0.:
            low = mid
        else:
            high = mid
    return low / 2. + high / 2.


def _equal_outcome_midpoint(minimum: float, cutoff: float, safe_value: float) -> float | None:
    """Fixed point of the conditional midpoint when the two outcome groups saturate."""
    location = (SUCCESS_REWARD + GAMMA * safe_value - minimum) / 2.
    if location > safe_value / DELAY:
        location = (SUCCESS_REWARD - minimum) / (2. - CYCLE)
    success = SUCCESS_REWARD + GAMMA * max(safe_value, DELAY * location)
    return location if cutoff <= (success + minimum) / 2. else None


def population_q(probability: float, cutoff: float, law: str) -> np.ndarray:
    """Solve the population fixed point by reducing it to one hazard score."""
    _check_population(probability, law)
    _check_cutoff(cutoff)

    def score(q: float) -> float:
        success = SUCCESS_REWARD + GAMMA * max(S, DELAY * q) - q
        return (1. - probability) * _clip(success, cutoff) - probability * _signed_cap(q, cutoff, law)

    if probability == 0.:
        return head_q(Q_MAX)
    minimum = COST if law == "constant" else MINIMUM
    if probability == .5:
        midpoint = _equal_outcome_midpoint(minimum, cutoff, S)
        if midpoint is not None:
            return head_q(midpoint)
    q = _bisect(score, -2. * COST, Q_MAX)
    return head_q(q)


def numerical_population_q(probability: float, cutoff: float, law: str) -> tuple[np.ndarray, int]:
    """Iterate all eight Bellman entries with independent hazard integration."""
    _check_population(probability, law)
    _check_cutoff(cutoff)
    q = np.zeros((4, 2))
    for iteration in range(1, 10001):
        old = q
        values = old.max(axis=-1)
        success_target = SUCCESS_REWARD + GAMMA * values[0]
        q = np.empty_like(old)
        q[:, 0] = SAFE_REWARD + GAMMA * values[0]
        q[:3, 1] = GAMMA * values[1:]
        minimum = COST if law == "constant" else MINIMUM
        if probability == 0.:
            q[3, 1] = success_target
        elif math.isinf(cutoff):
            q[3, 1] = (1. - probability) * success_target - probability * COST
        elif probability == .5 and cutoff <= (success_target + minimum) / 2.:
            q[3, 1] = (success_target - minimum) / 2.
        else:
            def score(location):
                if law == "constant":
                    terminal = _clip(COST + location, cutoff)
                else:
                    terminal = quadrature_cap(location, cutoff, signed=True)
                return (1. - probability) * _clip(success_target - location, cutoff) - probability * terminal

            q[3, 1] = _bisect(score, -2. * COST, success_target)
        if np.max(np.abs(q - old)) <= 1e-12:
            return q, iteration
    raise RuntimeError("full population Bellman iteration did not converge")


def _candidate(success_fraction, offset, linear_fraction, safe_reward):
    safe_value = safe_reward / (1. - GAMMA)
    q_safe = (success_fraction * (SUCCESS_REWARD + GAMMA * safe_value) - offset) / (
        success_fraction + linear_fraction
    )
    q_advance = (success_fraction * SUCCESS_REWARD - offset) / (
        (1. - CYCLE) * success_fraction + linear_fraction
    )
    return np.where(q_safe <= safe_value / DELAY, q_safe, q_advance)


def _list_inputs(severities, retained):
    events = np.asarray(severities, dtype=np.float64)
    keep = np.asarray(retained, dtype=bool)
    if events.ndim < 1 or keep.ndim < 2 or events.shape[-1] != keep.shape[-1]:
        raise ValueError("expected one severity per event and one retained mask per head")
    return np.broadcast_arrays(events[..., None, :], keep)


def _retained_means(events, keep):
    counts = keep.sum(axis=-1)
    means = (np.where(keep, events, 0.) / np.maximum(1, counts)[..., None]).sum(axis=-1)
    return np.where(counts > 0, means, np.nan)


def retained_means(severities, retained) -> np.ndarray:
    """Compute a mean for each nonempty retained event list in solver precision."""
    return _retained_means(*_list_inputs(severities, retained))


def scalar_empirical_q(severities, successes: int, cutoff: float, *, safe_reward=SAFE_REWARD) -> float:
    """Solve the full signed score by interpolating its piecewise-linear roots."""
    _check_cutoff(cutoff)
    costs = np.asarray(severities, dtype=np.float64)
    if costs.ndim != 1 or not np.isfinite(costs).all() or np.any(costs <= 0.) or successes < 0:
        return np.nan
    total = successes + costs.size
    if total == 0:
        return np.nan
    safe_value = float(safe_reward) / (1. - GAMMA)
    if successes == costs.size:
        midpoint = _equal_outcome_midpoint(float(costs.min()), cutoff, safe_value)
        if midpoint is not None:
            return midpoint
    if math.isinf(cutoff):
        def score(q):
            success = SUCCESS_REWARD + GAMMA * max(safe_value, DELAY * q) - q
            return (successes / total) * success - math.fsum((costs + q) / total)
    else:
        def score(q):
            success = SUCCESS_REWARD + GAMMA * max(safe_value, DELAY * q) - q
            clipped = np.clip(-costs - q, -cutoff, cutoff) / cutoff
            # Fsum over both outcomes gives exact cancellation on a flat score.
            return math.fsum([_clip(success, cutoff) / cutoff] * successes + clipped.tolist())

    lower = -float(costs.max(initial=0.))
    upper = max(SUCCESS_REWARD + GAMMA * safe_value, Q_MAX)
    tie = safe_value / DELAY
    edges = [lower, upper, tie]
    if math.isfinite(cutoff):
        for target_residual in (-cutoff, cutoff):
            at_safe = SUCCESS_REWARD + GAMMA * safe_value - target_residual
            at_advance = (SUCCESS_REWARD - target_residual) / (1. - CYCLE)
            edges.append(at_safe if at_safe <= tie else at_advance)
        edges.extend(-float(cost) + sign * cutoff for cost in costs for sign in (-1., 1.))
    knots = sorted({edge for edge in edges if lower <= edge <= upper})
    scores = [score(knot) for knot in knots]
    zeroes = [knot for knot, value in zip(knots, scores) if value == 0.]
    if zeroes:
        return zeroes[0] / 2. + zeroes[-1] / 2.
    for left, right, start, end in zip(knots, knots[1:], scores, scores[1:]):
        if start > 0. > end:
            weight = start / (start - end) if math.isfinite(start - end) else (
                (start / 2.) / (start / 2. - end / 2.)
            )
            return (1. - weight) * left + weight * right
    # The true endpoint root can numerically miss zero by a rounding unit.
    return lower if scores[0] < 0. else upper


def _solve_retained(events, keep, successes, cutoff, safe_reward, supported):
    _check_cutoff(cutoff)
    safe_reward = float(safe_reward)
    counts = keep.sum(axis=-1)
    successes = np.broadcast_to(np.asarray(successes), counts.shape)
    if not np.isfinite(successes).all() or np.any(successes < 0) or np.any(successes != np.floor(successes)):
        raise ValueError("success counts must be finite nonnegative integers")
    valid = (successes + counts > 0) & ~np.any(keep & (~np.isfinite(events) | (events <= 0.)), axis=-1)
    if supported is not None:
        valid &= np.broadcast_to(np.asarray(supported, dtype=bool), valid.shape)
    total = np.maximum(1, successes + counts)
    success_fraction = successes / total
    events = np.where(keep & valid[..., None], events, 0.)
    if math.isinf(cutoff):
        offset = (events / total[..., None]).sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = _candidate(success_fraction, offset, counts / total, safe_reward)
        return np.where(valid & np.isfinite(q), q, np.nan)

    # With an unclipped success residual and nonpositive terminal residuals,
    # solve each linear segment. The score is decreasing and convex, so a
    # tangent-root iteration from below cannot skip the root.
    frac = np.where(valid & (successes > 0), success_fraction, 1.)
    upper = max(SUCCESS_REWARD + GAMMA * safe_reward / (1. - GAMMA), Q_MAX)
    offset = (np.where(keep, np.minimum(cutoff, events + upper), 0.) / total[..., None]).sum(axis=-1)
    q = _candidate(frac, offset, 0., safe_reward)
    for _ in range(events.shape[-1] + 3):
        uncapped = keep & (events + q[..., None] < cutoff)
        shift = (np.where(keep, np.where(uncapped, events, cutoff), 0.) / total[..., None]).sum(axis=-1)
        updated = _candidate(frac, shift, uncapped.sum(axis=-1) / total, safe_reward)
        if np.array_equal(q, updated):
            break
        q = updated
    value = np.maximum(safe_reward / (1. - GAMMA), DELAY * q)
    success_error = SUCCESS_REWARD + GAMMA * value - q
    terminal = events + q[..., None]
    terminal_sum = (np.where(keep, np.minimum(terminal, cutoff), 0.) / total[..., None]).sum(axis=-1)
    quadratic_error = np.abs(success_fraction * success_error - terminal_sum)
    roundoff = 32. * np.finfo(np.float64).eps * np.maximum(1., np.abs(q))
    fast = (
        (successes > 0) & np.isfinite(q) & (np.abs(success_error) < cutoff - roundoff)
        & ~np.any(keep & (terminal < -roundoff[..., None]), axis=-1)
        & (quadratic_error <= roundoff)
    )
    q = np.asarray(np.where(valid, q, np.nan))
    for index in np.argwhere(valid & ~fast):
        key = tuple(index)
        q[key] = scalar_empirical_q(events[key][keep[key]], int(successes[key]), cutoff, safe_reward=safe_reward)
    return q


def empirical_q(severities, retained, successes, cutoff: float, *, safe_reward=SAFE_REWARD, supported=None):
    """Solve final Q for shared event lists and per-head masks and success counts."""
    return _solve_retained(*_list_inputs(severities, retained), successes, cutoff, safe_reward, supported)


def head_mean_q(severities, retained, successes, cutoff: float, *, safe_reward=SAFE_REWARD, supported=None):
    """Give each retained event its own head's realized severity mean."""
    events, keep = _list_inputs(severities, retained)
    finite = ~np.any(keep & (~np.isfinite(events) | (events <= 0.)), axis=-1)
    support = finite if supported is None else finite & supported
    means = np.broadcast_to(_retained_means(events, keep)[..., None], events.shape)
    return _solve_retained(means, keep, successes, cutoff, safe_reward, support)


def true_policy_values(probability: float, law: str) -> np.ndarray:
    """Evaluate all sixteen policies against the specified true transition model."""
    _check_population(probability, law)
    game = make_cliff_trap(catastrophe_prob=probability, loss_distribution=law)
    return np.stack([
        linear_policy_values(game, np.asarray(actions))[:4]
        for actions in product((0, 1), repeat=4)
    ])


def population_rows() -> list[dict]:
    """Export population checks with eight-entry agreement and true-game scores."""
    rows = []
    for probability, cutoff, law in product((0., .010, .020), (1., 14., 20., 1e8, np.inf), LAWS):
        q = population_q(probability, cutoff, law)
        numeric, iterations = numerical_population_q(probability, cutoff, law)
        q_error = float(np.max(np.abs(q - numeric)))
        if q_error > 3e-10:
            raise ValueError(f"independent population Q differs by {q_error}")
        values = true_policy_values(probability, law)
        policy = advances(q[:, 1] - q[:, 0])
        policy_index = sum(int(action) << shift for action, shift in zip(policy, (3, 2, 1, 0)))
        optimal = np.flatnonzero(np.all(np.abs(values - values.max(axis=0)) < IDEAL_TIE_ATOL, axis=1))
        if law == "pareto":
            cap_error = abs(pareto_cap(Z, cutoff) - quadrature_cap(Z, cutoff))
            terminal = quadrature_cap(float(q[3, 1]), cutoff, signed=True)
            if cap_error > 2e-12:
                raise ValueError(f"independent cap integral differs by {cap_error}")
        else:
            cap_error = 0.
            terminal = _clip(COST + float(q[3, 1]), cutoff)
        values_at_q = q.max(axis=-1)
        success_error = SUCCESS_REWARD + GAMMA * values_at_q[0] - q[3, 1]
        score_errors = [
            np.max(np.abs(SAFE_REWARD + GAMMA * values_at_q[0] - q[:, 0])),
            np.max(np.abs(GAMMA * values_at_q[1:] - q[:3, 1])),
            abs((1. - probability) * _clip(success_error, cutoff) - probability * terminal),
        ]
        fixed_score_error = float(max(score_errors))
        if fixed_score_error > 2e-12:
            raise ValueError(f"population solution has active score residual {fixed_score_error}")
        rows.append({
            "probability": probability,
            "cutoff": cutoff if np.isfinite(cutoff) else "mse",
            "law": law,
            "candidate_tie_score": tie_score(probability, cutoff, law),
            "switch_probability": switch_probability(cutoff, law),
            "start_gap": float(q[0, 1] - q[0, 0]),
            "start_action": "advance" if policy[0] else "safe",
            "ideal_policy": f"{policy_index:04b}",
            "true_game_start_value": float(values[policy_index, 0]),
            "true_game_start_policy_loss": float(values[:, 0].max() - values[policy_index, 0]),
            "true_game_optimal_policy": f"{optimal[0]:04b}",
            "max_independent_q_difference": q_error,
            "independent_cap_error_at_tie": cap_error,
            "max_active_score_residual": fixed_score_error,
            "bellman_iterations": iterations,
        })
    return rows


def validate_empirical() -> dict:
    """Check distinct signed-score regimes before running vector simulations."""
    lists = ([], [MINIMUM, 10., 40.], [10.], [1e25, 1e25], [7., 50., 100.], [1e-6, 1e-5, 20.])
    sizes = (400, 395, 1, 0, 1, 2)
    max_absolute = 0.
    max_relative = 0.
    max_score_error = 0.
    cases = 0
    for costs, successes in zip(lists, sizes):
        mask = np.ones((1, len(costs)), dtype=bool)
        for cutoff in (1., 14., 20., 1e8, np.inf):
            scalar = scalar_empirical_q(costs, successes, cutoff)
            fast = empirical_q(costs, mask, [successes], cutoff)[0]
            np.testing.assert_allclose(fast, scalar, rtol=4e-15, atol=4e-13)
            max_absolute = max(max_absolute, abs(float(fast) - scalar))
            max_relative = max(max_relative, abs(float(fast) - scalar) / max(1., abs(scalar)))
            success = SUCCESS_REWARD + GAMMA * max(S, DELAY * fast) - fast
            terminal = np.clip(-np.asarray(costs) - fast, -cutoff, cutoff)
            score = abs(successes * _clip(success, cutoff) + math.fsum(terminal)) / (successes + len(costs))
            scaled_score = score / max(1., abs(fast))
            if scaled_score > 2e-13:
                raise ValueError(f"empirical solution has scaled terminal score residual {scaled_score}")
            max_score_error = max(max_score_error, float(scaled_score))
            cases += 1
    return {"independent_signed_score_cases": cases,
            "max_absolute_q_difference": max_absolute, "max_scaled_q_difference": max_relative,
            "max_scaled_score_error": max_score_error}
