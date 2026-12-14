"""Training-free fixed-mean Pareto resolution for the frozen 04B masks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product
from math import exp, lgamma, log, log1p

import numpy as np

from src.cliff_trap_boundary_e import (
    advances,
    empirical_q,
    head_mean_q,
    head_q,
    true_policy_values,
)
from src.envs.tabular_mdps import make_cliff_trap


REFERENCE_SEED = 786041
ANALYSIS_ENTROPY = 786042
RESERVED_04E2_ENTROPY = 2026121404020201
REFERENCE_DRAWS = 20_000
SUPPLEMENT_DRAWS = 4_096
C_MIN = 20 / 3
BLOCKS = range(10)
CUTOFFS = (1.0, 14.0, 20.0, np.inf)
HAZARD_ROWS = 800
OTHER_ROWS = 200
N_HEADS = 10
MASK_P = .5
TIE_ATOL = 1e-10
STREAM_NAMES = (
    'archived_nested_extension',
    'fixed_list_severities', 'fixed_list_masks',
    'random_list_severities', 'random_list_masks',
    'natural_counts', 'natural_severities', 'natural_masks',
)


@dataclass(frozen=True)
class InputLists:
    """Rows of severities paired with fixed or row-varying masks and counts."""

    severities: np.ndarray
    retained: np.ndarray
    successes: np.ndarray
    supported: np.ndarray

    def take(self, rows: slice) -> InputLists:
        return InputLists(
            self.severities[rows],
            self.retained[rows] if self.retained.ndim == 3 else self.retained,
            self.successes[rows] if self.successes.ndim == 2 else self.successes,
            self.supported[rows] if self.supported.ndim == 2 else self.supported,
        )


@dataclass(frozen=True)
class Readout:
    gap: np.ndarray
    policy: np.ndarray


@dataclass(frozen=True)
class Paired:
    constant: Readout
    pareto: Readout
    head_mean_gap: np.ndarray
    precision: dict[str, int | float]


def _losses(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    return C_MIN * (1 + rng.pareto(3, size=shape))


def _blocks_rng(root: np.random.SeedSequence) -> list[np.random.Generator]:
    return [np.random.default_rng(child) for child in root.spawn(len(BLOCKS))]


def _streams() -> dict[str, list[np.random.Generator]]:
    return dict(zip(STREAM_NAMES, map(_blocks_rng, np.random.SeedSequence(ANALYSIS_ENTROPY).spawn(len(STREAM_NAMES))),
                    strict=True))


def _stream_settings() -> dict:
    return {
        'numpy': np.__version__,
        'bit_generator': 'PCG64 via numpy.random.default_rng',
        'reference': {
            'seed': REFERENCE_SEED,
            'blocks_in_order': list(BLOCKS),
            'draws_per_block': REFERENCE_DRAWS,
            'call': '(20/3) * (1 + rng.pareto(3, size=(20000, 8)))',
            'dtype': 'float64',
            'event_order': 'first eight entries in the original forced-event permutation',
            'intervening_draws': False,
        },
        'supplements': {
            'draws_per_block': SUPPLEMENT_DRAWS,
            'analysis_seed_sequence_entropy': ANALYSIS_ENTROPY,
            'seed_sequence_path': 'root.spawn(8)[purpose_index].spawn(10)[block]',
            'purpose_indices': {name: i for i, name in enumerate(STREAM_NAMES)},
            'cutoffs': ['1', '14', '20', 'mse'],
            'archived': 'first 4096 reference draws per block, plus independent columns 9–16 for k=16',
            'fixed_list': 'one 16-event list per block, first eight reused at k=8, 4096 new masks per list',
            'random_list': '4096 16-event lists and independent new masks per block, nested k values',
            'ordinary_mask': 'iid Bernoulli(.5) event retention plus Binomial remaining successes and other pair counts',
            'natural': 'Binomial(800,.010) counts, independent severities and masks conditionally on those counts',
            'secondary_counting_unit': 'coupled severity-list and/or mask replicate within a block',
        },
        'reserved_04E2': {
            'entropy': RESERVED_04E2_ENTROPY,
            'severity_spawn_key': ['block'],
            'draw_specification_if_chosen': '(20/3) * (1 + default_rng(child).pareto(3, size=8))',
            'streams_instantiated': False,
            'severity_draws_inspected': False,
        },
    }


def _readout(final_q: np.ndarray, *, safe_reward: float = .2, q_dtype=None) -> Readout:
    values = head_q(final_q, safe_reward=safe_reward)[..., :4, :]
    if q_dtype is not None:
        values = values.astype(q_dtype)
    mean_q = values.mean(axis=-3)
    gaps = mean_q[..., 1] - mean_q[..., 0]
    policy_code = advances(gaps) @ np.array([8, 4, 2, 1])
    return Readout(gaps[..., 0], np.where(np.isfinite(gaps).all(axis=-1), policy_code, -1))


def _solve(lists: InputLists, cutoff: float, **kwargs) -> np.ndarray:
    return empirical_q(lists.severities, lists.retained, lists.successes, cutoff,
                       supported=lists.supported, **kwargs)


def _join(readouts: list[Readout]) -> Readout:
    return Readout(np.concatenate([item.gap for item in readouts]),
                   np.concatenate([item.policy for item in readouts]))


def _paired(lists: InputLists, cutoff: float, batch_size: int, *, precision: bool = False) -> Paired:
    n, k = lists.severities.shape
    constant, pareto, mean_gaps = [], [], []
    f32_counts = dict(reward_gap_action_changes=0, reward_gap_raw_sign_changes=0,
                      reward_gap_nonfinite=0, reward_delta_raw_sign_changes=0,
                      reward_delta_tolerance_sign_changes=0, reward_rounded_nonfinite=0,
                      float32_q_action_changes=0, float32_q_raw_sign_changes=0,
                      float32_q_nonfinite=0, constant_reward_gap_action_changes=0,
                      constant_reward_gap_raw_sign_changes=0, constant_reward_gap_nonfinite=0,
                      reward_gap_max_abs_difference=0., float32_q_max_abs_difference=0.)
    for start in range(0, n, batch_size):
        items = lists.take(slice(start, start + batch_size))
        control = InputLists(np.full((len(items.severities), k), 10.), items.retained,
                             items.successes, items.supported)
        control_readout = _readout(_solve(control, cutoff))
        variable_q = _solve(items, cutoff)
        variable_readout = _readout(variable_q)
        constant.append(control_readout)
        pareto.append(variable_readout)
        replaced = head_mean_q(items.severities, items.retained, items.successes, cutoff,
                               supported=items.supported)
        mean_gaps.append(_readout(replaced).gap)
        if np.isinf(cutoff):
            np.testing.assert_allclose(variable_q, replaced, rtol=2e-14, atol=2e-12, equal_nan=True)
        if precision:
            safe32 = float(np.float32(.2))
            with np.errstate(over='ignore'):
                rounded = (-items.severities).astype(np.float32).astype(np.float64) * -1
            rounded_input = InputLists(rounded, items.retained, items.successes, items.supported)
            quantized_q = _solve(rounded_input, cutoff, safe_reward=safe32)
            quantized = _readout(quantized_q, safe_reward=safe32)
            control_g = _readout(_solve(control, cutoff, safe_reward=safe32), safe_reward=safe32).gap
            stored_q = _readout(quantized_q, safe_reward=safe32, q_dtype=np.float32)
            base_g, var_g = control_readout.gap, variable_readout.gap
            delta = var_g - base_g
            delta32 = quantized.gap - control_g
            for prefix, before, after in (
                ('reward_gap', var_g, quantized.gap),
                ('float32_q', var_g, stored_q.gap),
                ('constant_reward_gap', base_g, control_g),
            ):
                defined = np.isfinite(before) & np.isfinite(after)
                f32_counts[f'{prefix}_nonfinite'] += int(np.count_nonzero(~np.isfinite(after)))
                f32_counts[f'{prefix}_action_changes'] += int(np.count_nonzero(defined & (advances(before) != advances(after))))
                f32_counts[f'{prefix}_raw_sign_changes'] += int(np.count_nonzero(defined & (np.sign(before) != np.sign(after))))
                if f'{prefix}_max_abs_difference' in f32_counts:
                    f32_counts[f'{prefix}_max_abs_difference'] = max(
                        f32_counts[f'{prefix}_max_abs_difference'],
                        float(np.max(np.abs(before[defined] - after[defined]), initial=0.)))
            valid_delta = np.isfinite(delta) & np.isfinite(delta32)
            f32_counts['reward_delta_raw_sign_changes'] += int(np.count_nonzero(valid_delta & (np.sign(delta) != np.sign(delta32))))
            f32_counts['reward_delta_tolerance_sign_changes'] += int(np.count_nonzero(
                valid_delta & (_sign_atol(delta) != _sign_atol(delta32))))
            f32_counts['reward_rounded_nonfinite'] += int(np.count_nonzero(~np.isfinite(rounded)))
    return Paired(_join(constant), _join(pareto), np.concatenate(mean_gaps), f32_counts if precision else {})


def _sign_atol(values: np.ndarray) -> np.ndarray:
    return (values > TIE_ATOL).astype(int) - (values < -TIE_ATOL)


def _signs(values: np.ndarray, prefix: str) -> dict:
    valid = values[np.isfinite(values)]
    signs = _sign_atol(valid)
    return {
        f'{prefix}_defined': valid.size,
        f'{prefix}_negative': int(np.count_nonzero(signs < 0)),
        f'{prefix}_zero': int(np.count_nonzero(signs == 0)),
        f'{prefix}_positive': int(np.count_nonzero(signs > 0)),
    }


def _describe(values: np.ndarray, prefix: str, *, quantiles: bool = False) -> dict:
    valid = values[np.isfinite(values)]
    result = _signs(valid, prefix)
    result.update({
        f'{prefix}_mean': float(valid.mean()) if valid.size else None,
        f'{prefix}_sd': float(valid.std(ddof=1)) if valid.size > 1 else None,
        f'{prefix}_mcse': float(valid.std(ddof=1) / np.sqrt(valid.size)) if valid.size > 1 else None,
    })
    if quantiles:
        labels = ('min', 'p05', 'median', 'p95', 'max')
        points = map(float, np.quantile(valid, [0, .05, .5, .95, 1])) if valid.size else [None] * len(labels)
        result.update({f'{prefix}_{key}': val for key, val in zip(labels, points, strict=True)})
    return result


def _binomial_tail(n: int, k: int, p: float, *, lower: bool) -> float:
    """Sum a tail away from the mode using adjacent probability ratios."""
    log_point = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * log(p) + (n - k) * log1p(-p)
    point = exp(log_point)
    total = point
    if lower:
        odds = (1 - p) / p
        for at in range(k, 0, -1):
            point *= (at / (n - at + 1)) * odds
            total += point
            if point <= 1e-16 * total:
                break
    else:
        odds = p / (1 - p)
        for at in range(k, n):
            point *= ((n - at) / (at + 1)) * odds
            total += point
            if point <= 1e-16 * total:
                break
    return total


def clopper_pearson(k: int, n: int, alpha: float = .05) -> tuple[float, float]:
    """Two-sided exact binomial limits, up to bisection and tail rounding."""
    if n <= 0 or not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError('require 0 <= k <= n, n > 0 and 0 < alpha < 1')
    if k == 0:
        return 0., 1 - (alpha / 2)**(1 / n)
    if k == n:
        return (alpha / 2)**(1 / n), 1.
    target = alpha / 2
    low, high = 0., k / n
    for _ in range(48):
        mid = (low + high) / 2
        if _binomial_tail(n, k, mid, lower=False) >= target:
            high = mid
        else:
            low = mid
    lo = low
    low, high = k / n, 1.
    for _ in range(48):
        mid = (low + high) / 2
        if _binomial_tail(n, k, mid, lower=True) >= target:
            low = mid
        else:
            high = mid
    return lo, high


def poisson_binomial(probabilities) -> np.ndarray:
    """Mass function for the count of independent block events."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError('expected one vector of probabilities in [0, 1]')
    out = np.ones(1)
    for prob in probs:
        out = np.convolve(out, [1 - prob, prob])
    np.testing.assert_allclose(out.sum(), 1., rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.arange(len(out)) @ out, probs.sum(), rtol=0, atol=1e-13)
    return out


def _poisson_events(probabilities) -> np.ndarray:
    distribution = poisson_binomial(probabilities)
    return np.r_[distribution[:2], distribution[2:].sum()]


def _poisson_with_uncertainty(rows: list[dict]) -> dict:
    rates = [row['safe_to_advance_conditional_rate'] for row in rows]
    box = [row['simultaneous_rate_limits'] for row in rows]
    if any(rate is None for rate in rates):
        return {'defined': False, 'reason': 'at least one block lacks a defined safe constant control'}
    corners = np.stack([_poisson_events(vertex) for vertex in product(*box)])
    mass = poisson_binomial(rates)
    return {
        'defined': True,
        'probabilities': dict(zip(('zero', 'one', 'two_or_more'), map(float, _poisson_events(rates)), strict=True)),
        'pmf': mass.tolist(), 'mass': float(mass.sum()),
        'mean': float(np.arange(len(mass)) @ mass), 'sum_block_rates': float(sum(rates)),
        'simultaneous_95_percent_mc_limits': {
            key: [float(corners[:, idx].min()), float(corners[:, idx].max())]
            for idx, key in enumerate(('zero', 'one', 'two_or_more'))
        },
        'method': 'all vertices of a Bonferroni exact block interval box, with analytical zeros fixed',
    }


@cache
def _policy_lookup(probability: float, law: str) -> tuple[np.ndarray, np.ndarray, float]:
    values = true_policy_values(probability, law)
    best = np.max(values, axis=0)
    game = make_cliff_trap(catastrophe_prob=probability, loss_distribution=law)
    q = game.R_mean[0] + game.gamma * (game.P[0, :, :4] @ best)
    return values[:, 0], np.maximum(0, best[0] - q), float(best[0])


def _own_game(readout: Readout, p: float, law: str) -> dict:
    lookup, action_regrets, best = _policy_lookup(p, law)
    known = readout.policy >= 0
    policies = readout.policy[known]
    if not policies.size:
        return {f'{law}_{key}': None for key in ('policy_start_value_mean', 'policy_loss_mean', 'policy_loss_max',
                                                  'start_action_regret_mean', 'nonoptimal_start_count')}
    values = lookup[policies]
    regrets = action_regrets[policies >> 3]
    return {
        f'{law}_policy_start_value_mean': float(values.mean()),
        f'{law}_policy_loss_mean': float(np.maximum(0, best - values).mean()),
        f'{law}_policy_loss_max': float(np.maximum(0, best - values).max()),
        f'{law}_start_action_regret_mean': float(regrets.mean()),
        f'{law}_nonoptimal_start_count': int(np.count_nonzero(regrets > 1e-8)),
    }


def _switch_counts(paired: Paired) -> dict:
    before, after = paired.constant.gap, paired.pareto.gap
    valid = np.isfinite(before) & np.isfinite(after)
    a, b = advances(before), advances(after)
    all_rows = before.size
    result = {
        'total_count': all_rows,
        'defined_count': int(valid.sum()),
        'undefined_count': int((~valid).sum()),
        'constant_safe_count': int((valid & ~a).sum()),
        'constant_advance_count': int((valid & a).sum()),
    }
    for direction, denominator, switched in (('safe_to_advance', valid & ~a, b), ('advance_to_safe', valid & a, ~b)):
        count, conditional_n = int((denominator & switched).sum()), int(denominator.sum())
        rate = count / conditional_n if conditional_n else None
        result.update({
            f'{direction}_count': count,
            f'{direction}_all_draw_rate': count / all_rows,
            f'{direction}_all_draw_mcse': float(np.sqrt((count / all_rows) * (1 - count / all_rows) / all_rows)),
            f'{direction}_conditional_n': conditional_n,
            f'{direction}_conditional_rate': rate,
            f'{direction}_conditional_mcse': float(np.sqrt(rate * (1 - rate) / conditional_n)) if conditional_n else None,
        })
    return result


def _summarize(paired: Paired, p: float, *, quantiles: bool = False) -> dict:
    base, variable, replaced = paired.constant.gap, paired.pareto.gap, paired.head_mean_gap
    mean_shift = replaced - base
    variation = variable - replaced
    change = variable - base
    np.testing.assert_allclose(change, mean_shift + variation, rtol=0, atol=2e-15, equal_nan=True)
    return {
        **_switch_counts(paired),
        **_describe(base, 'constant_gap', quantiles=quantiles),
        **_describe(variable, 'pareto_gap', quantiles=quantiles),
        **_describe(change, 'delta_gap', quantiles=quantiles),
        **_describe(mean_shift, 'retained_mean_shift', quantiles=quantiles),
        **_describe(variation, 'variation_at_retained_mean', quantiles=quantiles),
        **_own_game(paired.constant, p, 'constant'),
        **_own_game(paired.pareto, p, 'pareto'),
        **paired.precision,
    }


def _archived_lists(severities, block, *, pooled: bool) -> InputLists:
    if pooled:
        return InputLists(severities, np.ones((1, block.k), dtype=bool), np.array([HAZARD_ROWS - block.k]),
                          np.ones(1, dtype=bool))
    return InputLists(severities, block.event_mask, block.successes, block.supported)


def _random_masks(rng, n: int, events: int, counts: np.ndarray):
    retention = rng.random((n, N_HEADS, events)) < MASK_P
    remaining = rng.binomial((HAZARD_ROWS - counts)[:, None], MASK_P, size=(n, N_HEADS))
    off_hazard = rng.binomial(OTHER_ROWS, MASK_P, size=(n, N_HEADS, 7))
    return retention, remaining, np.all(off_hazard > 0, axis=-1)


def _coupled_fixed_lists(rngs, block: int, n: int, random_severities: bool):
    design = 'random_list' if random_severities else 'fixed_list'
    random_rows = n if random_severities else 1
    full = np.broadcast_to(_losses(rngs[f'{design}_severities'][block], (random_rows, 16)), (n, 16))
    event_mask, remaining, off_hazard = _random_masks(rngs[f'{design}_masks'][block], n, 16, np.full(n, 16))
    for k in (8, 16):
        severity = full[:, :k]
        successes = remaining + event_mask[..., k:].sum(axis=-1)
        masked = InputLists(severity, event_mask[..., :k], successes, off_hazard)
        pooled = InputLists(severity, np.ones((1, k), dtype=bool), np.array([HAZARD_ROWS - k]),
                            np.ones(1, dtype=bool))
        yield k, masked, pooled, np.full(n, k)


def _natural_lists(rngs, block: int, n: int):
    counts = rngs['natural_counts'][block].binomial(HAZARD_ROWS, .01, size=n)
    capacity = int(counts.max())
    severities = _losses(rngs['natural_severities'][block], (n, capacity))
    retention, successes, off_hazard = _random_masks(rngs['natural_masks'][block], n, capacity, counts)
    event_exists = np.arange(capacity)[None, None, :] < counts[:, None, None]
    masked = InputLists(severities, retention & event_exists, successes, off_hazard)
    pooled = InputLists(severities, event_exists, (HAZARD_ROWS - counts)[:, None], np.ones(1, dtype=bool))
    return None, masked, pooled, counts


def _sample_stats(lists: InputLists, counts: np.ndarray) -> dict:
    sample_mean = np.divide(np.where(np.arange(lists.severities.shape[-1]) < counts[:, None],
                                    lists.severities, 0.).sum(axis=-1), counts,
                            out=np.full(counts.shape, np.nan), where=counts > 0)
    return {**_describe(sample_mean - 10, 'event_mean_minus_10', quantiles=True),
            'mean_realized_count': float(counts.mean()), 'zero_realized_count': int(np.count_nonzero(counts == 0)),
            'min_realized_count': int(counts.min()), 'max_realized_count': int(counts.max())}


def _cell_reference(paired: Paired, block, lists: InputLists, estimator: str) -> dict:
    cutoff = 14.
    smallest = InputLists(np.full((1, block.k), C_MIN), lists.retained, lists.successes, lists.supported)
    upper_gap = float(_readout(_solve(smallest, cutoff)).gap[0])
    defined_bound = np.isfinite(upper_gap)
    if defined_bound and np.any(paired.pareto.gap > upper_gap + 1e-12):
        raise AssertionError('a simulated gap exceeded its componentwise best case')
    row = {
        'block': block.block, 'k': block.k, 'p': block.p, 'cutoff': '14', 'estimator': estimator,
        'constant_gap': float(paired.constant.gap[0]), 'upper_gap': upper_gap if defined_bound else None,
        'analytically_impossible': bool(not advances(upper_gap)) if defined_bound else None,
        **_summarize(paired, block.p, quantiles=True),
        **_sample_stats(lists, np.full(lists.severities.shape[0], block.k)),
    }
    n, x = row['safe_to_advance_conditional_n'], row['safe_to_advance_count']
    row.update({'block_rate_limits': None, 'simultaneous_rate_limits': None, 'zero_upper_95': None,
                'zero_upper_95_familywise': None})
    if n:
        impossible = row['analytically_impossible']
        row['block_rate_limits'] = (0., 0.) if impossible else clopper_pearson(x, n)
        row['simultaneous_rate_limits'] = (0., 0.) if impossible else clopper_pearson(x, n, .05 / len(BLOCKS))
        if x == 0:
            row['zero_upper_95'] = 0. if impossible else 1 - .05**(1 / n)
            row['zero_upper_95_familywise'] = 0. if impossible else 1 - (.05 / len(BLOCKS))**(1 / n)
    return row


def _concat_pairs(parts: list[Paired]) -> Paired:
    return Paired(_join([part.constant for part in parts]), _join([part.pareto for part in parts]),
                  np.concatenate([part.head_mean_gap for part in parts]), {})


def _ten_block(parts: list[Paired]) -> dict:
    base = np.stack([part.constant.gap for part in parts]).mean(axis=0)
    variable = np.stack([part.pareto.gap for part in parts]).mean(axis=0)
    change = variable - base
    universally_defined = np.isfinite(base) & np.isfinite(variable)
    switch = _sign_atol(base) * _sign_atol(variable) < 0
    negative_to_positive = (_sign_atol(base) < 0) & (_sign_atol(variable) > 0)
    positive_to_negative = (_sign_atol(base) > 0) & (_sign_atol(variable) < 0)
    average = change[universally_defined].mean() if universally_defined.any() else 0.
    opposite = _sign_atol(change) * _sign_atol(average) < 0
    defined = int(universally_defined.sum())
    opposite_count = int(np.count_nonzero(universally_defined & opposite))
    return {
        'joint_replicates': int(base.size),
        'joint_defined': defined,
        'gap_sign_reversals': int(np.count_nonzero(universally_defined & switch)),
        'negative_gap_to_positive': int(np.count_nonzero(universally_defined & negative_to_positive)),
        'positive_gap_to_negative': int(np.count_nonzero(universally_defined & positive_to_negative)),
        'delta_opposite_to_design_mean': opposite_count,
        'delta_opposite_to_design_mean_rate': opposite_count / defined if defined else None,
        'joint_delta_zero_opposite_upper_95': 1 - .05**(1 / defined) if defined and not opposite_count else None,
        **_describe(change, 'joint_mean_delta', quantiles=True),
    }


def _stratified_mcse(parts: list[Paired], combined: dict) -> dict:
    """Propagate independent within-block errors, holding the block set fixed."""
    total = combined['total_count']
    result = {}
    for direction in ('safe_to_advance', 'advance_to_safe'):
        denominator = combined[f'{direction}_conditional_n']
        rate = combined[f'{direction}_conditional_rate']
        all_variance, ratio_variance = 0., 0.
        for part in parts:
            before, after = part.constant.gap, part.pareto.gap
            valid = np.isfinite(before) & np.isfinite(after)
            a, b = advances(before), advances(after)
            eligible = valid & (~a if direction == 'safe_to_advance' else a)
            switch = eligible & (b if direction == 'safe_to_advance' else ~b)
            n = switch.size
            if n > 1:
                all_variance += n * switch.var(ddof=1)
                if rate is not None:
                    # Linearized ratio estimator. Including the eligibility
                    # indicator retains covariance with the switch numerator.
                    ratio_variance += n * (switch.astype(float) - rate * eligible).var(ddof=1)
        result[f'{direction}_all_draw_mcse'] = float(np.sqrt(all_variance) / total)
        result[f'{direction}_conditional_mcse'] = float(np.sqrt(ratio_variance) / denominator) if denominator else None
    for key, values in (
        ('constant_gap', [part.constant.gap for part in parts]),
        ('pareto_gap', [part.pareto.gap for part in parts]),
        ('delta_gap', [part.pareto.gap - part.constant.gap for part in parts]),
        ('retained_mean_shift', [part.head_mean_gap - part.constant.gap for part in parts]),
        ('variation_at_retained_mean', [part.pareto.gap - part.head_mean_gap for part in parts]),
    ):
        finite = [row[np.isfinite(row)] for row in values]
        variance = sum(row.size * row.var(ddof=1) for row in finite if row.size > 1)
        n = sum(row.size for row in finite)
        result[f'{key}_mcse'] = float(np.sqrt(variance) / n) if n else None
    return result


def _across_blocks(parts: list[Paired], p: float) -> dict:
    combined = _summarize(_concat_pairs(parts), p, quantiles=True)
    averages = [_describe(part.pareto.gap - part.constant.gap, 'delta')['delta_mean'] for part in parts]
    valid_averages = [x for x in averages if x is not None]
    rates = [_switch_counts(part)['safe_to_advance_all_draw_rate'] for part in parts]
    combined.update({
        'block_mean_delta_sd': float(np.std(valid_averages, ddof=1)) if len(valid_averages) > 1 else None,
        'block_safe_to_advance_rate_sd': float(np.std(rates, ddof=1)),
        **_stratified_mcse(parts, combined),
        **_ten_block(parts),
    })
    return combined


def _cutoff_label(cutoff: float) -> str:
    return f'{cutoff:g}' if np.isfinite(cutoff) else 'mse'


def _diagnostic_checks(paired: Paired, cutoff: float) -> None:
    if np.isinf(cutoff):
        np.testing.assert_allclose(paired.pareto.gap, paired.head_mean_gap, rtol=0, atol=2e-12, equal_nan=True)


def simulate(blocks: dict, *, batch_size: int = 512) -> dict:
    """Run the frozen design and return only summary rows, with no raw draws."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if set(blocks) != {(block, k) for block in BLOCKS for k in (8, 16)}:
        raise ValueError('expected precisely the ten original paired 04B blocks')
    rng = np.random.default_rng(REFERENCE_SEED)
    rngs = _streams()
    reference_rows, archived_controls = [], []
    reference_parts = {label: [] for label in ('pooled', 'masked')}
    archive_parts = {}
    for number in BLOCKS:
        draws = _losses(rng, (REFERENCE_DRAWS, 8))
        short = draws[:SUPPLEMENT_DRAWS]
        nested = np.concatenate((short, _losses(rngs['archived_nested_extension'][number], (SUPPLEMENT_DRAWS, 8))), axis=1)
        for k, severities in ((8, short), (16, nested)):
            block = blocks[number, k]
            for label in ('pooled', 'masked'):
                pooled = label == 'pooled'
                if k == 8:
                    lists = _archived_lists(draws, block, pooled=pooled)
                    paired = _paired(lists, 14., batch_size, precision=True)
                    reference_parts[label].append(paired)
                    reference_rows.append(_cell_reference(paired, block, lists, label))
                controls = _archived_lists(severities, block, pooled=pooled)
                for cutoff in CUTOFFS:
                    if k == 8 and cutoff == 14:
                        continue
                    data = _paired(controls, cutoff, batch_size, precision=True)
                    _diagnostic_checks(data, cutoff)
                    control_key = (k, cutoff, label)
                    archive_parts.setdefault(control_key, []).append(data)
                    archived_controls.append({
                        'block': number, 'k': k, 'p': block.p, 'cutoff': _cutoff_label(cutoff), 'estimator': label,
                        **_summarize(data, block.p, quantiles=True),
                        **_sample_stats(controls, np.full(severities.shape[0], k)),
                    })
    reference_summary = {}
    for label, parts in reference_parts.items():
        rows = [row for row in reference_rows if row['estimator'] == label]
        rates = [row['safe_to_advance_all_draw_rate'] for row in rows]
        loo = [(sum(rates) - x) / (len(rates) - 1) for x in rates]
        gaps = [row['delta_gap_mean'] for row in rows if row['delta_gap_mean'] is not None]
        loo_gap = [(sum(gaps) - x) / (len(gaps) - 1) for x in gaps] if len(gaps) > 1 else []
        reference_summary[label] = {
            **_across_blocks(parts, .01),
            'leave_one_block_out_rates': loo,
            'leave_one_block_out_rate_range': [min(loo), max(loo)],
            'leave_one_block_out_mean_delta_gaps': loo_gap,
            'leave_one_block_out_mean_delta_gap_range': [min(loo_gap), max(loo_gap)] if loo_gap else None,
            'expected_switch_share_by_block': [x / sum(rates) if sum(rates) else 0. for x in rates],
            'poisson_binomial': _poisson_with_uncertainty(rows),
        }
    archived_control_summary = [
        {'k': k, 'p': k / HAZARD_ROWS, 'cutoff': _cutoff_label(cutoff), 'estimator': label,
         **_across_blocks(parts, k / HAZARD_ROWS)}
        for (k, cutoff, label), parts in archive_parts.items()
    ]
    random_blocks, random_designs = [], []
    for design in ('fixed_list', 'random_list', 'natural'):
        designs = {}
        for number in BLOCKS:
            cells = ([_natural_lists(rngs, number, SUPPLEMENT_DRAWS)] if design == 'natural' else
                     _coupled_fixed_lists(rngs, number, SUPPLEMENT_DRAWS, design == 'random_list'))
            for k, masked, pooled, counts in cells:
                probability = .01 if k is None else k / HAZARD_ROWS
                for label, inputs in (('pooled', pooled), ('masked', masked)):
                    sample = _sample_stats(inputs, counts)
                    for cutoff in CUTOFFS:
                        data = _paired(inputs, cutoff, batch_size)
                        _diagnostic_checks(data, cutoff)
                        key = k, probability, cutoff, label
                        designs.setdefault(key, []).append(data)
                        random_blocks.append({
                            'design': design, 'block': number, 'k': k, 'p': probability,
                            'cutoff': _cutoff_label(cutoff), 'estimator': label,
                            **_summarize(data, probability, quantiles=True), **sample,
                        })
        random_designs.extend(
            {'design': design, 'k': k, 'p': probability, 'cutoff': _cutoff_label(cutoff), 'estimator': label,
             **_across_blocks(parts, probability)}
            for (k, probability, cutoff, label), parts in designs.items()
        )
    return {
        'reference_blocks': reference_rows,
        'reference_summary': reference_summary,
        'archived_controls': archived_controls,
        'archived_control_summary': archived_control_summary,
        'random_designs': random_designs,
        'random_blocks': random_blocks,
        'stream_settings': _stream_settings(),
    }
