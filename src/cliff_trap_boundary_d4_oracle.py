"""Pre-fit true and clipped-backup references for the paired Cliff-Trap games."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np

from src.cliff_trap_boundary_b_design import head_probabilities
from src.cliff_trap_boundary_c_inputs import CReplay
from src.cliff_trap_boundary_c_metrics import IDEAL_ATOL, ORACLE_ATOL
from src.cliff_trap_boundary_d2_readouts import PolicyScores
from src.cliff_trap_boundary_d3_design import LABEL_SCORE_ATOL
from src.cliff_trap_boundary_numeric import linear_policy_values, solve_backup
from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay_eval import cliff_trap_policy_values


P = .005
GAMMA = .95
SAFE_REWARD = .2
SUCCESS_REWARD = 1.
COSTS = (10., 40.)
CUTOFFS = (1., 20., 64., None)
STATES = 4
S = SAFE_REWARD / (1 - GAMMA)
Z = S / GAMMA**3
A = SUCCESS_REWARD + GAMMA * S - Z
C_SWITCH = (1 - P) * A / P - Z
D_SWITCH_AT_40 = (1 - P) * A / P
TIE_BRACKET = .01
IDEAL_Q_CHECK_ATOL = 3e-10


@dataclass(frozen=True)
class IdealSolution:
    q: np.ndarray
    policy: str
    start_gap: float
    max_independent_q_error: float
    max_score_error: float


@dataclass(frozen=True)
class MaskedIdeal:
    q: np.ndarray
    supported: np.ndarray
    event_counts: np.ndarray
    hazard_counts: np.ndarray
    pair_counts: np.ndarray
    max_independent_q_error: float | None
    max_retained_score_error: float | None


def _game(cost: float, p: float):
    return make_cliff_trap(
        corridor_length=STATES, gamma=GAMMA, safe_reward=SAFE_REWARD,
        success_reward=SUCCESS_REWARD, catastrophe_prob=p, catastrophe_mean=cost,
        loss_distribution="constant",
    )


def _validate(cost: float, probability: float, cutoff: float | None) -> None:
    if not np.isfinite(cost) or cost <= 0 or not 0 <= probability <= 1:
        raise ValueError("cost must be finite and positive and probability must be in [0, 1]")
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("cutoff must be finite and positive, or None for the mean")


def tie_score(cost: float, probability: float, cutoff: float | None) -> float:
    """Target-minus-Q clipped score at the candidate start tie."""
    _validate(cost, probability, cutoff)
    limit = np.inf if cutoff is None else cutoff
    return (1 - probability) * min(A, limit) - probability * min(cost + Z, limit)


def ideal_policy(q: np.ndarray) -> str:
    """Report safe within the frozen 04D3 tolerance, preserving unrounded Q."""
    return "".join(map(str, ((q[:, 1] - q[:, 0]) > IDEAL_ATOL).astype(int)))


def _risk_location(success: float, cost: float, p: float, cutoff: float | None) -> float:
    weight = 1 - p
    if cutoff is None or p == .5 or max(p, weight) * (success + cost) <= cutoff:
        return weight * success - p * cost
    if p < .5:
        return success - cutoff * (p / weight)
    return -cost + cutoff * (weight / p)


def _closed_form_q(cost: float, p: float, cutoff: float | None) -> np.ndarray:
    # Any delayed safe reset discounts a positive reset value. The maximizing
    # start is either immediate safe or continuing through every corridor state.
    weight = 1 - p
    mean_cycle = GAMMA**3 * (weight * SUCCESS_REWARD - p * cost) / (1 - GAMMA**4 * weight)
    start = max(S, mean_cycle)
    if cutoff is not None and p < .5:
        success = SUCCESS_REWARD + GAMMA * start
        if weight * (success + cost) > cutoff:
            clipped_cycle = GAMMA**3 * (SUCCESS_REWARD - cutoff * (p / weight)) / (1 - GAMMA**4)
            start = max(S, clipped_cycle)
    q = np.empty((STATES, 2), dtype=np.float64)
    q[:, 0] = SAFE_REWARD + GAMMA * start
    q[STATES - 1, 1] = _risk_location(SUCCESS_REWARD + GAMMA * start, cost, p, cutoff)
    for state in range(STATES - 2, -1, -1):
        q[state, 1] = GAMMA * q[state + 1].max()
    return q


@lru_cache(maxsize=512)
def solve_ideal(cost: float, probability: float, cutoff: float | None) -> IdealSolution:
    """Compare the corridor solution with a separate clipped-score root solver."""
    _validate(cost, probability, cutoff)
    q = _closed_form_q(cost, probability, cutoff)
    numeric = solve_backup(probability, cutoff, game=_game(cost, probability))
    independent_error = float(np.max(np.abs(q - numeric.q[:STATES])))
    np.testing.assert_allclose(q, numeric.q[:STATES], rtol=0, atol=IDEAL_Q_CHECK_ATOL)
    if max(numeric.bellman_residual, numeric.score_residual) > 1e-11:
        raise ValueError("independent backup exceeded the 04A residual tolerance")
    q.setflags(write=False)
    return IdealSolution(q, ideal_policy(q), float(q[0, 1] - q[0, 0]), independent_error,
                         float(numeric.score_residual))


def solve_masked_ideal(source: CReplay, cost: float, cutoff: float | None) -> MaskedIdeal:
    """Average unique retained rows within each head's complete empirical game."""
    _validate(cost, P, cutoff)
    ds, masks = source.dataset, source.schedule.masks
    if ds.corridor_length != STATES or masks.shape[0] != ds.size or not np.isin(masks, (0, 1)).all():
        raise ValueError("expected one binary mask per replay row and head in the four-state game")
    hazard, event = ds.hazard_mask, ds.catastrophe_mask
    if np.any(event & ~hazard):
        raise ValueError("catastrophe outside the final advance action")
    pair_ids = ds.states * 2 + ds.actions
    head_pairs = np.stack([
        np.bincount(pair_ids[mask], minlength=2 * STATES).reshape(STATES, 2)
        for mask in masks.T.astype(bool)
    ])
    supported = (head_pairs > 0).all(axis=(1, 2))
    hazard_counts = masks[hazard].sum(axis=0, dtype=int)
    event_counts = masks[event].sum(axis=0, dtype=int)
    rates = head_probabilities(event_counts, hazard_counts)
    q = np.full(head_pairs.shape, np.nan, dtype=np.float64)
    score_max, independent_max = [], []
    rewards = ds.rewards.astype(np.float64)
    rewards[event] = -cost
    limit = np.inf if cutoff is None else cutoff
    for head in np.flatnonzero(supported):
        result = solve_ideal(cost, float(rates[head]), cutoff)
        q[head] = result.q
        values = result.q.max(axis=1)
        targets = rewards.copy()
        targets[~event] += GAMMA * values[ds.next_states[~event]]
        error = targets - result.q[ds.states, ds.actions]
        retained = masks[:, head].astype(bool)
        sums = np.bincount(pair_ids[retained], weights=np.clip(error[retained], -limit, limit),
                           minlength=2 * STATES)
        scores = sums / head_pairs[head].ravel()
        np.testing.assert_allclose(scores, 0., rtol=0, atol=LABEL_SCORE_ATOL)
        score_max.append(float(np.max(np.abs(scores))))
        independent_max.append(result.max_independent_q_error)
    return MaskedIdeal(q, supported, event_counts, hazard_counts, head_pairs,
                       max(independent_max, default=None), max(score_max, default=None))


def verify_transitions() -> dict:
    """Audit every deterministic path and both branches of the sampled hazard."""
    transitions = []
    rng = np.random.default_rng(404)
    for cost in COSTS:
        expected = _game(cost, P)
        np.testing.assert_array_equal(expected.init_dist, [1., 0., 0., 0., 0.])
        np.testing.assert_array_equal(expected.terminal_mask, [False] * STATES + [True])
        for p in (0., 1.):
            game = _game(cost, p)
            deterministic = (
                [(state, 0, (0, SAFE_REWARD, False)) for state in range(STATES)]
                + [(state, 1, (state + 1, 0., False)) for state in range(STATES - 1)]
                + [(STATES - 1, 1, (0, SUCCESS_REWARD, False) if p == 0. else (STATES, -cost, True))]
                + [(STATES, action, (STATES, 0., True)) for action in range(2)]
            )
            for state, action, path in deterministic:
                if game.sample_step(state, action, rng) != path:
                    raise ValueError("unexpected sample transition on a deterministic path")
                np.testing.assert_array_equal(np.flatnonzero(game.P[state, action]), [path[0]])
                np.testing.assert_equal(game.R_mean[state, action], path[1])
                transitions.append({"cost": cost, "forced_probability": p, "state": state, "action": action,
                                    "next_state": path[0], "reward": path[1], "terminal": path[2]})
        np.testing.assert_array_equal(expected.P[STATES - 1, 1], [1 - P, 0., 0., 0., P])
        np.testing.assert_equal(expected.R_mean[STATES - 1, 1], (1 - P) * SUCCESS_REWARD - P * cost)
    return {"true_probability": P, "verified_transition_cases": transitions,
            "checked_sampler_paths": len(transitions)}


def true_policy_oracles() -> tuple[dict[float, PolicyScores], list[dict]]:
    """Solve 16 policies in each of the two games and three cases around the tie."""
    oracles, rows = {}, []
    cases = (("cost10", COSTS[0]), ("cost40", COSTS[1]), ("below_tie", C_SWITCH - TIE_BRACKET),
             ("tie", C_SWITCH), ("above_tie", C_SWITCH + TIE_BRACKET))
    for case, cost in cases:
        game = _game(cost, P)
        values, checked = {}, {}
        for actions in product((0, 1), repeat=STATES):
            key, action_array = "".join(map(str, actions)), np.asarray(actions)
            values[key] = linear_policy_values(game, action_array)
            checked[key] = cliff_trap_policy_values(game, action_array)
            np.testing.assert_allclose(values[key], checked[key], rtol=0, atol=ORACLE_ATOL)
        optimum = np.stack(list(values.values())).max(axis=0)
        q = game.R_mean + game.gamma * (game.P @ optimum)
        q_independent = solve_ideal(cost, P, None).q
        np.testing.assert_allclose(q[:STATES], q_independent, rtol=0, atol=ORACLE_ATOL)
        start = float(optimum[0])
        gap = float(q[0, 1] - q[0, 0])
        implied_gap_sign = 0 if abs(gap) <= ORACLE_ATOL else int(np.sign(gap))
        expected_gap_sign = {"cost10": 1, "cost40": -1, "below_tie": 1, "tie": 0, "above_tie": -1}
        if implied_gap_sign != expected_gap_sign[case]:
            raise ValueError(f"unexpected true-game start at {case}")
        oracles[cost] = PolicyScores({key: float(v[0]) for key, v in values.items()}, start, q[0])
        for key, policy_values in values.items():
            rows.append({
                "cost": cost, "p": P, "oracle_case": case, "policy": key,
                "linear_start_value": float(policy_values[0]), "recurrence_start_value": float(checked[key][0]),
                "optimal_value": start, "optimal_q_safe": float(q[0, 0]), "optimal_q_advance": float(q[0, 1]),
                "policy_loss": max(0., start - float(policy_values[0])),
                **{f"linear_value_state{state}": float(value) for state, value in enumerate(policy_values)},
                **{f"recurrence_value_state{state}": float(value) for state, value in enumerate(checked[key])},
            })
    np.testing.assert_allclose(C_SWITCH, 22.1193760023, atol=1e-9, rtol=0)
    np.testing.assert_allclose(D_SWITCH_AT_40, 26.7847791223, atol=1e-9, rtol=0)
    for cost, check in zip(COSTS, (4.2740690468, 3.5956453885), strict=True):
        scores = oracles[cost].values_by_policy
        np.testing.assert_allclose(scores["1111"], check, atol=1e-9, rtol=0)
        np.testing.assert_allclose(scores["0000"], 4., atol=ORACLE_ATOL, rtol=0)
    return oracles, rows


def _q_fields(q: np.ndarray) -> dict:
    return {f"q_{state}_{action}": float(q[state, action]) if np.isfinite(q[state, action]) else None
            for state, action in product(range(STATES), (0, 1))}


def _ideal_fields(q: np.ndarray, supported: bool) -> dict:
    policy = ideal_policy(q) if supported else None
    return {"policy": policy, "start_action": int(policy[0]) if policy is not None else None,
            "start_gap": float(q[0, 1] - q[0, 0]) if supported else None, **_q_fields(q)}


def _cutoff_label(cutoff: float | None) -> str:
    return "mean" if cutoff is None else f"{cutoff:g}"


def _write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_oracle_evidence(root: Path, sources: dict[int, CReplay], *, production: bool = True) -> dict:
    """Write full analytic references and frozen arrays, independent of training."""
    if not sources or (production and sorted(sources) != list(range(10))):
        raise ValueError("unexpected oracle source blocks")
    root.mkdir(parents=True, exist_ok=True)
    _, policies = true_policy_oracles()
    verified_paths = verify_transitions()
    population, heads, ensembles = [], [], []
    blocks = sorted(sources)
    masked_by_block = []
    for block in blocks:
        masked_by_cost = []
        for cost in COSTS:
            masked_by_cutoff = []
            for cutoff in CUTOFFS:
                cutoff_label = _cutoff_label(cutoff)
                if block == blocks[0]:
                    ideal = solve_ideal(cost, P, cutoff)
                    population.append({"p": P, "cost": cost, "cutoff": cutoff_label,
                                       "tie_score": tie_score(cost, P, cutoff),
                                       "max_q_error": ideal.max_independent_q_error,
                                       "max_score_error": ideal.max_score_error, **_ideal_fields(ideal.q, True)})
                masked = solve_masked_ideal(sources[block], cost, cutoff)
                masked_by_cutoff.append(masked)
                identities = {"base_block": block, "cost": cost, "cutoff": cutoff_label}
                for head, (q_head, support, events, visits, counts) in enumerate(zip(
                    masked.q, masked.supported, masked.event_counts, masked.hazard_counts,
                    masked.pair_counts, strict=True,
                )):
                    heads.append({**identities, "head": head, "supported": bool(support),
                                  "retained_events": int(events), "retained_hazard": int(visits),
                                  "retained_frequency": int(events) / int(visits) if visits else None,
                                  **{f"retained_{s}_{a}": int(counts[s, a])
                                     for s, a in product(range(STATES), (0, 1))},
                                  **_ideal_fields(q_head, bool(support))})
                complete = bool(masked.supported.all())
                fields = _ideal_fields(masked.q.mean(axis=0), complete)
                votes = ((masked.q[:, 0, 1] - masked.q[:, 0, 0]) > IDEAL_ATOL).sum() if complete else None
                ensembles.append({**identities, "supported_heads": int(masked.supported.sum()),
                                  "advance_votes": int(votes) if votes is not None else None,
                                  "max_q_error": masked.max_independent_q_error,
                                  "max_retained_score_error": masked.max_retained_score_error, **fields})
            masked_by_cost.append(masked_by_cutoff)
        masked_by_block.append(masked_by_cost)
    advances = {label: [sum(row["start_action"] == 1 for row in ensembles
                            if row["cutoff"] == label and row["cost"] == cost) for cost in COSTS]
                for label in map(_cutoff_label, CUTOFFS)}
    expected = {"1": [10, 10], "20": [9, 6], "64": [9, 0], "mean": [9, 0]}
    # Preserve any departure from the planning checks in the freeze evidence.
    checks = {
        **verified_paths, "true_policy_cases": len(policies), "cost_switch": C_SWITCH,
        "cutoff_switch_at_cost40": D_SWITCH_AT_40, "S": S, "z": Z, "A": A,
        "ideal_tie_atol": IDEAL_ATOL, "oracle_scoring_atol": ORACLE_ATOL,
        "independent_ideal_q_atol": IDEAL_Q_CHECK_ATOL, "retained_score_atol": LABEL_SCORE_ATOL,
        "masked_advance_counts_by_cutoff_cost10_then_cost40": advances,
        "masked_planning_reference": expected if production else None,
        "masked_planning_reference_matches": advances == expected if production else None,
        "all_masked_ensembles_supported": all(row["start_action"] is not None for row in ensembles),
        "optimizer_steps": 0,
    }
    for name, rows in (("oracle_policies.csv", policies), ("population_ideal.csv", population),
                       ("masked_ideal_heads.csv", heads), ("masked_ideal_ensembles.csv", ensembles)):
        _write_table(root / name, rows)
    for_cost_independent = [by_cost[0][0] for by_cost in masked_by_block]
    np.savez_compressed(root / "masked_ideal_q.npz", block=np.asarray(blocks), cost=np.asarray(COSTS),
                        cutoff=np.asarray([np.inf if cutoff is None else cutoff for cutoff in CUTOFFS]),
                        q=np.asarray([[[result.q for result in by_cutoff] for by_cutoff in by_cost]
                                      for by_cost in masked_by_block]),
                        **{name: np.stack([getattr(result, name) for result in for_cost_independent])
                           for name in ("supported", "event_counts", "hazard_counts", "pair_counts")})
    (root / "oracle_verification.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    return checks
