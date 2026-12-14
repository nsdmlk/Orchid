"""Archived-precision decisions and inference on independent Cliff-Trap blocks."""

from __future__ import annotations

import numpy as np

from src.cliff_trap_boundary_c_metrics import HEADS, IDEAL_ATOL, ORACLE_ATOL
from src.cliff_trap_boundary_c_stats import _paired_bootstrap, paired_binary_interval
from src.cliff_trap_boundary_d2_readouts import PolicyScores, solve_policies
from src.cliff_trap_boundary_numeric import enumerate_expected_return
from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay_eval import cliff_trap_policy_values


def bootstrap_blocks(blocks: list[int], seed: int, replicates: int) -> np.ndarray:
    """Resample sorted, unique independent base blocks only."""
    if not blocks or blocks != sorted(set(blocks)):
        raise ValueError("bootstrap needs sorted distinct base blocks")
    return np.random.default_rng(seed).integers(0, len(blocks), (replicates, len(blocks)))


def pair_blocks(left: list[dict], right: list[dict]) -> list[tuple[dict, dict]]:
    """Join once on each independent base block, without dropping unmatched fits."""
    def index(rows: list[dict]) -> dict:
        pairs = {row["base_block"]: row for row in rows}
        if len(pairs) != len(rows):
            raise ValueError("duplicate linked block")
        return pairs

    first, second = index(left), index(right)
    if not first or first.keys() != second.keys():
        raise ValueError("incomplete linked blocks")
    return [(first[block], second[block]) for block in sorted(first)]


def contrast(left, right, draws: np.ndarray, *, binary: bool = False) -> dict:
    """Compute a left minus right contrast; show omissions explicitly."""
    pairs = list(zip(left, right, strict=True))
    valid = [(a, b) for a, b in pairs if a is not None and b is not None]
    first, second = np.asarray(valid, dtype=float).reshape(-1, 2).T if valid else ([], [])
    if len(valid) == len(pairs) and binary:
        return {"defined_pairs": len(valid), **paired_binary_interval(first, second, draws)}
    changes = np.subtract(first, second)
    lo, hi = _paired_bootstrap(changes, draws) if len(changes) == len(pairs) else (None, None)
    return {
        "blocks": len(pairs), "defined_pairs": len(valid),
        "left_mean": mean_or_none(first), "right_mean": mean_or_none(second),
        "difference": mean_or_none(changes),
        "paired_bootstrap95_low": lo, "paired_bootstrap95_high": hi,
        "paired_bootstrap_collapsed": lo is not None and lo == hi,
    }


def mean_or_none(values) -> float | None:
    defined = [value for value in values if value is not None]
    return float(np.mean(defined, dtype=np.float64)) if defined else None


def policy_oracles(environment: dict, probabilities: list[float]) -> tuple[dict, list[dict]]:
    """Independently solve and cross-check all 16 policies for each true game."""
    oracles, rows = {}, []
    for p in probabilities:
        game = make_cliff_trap(**environment, catastrophe_prob=p)
        oracle = solve_policies(game)
        independent_q, optimal_values = enumerate_expected_return(game)
        np.testing.assert_allclose(oracle.optimal_q_start, independent_q[0], rtol=0, atol=ORACLE_ATOL)
        np.testing.assert_allclose(oracle.optimal_value, optimal_values[0], rtol=0, atol=ORACLE_ATOL)
        oracles[p] = oracle
        for policy, value in oracle.values_by_policy.items():
            recurrence_value = float(cliff_trap_policy_values(game, np.array(list(policy), dtype=int))[0])
            np.testing.assert_allclose(value, recurrence_value, rtol=0, atol=ORACLE_ATOL)
            rows.append({
                "p": p, "policy": policy, "linear_start_value": value,
                "recurrence_start_value": recurrence_value, "optimal_value": oracle.optimal_value,
                "optimal_q_safe": float(oracle.optimal_q_start[0]),
                "optimal_q_advance": float(oracle.optimal_q_start[1]),
                "policy_loss": max(0., oracle.optimal_value - value),
            })
    return oracles, rows


def ideal_start(label: np.ndarray, supported: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep unsupported heads undefined, and ties safe under the ideal tolerance."""
    if label.shape != (HEADS, 4, 2) or label.dtype != np.float64:
        raise ValueError("invalid float64 empirical label table")
    if supported.shape != (HEADS,) or supported.dtype != np.bool_:
        raise ValueError("invalid per-head support flags")
    np.testing.assert_array_equal(np.isfinite(label).all(axis=(1, 2)), supported)
    gaps = np.where(supported, label[:, 0, 1] - label[:, 0, 0], np.nan)
    return gaps, np.where(supported, gaps > IDEAL_ATOL, np.nan)


def start_metrics(q: np.ndarray, ideal_gap: np.ndarray, oracle: PolicyScores) -> dict[str, np.ndarray]:
    """Measure one or more float32 start readouts, averaging Q before voting."""
    if q.ndim != 3 or q.shape[1:] != (HEADS, 2) or q.dtype != np.float32 or not np.isfinite(q).all():
        raise ValueError("expected finite float32 (time, head, action) start values")
    mean = q.mean(axis=1)
    action = mean.argmax(axis=1)
    head_action = q.argmax(axis=2)
    support = (head_action == action[:, None]).sum(axis=1)
    head_gap = q[:, :, 1] - q[:, :, 0]
    regret = np.maximum(0., oracle.optimal_value - oracle.optimal_q_start[action])
    wrong = regret > ORACLE_ATOL
    then_unanimous = support == HEADS
    then_ge9 = support >= HEADS - 1
    defined = np.isfinite(ideal_gap)
    head_gap_error = (
        np.abs(head_gap[:, defined] - ideal_gap[defined]).mean(axis=1)
        if defined.any() else np.full(len(q), np.nan)
    )
    return {
        "action": action, "wrong": wrong, "gap": mean[:, 1] - mean[:, 0],
        "head_gap": head_gap, "head_action": head_action,
        "head_gap_sd": head_gap.std(axis=1, dtype=np.float64),
        "advance_votes": head_action.sum(axis=1), "support_votes": support,
        "start_action_regret": regret, "unanimous": then_unanimous,
        "wrong_unanimous": wrong & then_unanimous,
        "correct_unanimous": ~wrong & then_unanimous,
        "ge9": then_ge9, "wrong_ge9": wrong & then_ge9, "correct_ge9": ~wrong & then_ge9,
        "head_gap_mae": head_gap_error,
    }


def endpoint_metrics(q: np.ndarray, ideal: np.ndarray, supported: np.ndarray,
                     ideal_gap: np.ndarray, oracle: PolicyScores) -> tuple[dict, dict]:
    """Choose and score the complete four-state greedy policy at a saved endpoint."""
    if q.shape != (HEADS, 4, 2) or q.dtype != np.float32 or not np.isfinite(q).all():
        raise ValueError("invalid active endpoint values")
    start = start_metrics(q[None, :, 0, :], ideal_gap, oracle)
    greedy = q.mean(axis=0).argmax(axis=1)
    if int(start["action"][0]) != int(greedy[0]):
        raise ValueError("start slice and all-state forward decisions differ")
    policy = "".join(map(str, greedy))
    value = oracle.values_by_policy[policy]
    metrics = {key: array[0].item() for key, array in start.items()
               if key not in ("head_gap", "head_action")}
    if not supported.any():
        metrics["head_gap_mae"] = None
    ideal_policy = None
    ideal_mean_gap = None
    if supported.all():
        ideal_mean = ideal.mean(axis=0)
        ideal_signed = ideal_mean[:, 1] - ideal_mean[:, 0]
        ideal_mean_gap = float(ideal_signed[0])
        ideal_policy = "".join(map(str, (ideal_signed > IDEAL_ATOL).astype(int)))
    metrics.update(
        label_mean_gap=ideal_mean_gap, label_policy=ideal_policy,
        label_start_matches=policy[0] == ideal_policy[0] if ideal_policy is not None else None,
        label_policy_matches=policy == ideal_policy if ideal_policy is not None else None,
        policy=policy, policy_loss=max(0., oracle.optimal_value - value),
        policy_value=value, label_supported_heads=int(supported.sum()),
        mean_active_q_mae=float(np.abs(q[supported] - ideal[supported]).mean()) if supported.any() else None,
    )
    return metrics, start


def coverage(rows: list[dict], threshold: str) -> dict:
    """Keep joint, marginal and conditional denominators distinct."""
    blocks = len(rows)
    covered = sum(row[threshold] for row in rows)
    wrong_covered = sum(row[f"wrong_{threshold}"] for row in rows)
    correct_covered = sum(row[f"correct_{threshold}"] for row in rows)
    if wrong_covered + correct_covered != covered or covered > blocks:
        raise ValueError("invalid coverage partition")
    return {
        f"{threshold}_covered": covered, f"{threshold}_coverage": covered / blocks,
        f"{threshold}_wrong_covered": wrong_covered,
        f"{threshold}_correct_covered": correct_covered,
        f"{threshold}_joint_wrong_rate": wrong_covered / blocks,
        f"{threshold}_conditional_error": wrong_covered / covered if covered else None,
    }
