from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class OracleSolution:
    """Точное решение табличного MDP."""
    q_star: np.ndarray            # (S, A)
    v_star: np.ndarray            # (S,)
    opt_action_mask: np.ndarray   # (S, A) bool — все оптимальные действия с учетом tie_tol
    action_gaps: np.ndarray       # (S,) зазор Q*(s, a*) - max_{a not opt} Q*(s, a)
    terminal_mask: np.ndarray     # (S,) bool
    n_iters: int
    bellman_residual: float


def solve_mdp_value_iteration(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float,
    terminal_mask: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 100_000,
    tie_tol: float = 1e-8,
) -> OracleSolution:
    """
    Точный Value Iteration для конечного MDP.

    Parameters
    ----------
    P : np.ndarray, shape (S, A, S)
        Тензор вероятностей переходов P[s, a, s'].
    R : np.ndarray, shape (S, A) или (S, A, S)
        Математическое ожидание награды r(s, a) или r(s, a, s').
    gamma : float
        Коэффициент дисконтирования в [0, 1).
    terminal_mask : np.ndarray, shape (S,), optional
        Булева маска терминальных состояний (в них V*(s) = 0).
    tol : float
        Порог сходимости по L_inf норме обновления V.
    tie_tol : float
        Допуск для признания нескольких действий равнооптимальными.
    """
    assert P.ndim == 3, f"Ожидается P формы (S, A, S), получено {P.shape}"
    S, A, S2 = P.shape
    assert S == S2, "Первая и третья размерности P должны совпадать"
    assert 0.0 <= gamma < 1.0, "gamma должна быть в [0, 1)"

    if R.ndim == 3:
        R_sa = np.sum(P * R, axis=-1)
    elif R.ndim == 2:
        R_sa = R.astype(np.float64, copy=False)
    else:
        raise ValueError(f"Ожидается R формы (S, A) или (S, A, S), получено {R.shape}")

    if terminal_mask is None:
        term = np.zeros(S, dtype=bool)
    else:
        term = np.asarray(terminal_mask, dtype=bool)

    V = np.zeros(S, dtype=np.float64)
    residual = np.inf
    n_iters = 0

    for it in range(1, max_iter + 1):
        V_next = np.where(term, 0.0, V)
        Q = R_sa + gamma * np.einsum("ijk,k->ij", P, V_next)
        if np.any(term):
            Q[term] = 0.0
        V_new = np.max(Q, axis=1)
        residual = float(np.max(np.abs(V_new - V)))
        V = V_new
        n_iters = it
        if residual < tol:
            break

    V_next = np.where(term, 0.0, V)
    Q_star = R_sa + gamma * np.einsum("ijk,k->ij", P, V_next)
    if np.any(term):
        Q_star[term] = 0.0
    V_star = np.max(Q_star, axis=1)

    # Все действия в пределах tie_tol от оптимума считаются оптимальными
    opt_mask = (V_star[:, None] - Q_star) <= tie_tol

    # Зазор до лучшего строго субоптимального действия (полезно для стратификации анализа)
    subopt_q = np.where(opt_mask, -np.inf, Q_star)
    best_subopt = np.max(subopt_q, axis=1)
    action_gaps = np.where(np.isfinite(best_subopt), V_star - best_subopt, 0.0)

    return OracleSolution(
        q_star=Q_star,
        v_star=V_star,
        opt_action_mask=opt_mask,
        action_gaps=action_gaps,
        terminal_mask=term,
        n_iters=n_iters,
        bellman_residual=residual,
    )


def compute_occupancy_measure(
    P: np.ndarray,
    policy_probs: np.ndarray,
    init_dist: np.ndarray,
    gamma: float,
    terminal_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Точное нормированное дисконтированное распределение посещаемости состояний
    d_pi(s) = (1 - gamma) * sum_{t>=0} gamma^t P(s_t = s | pi, d_0).
    """
    S = P.shape[0]
    P_pi = np.einsum("sa,sak->sk", policy_probs, P)
    if terminal_mask is not None:
        P_pi = P_pi.copy()
        P_pi[terminal_mask] = 0.0

    # (I - gamma * P_pi^T) d = (1 - gamma) * init_dist
    A_mat = np.eye(S) - gamma * P_pi.T
    d = np.linalg.solve(A_mat, (1.0 - gamma) * init_dist)
    d = np.clip(d, 0.0, None)
    if terminal_mask is not None:
        d[terminal_mask] = 0.0
    total = float(np.sum(d))
    return d / total if total > 0 else np.ones(S) / S


def extract_action_confidence(
    q_samples: np.ndarray,
    method: str = "vote",
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Извлекает выбранное действие, уверенность в его оптимальности и нормированный зазор.

    Parameters
    ----------
    q_samples : np.ndarray, shape (M, S, A)
        Оценки Q от M голов ансамбля / MC-прогонов / сэмплов постериора.
    method : {"vote", "pairwise_mc"}
        - "vote": доля голов, у которых argmax совпадает с argmax среднего Q.
        - "pairwise_mc": доля голов, где выбранное действие превосходит второе лучшее.

    Returns
    -------
    chosen_actions : np.ndarray, shape (S,)
    confidences : np.ndarray, shape (S,) в [0, 1]
    margin_z : np.ndarray, shape (S,) — (Q_(1) - Q_(2)) / std(Q_(1) - Q_(2)),
               прямая фича для 3-й темы (адаптивные вычисления).
    """
    assert q_samples.ndim == 3, f"Ожидается (M, S, A), получено {q_samples.shape}"
    M, S, A = q_samples.shape
    q_mean = np.mean(q_samples, axis=0)          # (S, A)
    chosen_actions = np.argmax(q_mean, axis=1)   # (S,)

    # Второе лучшее действие по среднему Q
    order = np.argsort(q_mean, axis=1)
    top1 = order[:, -1]
    top2 = order[:, -2]
    idx_s = np.arange(S)

    diff_samples = q_samples[:, idx_s, top1] - q_samples[:, idx_s, top2]  # (M, S)
    margin_z = np.mean(diff_samples, axis=0) / (np.std(diff_samples, axis=0) + eps)

    if method == "vote":
        head_argmax = np.argmax(q_samples, axis=2)  # (M, S)
        confidences = np.mean(head_argmax == chosen_actions[None, :], axis=0)
    elif method == "pairwise_mc":
        confidences = np.mean(diff_samples > 0.0, axis=0)
    else:
        raise ValueError(f"Неизвестный метод confidence: {method}")

    return chosen_actions, confidences.astype(np.float64), margin_z.astype(np.float64)


def compute_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    weights: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Взвешенный Action-ECE и статистика по бинам для Reliability Diagram."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc = np.full(n_bins, np.nan)
    bin_conf = np.full(n_bins, np.nan)
    bin_weight = np.zeros(n_bins)

    ece = 0.0
    for k in range(n_bins):
        lo, hi = bin_edges[k], bin_edges[k + 1]
        if k == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)

        w_k = float(np.sum(weights[mask]))
        bin_weight[k] = w_k
        if w_k > 0.0:
            acc_k = float(np.sum(weights[mask] * correct[mask]) / w_k)
            conf_k = float(np.sum(weights[mask] * confidences[mask]) / w_k)
            bin_acc[k] = acc_k
            bin_conf[k] = conf_k
            ece += w_k * abs(acc_k - conf_k)

    bins_info = {
        "bin_edges": bin_edges,
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_weight": bin_weight,
    }
    return float(ece), bins_info


def compute_aurc_tie_safe(
    confidences: np.ndarray,
    losses: np.ndarray,
    weights: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Точный Area Under Risk-Coverage Curve (AURC), инвариантный к порядку
    состояний с одинаковой уверенностью (критично для дискретных ансамблей).

    Интегрирует селективный риск R(c) по покрытию c in (0, 1].
    Возвращает (aurc, coverages, selective_risks) для построения кривой.
    """
    # Группируем по уникальным значениям уверенности по убыванию
    uniq_confs = np.unique(confidences)[::-1]
    coverages = []
    risks = []

    aurc = 0.0
    cum_w = 0.0
    cum_loss = 0.0

    for c_val in uniq_confs:
        mask = confidences == c_val
        w_g = float(np.sum(weights[mask]))
        if w_g <= 0.0:
            continue
        r_g = float(np.sum(weights[mask] * losses[mask]) / w_g)

        new_w = cum_w + w_g
        new_loss = cum_loss + w_g * r_g

        # Точный интеграл int_{cum_w}^{new_w} (cum_loss + r_g * (u - cum_w)) / u du
        if cum_w == 0.0:
            aurc += r_g * new_w
        else:
            aurc += r_g * w_g + (cum_loss - r_g * cum_w) * np.log(new_w / cum_w)

        cum_w = new_w
        cum_loss = new_loss
        coverages.append(cum_w)
        risks.append(cum_loss / cum_w)

    return float(aurc), np.asarray(coverages), np.asarray(risks)


def evaluate_action_confidence(
    q_samples: np.ndarray,
    oracle: OracleSolution,
    state_weights: Optional[np.ndarray] = None,
    confidence_method: str = "vote",
    thresholds: Iterable[float] = (0.8, 0.9, 0.95),
    n_bins: int = 10,
    gamma: float = 0.0,
) -> Dict[str, object]:
    """
    Полный оракульный аудит уверенности агента на одном чекпоинте.
    Включает масштаб-инвариантный регрет для честного сравнения разных gamma.
    """
    active = ~oracle.terminal_mask

    if state_weights is None:
        w = active.astype(np.float64)
    else:
        w = np.where(active, np.asarray(state_weights, dtype=np.float64), 0.0)

    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("Сумма весов активных состояний должна быть > 0")
    w = w / w_sum

    chosen, conf, margin_z = extract_action_confidence(q_samples, method=confidence_method)

    idx = np.where(w > 0.0)[0]
    w_act = w[idx]
    chosen_act = chosen[idx]
    conf_act = conf[idx]

    is_opt = oracle.opt_action_mask[idx, chosen_act].astype(np.float64)
    is_err = 1.0 - is_opt
    regret = np.maximum(0.0, oracle.v_star[idx] - oracle.q_star[idx, chosen_act])

    # Масштабные коэффициенты для сравнения между разными gamma
    discount_scale = 1.0 - float(gamma)
    q_spans = np.max(oracle.q_star[idx], axis=1) - np.min(oracle.q_star[idx], axis=1)
    q_range = max(float(np.sum(w_act * q_spans)), 1e-12)

    accuracy = float(np.sum(w_act * is_opt))
    exp_regret = float(np.sum(w_act * regret))
    brier = float(np.sum(w_act * (conf_act - is_opt) ** 2))
    ece, bins_info = compute_ece(conf_act, is_opt, w_act, n_bins=n_bins)

    aurc_err, cov_curve, err_curve = compute_aurc_tie_safe(conf_act, is_err, w_act)
    aurc_reg, _, reg_curve = compute_aurc_tie_safe(conf_act, regret, w_act)

    metrics: Dict[str, object] = {
        "action_accuracy": accuracy,
        "expected_regret": exp_regret,
        "norm_expected_regret": discount_scale * exp_regret,
        "range_norm_expected_regret": exp_regret / q_range,
        "mean_confidence": float(np.sum(w_act * conf_act)),
        "action_ece": ece,
        "brier_score": brier,
        "aurc_error": aurc_err,
        "aurc_regret": aurc_reg,
        "reliability_bins": bins_info,
        "rc_coverage": cov_curve,
        "rc_error": err_curve,
        "rc_regret": reg_curve,
        "mean_margin_z": float(np.sum(w_act * margin_z[idx])),
    }

    for tau in thresholds:
        tag = f"{tau:.2f}".rstrip("0").rstrip(".")
        hi = conf_act >= tau
        cov_tau = float(np.sum(w_act[hi]))
        metrics[f"cov@{tag}"] = cov_tau
        if cov_tau > 0.0:
            hc_reg = float(np.sum(w_act[hi] * regret[hi]) / cov_tau)
            metrics[f"oer@{tag}"] = float(np.sum(w_act[hi] * is_err[hi]) / cov_tau)
            metrics[f"hc_regret@{tag}"] = hc_reg
            metrics[f"norm_hc_regret@{tag}"] = discount_scale * hc_reg
            metrics[f"range_norm_hc_regret@{tag}"] = hc_reg / q_range
        else:
            metrics[f"oer@{tag}"] = float("nan")
            metrics[f"hc_regret@{tag}"] = float("nan")
            metrics[f"norm_hc_regret@{tag}"] = float("nan")
            metrics[f"range_norm_hc_regret@{tag}"] = float("nan")

    return metrics