"""Conformal calibration and score-function implementations."""


from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as queue_module
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from projection_types import (
    SCORE_CHOICES,
    canonical_score_name,
    is_full_score_name,
    is_randomized_majority_score,
)

base = sys.modules[__name__]

def ols_beta(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return beta


def conformal_quantile(scores: np.ndarray, alpha_mis: float) -> float:
    scores = np.asarray(scores, dtype=float)
    n = int(scores.size)
    if n == 0:
        return math.inf
    if not (0.0 <= alpha_mis <= 1.0):
        raise ValueError("alpha_mis must be in [0, 1]")
    k = int(math.ceil((1.0 - alpha_mis) * (n + 1)))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def subset_log_missing_odds(
    cells: Sequence[Tuple[int, int]],
    observation_probabilities: np.ndarray,
) -> float:
    probs = np.asarray(observation_probabilities, dtype=float)
    total = 0.0
    for i, j in cells:
        p = float(probs[int(i), int(j)])
        if p <= 0.0:
            return math.inf
        if p >= 1.0:
            return -math.inf
        total += math.log1p(-p) - math.log(p)
    return float(total)


def weighted_conformal_quantile_for_subset(
    scores: np.ndarray,
    cal_blocks: Sequence[Sequence[Tuple[int, int]]],
    test_subset: Sequence[Tuple[int, int]],
    observation_probabilities: np.ndarray,
    alpha_mis: float,
) -> float:
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return math.inf
    if scores.size != len(cal_blocks):
        raise ValueError("scores and cal_blocks must have the same length for weighted conformal quantile")
    alpha_value = float(alpha_mis)
    if not (0.0 <= alpha_value <= 1.0):
        raise ValueError("alpha_mis must be in [0, 1]")

    weights = normalized_conformal_weights_for_subset(
        cal_blocks,
        test_subset,
        observation_probabilities,
    )
    if weights is None:
        return math.inf

    target = 1.0 - alpha_value
    order = np.argsort(scores)
    cumulative = 0.0
    for idx in order:
        cumulative += float(weights[int(idx)])
        if cumulative >= target - 1e-15:
            return float(scores[int(idx)])
    return math.inf


def normalized_conformal_weights_for_subset(
    cal_blocks: Sequence[Sequence[Tuple[int, int]]],
    test_subset: Sequence[Tuple[int, int]],
    observation_probabilities: np.ndarray,
) -> Optional[np.ndarray]:
    """Return normalized calibration-plus-test missing-odds weights."""
    log_h_cal = np.asarray(
        [subset_log_missing_odds(block, observation_probabilities) for block in cal_blocks],
        dtype=float,
    )
    log_h_test = subset_log_missing_odds(test_subset, observation_probabilities)
    all_log_weights = np.concatenate([log_h_cal, np.asarray([log_h_test], dtype=float)])

    positive_infinite = np.isposinf(all_log_weights)
    if np.any(positive_infinite):
        weights = positive_infinite.astype(float)
        return weights / float(np.sum(weights))
    finite = np.isfinite(all_log_weights)
    if not np.any(finite):
        return None
    max_log = float(np.max(all_log_weights[finite]))
    raw_weights = np.zeros_like(all_log_weights, dtype=float)
    raw_weights[finite] = np.exp(all_log_weights[finite] - max_log)
    denominator = float(np.sum(raw_weights))
    if denominator <= 0.0 or not math.isfinite(denominator):
        return None
    return raw_weights / denominator


def weighted_conformal_quantiles_for_subsets(
    scores: np.ndarray,
    cal_blocks: Sequence[Sequence[Tuple[int, int]]],
    test_subsets: Sequence[Sequence[Tuple[int, int]]],
    observation_probabilities: np.ndarray,
    alpha_mis: float,
) -> List[float]:
    return [
        weighted_conformal_quantile_for_subset(
            scores,
            cal_blocks,
            subset,
            observation_probabilities,
            alpha_mis,
        )
        for subset in test_subsets
    ]


def q_for_subset(q: object, index: int) -> float:
    if isinstance(q, np.ndarray):
        return float(q[int(index)])
    if isinstance(q, (list, tuple)):
        return float(q[int(index)])
    return float(q)


def beta1_gradient_matrix(Z0: np.ndarray, Y: np.ndarray, target_index: int = 0) -> np.ndarray:
    """Gradient of OLS beta[target_index] with respect to entries of Z at Z0.

    For beta=(Z'Z)^(-1)Z'Y, with residual e=Y-Z beta and
    h=(Z'Z)^(-1) e_target, the derivative is
        d beta_target / d Z_ij = h_j e_i - (z_i^T h) beta_j.
    We use a pseudoinverse fallback when Z'Z is numerically singular.
    """
    n, m = Z0.shape
    A = Z0.T @ Z0
    g = Z0.T @ Y
    try:
        beta = np.linalg.solve(A, g)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(A) @ g
    e_target = np.zeros(m)
    e_target[int(target_index)] = 1.0
    try:
        h = np.linalg.solve(A, e_target)
    except np.linalg.LinAlgError:
        h = np.linalg.pinv(A) @ e_target
    resid = Y - Z0 @ beta
    Zh = Z0 @ h
    grad = np.zeros_like(Z0, dtype=float)
    for j in range(m):
        grad[:, j] = h[j] * resid - Zh * beta[j]
    return grad


def estimate_local_uncertainty(
    X: np.ndarray,
    Xhat_for_svd: np.ndarray,
    Xhat_raw_for_sigma: np.ndarray,
    train_idx: np.ndarray,
    M_obs: np.ndarray,
    *,
    rank_for_svd: Optional[int] = None,
    observation_probabilities: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Estimate local scales s_hat_ij under homogeneous missingness.

    p_obs_hat = |O|/(n m),
    sigma_hat^2 = ||X_tra - Xhat_raw_tra||_F^2 / |O_tra|,
    theta_ij^2 = (sigma_hat^2/p_obs_hat)(||U_i.||^2 + ||V_j.||^2),
    s_hat_ij = sqrt(theta_ij^2 + sigma_hat^2).
    """
    n, m = X.shape
    p_obs_hat = float(np.count_nonzero(M_obs)) / float(M_obs.size)
    if train_idx.size > 0:
        tr_i = train_idx[:, 0]
        tr_j = train_idx[:, 1]
        sigma2 = float(np.mean((X[tr_i, tr_j] - Xhat_raw_for_sigma[tr_i, tr_j]) ** 2))
    else:
        sigma2 = float(np.mean((X[M_obs] - Xhat_raw_for_sigma[M_obs]) ** 2)) if np.any(M_obs) else 1.0

    # ALS completions are low-rank.  When the requested rank is known, avoid a
    # prohibitively expensive full SVD for large real-data matrices.
    requested_rank = None if rank_for_svd is None else max(1, min(int(rank_for_svd), min(n, m)))
    if requested_rank is not None and requested_rank < min(n, m):
        try:
            from scipy.sparse.linalg import svds  # type: ignore

            U, sing, Vt = svds(
                Xhat_for_svd,
                k=requested_rank,
                which="LM",
                return_singular_vectors=True,
                random_state=0,
            )
            order = np.argsort(sing)[::-1]
            U, sing, Vt = U[:, order], sing[order], Vt[order, :]
        except Exception:
            U, sing, Vt = np.linalg.svd(Xhat_for_svd, full_matrices=False)
    else:
        U, sing, Vt = np.linalg.svd(Xhat_for_svd, full_matrices=False)
    if rank_for_svd is None:
        tol = max(Xhat_for_svd.shape) * np.finfo(float).eps * (sing[0] if sing.size else 1.0)
        r_eff = int(np.sum(sing > tol))
        r_eff = max(1, r_eff) if sing.size else 1
    else:
        r_eff = max(1, min(int(rank_for_svd), len(sing)))
    U_r = U[:, :r_eff]
    V_r = Vt.T[:, :r_eff]
    row_lev = np.sum(U_r ** 2, axis=1)
    col_lev = np.sum(V_r ** 2, axis=1)
    if observation_probabilities is None:
        probability_scale: float | np.ndarray = p_obs_hat
    else:
        probability_scale = np.asarray(observation_probabilities, dtype=float)
        if probability_scale.shape != X.shape:
            raise ValueError("observation_probabilities must have the same shape as X")
        probability_scale = np.clip(probability_scale, 1e-8, 1.0 - 1e-8)
    theta2 = (sigma2 / probability_scale) * (row_lev[:, None] + col_lev[None, :])
    s_hat = np.sqrt(theta2 + sigma2)
    info = {
        "p_obs_hat": p_obs_hat,
        "observation_probabilities": None if observation_probabilities is None else probability_scale,
        "sigma2_hat": sigma2,
        "sigma_hat": math.sqrt(sigma2),
        "svd_rank_used": float(r_eff),
        "s_min": float(np.min(s_hat)),
        "s_median": float(np.median(s_hat)),
        "s_max": float(np.max(s_hat)),
        "covariance_U": U_r,
        "covariance_V": V_r,
    }
    return s_hat, info


def missing_cells_from_mask(M_obs: np.ndarray) -> List[Tuple[int, int]]:
    return [(int(i), int(j)) for i, j in zip(*np.where(~M_obs))]


def normal_quantile(level: float) -> float:
    return float(NormalDist().inv_cdf(float(level)))


def covariance_feature_matrix_for_cells(
    cells: Sequence[Tuple[int, int]],
    uncertainty_info: Dict[str, object],
) -> np.ndarray:
    U_r = np.asarray(uncertainty_info["covariance_U"], dtype=float)
    V_r = np.asarray(uncertainty_info["covariance_V"], dtype=float)
    if not cells:
        return np.zeros((0, 0), dtype=float)
    rows = sorted({int(i) for i, _ in cells})
    columns = sorted({int(j) for _, j in cells})
    row_block = {value: idx for idx, value in enumerate(rows)}
    column_block = {value: idx for idx, value in enumerate(columns)}
    u_rank = U_r.shape[1]
    v_rank = V_r.shape[1]
    u_width = len(columns) * u_rank
    features = np.zeros((len(cells), u_width + len(rows) * v_rank), dtype=float)
    for cell_idx, (i, j) in enumerate(cells):
        i, j = int(i), int(j)
        u_start = column_block[j] * u_rank
        v_start = u_width + row_block[i] * v_rank
        features[cell_idx, u_start:u_start + u_rank] = U_r[i]
        features[cell_idx, v_start:v_start + v_rank] = V_r[j]
    return features


def covariance_matrix_for_cells(
    cells: Sequence[Tuple[int, int]],
    uncertainty_info: Optional[Dict[str, object]],
) -> np.ndarray:
    if uncertainty_info is None:
        raise ValueError("uncertainty_info is required")
    sigma2 = float(uncertainty_info["sigma2_hat"])
    F = covariance_feature_matrix_for_cells(cells, uncertainty_info)
    probability_matrix = uncertainty_info.get("observation_probabilities")
    if probability_matrix is None:
        p_obs = float(uncertainty_info["p_obs_hat"])
        if p_obs <= 0.0:
            raise ValueError("p_obs_hat must be positive")
        scaled_F = F / math.sqrt(p_obs)
    else:
        probs = np.asarray([np.asarray(probability_matrix)[int(i), int(j)] for i, j in cells], dtype=float)
        scaled_F = F / np.sqrt(np.clip(probs, 1e-8, 1.0))[:, None]
    cov = sigma2 * (scaled_F @ scaled_F.T) + sigma2 * np.eye(len(cells), dtype=float)
    return 0.5 * (cov + cov.T)


def block_score(residuals: np.ndarray, score: str, scales: Optional[np.ndarray] = None) -> float:
    residuals = np.asarray(residuals, dtype=float)
    if residuals.size == 0:
        return 0.0
    if scales is not None:
        scales = np.asarray(scales, dtype=float)
        residuals = residuals / np.maximum(scales, 1e-12)
    if score == "max":
        return float(np.max(np.abs(residuals)))
    if score == "l2":
        return float(np.linalg.norm(residuals, ord=2))
    raise ValueError("entrywise block_score only supports max/l2")


def functional_gradient_vector_for_cells(
    grad: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return raw ``g_tilde`` in standardized-residual coordinates.

    For ``v_ij = (Z_ij - Xhat_ij) / s_hat_ij``, the functional linearization
    has coefficient ``g_tilde_ij = s_hat_ij * dT/dZ_ij``.  This helper is the
    single source of those coefficients for calibration, candidate scoring,
    and projection constraints.
    """
    vals = []
    for i, j in cells:
        scale = 1.0 if s_hat is None else float(max(s_hat[int(i), int(j)], 1e-12))
        vals.append(scale * float(grad[int(i), int(j)]))
    return np.asarray(vals, dtype=float)


def functional_gradient_coefficients_for_cells(
    grad: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
    *,
    normalized: bool,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return raw ``g_tilde`` or its unit direction for a score constraint."""
    g_tilde = functional_gradient_vector_for_cells(grad, cells, s_hat=s_hat)
    if not normalized:
        return g_tilde
    norm = float(np.linalg.norm(g_tilde, ord=2))
    if norm <= eps:
        return np.zeros_like(g_tilde)
    return g_tilde / norm


def standardized_residual_vector_for_cells(
    Xtrue_or_candidate: np.ndarray,
    Xcenter: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return ``v_S=(Z_S-Xhat_S)/s_hat_S`` in the supplied cell order."""
    vals = []
    for i, j in cells:
        scale = 1.0 if s_hat is None else float(max(s_hat[int(i), int(j)], 1e-12))
        vals.append(
            (float(Xtrue_or_candidate[int(i), int(j)]) - float(Xcenter[int(i), int(j)]))
            / scale
        )
    return np.asarray(vals, dtype=float)


def signed_abs_score(signed_score: float) -> float:
    return abs(float(signed_score))


def positive_scale(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(x) and x > 1e-12:
        return x
    return None


def require_positive_scale(value: object, name: str) -> float:
    x = positive_scale(value)
    if x is None:
        raise ValueError(f"{name} must be finite and positive")
    return x


def require_first_positive_scale(scale_info: Dict[str, object], keys: Sequence[str], name: str) -> float:
    for key in keys:
        x = positive_scale(scale_info.get(key))
        if x is not None:
            return x
    raise ValueError(f"{name} must be finite and positive")


def optional_first_positive_scale(
    scale_info: Optional[Dict[str, object]],
    keys: Sequence[str],
    *,
    default: float,
) -> float:
    if scale_info is not None:
        for key in keys:
            x = positive_scale(scale_info.get(key))
            if x is not None:
                return x
    return require_positive_scale(default, "default scale")


def standardized_l2_score_for_cells(
    Xtrue: np.ndarray,
    Xcenter: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
) -> float:
    if len(cells) == 0:
        return 0.0
    return float(
        np.linalg.norm(
            standardized_residual_vector_for_cells(Xtrue, Xcenter, cells, s_hat=s_hat),
            ord=2,
        )
    )


def validate_grad_l2_t(grad_l2_t: float) -> float:
    t = float(grad_l2_t)
    if not (0.0 < t <= 1.0):
        raise ValueError("grad_l2_t must satisfy 0 < t <= 1")
    return t


def functional_raw_grad_signed_score(
    Xtrue: np.ndarray,
    Xcenter: np.ndarray,
    grad_center: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
) -> float:
    """Return the unnormalized plain-grad score ``g_tilde_S^T v_S``."""
    if len(cells) == 0:
        return 0.0
    g_tilde = functional_gradient_coefficients_for_cells(
        grad_center, cells, s_hat=s_hat, normalized=False
    )
    v = standardized_residual_vector_for_cells(Xtrue, Xcenter, cells, s_hat=s_hat)
    return float(g_tilde @ v)


def functional_unit_grad_signed_score(
    Xtrue: np.ndarray,
    Xcenter: np.ndarray,
    grad_center: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
) -> float:
    """Return the normalized grad-l2 directional score ``u_S^T v_S``."""
    if len(cells) == 0:
        return 0.0
    unit_direction = functional_gradient_coefficients_for_cells(
        grad_center, cells, s_hat=s_hat, normalized=True
    )
    v = standardized_residual_vector_for_cells(Xtrue, Xcenter, cells, s_hat=s_hat)
    return float(unit_direction @ v)


def functional_grad_score(
    Xtrue: np.ndarray,
    Xcenter: np.ndarray,
    grad_center: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    s_hat: Optional[np.ndarray] = None,
) -> float:
    signed_linear = functional_raw_grad_signed_score(
        Xtrue, Xcenter, grad_center, cells, s_hat=s_hat
    )
    return signed_abs_score(signed_linear)


def grad_l2_score(
    Xtrue: np.ndarray,
    Xcenter: np.ndarray,
    grad_center: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    *,
    s_hat: Optional[np.ndarray] = None,
    grad_l2_t: float = 0.5,
) -> float:
    t = validate_grad_l2_t(grad_l2_t)
    signed_linear = functional_unit_grad_signed_score(
        Xtrue, Xcenter, grad_center, cells, s_hat=s_hat
    )
    l2_score = standardized_l2_score_for_cells(Xtrue, Xcenter, cells, s_hat=s_hat)
    return float(max(l2_score, abs(signed_linear) / t))




def compute_calibration_scores(
    X: np.ndarray,
    Xhat_cal: np.ndarray,
    Y: np.ndarray,
    cal_blocks: Sequence[np.ndarray],
    score: str,
    *,
    s_hat: Optional[np.ndarray] = None,
    target_index: int = 0,
    ridge_lambda: float = 0.5,
    grad_l2_t: float = 0.5,
    grad_l2_scale_info: Optional[Dict[str, object]] = None,
    functional_gradient: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute block scores using an optional shared functional gradient.

    For grad-based scores, the caller must supply the gradient evaluated at
    the paper's training-only linearization point X_tilde.  Residuals remain
    centered at Xhat_cal.
    """
    scores = []
    score_key = canonical_score_name(score)
    if score_key == "Bound":
        return np.asarray(scores, dtype=float)
    grad_center = None
    if score_key in ("grad", "grad-l2"):
        if functional_gradient is None:
            raise ValueError("grad and grad-l2 calibration scores require functional_gradient at X_tilde")
        grad_center = np.asarray(functional_gradient, dtype=float)
        if grad_center.shape != Xhat_cal.shape:
            raise ValueError("functional_gradient must have the same shape as Xhat_cal")
    for idx in cal_blocks:
        cells = [(int(i), int(j)) for i, j in idx]
        if score_key == "grad":
            scores.append(functional_grad_score(
                X,
                Xhat_cal,
                grad_center,
                cells,
                s_hat=s_hat,
            ))
        elif score_key == "grad-l2":
            scores.append(grad_l2_score(
                X,
                Xhat_cal,
                grad_center,
                cells,
                s_hat=s_hat,
                grad_l2_t=grad_l2_t,
            ))
        else:
            residuals = X[idx[:, 0], idx[:, 1]] - Xhat_cal[idx[:, 0], idx[:, 1]]
            scales = None if s_hat is None else s_hat[idx[:, 0], idx[:, 1]]
            scores.append(block_score(residuals, score_key, scales=scales))
    return np.asarray(scores, dtype=float)
