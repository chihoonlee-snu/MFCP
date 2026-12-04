"""ALS matrix completion and baseline functional intervals."""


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

import projection_scores as base
from projection_scores import covariance_matrix_for_cells, normal_quantile
from projection_types import ALS_FUNCTIONALS, FunctionalSpec

def matrix_completion_rank(rank: Optional[int], n: int, m: int) -> int:
    value = 5 if rank is None else int(rank)
    return max(1, min(value, n, m))


def als_solve_weighted_columns(
    M: np.ndarray,
    left_factor: np.ndarray,
    observed: np.ndarray,
    *,
    rank: int,
) -> np.ndarray:
    """Solve one unregularized least-squares problem per column.

    When a block problem is rank deficient, ``lstsq`` returns its
    Moore--Penrose minimum-norm minimizer.
    """
    right_factor = np.zeros((M.shape[1], rank), dtype=float)
    for j in range(M.shape[1]):
        weighted_left = observed[:, j:j + 1].copy() * left_factor
        target = observed[:, j:j + 1].copy() * M[:, j:j + 1]
        if not (np.all(np.isfinite(weighted_left)) and np.all(np.isfinite(target))):
            raise FloatingPointError("ALS least-squares problem contains non-finite values.")
        solution, _, _, _ = np.linalg.lstsq(weighted_left, target, rcond=None)
        if not np.all(np.isfinite(solution)):
            raise np.linalg.LinAlgError("ALS least-squares solution is non-finite.")
        right_factor[j] = solution[:, 0]
    return right_factor


def als_initialize_left_factor(observed_matrix: np.ndarray, rank: int) -> np.ndarray:
    """Initialize A with the leading left singular vectors of X_obs."""
    n, m = observed_matrix.shape
    if rank < min(n, m):
        try:
            from scipy.sparse.linalg import svds  # type: ignore

            U, singular_values, _ = svds(
                observed_matrix,
                k=rank,
                which="LM",
                return_singular_vectors=True,
                random_state=0,
            )
            order = np.argsort(singular_values)[::-1]
            return U[:, order]
        except Exception:
            # Keep the ALS implementation usable where SciPy's sparse SVD is
            # unavailable or does not converge.
            pass
    U, _, _ = np.linalg.svd(observed_matrix, full_matrices=False)
    return U[:, :rank]


def fit_als_matrix_completion_pair(
    X: np.ndarray,
    train_idx: np.ndarray,
    rank_max: Optional[int] = None,
    maxit: int = 200,
    tol: float = 1e-5,
    entry_lower_bound: float = -5.0,
    entry_upper_bound: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the entrywise-clipped ALS completion (twice for compatibility)."""
    n, m = X.shape
    rank = matrix_completion_rank(rank_max, n, m)
    observed = np.zeros((n, m), dtype=bool)
    if train_idx.size > 0:
        observed[train_idx[:, 0], train_idx[:, 1]] = True

    M = np.zeros((n, m), dtype=float)
    M[observed] = X[observed]
    omega = observed.astype(float)
    # Spectral initialization: A starts at the leading left singular vectors
    # of X_obs (unobserved entries set to zero).  Each ALS iteration then
    # minimizes over B first, followed by A.
    A = als_initialize_left_factor(M, rank)
    previous = np.zeros((n, m), dtype=float)
    for _ in range(maxit):
        B = als_solve_weighted_columns(M, A, omega, rank=rank)
        A = als_solve_weighted_columns(M.T, B, omega.T, rank=rank)
        current = A @ B.T
        denom = np.linalg.norm(current, ord="fro")
        rel_change = np.linalg.norm(current - previous, ord="fro") / denom if denom > 0.0 else math.inf
        previous = current
        if rel_change <= tol:
            break

    Xhat = np.clip(A @ B.T, entry_lower_bound, entry_upper_bound)
    return Xhat.copy(), Xhat


def fit_als_matrix_completion(
    X: np.ndarray,
    train_idx: np.ndarray,
    rank_max: Optional[int] = None,
    maxit: int = 200,
    tol: float = 1e-5,
    entry_lower_bound: float = -5.0,
    entry_upper_bound: float = 5.0,
) -> np.ndarray:
    """Fit a bounded low-rank matrix by alternating least squares on observed cells.

    The observed entries indexed by ``train_idx`` are held fixed for fitting;
    the returned matrix supplies the completion used by projection and ALS
    baselines.
    """
    Xhat, _ = fit_als_matrix_completion_pair(
        X, train_idx, rank_max, maxit, tol, entry_lower_bound, entry_upper_bound
    )
    return Xhat


# Backward-compatible names retained for callers that still use the former
# nuclear-completion terminology.
fit_nuclear_matrix_completion_pair = fit_als_matrix_completion_pair
fit_nuclear_matrix_completion = fit_als_matrix_completion


def patch_base_functional(spec: FunctionalSpec) -> None:
    """Register the active functional gradient with shared ALS utilities."""
    base.beta1_gradient_matrix = spec.gradient_func


def missing_vector_gradient(grad: np.ndarray, cells: Sequence[Tuple[int, int]]) -> np.ndarray:
    return np.asarray([float(grad[int(i), int(j)]) for i, j in cells], dtype=float)


def linear_gaussian_sd_for_cells(
    coeff: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    uncertainty_info: Dict[str, object],
) -> float:
    if not cells:
        return 0.0
    c = missing_vector_gradient(coeff, cells)
    sigma2 = float(uncertainty_info["sigma2_hat"])
    variance = sigma2 * float(np.dot(c, c))
    U_r = np.asarray(uncertainty_info["covariance_U"], dtype=float)
    V_r = np.asarray(uncertainty_info["covariance_V"], dtype=float)
    probability_matrix = uncertainty_info.get("observation_probabilities")
    if probability_matrix is None:
        probs = np.full(len(cells), float(uncertainty_info["p_obs_hat"]), dtype=float)
    else:
        probs = np.asarray([np.asarray(probability_matrix)[int(i), int(j)] for i, j in cells], dtype=float)
    weighted_c = c / np.sqrt(np.clip(probs, 1e-8, 1.0))
    row_indices = np.asarray([int(i) for i, _ in cells], dtype=int)
    column_indices = np.asarray([int(j) for _, j in cells], dtype=int)
    by_column = np.zeros((V_r.shape[0], U_r.shape[1]), dtype=float)
    by_row = np.zeros((U_r.shape[0], V_r.shape[1]), dtype=float)
    np.add.at(by_column, column_indices, weighted_c[:, None] * U_r[row_indices])
    np.add.at(by_row, row_indices, weighted_c[:, None] * V_r[column_indices])
    variance += sigma2 * (
        float(np.sum(by_column ** 2)) + float(np.sum(by_row ** 2))
    )
    return math.sqrt(max(0.0, variance))


def sample_missing_errors(
    *,
    cells: Sequence[Tuple[int, int]],
    uncertainty_info: Dict[str, object],
    rng: np.random.Generator,
    n_samples: int,
) -> np.ndarray:
    sigma2 = float(uncertainty_info["sigma2_hat"])
    sigma = math.sqrt(max(0.0, sigma2))
    errors = sigma * rng.normal(size=(int(n_samples), len(cells)))
    if cells and sigma > 0.0:
        U_r = np.asarray(uncertainty_info["covariance_U"], dtype=float)
        V_r = np.asarray(uncertainty_info["covariance_V"], dtype=float)
        probability_matrix = uncertainty_info.get("observation_probabilities")
        if probability_matrix is None:
            probs = np.full(len(cells), float(uncertainty_info["p_obs_hat"]), dtype=float)
        else:
            probs = np.asarray([np.asarray(probability_matrix)[int(i), int(j)] for i, j in cells], dtype=float)
        row_indices = np.asarray([int(i) for i, _ in cells], dtype=int)
        column_indices = np.asarray([int(j) for _, j in cells], dtype=int)
        unique_rows, row_inverse = np.unique(row_indices, return_inverse=True)
        unique_columns, column_inverse = np.unique(column_indices, return_inverse=True)
        row_latent = rng.normal(size=(int(n_samples), len(unique_rows), V_r.shape[1]))
        column_latent = rng.normal(size=(int(n_samples), len(unique_columns), U_r.shape[1]))
        scales = sigma / np.sqrt(np.clip(probs, 1e-8, 1.0))
        for cell_idx, (i, j) in enumerate(zip(row_indices, column_indices)):
            shared = column_latent[:, column_inverse[cell_idx], :] @ U_r[i]
            shared += row_latent[:, row_inverse[cell_idx], :] @ V_r[j]
            errors[:, cell_idx] += scales[cell_idx] * shared
    return errors


def _normal_cdf(x: float, mean: float = 0.0, sd: float = 1.0) -> float:
    if sd <= 0.0:
        return 1.0 if float(x) >= float(mean) else 0.0
    return float(NormalDist(mu=float(mean), sigma=float(sd)).cdf(float(x)))


def _normal_ppf(level: float, mean: float = 0.0, sd: float = 1.0) -> float:
    if sd <= 0.0:
        return float(mean)
    return float(NormalDist(mu=float(mean), sigma=float(sd)).inv_cdf(float(level)))


def gaussian_quadratic_form_parameters(
    g: np.ndarray,
    H: np.ndarray,
    Sigma: np.ndarray,
    *,
    eig_tol: float = 1e-10,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Represent g'Delta - 0.5 Delta'H Delta for Delta ~ N(0, Sigma).

    Returns (constant, weights, noncentralities, normal_sd) such that

        g'Delta - 0.5 Delta'H Delta
        = constant + sum_k weights[k] * chi2_1(noncentralities[k])
          + normal_sd * N(0, 1).

    This transformation is exact up to the eigenvalue tolerance used to
    separate numerically zero quadratic directions from linear-only directions.
    """
    g = np.asarray(g, dtype=float).reshape(-1)
    H = np.asarray(H, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    if H.shape != (g.size, g.size):
        raise ValueError("H must be square with dimension len(g)")
    if Sigma.shape != (g.size, g.size):
        raise ValueError("Sigma must be square with dimension len(g)")

    H = 0.5 * (H + H.T)
    Sigma = 0.5 * (Sigma + Sigma.T)

    sigma_eigvals, sigma_eigvecs = np.linalg.eigh(Sigma)
    max_sigma = float(np.max(np.abs(sigma_eigvals))) if sigma_eigvals.size else 0.0
    sigma_tol = max(1e-14, max_sigma * float(eig_tol))
    positive = sigma_eigvals > sigma_tol
    if not np.any(positive):
        return 0.0, np.zeros(0, dtype=float), np.zeros(0, dtype=float), 0.0

    L = sigma_eigvecs[:, positive] * np.sqrt(np.maximum(sigma_eigvals[positive], 0.0))[None, :]
    A = -0.5 * (L.T @ H @ L)
    A = 0.5 * (A + A.T)
    b = L.T @ g

    weights_all, U = np.linalg.eigh(A)
    c = U.T @ b
    max_weight = float(np.max(np.abs(weights_all))) if weights_all.size else 0.0
    weight_tol = max(1e-14, max_weight * float(eig_tol))
    nonzero = np.abs(weights_all) > weight_tol

    weights = weights_all[nonzero].astype(float, copy=True)
    c_nonzero = c[nonzero]
    noncentralities = (c_nonzero / (2.0 * weights)) ** 2 if weights.size else np.zeros(0, dtype=float)
    constant = -float(np.sum((c_nonzero ** 2) / (4.0 * weights))) if weights.size else 0.0

    normal_var = float(np.sum(c[~nonzero] ** 2))
    normal_sd = math.sqrt(max(0.0, normal_var))
    return constant, weights, noncentralities.astype(float, copy=False), normal_sd


def generalized_noncentral_chi_square_moments(
    constant: float,
    weights: np.ndarray,
    noncentralities: np.ndarray,
    normal_sd: float,
) -> Tuple[float, float]:
    weights = np.asarray(weights, dtype=float)
    noncentralities = np.asarray(noncentralities, dtype=float)
    mean = float(constant) + float(np.sum(weights * (1.0 + noncentralities)))
    var = float(normal_sd) ** 2 + float(np.sum(2.0 * weights ** 2 * (1.0 + 2.0 * noncentralities)))
    return mean, max(0.0, var)


def generalized_noncentral_chi_square_support(
    constant: float,
    weights: np.ndarray,
    normal_sd: float,
) -> Tuple[float, float]:
    weights = np.asarray(weights, dtype=float)
    has_normal = float(normal_sd) > 0.0
    has_positive = bool(np.any(weights > 0.0))
    has_negative = bool(np.any(weights < 0.0))
    lower = -math.inf if has_normal or has_negative else float(constant)
    upper = math.inf if has_normal or has_positive else float(constant)
    return lower, upper


def generalized_noncentral_chi_square_cdf(
    x: float,
    constant: float,
    weights: np.ndarray,
    noncentralities: np.ndarray,
    normal_sd: float,
    *,
    epsabs: float = 1e-8,
    epsrel: float = 1e-8,
    limit: int = 500,
) -> float:
    """CDF of constant + sum weights*chi2_1(noncentrality) + normal_sd*N(0,1).

    The generic branch uses Gil-Pelaez characteristic-function inversion.
    Special cases are handled analytically to avoid unnecessary quadrature.
    """
    x = float(x)
    constant = float(constant)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    noncentralities = np.asarray(noncentralities, dtype=float).reshape(-1)
    normal_sd = float(normal_sd)
    if weights.shape != noncentralities.shape:
        raise ValueError("weights and noncentralities must have the same shape")

    lower_support, upper_support = generalized_noncentral_chi_square_support(constant, weights, normal_sd)
    if x < lower_support:
        return 0.0
    if x >= upper_support:
        return 1.0

    if weights.size == 0:
        return _normal_cdf(x, mean=constant, sd=normal_sd)

    if normal_sd <= 0.0 and weights.size == 1:
        try:
            from scipy.stats import ncx2  # type: ignore
        except Exception as exc:  # pragma: no cover - scipy is expected in these experiments.
            raise RuntimeError("scipy is required for exact ALS quadratic quantiles") from exc
        weight = float(weights[0])
        nc = float(noncentralities[0])
        if weight > 0.0:
            threshold = (x - constant) / weight
            return 0.0 if threshold <= 0.0 else float(ncx2.cdf(threshold, 1, nc))
        threshold = (x - constant) / weight
        return 1.0 if threshold <= 0.0 else float(ncx2.sf(threshold, 1, nc))

    try:
        from scipy import integrate  # type: ignore
    except Exception as exc:  # pragma: no cover - scipy is expected in these experiments.
        raise RuntimeError("scipy is required for exact ALS quadratic quantiles") from exc

    mean, _ = generalized_noncentral_chi_square_moments(
        constant, weights, noncentralities, normal_sd
    )

    def integrand(t: float) -> float:
        t = float(t)
        if t == 0.0:
            return mean - x
        z = 1.0 - 2.0j * t * weights
        log_phi_minus_itx = 1.0j * t * (constant - x)
        if normal_sd > 0.0:
            log_phi_minus_itx += -0.5 * (normal_sd * t) ** 2
        log_phi_minus_itx += np.sum(
            -0.5 * np.log(z) + (1.0j * t * weights * noncentralities) / z
        )
        return float(np.imag(np.exp(log_phi_minus_itx)) / t)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("ignore")
        integral, _ = integrate.quad(
            integrand,
            0.0,
            np.inf,
            epsabs=float(epsabs),
            epsrel=float(epsrel),
            limit=int(limit),
        )
    cdf = 0.5 - float(integral) / math.pi
    if cdf < 0.0 and cdf > -5e-8:
        cdf = 0.0
    if cdf > 1.0 and cdf < 1.0 + 5e-8:
        cdf = 1.0
    return float(min(1.0, max(0.0, cdf)))


def generalized_noncentral_chi_square_quantile(
    level: float,
    constant: float,
    weights: np.ndarray,
    noncentralities: np.ndarray,
    normal_sd: float,
    *,
    epsabs: float = 1e-8,
    epsrel: float = 1e-8,
) -> float:
    level = float(level)
    if not (0.0 < level < 1.0):
        raise ValueError("quantile level must be in (0, 1)")

    weights = np.asarray(weights, dtype=float).reshape(-1)
    noncentralities = np.asarray(noncentralities, dtype=float).reshape(-1)
    constant = float(constant)
    normal_sd = float(normal_sd)

    if weights.size == 0:
        return _normal_ppf(level, mean=constant, sd=normal_sd)

    if normal_sd <= 0.0 and weights.size == 1:
        try:
            from scipy.stats import ncx2  # type: ignore
        except Exception as exc:  # pragma: no cover - scipy is expected in these experiments.
            raise RuntimeError("scipy is required for exact ALS quadratic quantiles") from exc
        weight = float(weights[0])
        nc = float(noncentralities[0])
        if weight > 0.0:
            return constant + weight * float(ncx2.ppf(level, 1, nc))
        return constant + weight * float(ncx2.isf(level, 1, nc))

    try:
        from scipy import optimize  # type: ignore
    except Exception as exc:  # pragma: no cover - scipy is expected in these experiments.
        raise RuntimeError("scipy is required for exact ALS quadratic quantiles") from exc

    mean, var = generalized_noncentral_chi_square_moments(
        constant, weights, noncentralities, normal_sd
    )
    sd = math.sqrt(max(var, 1e-24))
    lower_support, upper_support = generalized_noncentral_chi_square_support(
        constant, weights, normal_sd
    )

    def cdf_minus_level(value: float) -> float:
        return generalized_noncentral_chi_square_cdf(
            value,
            constant,
            weights,
            noncentralities,
            normal_sd,
            epsabs=epsabs,
            epsrel=epsrel,
        ) - level

    if math.isfinite(lower_support):
        lo = float(lower_support)
        flo = -level
    else:
        lo = mean - 8.0 * sd
        flo = cdf_minus_level(lo)
        step = 8.0 * sd
        for _ in range(80):
            if flo <= 0.0:
                break
            lo -= step
            step *= 2.0
            flo = cdf_minus_level(lo)
        if flo > 0.0:
            raise RuntimeError("failed to bracket lower tail for exact ALS quantile")

    if math.isfinite(upper_support):
        hi = float(upper_support)
        fhi = 1.0 - level
    else:
        hi = mean + 8.0 * sd
        fhi = cdf_minus_level(hi)
        step = 8.0 * sd
        for _ in range(80):
            if fhi >= 0.0:
                break
            hi += step
            step *= 2.0
            fhi = cdf_minus_level(hi)
        if fhi < 0.0:
            raise RuntimeError("failed to bracket upper tail for exact ALS quantile")

    if hi <= lo:
        return float(lo)
    xtol = max(1e-10, 1e-8 * max(1.0, abs(mean), sd))
    return float(optimize.brentq(cdf_minus_level, lo, hi, xtol=xtol, rtol=1e-8, maxiter=100))


def exact_gaussian_quadratic_error_quantiles(
    *,
    g: np.ndarray,
    H: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    uncertainty_info: Dict[str, object],
    alpha: float,
) -> Tuple[float, float]:
    Sigma = covariance_matrix_for_cells(cells, uncertainty_info)
    constant, weights, noncentralities, normal_sd = gaussian_quadratic_form_parameters(g, H, Sigma)
    lower_q = generalized_noncentral_chi_square_quantile(
        0.5 * float(alpha), constant, weights, noncentralities, normal_sd
    )
    upper_q = generalized_noncentral_chi_square_quantile(
        1.0 - 0.5 * float(alpha), constant, weights, noncentralities, normal_sd
    )
    return lower_q, upper_q


def als_error_quantiles(
    *,
    spec: FunctionalSpec,
    center: np.ndarray,
    Y: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    uncertainty_info: Dict[str, object],
    alpha: float,
) -> Tuple[float, float, str]:
    """Compute ALS uncertainty quantiles for the target functional.

    Linear mean contrasts use an analytic Gaussian interval; quadratic
    variance contrasts use the exact Gaussian quadratic-form distribution.
    """
    if spec.name not in ALS_FUNCTIONALS:
        raise ValueError(
            "ALS is only implemented for group_mean_difference and "
            "group_var_difference."
        )
    if not cells:
        return 0.0, 0.0, "degenerate_no_missing"
    grad = spec.gradient_func(center, Y, target_index=0)
    # Linear group functionals only depend on a small subset of the matrix.
    # Discard zero-gradient missing cells before constructing uncertainty
    # features; this is exact and avoids allocating huge zero Hessians.
    active_cells = [
        (int(i), int(j)) for i, j in cells
        if abs(float(grad[int(i), int(j)])) > 0.0
    ]
    if spec.name == "group_mean_difference":
        sd = linear_gaussian_sd_for_cells(grad, active_cells, uncertainty_info)
        z = normal_quantile(1.0 - 0.5 * float(alpha))
        return -z * sd, z * sd, "normal_linear"

    g = missing_vector_gradient(grad, active_cells)
    H = spec.hessian_func(center, Y, active_cells, target_index=0)
    if np.allclose(H, 0.0, atol=1e-12):
        sd = linear_gaussian_sd_for_cells(grad, active_cells, uncertainty_info)
        z = normal_quantile(1.0 - 0.5 * float(alpha))
        return -z * sd, z * sd, "normal_linear"

    lower_q, upper_q = exact_gaussian_quadratic_error_quantiles(
        g=g,
        H=H,
        cells=active_cells,
        uncertainty_info=uncertainty_info,
        alpha=float(alpha),
    )
    return lower_q, upper_q, "exact_quadratic"


def write_single_interval_csv(path: str, row: Dict[str, object]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def als_baseline_common_row(
    *,
    spec: FunctionalSpec,
    args: argparse.Namespace,
    score_key: str,
    X: np.ndarray,
    M_obs: np.ndarray,
    functional_true: float,
    functional_plugin: float,
    functional_center: float,
    beta_true: np.ndarray,
    data_seed: int,
    mask_seed: int,
    split_seed: int,
    cal_subset_seed: Optional[int],
    n_missing: int,
    n_missing_cmc: int,
    s_info: Dict[str, object],
) -> Dict[str, object]:
    return {
        "method": spec.csv_method,
        "functional": spec.name,
        "projection_mode": "als",
        "interval_endpoint": args.interval_endpoint,
        "score": args.score,
        "cmc_entry_scope": args.cmc_entry_scope,
        "cmc_active_scope": "full",
        "functional_entry_count": int(X.size),
        "cmc_entry_count": int(X.size),
        "cmc_missing_count": int(n_missing_cmc),
        "completion_train_observed": int(np.count_nonzero(M_obs)),
        "g_train_observed": int(np.count_nonzero(M_obs)),
        "n": args.n,
        "m": args.m,
        "p_obs": args.p_obs,
        "missing_type": args.missing_type,
        "hetero_model": args.hetero_model if args.missing_type == "heterogeneous" else "",
        "logistic_tau": args.logistic_tau if args.missing_type == "heterogeneous" and args.hetero_model == "logistic" else None,
        "MLE_lambda": args.mle_lambda if args.missing_type == "heterogeneous" and args.hetero_model == "logistic" else None,
        "mle_thinning_probability": (
            1.0 - float(args.calibration_split_ratio)
            if args.missing_type == "heterogeneous" else None
        ),
        "missing_a": None,
        "missing_b": None,
        "row_hetero_groups": args.row_hetero_groups if args.missing_type == "heterogeneous" and args.hetero_model == "row_hetero" else None,
        "row_hetero_probs": args.row_hetero_probs if args.missing_type == "heterogeneous" and args.hetero_model == "row_hetero" else None,
        "subset_r": int(n_missing),
        "subset_r_requested": args.subset_r,
        "subset_r_input_mode": "not_used",
        "subset_r_fixed_requested": args.subset_r,
        "subset_r_fraction": None,
        "n_sub": 1,
        "n_sub_requested": args.n_sub,
        "subset_sampling": None,
        "subset_sampling_regime": "not_used",
        "subset_n_missing": int(n_missing),
        "subset_total_slots": "",
        "subset_covered_missing": "",
        "subset_min_entry_degree": "",
        "subset_max_entry_degree": "",
        "subset_pairwise_disjoint": "",
        "subset_all_missing_covered": "",
        "eta": None,
        "vote_threshold": None,
        "rand_threshold_u": None,
        "rand_threshold_seed": None,
        "alpha": args.alpha,
        "alpha_score": args.alpha,
        "data_seed": data_seed,
        "mask_seed": mask_seed,
        "split_seed": split_seed,
        "cal_subset_seed": cal_subset_seed,
        "ridge_lambda": None,
        "grad_l2_t": None,
        "sample_subset_seed": None,
        "sample_subset_seed_base": None,
        "ncal": 0,
        "required_count": None,
        "required_counts": "",
        "subset_true_active_count": None,
        "subset_true_vote_fraction": None,
        "majority_region_true_covered": None,
        "true_functional": functional_true,
        "plugin_functional": functional_plugin,
        "center_functional": functional_center,
        "beta_true_0": beta_true[0],
        "gurobi_seed": None,
        "threads": args.threads,
        "p_obs_hat": s_info.get("p_obs_hat"),
        "sigma_hat": s_info.get("sigma_hat"),
        "svd_rank_used": s_info.get("svd_rank_used"),
    }
