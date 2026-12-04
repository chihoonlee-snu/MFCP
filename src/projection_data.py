"""Data generation, missingness estimation, splitting, and completion-cache helpers."""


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

def derive_rand_threshold_seed(*values: int) -> int:
    entropy = [int(value) & 0xFFFFFFFF for value in values]
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])


def idx_from_mask(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(mask)


def parse_row_hetero_groups(text: Optional[str], n: int) -> List[Tuple[int, int]]:
    if text is None or not str(text).strip():
        raise ValueError("--row-hetero-groups is required when --hetero-model row_hetero is used")
    groups: List[Tuple[int, int]] = []
    seen = np.zeros(int(n), dtype=bool)
    for raw_piece in str(text).split(","):
        piece = raw_piece.strip()
        if not piece:
            continue
        if ":" in piece:
            left, right = piece.split(":", 1)
        elif "-" in piece:
            left, right = piece.split("-", 1)
        else:
            raise ValueError(
                f"invalid row group {piece!r}; use Python-style ranges, e.g. 0:25,25:50,50:100"
            )
        start, end = int(left), int(right)
        if start < 0 or end <= start or end > int(n):
            raise ValueError(f"row group {piece!r} must satisfy 0 <= start < end <= n={n}")
        if np.any(seen[start:end]):
            raise ValueError(f"row group {piece!r} overlaps with an earlier row group")
        seen[start:end] = True
        groups.append((start, end))
    if not groups:
        raise ValueError("--row-hetero-groups must contain at least one row group")
    if not np.all(seen):
        missing_rows = np.flatnonzero(~seen)
        preview = ",".join(str(int(x)) for x in missing_rows[:10])
        more = "..." if missing_rows.size > 10 else ""
        raise ValueError(
            "row_hetero currently requires the row groups to cover every row exactly once; "
            f"uncovered rows: {preview}{more}"
        )
    return groups


def parse_row_hetero_probs(text: Optional[str], n_groups: int) -> List[float]:
    if text is None or not str(text).strip():
        raise ValueError("--row-hetero-probs is required when --hetero-model row_hetero is used")
    probs = [float(piece.strip()) for piece in str(text).split(",") if piece.strip()]
    if len(probs) != int(n_groups):
        raise ValueError(
            f"--row-hetero-probs has length {len(probs)}, but --row-hetero-groups has length {n_groups}"
        )
    if any((not math.isfinite(p) or p <= 0.0 or p >= 1.0) for p in probs):
        raise ValueError("--row-hetero-probs values must be finite probabilities in (0, 1)")
    return probs


def row_hetero_probability_matrix(
    n: int,
    m: int,
    row_groups: Sequence[Tuple[int, int]],
    row_group_probs: Sequence[float],
) -> np.ndarray:
    if len(row_groups) != len(row_group_probs):
        raise ValueError("row_groups and row_group_probs must have the same length")
    probs = np.empty((int(n), int(m)), dtype=float)
    for (start, end), p in zip(row_groups, row_group_probs):
        probs[int(start):int(end), :] = float(p)
    return probs


def normalize_noise_spec(
    noise_model: str,
    noise_parameter: float,
    noise_constant: Optional[float],
) -> Tuple[str, float, Optional[float]]:
    """Validate a matrix-entry noise specification."""
    kind = str(noise_model).strip().lower()
    try:
        parameter = float(noise_parameter)
    except (TypeError, ValueError) as exc:
        raise ValueError("noise parameter must be numeric") from exc
    if not math.isfinite(parameter):
        raise ValueError("noise parameter must be finite")
    if kind == "gaussian":
        if parameter < 0.0 or noise_constant is not None:
            raise ValueError("Gaussian noise requires std >= 0 and no constant")
        return kind, parameter, None
    if kind == "t":
        try:
            constant = float(noise_constant)
        except (TypeError, ValueError) as exc:
            raise ValueError("t noise requires a numeric constant") from exc
        if parameter <= 0.0 or not math.isfinite(constant) or constant < 0.0:
            raise ValueError("t noise requires df > 0 and constant >= 0")
        return kind, parameter, constant
    raise ValueError("noise model must be 'gaussian' or 't'")


def generate_regression_data(
    *,
    n: int,
    m: int,
    p_obs: float,
    seed: int,
    missing_type: str = "homogeneous",
    hetero_model: str = "logistic",
    missing_a: float = 0.0,
    missing_b: float = 0.0,
    logistic_tau: float = 0.0,
    logistic_hetero_a: float = 0.5,
    row_hetero_groups: Optional[Sequence[Tuple[int, int]]] = None,
    row_hetero_probs: Optional[Sequence[float]] = None,
    mask_seed: Optional[int] = None,
    rank: int = 5,
    sigma_x: float = 0.1,
    noise_model: str = "gaussian",
    noise_parameter: Optional[float] = None,
    noise_constant: Optional[float] = None,
    sigma_y: float = 0.1,
    response_beta: Optional[Sequence[float]] = None,
    entry_lower_bound: float = -5.0,
    entry_upper_bound: float = 5.0,
    return_generation_info: bool = False,
) -> (
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]
):
    """Generate data and, when requested, return its generation metadata."""
    rng = np.random.default_rng(seed)
    rng_mask = np.random.default_rng(seed if mask_seed is None else int(mask_seed))
    k = max(1, min(rank, n, m))
    L = rng.normal(size=(n, k))
    F = rng.normal(size=(m, k))
    latent_signal = L @ F.T
    parameter = sigma_x if noise_parameter is None else noise_parameter
    noise_kind, parameter, constant = normalize_noise_spec(
        noise_model,
        parameter,
        noise_constant,
    )
    if noise_kind == "gaussian":
        entry_noise = parameter * rng.normal(size=(n, m))
    else:
        entry_noise = float(constant) * rng.standard_t(parameter, size=(n, m))
    X = latent_signal + entry_noise
    X = np.clip(X, entry_lower_bound, entry_upper_bound)

    beta_true = np.zeros(m)
    if response_beta is None:
        beta_true[0] = 1.25
        if m > 1:
            beta_true[1] = 0.75
        if m > 2:
            beta_true[2] = -0.50
    else:
        response_beta_array = np.asarray(response_beta, dtype=float)
        if response_beta_array.ndim != 1 or response_beta_array.size > m:
            raise ValueError(f"response_beta must contain at most m={m} coefficients")
        if not np.all(np.isfinite(response_beta_array)):
            raise ValueError("response_beta coefficients must be finite")
        beta_true[:response_beta_array.size] = response_beta_array
    Y = X @ beta_true + sigma_y * rng.normal(size=n)

    missing_type = str(missing_type).strip().lower()
    if missing_type == "homogeneous":
        observation_probabilities = np.full((n, m), float(p_obs), dtype=float)
        missing_u = None
        missing_v = None
    elif missing_type == "heterogeneous":
        hetero_model = str(hetero_model).strip().lower()
        if hetero_model == "logistic":
            hetero_a = float(logistic_hetero_a)
            if not math.isfinite(hetero_a) or hetero_a < 0.0:
                raise ValueError(f"logistic_hetero_a must be a finite nonnegative value, got {logistic_hetero_a!r}")
            missing_u = rng_mask.uniform(-hetero_a, hetero_a, size=n)
            missing_v = rng_mask.uniform(-hetero_a, hetero_a, size=m)
            eta = float(logistic_tau) + missing_u[:, None] + missing_v[None, :]
            observation_probabilities = 1.0 / (1.0 + np.exp(-np.clip(eta, -700.0, 700.0)))
        elif hetero_model == "row_hetero":
            if row_hetero_groups is None or row_hetero_probs is None:
                raise ValueError("row_hetero missingness requires row_hetero_groups and row_hetero_probs")
            missing_u = None
            missing_v = None
            observation_probabilities = row_hetero_probability_matrix(
                n,
                m,
                row_hetero_groups,
                row_hetero_probs,
            )
        else:
            raise ValueError(f"Unknown hetero_model: {hetero_model!r}")
    else:
        raise ValueError(f"Unknown missing_type: {missing_type!r}")
    M_obs = rng_mask.uniform(size=(n, m)) < observation_probabilities
    if return_generation_info:
        U, _, Vt = np.linalg.svd(latent_signal, full_matrices=False)
        generation_info = {
            "p_obs": float(p_obs),
            "missing_type": missing_type,
            "hetero_model": hetero_model if missing_type == "heterogeneous" else "homogeneous",
            "observation_probabilities": observation_probabilities,
            "logistic_tau": float(logistic_tau) if missing_type == "heterogeneous" and hetero_model == "logistic" else None,
            "logistic_hetero_a": float(logistic_hetero_a) if missing_type == "heterogeneous" and hetero_model == "logistic" else None,
            "missing_u": missing_u,
            "missing_v": missing_v,
            "sigma_x": float(sigma_x),
            "noise_model": noise_kind,
            "noise_parameter": float(parameter),
            "noise_constant": constant,
            "latent_rank": int(k),
            "covariance_U": U[:, :k],
            "covariance_V": Vt.T[:, :k],
        }
        return X, Y, M_obs, beta_true, generation_info
    return X, Y, M_obs, beta_true


def make_train_cal_split(
    obs_idx: np.ndarray,
    r: int,
    rng: np.random.Generator,
    cal_subset_rng: Optional[np.random.Generator] = None,
    calibration_split_ratio: float = 0.5,
):
    nobs = int(obs_idx.shape[0])
    c = float(calibration_split_ratio)
    if r <= 0:
        raise ValueError("r must be positive")
    if not math.isfinite(c) or c < 0.0 or c > 1.0:
        raise ValueError(f"calibration_split_ratio must be in [0, 1], got {calibration_split_ratio!r}")
    if nobs < r:
        return {"ncal": 0, "train_idx": obs_idx.copy(), "cal_blocks": []}
    # Algorithm 1 uses floor(c * N_obs / r), so every selected calibration
    # block has exactly r entries and the remaining observed entries train the
    # completion model.
    ncal = int(math.floor(float(nobs) * c / float(r)))
    ncal = min(ncal, int(nobs // r))
    n_cal_entries = int(r * ncal)
    if ncal < 1:
        return {"ncal": 0, "train_idx": obs_idx.copy(), "cal_blocks": []}
    cal_rows = rng.choice(nobs, size=n_cal_entries, replace=False)
    cal_mask = np.zeros(nobs, dtype=bool)
    cal_mask[cal_rows] = True
    cal_idx = obs_idx[cal_mask].copy()
    train_idx = obs_idx[~cal_mask].copy()
    block_rng = cal_subset_rng if cal_subset_rng is not None else rng
    perm = block_rng.permutation(n_cal_entries)
    cal_idx = cal_idx[perm]
    cal_blocks = [cal_idx[(j * r):((j + 1) * r)] for j in range(ncal)]
    return {"ncal": ncal, "train_idx": train_idx, "cal_blocks": cal_blocks}


def all_entry_mask_like(X: np.ndarray) -> np.ndarray:
    return np.ones_like(X, dtype=bool)


def combine_index_arrays(*arrays: np.ndarray) -> np.ndarray:
    kept = [np.asarray(arr, dtype=int).reshape((-1, 2)) for arr in arrays if np.asarray(arr).size > 0]
    if not kept:
        return np.empty((0, 2), dtype=int)
    combined = np.vstack(kept)
    if combined.size == 0:
        return np.empty((0, 2), dtype=int)
    return np.unique(combined, axis=0)


def array_digest(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(data.shape).encode("utf-8"))
    h.update(str(data.dtype).encode("utf-8"))
    h.update(data.view(np.uint8))
    return h.hexdigest()


def shared_completion_cache_path(
    cache_dir: Optional[str],
    *,
    spec_name: str,
    score_group: str,
    X: np.ndarray,
    M_obs: np.ndarray,
    cmc_entry_mask: np.ndarray,
    completion_train_mask: np.ndarray,
    data_seed: int,
    mask_seed: int,
    split_seed: int,
    cal_subset_seed: Optional[int],
    calibration_split_ratio: float,
    als_rank: int,
    mc_maxit: int,
    mc_tol: float,
    entry_lower_bound: float,
    entry_upper_bound: float,
) -> Optional[Path]:
    if not cache_dir:
        return None
    payload = {
        "version": 5,
        "spec": spec_name,
        "score_group": score_group,
        "x": array_digest(X),
        "m_obs": array_digest(M_obs.astype(np.uint8)),
        "cmc_entry_mask": array_digest(cmc_entry_mask.astype(np.uint8)),
        "completion_train_mask": array_digest(completion_train_mask.astype(np.uint8)),
        "data_seed": int(data_seed),
        "mask_seed": int(mask_seed),
        "split_seed": int(split_seed),
        "cal_subset_seed": None if cal_subset_seed is None else int(cal_subset_seed),
        "calibration_split_ratio": float(calibration_split_ratio),
        "als_rank": int(als_rank),
        "mc_maxit": int(mc_maxit),
        "mc_tol": float(mc_tol),
        "entry_lower_bound": float(entry_lower_bound),
        "entry_upper_bound": float(entry_upper_bound),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
    return Path(cache_dir) / f"{spec_name}_{score_group}_{key}.npz"


def cal_blocks_to_array(cal_blocks: Sequence[np.ndarray], r: int) -> np.ndarray:
    if not cal_blocks:
        return np.empty((0, int(max(1, r)), 2), dtype=int)
    return np.stack([np.asarray(block, dtype=int).reshape((-1, 2)) for block in cal_blocks], axis=0)


def array_to_cal_blocks(arr: np.ndarray) -> List[np.ndarray]:
    data = np.asarray(arr, dtype=int)
    return [data[k].copy() for k in range(data.shape[0])]


def save_completion_cache(
    path: Optional[Path],
    *,
    split: Dict[str, object],
    completion_train_idx: np.ndarray,
    completion_train_mask: np.ndarray,
    Xhat_cal: np.ndarray,
    Xhat_raw: np.ndarray,
    s_hat: np.ndarray,
    s_info: Dict[str, object],
    effective_subset_r: int,
    als_runtime: float,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ncal=np.asarray([int(split["ncal"])], dtype=int),
        train_idx=np.asarray(split["train_idx"], dtype=int),
        cal_blocks=cal_blocks_to_array(split["cal_blocks"], effective_subset_r),
        completion_train_idx=np.asarray(completion_train_idx, dtype=int),
        completion_train_mask=np.asarray(completion_train_mask, dtype=bool),
        Xhat_cal=np.asarray(Xhat_cal, dtype=float),
        Xhat_raw=np.asarray(Xhat_raw, dtype=float),
        s_hat=np.asarray(s_hat, dtype=float),
        als_runtime=np.asarray([float(als_runtime)], dtype=float),
        p_obs_hat=np.asarray([float(s_info["p_obs_hat"])], dtype=float),
        sigma2_hat=np.asarray([float(s_info.get("sigma2_hat", 0.0))], dtype=float),
        sigma_hat=np.asarray([float(s_info["sigma_hat"])], dtype=float),
        svd_rank_used=np.asarray([float(s_info["svd_rank_used"])], dtype=float),
        s_min=np.asarray([float(s_info["s_min"])], dtype=float),
        s_median=np.asarray([float(s_info["s_median"])], dtype=float),
        s_max=np.asarray([float(s_info["s_max"])], dtype=float),
        covariance_U=np.asarray(s_info.get("covariance_U", np.zeros((0, 0))), dtype=float),
        covariance_V=np.asarray(s_info.get("covariance_V", np.zeros((0, 0))), dtype=float),
        observation_probabilities=np.asarray(
            s_info.get("observation_probabilities")
            if s_info.get("observation_probabilities") is not None else np.zeros((0, 0)),
            dtype=float,
        ),
    )


def load_completion_cache(path: Optional[Path]) -> Optional[Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]]:
    if path is None or not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if not {"covariance_U", "covariance_V"}.issubset(data.files):
            return None
        split = {
            "ncal": int(data["ncal"][0]),
            "train_idx": np.asarray(data["train_idx"], dtype=int),
            "cal_blocks": array_to_cal_blocks(data["cal_blocks"]),
        }
        s_info: Dict[str, object] = {
            "als_runtime": float(data["als_runtime"][0]) if "als_runtime" in data.files else 0.0,
            "p_obs_hat": float(data["p_obs_hat"][0]),
            "sigma2_hat": float(data["sigma2_hat"][0]),
            "sigma_hat": float(data["sigma_hat"][0]),
            "svd_rank_used": float(data["svd_rank_used"][0]),
            "s_min": float(data["s_min"][0]),
            "s_median": float(data["s_median"][0]),
            "s_max": float(data["s_max"][0]),
            "covariance_U": np.asarray(data["covariance_U"], dtype=float),
            "covariance_V": np.asarray(data["covariance_V"], dtype=float),
            "observation_probabilities": (
                np.asarray(data["observation_probabilities"], dtype=float)
                if "observation_probabilities" in data.files and data["observation_probabilities"].size
                else None
            ),
        }
        return (
            split,
            np.asarray(data["completion_train_idx"], dtype=int),
            np.asarray(data["completion_train_mask"], dtype=bool),
            np.asarray(data["Xhat_cal"], dtype=float),
            np.asarray(data["Xhat_raw"], dtype=float),
            np.asarray(data["s_hat"], dtype=float),
            s_info,
        )


def validate_entry_mask(mask: np.ndarray, shape: Tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.any(arr):
        raise ValueError(f"{name} must contain at least one entry")
    return arr


def estimate_heterogeneous_observation_probabilities(
    A: np.ndarray,
    relevant_mask: np.ndarray,
    relevant_training_mask: np.ndarray,
    *,
    thinning_probability: float = 0.5,
    regularization_lambda: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Fit logit(p_ij)=tau+gamma_i+delta_j using the working thinning likelihood."""
    from scipy.optimize import minimize  # type: ignore

    A = np.asarray(A, dtype=bool)
    relevant_mask = np.asarray(relevant_mask, dtype=bool)
    B = np.asarray(relevant_training_mask, dtype=bool)
    n, m = A.shape
    pi = float(thinning_probability)
    lam = float(regularization_lambda)
    if relevant_mask.shape != A.shape or B.shape != A.shape:
        raise ValueError("A, relevant_mask, and relevant_training_mask must have equal shapes")
    if not 0.0 < pi < 1.0:
        raise ValueError("thinning_probability must lie in (0, 1)")
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("regularization_lambda must be a finite nonnegative value")
    if np.any(B & (~A | ~relevant_mask)):
        raise ValueError("relevant training indicators must be observed and T-relevant")

    A_float = A.astype(float)
    B_float = B.astype(float)
    irrelevant = ~relevant_mask

    def objective_and_gradient(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        tau = float(theta[0])
        gamma_free = theta[1:n]
        gamma = np.empty(n, dtype=float)
        if n > 1:
            gamma[:n - 1] = gamma_free
            gamma[n - 1] = -float(np.sum(gamma_free))
        else:
            gamma[0] = 0.0
        delta_free = theta[n:]
        delta = np.empty(m, dtype=float)
        if m > 1:
            delta[:m - 1] = delta_free
            delta[m - 1] = -float(np.sum(delta_free))
        else:
            delta[0] = 0.0
        eta = tau + gamma[:, None] + delta[None, :]
        eta_clipped = np.clip(eta, -700.0, 700.0)
        p = 1.0 / (1.0 + np.exp(-eta_clipped))

        log_denom = np.logaddexp(0.0, eta)
        ll_irrelevant = A_float * eta - log_denom
        log_thinned_zero_numerator = np.logaddexp(0.0, eta + math.log1p(-pi))
        ll_relevant = (
            B_float * eta
            + (1.0 - B_float) * log_thinned_zero_numerator
            - log_denom
        )
        ll = float(np.sum(ll_irrelevant[irrelevant]) + np.sum(ll_relevant[relevant_mask]))

        score = np.empty_like(eta)
        score[irrelevant] = A_float[irrelevant] - p[irrelevant]
        denom = np.maximum(1.0 - pi * p[relevant_mask], 1e-15)
        score[relevant_mask] = (
            (B_float[relevant_mask] - pi * p[relevant_mask])
            * (1.0 - p[relevant_mask]) / denom
        )
        G = np.sum(score, axis=1)
        H = np.sum(score, axis=0)
        penalty = lam * (float(np.dot(gamma, gamma)) + float(np.dot(delta, delta)))
        tau_gradient = -float(np.sum(score))
        gamma_gradient = -(G[:n - 1] - G[n - 1]) if n > 1 else np.zeros(0, dtype=float)
        delta_gradient = -(H[:m - 1] - H[m - 1]) if m > 1 else np.zeros(0, dtype=float)
        if lam:
            gamma_gradient = gamma_gradient + 2.0 * lam * (gamma[:n - 1] - gamma[n - 1])
            delta_gradient = delta_gradient + 2.0 * lam * (delta[:m - 1] - delta[m - 1])
        gradient = np.concatenate([
            np.asarray([tau_gradient], dtype=float),
            gamma_gradient,
            delta_gradient,
        ])
        return -ll + penalty, gradient

    result = minimize(
        objective_and_gradient,
        np.zeros(1 + max(0, n - 1) + max(0, m - 1), dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    theta_hat = np.asarray(result.x, dtype=float)
    tau_hat = float(theta_hat[0])
    gamma_hat = np.empty(n, dtype=float)
    if n > 1:
        gamma_hat[:n - 1] = theta_hat[1:n]
        gamma_hat[n - 1] = -float(np.sum(gamma_hat[:n - 1]))
    else:
        gamma_hat[0] = 0.0
    delta_hat = np.empty(m, dtype=float)
    if m > 1:
        delta_hat[:m - 1] = theta_hat[n:]
        delta_hat[m - 1] = -float(np.sum(delta_hat[:m - 1]))
    else:
        delta_hat[0] = 0.0
    eta_hat = tau_hat + gamma_hat[:, None] + delta_hat[None, :]
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(eta_hat, -700.0, 700.0)))
    info = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(getattr(result, "nit", 0)),
        "objective": float(result.fun),
        "thinning_probability": pi,
        "regularization_lambda": lam,
        "tau_hat": tau_hat,
        "gamma_hat": gamma_hat,
        "delta_hat": delta_hat,
        "p_hat_min": float(np.min(p_hat)),
        "p_hat_mean": float(np.mean(p_hat)),
        "p_hat_max": float(np.max(p_hat)),
    }
    return p_hat, info


def estimate_row_hetero_observation_probabilities(
    A: np.ndarray,
    relevant_mask: np.ndarray,
    relevant_training_mask: np.ndarray,
    *,
    row_groups: Sequence[Tuple[int, int]],
    thinning_probability: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Fit one observation probability per row group under the working thinning likelihood."""
    A = np.asarray(A, dtype=bool)
    relevant_mask = np.asarray(relevant_mask, dtype=bool)
    B = np.asarray(relevant_training_mask, dtype=bool)
    n, m = A.shape
    pi = float(thinning_probability)
    if relevant_mask.shape != A.shape or B.shape != A.shape:
        raise ValueError("A, relevant_mask, and relevant_training_mask must have equal shapes")
    if not 0.0 < pi < 1.0:
        raise ValueError("thinning_probability must lie in (0, 1)")
    if np.any(B & (~A | ~relevant_mask)):
        raise ValueError("relevant training indicators must be observed and T-relevant")

    seen = np.zeros(n, dtype=bool)
    parsed_groups: List[Tuple[int, int]] = []
    for index, group in enumerate(row_groups):
        if len(group) != 2:
            raise ValueError(f"row_groups[{index}] must be a two-element (start, end) pair")
        start, end = int(group[0]), int(group[1])
        if start < 0 or end <= start or end > n:
            raise ValueError(f"row_groups[{index}]={group!r} must satisfy 0 <= start < end <= n")
        if np.any(seen[start:end]):
            raise ValueError(f"row_groups[{index}]={group!r} overlaps with an earlier group")
        seen[start:end] = True
        parsed_groups.append((start, end))
    if not np.all(seen):
        raise ValueError("row_hetero MLE requires row groups to cover every row exactly once")

    p_hat = np.empty((n, m), dtype=float)
    group_p: List[float] = []
    eps = 1e-10
    for start, end in parsed_groups:
        group_relevant = relevant_mask[start:end, :]
        group_irrelevant = ~group_relevant
        group_A = A[start:end, :]
        group_B = B[start:end, :]

        n_irrel = int(np.count_nonzero(group_irrelevant))
        y_irrel = int(np.count_nonzero(group_A & group_irrelevant))
        n_rel = int(np.count_nonzero(group_relevant))
        y_rel = int(np.count_nonzero(group_B & group_relevant))
        if n_irrel + n_rel <= 0:
            raise ValueError(f"row group [{start}, {end}) contains no cells")

        def score_derivative(p: float) -> float:
            return (
                (y_irrel + y_rel) / p
                - (n_irrel - y_irrel) / (1.0 - p)
                - pi * (n_rel - y_rel) / (1.0 - pi * p)
            )

        lo, hi = eps, 1.0 - eps
        dlo = score_derivative(lo)
        dhi = score_derivative(hi)
        if dlo <= 0.0:
            p_group = lo
        elif dhi >= 0.0:
            p_group = hi
        else:
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if score_derivative(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            p_group = 0.5 * (lo + hi)
        p_hat[start:end, :] = p_group
        group_p.append(float(p_group))

    info = {
        "success": True,
        "status": 0,
        "message": "closed-form one-dimensional row-group likelihood solved by bisection",
        "iterations": 0,
        "objective": math.nan,
        "row_groups": parsed_groups,
        "row_group_p_hat": group_p,
        "p_hat_min": float(np.min(p_hat)),
        "p_hat_mean": float(np.mean(p_hat)),
        "p_hat_max": float(np.max(p_hat)),
    }
    return p_hat, info
