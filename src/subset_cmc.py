"""Subset-wise conformal matrix-completion sampling and region constraints."""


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

from projection_scores import (
    functional_gradient_coefficients_for_cells,
    q_for_subset,
    validate_grad_l2_t,
)

def subset_required_count_from_eta(n_sub: int, eta: float) -> int:
    if n_sub < 1:
        raise ValueError("n_sub must be positive")
    if not (0.0 < eta <= 1.0):
        raise ValueError("eta must be in (0, 1]")
    return int(math.floor((1.0 - eta) * n_sub) + 1)


def subset_required_count_from_vote_threshold(n_sub: int, threshold: float) -> int:
    if n_sub < 1:
        raise ValueError("n_sub must be positive")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("vote threshold must be in [0, 1]")
    return int(math.floor(float(threshold) * n_sub) + 1)


def majority_subset_r_max(
    n_missing_cmc: int,
    n_observed_cmc: int,
    alpha: float,
    calibration_split_ratio: float = 0.5,
) -> int:
    """Largest feasible subset size for majority-vote CMC calibration."""
    n_missing = int(n_missing_cmc)
    n_observed = int(n_observed_cmc)
    alpha_value = float(alpha)
    c = float(calibration_split_ratio)
    if not math.isfinite(alpha_value) or alpha_value <= 0.0:
        raise ValueError(f"alpha must be positive to compute fraction-mode subset_r; got {alpha!r}.")
    if not math.isfinite(c) or c < 0.0 or c > 1.0:
        raise ValueError(
            f"calibration_split_ratio must be in [0, 1] to compute fraction-mode subset_r; "
            f"got {calibration_split_ratio!r}."
        )
    majority_blocks = int(math.ceil(2.0 / alpha_value - 1.0))
    if majority_blocks < 1:
        raise ValueError(
            f"alpha={alpha_value!r} gives ceil(2/alpha - 1)={majority_blocks}; "
            "expected a positive majority calibration block count."
        )
    observed_limited = int(math.floor(float(n_observed) * c / float(majority_blocks)))
    return max(0, min(n_missing, observed_limited))


def product_bounds(lb1: float, ub1: float, lb2: float, ub2: float) -> Tuple[float, float]:
    vals = [lb1 * lb2, lb1 * ub2, ub1 * lb2, ub1 * ub2]
    return float(min(vals)), float(max(vals))


def full_missing_subset(M_obs: np.ndarray) -> List[List[Tuple[int, int]]]:
    missing = [(int(i), int(j)) for i, j in zip(*np.where(~M_obs))]
    if not missing:
        return []
    return [missing]


def singleton_missing_subsets(M_obs: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Return one deterministic size-one CMC subset for every missing entry."""
    return [[(int(i), int(j))] for i, j in zip(*np.where(~M_obs))]


def structured_sampling_regime(M_obs: np.ndarray, subset_r: int, n_sub: int) -> str:
    n_missing = int(np.count_nonzero(~M_obs))
    if n_missing == 0:
        return "empty"
    r = int(subset_r)
    m = int(n_sub)
    if m <= 0:
        raise ValueError("Structured subset sampling is impossible: n_sub must be positive when missing entries exist.")
    if not (1 <= r <= n_missing):
        raise ValueError(f"Structured subset sampling requires 1 <= subset_r <= N_mis; got subset_r={r}, N_mis={n_missing}.")
    return "cover" if m * r >= n_missing else "disjoint"


def sample_structured_missing_subsets(M_obs: np.ndarray, subset_r: int, n_sub: int, seed: int) -> List[List[Tuple[int, int]]]:
    """Sample a permutation-invariant dependent missing-subset family.

    The sampled subsets are not independent. Independence is not needed for the
    marginal coverage proof: because the construction starts from a random
    permutation of missing entries and then applies a symmetric rule, each
    sampled S_l is marginally uniform over all r-subsets of O^c.  Therefore,
    conditional on the split, E[H_hat_r(X)] = H_r(X), so Markov gives the
    sampled-region marginal guarantee without an independent-sampling penalty. This
    is marginal over the sampled subset family, not conditional on a fixed one.
    """
    rng = np.random.default_rng(seed)
    missing = [(int(i), int(j)) for i, j in zip(*np.where(~M_obs))]
    n_missing = len(missing)
    if n_missing == 0:
        return []
    m = int(n_sub)
    r = int(subset_r)
    if m <= 0:
        raise ValueError("Structured subset sampling is impossible: n_sub must be positive when missing entries exist.")
    if not (1 <= r <= n_missing):
        raise ValueError(f"Structured subset sampling requires 1 <= subset_r <= N_mis; got subset_r={r}, N_mis={n_missing}.")

    permuted = list(map(int, rng.permutation(n_missing)))
    if m * r < n_missing:
        selected = permuted[:m * r]
        subset_indices = [selected[(ell * r):((ell + 1) * r)] for ell in range(m)]
    else:
        subset_indices = [[] for _ in range(m)]
        for t, idx in enumerate(permuted):
            subset_indices[t % m].append(idx)

        all_indices = np.arange(n_missing, dtype=int)
        for indices in subset_indices:
            need = r - len(indices)
            if need <= 0:
                continue
            present = set(indices)
            available = np.asarray([idx for idx in all_indices if int(idx) not in present], dtype=int)
            extra = rng.choice(available, size=need, replace=False)
            indices.extend(int(idx) for idx in extra)

    for indices in subset_indices:
        order = list(map(int, rng.permutation(len(indices))))
        indices[:] = [indices[pos] for pos in order]
    subset_order = list(map(int, rng.permutation(m)))
    subset_indices = [subset_indices[pos] for pos in subset_order]
    subsets = [[missing[int(idx)] for idx in indices] for indices in subset_indices]
    diag = missing_subset_coverage_diagnostics(M_obs, subsets, r)
    if any(len(subset) != r for subset in subsets):
        raise RuntimeError("Structured subset sampling verification failed: at least one subset has wrong size.")
    if any(len(set(subset)) != r for subset in subsets):
        raise RuntimeError("Structured subset sampling verification failed: at least one subset contains duplicate cells.")
    if m * r >= n_missing and not bool(diag["all_missing_covered"]):
        raise RuntimeError("Structured subset sampling verification failed: cover regime did not cover all missing entries.")
    if m * r < n_missing and not bool(diag["pairwise_disjoint"]):
        raise RuntimeError("Structured subset sampling verification failed: disjoint regime produced overlapping subsets.")
    return subsets


def sample_missing_subset_family(
    M_obs: np.ndarray,
    subset_r: int,
    n_sub: int,
    seed: int,
) -> List[List[Tuple[int, int]]]:
    """Sample the missing-entry CMC subsets used to calibrate the projection region.

    The construction is marginally uniform over subsets and switches between
    disjoint and covering regimes according to the available subset slots.
    """
    return sample_structured_missing_subsets(M_obs, subset_r, n_sub, seed)


def missing_subset_coverage_diagnostics(
    M_obs: np.ndarray,
    subsets: Sequence[Sequence[Tuple[int, int]]],
    subset_r: int,
) -> Dict[str, object]:
    missing = [(int(i), int(j)) for i, j in zip(*np.where(~M_obs))]
    index = {cell: pos for pos, cell in enumerate(missing)}
    degrees = np.zeros(len(missing), dtype=int)
    for subset in subsets:
        seen = set()
        for cell in subset:
            key = (int(cell[0]), int(cell[1]))
            if key in index and key not in seen:
                degrees[index[key]] += 1
                seen.add(key)
    total_slots = int(sum(len(subset) for subset in subsets))
    pairwise_disjoint = bool(np.max(degrees) <= 1) if degrees.size else True
    covered_missing = int(np.count_nonzero(degrees)) if degrees.size else 0
    return {
        "n_missing": int(len(missing)),
        "n_sub": int(len(subsets)),
        "subset_r": int(subset_r),
        "total_slots": total_slots,
        "covered_missing": covered_missing,
        "min_entry_degree": int(np.min(degrees)) if degrees.size else 0,
        "max_entry_degree": int(np.max(degrees)) if degrees.size else 0,
        "pairwise_disjoint": pairwise_disjoint,
        "all_missing_covered": bool(covered_missing == len(missing)),
        "structured_regime": "empty" if not missing else ("cover" if total_slots >= len(missing) else "disjoint"),
    }


def add_majority_region(
    model: gp.Model,
    Z: Dict[Tuple[int, int], gp.Var],
    *,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    center: np.ndarray,
    subsets: Sequence[Sequence[Tuple[int, int]]],
    required_count: int,
    q: object,
    score: str,
    entry_lower_bound: float,
    entry_upper_bound: float,
    s_hat: Optional[np.ndarray] = None,
    grad_center: Optional[np.ndarray] = None,
    ridge_lambda: float = 0.5,
    grad_l2_t: float = 0.5,
    grad_l2_scale_info: Optional[Dict[str, object]] = None,
    target_index: int = 0,
) -> List[gp.Var]:
    """Add conformal score constraints and a required-majority vote condition.

    Missing entries are Gurobi variables while observed entries remain fixed;
    the returned binary variables record which sampled subset constraints are
    active in the feasible projection region.
    """
    n, m = X.shape

    # Missing-only Z formulation: observed entries are constants X[i,j].
    # Since subsets are sampled from missing entries only, every cell used below
    # should have a corresponding Z[(i,j)] variable.
    if len(subsets) == 0:
        return []

    # When every subset must be active, impose those score constraints directly.
    # This is the CMC-Bonf region and avoids unnecessary binary vote variables.
    if int(required_count) >= len(subsets):
        add_active_subset_region(
            model,
            Z,
            X=X,
            Y=Y,
            M_obs=M_obs,
            center=center,
            subsets=subsets,
            s_hat=s_hat,
            grad_center=grad_center,
            ridge_lambda=ridge_lambda,
            grad_l2_t=grad_l2_t,
            grad_l2_scale_info=grad_l2_scale_info,
            target_index=target_index,
            q=q,
            score=score,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
        )
        return []

    u_vars = []
    L = float(entry_lower_bound)
    U = float(entry_upper_bound)
    score_key = canonical_score_name(score)

    for b, cells in enumerate(subsets):
        u = model.addVar(vtype=GRB.BINARY, name=f"mv_{b}")
        u_vars.append(u)
        q_b = q_for_subset(q, b)
        if not np.isfinite(q_b):
            continue

        if score_key == "max":
            # Standardized entrywise max score:
            #     u_b = 1 => |Z_ij-center_ij| / s_hat_ij <= q.
            for i, j in cells:
                c = float(center[i, j])
                scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                rad = q_b * scale
                model.addGenConstrIndicator(u, True, Z[i, j] - c <= rad, name=f"mv_pos_ind_{b}_{i}_{j}")
                model.addGenConstrIndicator(u, True, c - Z[i, j] <= rad, name=f"mv_neg_ind_{b}_{i}_{j}")

        elif score_key == "l2":
            # Standardized entrywise l2 score:
            #     sum ((Z_ij-center_ij)/s_hat_ij)^2 <= q^2.
            expr = gp.QuadExpr()
            max_sum_sq = 0.0
            for i, j in cells:
                c = float(center[i, j])
                scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                expr.add(((Z[i, j] - c) * (Z[i, j] - c)) / (scale * scale))
                max_sum_sq += (max(abs(L - c), abs(U - c)) / scale) ** 2
            big_m = max(0.0, max_sum_sq - q_b ** 2) + 1.0
            model.addQConstr(expr <= q_b ** 2 + big_m * (1 - u), name=f"mv_l2_{b}")

        elif score_key == "grad":
            if grad_center is None:
                raise ValueError("grad_center is required for grad score")
            coeffs = functional_gradient_coefficients_for_cells(
                grad_center, cells, s_hat=s_hat, normalized=False
            )
            expr = gp.LinExpr()
            for a, (i, j) in enumerate(cells):
                coeff = float(coeffs[a])
                if coeff != 0.0:
                    scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                    expr.add(coeff * ((Z[i, j] - float(center[i, j])) / scale))
            pos_rad = q_b
            neg_rad = q_b
            model.addGenConstrIndicator(u, True, expr <= pos_rad, name=f"mv_grad_pos_{b}")
            model.addGenConstrIndicator(u, True, -expr <= neg_rad, name=f"mv_grad_neg_{b}")

        elif score_key == "grad-l2":
            if grad_center is None:
                raise ValueError("grad_center is required for grad-l2 score")
            t_grad = validate_grad_l2_t(grad_l2_t)
            l2_expr = gp.QuadExpr()
            max_sum_sq = 0.0
            for i, j in cells:
                c0 = float(center[i, j])
                scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                l2_expr.add(((Z[i, j] - c0) * (Z[i, j] - c0)) / (scale * scale))
                max_sum_sq += (max(abs(L - c0), abs(U - c0)) / scale) ** 2
            l2_rad = q_b
            big_m_l2 = max(0.0, max_sum_sq - l2_rad ** 2) + 1.0
            model.addQConstr(l2_expr <= l2_rad ** 2 + big_m_l2 * (1 - u), name=f"mv_grad_l2_l2_{b}")

            coeffs = functional_gradient_coefficients_for_cells(
                grad_center, cells, s_hat=s_hat, normalized=True
            )
            expr = gp.LinExpr()
            for a, (i, j) in enumerate(cells):
                coeff = float(coeffs[a])
                if coeff != 0.0:
                    scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                    expr.add(coeff * ((Z[i, j] - float(center[i, j])) / scale))
            if np.any(coeffs):
                pos_rad = q_b * t_grad
                neg_rad = q_b * t_grad
                model.addGenConstrIndicator(u, True, expr <= pos_rad, name=f"mv_grad_l2_pos_{b}")
                model.addGenConstrIndicator(u, True, -expr <= neg_rad, name=f"mv_grad_l2_neg_{b}")

        else:
            raise ValueError("score must be max/l2/grad/grad-l2")

    model.addConstr(gp.quicksum(u_vars) >= int(required_count), name="majority_count")
    return u_vars


def add_active_subset_region(
    model: gp.Model,
    Z: Dict[Tuple[int, int], gp.Var],
    *,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    center: np.ndarray,
    subsets: Sequence[Sequence[Tuple[int, int]]],
    q: object,
    score: str,
    entry_lower_bound: float,
    entry_upper_bound: float,
    s_hat: Optional[np.ndarray] = None,
    grad_center: Optional[np.ndarray] = None,
    ridge_lambda: float = 0.5,
    grad_l2_t: float = 0.5,
    grad_l2_scale_info: Optional[Dict[str, object]] = None,
    target_index: int = 0,
) -> None:
    """Enforce score constraints directly for a fixed active set.

    This is the active-set enumeration counterpart of add_majority_region.
    There are no vote binaries and no activation big-M constants: every subset
    passed here is required to satisfy its score constraint.
    """
    n, m = X.shape
    if len(subsets) == 0:
        return
    score_key = canonical_score_name(score)

    for b, cells in enumerate(subsets):
        q_b = q_for_subset(q, b)
        if not np.isfinite(q_b):
            continue
        if score_key == "max":
            for i, j in cells:
                c0 = float(center[i, j])
                scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                rad = q_b * scale
                model.addConstr(Z[i, j] - c0 <= rad, name=f"act_pos_{b}_{i}_{j}")
                model.addConstr(c0 - Z[i, j] <= rad, name=f"act_neg_{b}_{i}_{j}")

        elif score_key == "l2":
            expr = gp.QuadExpr()
            for i, j in cells:
                c0 = float(center[i, j])
                scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                expr.add(((Z[i, j] - c0) * (Z[i, j] - c0)) / (scale * scale))
            model.addQConstr(expr <= q_b ** 2, name=f"act_l2_{b}")

        elif score_key == "grad":
            if grad_center is None:
                raise ValueError("grad_center is required for grad score")
            coeffs = functional_gradient_coefficients_for_cells(
                grad_center, cells, s_hat=s_hat, normalized=False
            )
            expr = gp.LinExpr()
            for a, (i, j) in enumerate(cells):
                coeff = float(coeffs[a])
                if coeff != 0.0:
                    scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                    expr.add(coeff * ((Z[i, j] - float(center[i, j])) / scale))
            pos_rad = q_b
            neg_rad = q_b
            model.addConstr(expr <= pos_rad, name=f"act_grad_pos_{b}")
            model.addConstr(-expr <= neg_rad, name=f"act_grad_neg_{b}")

        elif score_key == "grad-l2":
            if grad_center is None:
                raise ValueError("grad_center is required for grad-l2 score")
            t_grad = validate_grad_l2_t(grad_l2_t)
            l2_expr = gp.QuadExpr()
            for i, j in cells:
                c0 = float(center[i, j])
                scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                l2_expr.add(((Z[i, j] - c0) * (Z[i, j] - c0)) / (scale * scale))
            l2_rad = q_b
            model.addQConstr(l2_expr <= l2_rad ** 2, name=f"act_grad_l2_l2_{b}")

            coeffs = functional_gradient_coefficients_for_cells(
                grad_center, cells, s_hat=s_hat, normalized=True
            )
            expr = gp.LinExpr()
            for a, (i, j) in enumerate(cells):
                coeff = float(coeffs[a])
                if coeff != 0.0:
                    scale = 1.0 if s_hat is None else float(max(s_hat[i, j], 1e-12))
                    expr.add(coeff * ((Z[i, j] - float(center[i, j])) / scale))
            if np.any(coeffs):
                pos_rad = q_b * t_grad
                neg_rad = q_b * t_grad
                model.addConstr(expr <= pos_rad, name=f"act_grad_l2_pos_{b}")
                model.addConstr(-expr <= neg_rad, name=f"act_grad_l2_neg_{b}")

        else:
            raise ValueError("score must be max/l2/grad/grad-l2")
