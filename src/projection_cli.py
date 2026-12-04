"""Command-line orchestration for one functional-projection run."""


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
    is_bonferroni_score,
    is_full_score_name,
    is_randomized_majority_score,
)
from projection_data import normalize_noise_spec

from projection_common_api import *
import projection_common_api as base
from projection_types import ALS_FUNCTIONALS, ALS_SCORES, FunctionalSpec
from als_projection import als_baseline_common_row, als_error_quantiles, patch_base_functional, write_single_interval_csv
from majority_vote_projection import drain_progress_queue, solve_subset_batch_worker


def _index_set(indices: np.ndarray) -> set[tuple[int, int]]:
    """Convert an index array into an order-independent set of matrix cells."""
    array = np.asarray(indices, dtype=int).reshape((-1, 2))
    return {(int(i), int(j)) for i, j in array}


def calibration_indices(cal_blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Return the unique union of calibration blocks as an ``(k, 2)`` array."""
    return combine_index_arrays(*cal_blocks)


def validate_conformal_split(
    *,
    split_obs_idx: np.ndarray,
    split: Dict[str, object],
    outside_cmc_obs_idx: np.ndarray,
    completion_train_idx: np.ndarray,
    effective_subset_r: int,
) -> Dict[str, int]:
    """Enforce Algorithm 1's disjoint train/calibration construction.

    The completion fit, uncertainty estimate, and conformal scores must use
    one shared split.  A failure here signals a scientific implementation
    error rather than a recoverable numerical issue.
    """
    blocks = list(split["cal_blocks"])
    if any(np.asarray(block).reshape((-1, 2)).shape[0] != int(effective_subset_r) for block in blocks):
        raise RuntimeError("Calibration blocks must all have size effective_subset_r")
    calibration_idx = calibration_indices(blocks)
    all_block_entries = sum(np.asarray(block).reshape((-1, 2)).shape[0] for block in blocks)
    calibration_set = _index_set(calibration_idx)
    train_set = _index_set(np.asarray(split["train_idx"], dtype=int))
    split_observed_set = _index_set(split_obs_idx)
    completion_set = _index_set(completion_train_idx)
    expected_completion = combine_index_arrays(
        np.asarray(split["train_idx"], dtype=int), outside_cmc_obs_idx
    )
    expected_completion_set = _index_set(expected_completion)
    if len(calibration_set) != all_block_entries:
        raise RuntimeError("Calibration blocks overlap or contain duplicate entries")
    if calibration_set.intersection(train_set):
        raise RuntimeError("Calibration entries overlap split training entries")
    if train_set.union(calibration_set) != split_observed_set:
        raise RuntimeError("Split training and calibration entries do not partition CMC-scope observations")
    overlap_count = len(calibration_set.intersection(completion_set))
    if overlap_count:
        raise RuntimeError(
            f"Calibration entries must not be used for completion training; overlap_count={overlap_count}"
        )
    if completion_set != expected_completion_set:
        raise RuntimeError("completion_train_idx must equal split training entries union outside-CMC observations")
    return {
        "calibration_entry_count": len(calibration_set),
        "train_cal_overlap_count": overlap_count,
        "completion_train_observed": len(completion_set),
    }


def build_score_linearization_center(
    X: np.ndarray,
    Xhat_cal: np.ndarray,
    completion_train_mask: np.ndarray,
) -> np.ndarray:
    """Construct X_tilde: observed values only on the completion-training mask."""
    if X.shape != Xhat_cal.shape or X.shape != completion_train_mask.shape:
        raise ValueError("X, Xhat_cal, and completion_train_mask must have the same shape")
    center = np.asarray(Xhat_cal, dtype=float).copy()
    center[np.asarray(completion_train_mask, dtype=bool)] = X[np.asarray(completion_train_mask, dtype=bool)]
    return center


def projection_mode_label(*, is_baseline: bool, is_als_baseline: bool, is_bonferroni: bool, is_full_method: bool) -> str:
    """Return the unambiguous machine-readable projection-family label."""
    if is_baseline:
        return "Bound"
    if is_als_baseline:
        return "als"
    if is_bonferroni:
        return "CMC-Bonf"
    if is_full_method:
        return "full"
    return "majority"


def score_description(score_key: str, spec_name: str, grad_l2_t: float) -> Optional[str]:
    """Return the paper-facing score description used in run logs."""
    if score_key == "grad":
        return f"grad score uses |<g_tilde_{spec_name}, v>| without gradient normalization"
    if score_key == "grad-l2":
        return (
            "grad-l2 score uses max(||v||_2, |<u, v>|/t), where "
            f"u is the normalized g_tilde_{spec_name} direction and t={grad_l2_t}"
        )
    return None

def build_parser(spec: FunctionalSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=spec.description)
    parser.add_argument("--score", type=str, default="max", choices=SCORE_CHOICES)
    parser.add_argument("--ridge-lambda", dest="ridge_lambda", type=float, default=0.5, help=argparse.SUPPRESS)
    parser.add_argument("--functional-c", dest="ridge_lambda", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--grad-l2-t", dest="grad_l2_t", type=float, default=0.5, help="Directional parameter t for grad-l2. The score is max(||v||_2, |<u,v>|/t), where u is normalized and 0 < t <= 1. Default: 0.5.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--m", type=int, default=5)
    parser.add_argument("--p-obs", type=float, default=0.9)
    parser.add_argument("--missing-type", choices=("homogeneous", "heterogeneous"), default="homogeneous")
    parser.add_argument("--hetero-model", choices=("logistic", "row_hetero"), default="logistic")
    parser.add_argument("--missing-a", type=float, default=0.0)
    parser.add_argument("--missing-b", type=float, default=0.0)
    parser.add_argument("--logistic-tau", type=float, default=0.0)
    parser.add_argument("--logistic-hetero-a", type=float, default=0.5, help="Logistic heterogeneous missingness amplitude: gamma_i, delta_j iid U[-a,a]. Default: 0.5.")
    parser.add_argument("--mle-lambda", type=float, default=0.0)
    parser.add_argument("--row-hetero-groups", type=str, default=None, help="Row groups for row_hetero, e.g. 0:25,25:50,50:100.")
    parser.add_argument("--row-hetero-probs", type=str, default=None, help="Group probabilities for row_hetero, e.g. 0.85,0.90,0.95.")
    parser.add_argument("--subset-r", type=int, default=10)
    parser.add_argument("--subset-r-fraction", type=float, default=None, help="If set, use ceil(fraction * min(N_T_mis, floor(N_T_obs * calibration_split_ratio / ceil(2/alpha - 1)))) as subset_r. Must satisfy 0 < fraction <= 1.")
    parser.add_argument("--subset-r-mode", choices=("fixed", "fraction", "mixed"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--n-sub", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--q-override", type=float, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--mask-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--cal-subset-seed", type=int, default=None)
    parser.add_argument("--calibration-split-ratio", type=float, default=0.5, help="Fraction c of functional-relevant observed entries allocated to calibration blocks. ncal=floor(N_obs_relevant*c/subset_r), capped to complete size-r blocks. Default: 0.5.")
    parser.add_argument("--subset-seed", type=int, default=None)
    parser.add_argument("--sample-subset-seed", type=int, default=None)
    parser.add_argument("--rand-threshold-seed", type=int, default=None, help="Seed for U in the MFCP-Maj-* threshold 1/2 + U/2. Defaults to a separate stream derived from the sample-subset seed.")
    parser.add_argument("--rank", dest="data_rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data-rank", dest="data_rank", type=int, default=None, help="Latent rank used when generating X. Default: 5.")
    parser.add_argument("--als-rank", dest="als_rank", type=int, default=None, help="Rank used by ALS matrix completion and local-uncertainty SVD. Default: 5.")
    parser.add_argument("--sigma-x", type=float, default=0.1)
    parser.add_argument("--noise-model", choices=("gaussian", "t"), default="gaussian")
    parser.add_argument(
        "--noise-parameter",
        type=float,
        default=None,
        help="Gaussian std or Student-t degrees of freedom. Defaults to --sigma-x for Gaussian noise.",
    )
    parser.add_argument("--noise-constant", type=float, default=None, help="Scale in constant * t_df.")
    parser.add_argument("--sigma-y", type=float, default=0.1)
    parser.add_argument(
        "--response-beta",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--entry-lower-bound", type=float, default=-5.0)
    parser.add_argument("--entry-upper-bound", type=float, default=5.0)
    parser.add_argument("--rank-max", dest="rank_max", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--mc-maxit", type=int, default=200)
    parser.add_argument("--mc-tol", type=float, default=1e-5)
    parser.add_argument("--target-index", type=int, default=0, help="Accepted for score helper compatibility; ignored by mean/singular functionals.")
    parser.add_argument("--cmc-entry-scope", choices=("full", "functional"), default="full", help="Use all entries for CMC, or restrict CMC split/calibration/subset sampling to entries used by the functional.")
    parser.add_argument("--solve-time-limit", type=float, default=120.0)
    parser.add_argument("--stage2-time-limit", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mip-focus", type=int, default=1)
    parser.add_argument("--numeric-focus", type=int, default=1)
    parser.add_argument("--obbt", type=int, default=-1)
    parser.add_argument("--cuts", type=int, default=-1)
    parser.add_argument("--presolve", type=int, default=-1)
    parser.add_argument("--var-branch", type=int, default=-1)
    parser.add_argument("--gurobi-seed-list", dest="seed_list", type=str, default="7", help="Comma-separated Gurobi Seed values. Multiple values enable seed racing when --seed-time-limit is positive.")
    parser.add_argument("--seed-list", dest="seed_list", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--seed-time-limit", type=float, default=None, help="If set with multiple Gurobi seeds, run each seed for this many seconds, keep the smallest absolute gap, then continue it for the remaining solve time.")
    parser.add_argument("--feasibility-tol", type=float, default=1e-6)
    parser.add_argument("--optimality-tol", type=float, default=1e-6)
    parser.add_argument("--absolute-gap-tol", type=float, default=None)
    parser.add_argument("--abs-gap-tol", dest="absolute_gap_tol", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--relative-mip-gap", type=float, default=None)
    parser.add_argument("--no-sse-bound", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-yte-identity", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-interval", type=float, default=5.0)
    parser.add_argument("--interval-endpoint", choices=("objbound", "midpoint", "incumbent"), default="objbound", help="Endpoint used for final interval coverage/length: Gurobi ObjBound, midpoint between incumbent and ObjBound, or the final incumbent value.")
    parser.add_argument("--run-label", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--gurobi-output", action="store_true")
    parser.add_argument("--log-file-prefix", type=str, default=None)
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--shared-cache-dir", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--reuse-bound-result", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--weight-source",
        choices=("estimated", "true", "homo", "temperature"),
        default="estimated",
        help="Observation-probability source for heterogeneous conformal weights.",
    )
    parser.add_argument(
        "--weight-kappa",
        type=float,
        default=1.0,
        help="Temperature multiplier for --weight-source temperature.",
    )
    parser.add_argument(
        "--real-data-npz",
        type=str,
        default=None,
        help="Optional fixed real-data matrix cache with X and base_observed arrays.",
    )
    if spec.add_extra_args is not None:
        spec.add_extra_args(parser)
    return parser


def run_projection_main(spec: FunctionalSpec) -> None:
    """Run one complete projection interval experiment from command-line inputs.

    It generates or loads data, performs matrix completion and calibration,
    constructs the CMC projection region, solves both interval endpoints, and
    writes one machine-readable result row.
    """
    patch_base_functional(spec)
    parser = build_parser(spec)
    args = parser.parse_args()

    if args.stage2_time_limit is not None:
        print("[warning] --stage2-time-limit is deprecated; use --solve-time-limit instead.")
    if args.seed is not None and args.data_seed is not None and int(args.seed) != int(args.data_seed):
        raise ValueError("Use only one data seed: --data-seed and deprecated --seed were both supplied with different values.")
    if args.subset_seed is not None and args.sample_subset_seed is not None and int(args.subset_seed) != int(args.sample_subset_seed):
        raise ValueError("Use only one sample subset seed: --subset-seed and --sample-subset-seed were both supplied with different values.")
    if args.n_sub < 1:
        raise ValueError("n-sub must be positive")
    score_key = base.canonical_score_name(args.score)
    is_baseline = score_key == "Bound"
    is_als = score_key in ALS_SCORES
    is_als_baseline = is_als
    if is_als and spec.name not in ALS_FUNCTIONALS:
        raise ValueError(f"ALS is not implemented for functional {spec.name!r}")
    is_full_method = base.is_full_score_name(args.score)
    is_bonferroni = is_bonferroni_score(args.score)
    if score_key == "grad-l2":
        base.validate_grad_l2_t(args.grad_l2_t)
    if args.entry_lower_bound >= args.entry_upper_bound:
        raise ValueError("entry-lower-bound must be smaller than entry-upper-bound")
    data_rank = int(args.data_rank if args.data_rank is not None else 5)
    als_rank = int(args.als_rank if args.als_rank is not None else (args.rank_max if args.rank_max is not None else 5))
    noise_parameter = args.sigma_x if args.noise_parameter is None else args.noise_parameter
    noise_model, noise_parameter, noise_constant = normalize_noise_spec(
        args.noise_model,
        noise_parameter,
        args.noise_constant,
    )
    response_beta = (
        None
        if args.response_beta is None
        else [float(value.strip()) for value in args.response_beta.split(",")]
    )
    data_seed = int(args.data_seed if args.data_seed is not None else (args.seed if args.seed is not None else 0))
    mask_seed = int(args.mask_seed if args.mask_seed is not None else data_seed)
    np.random.seed(data_seed)
    explicit_subset_seed = args.sample_subset_seed if args.sample_subset_seed is not None else args.subset_seed
    split_seed = int(args.split_seed if args.split_seed is not None else 123)
    subset_seed = int(explicit_subset_seed if explicit_subset_seed is not None else 321)
    cal_subset_seed = None if args.cal_subset_seed is None else int(args.cal_subset_seed)
    calibration_split_ratio = float(args.calibration_split_ratio)
    if not math.isfinite(calibration_split_ratio) or calibration_split_ratio < 0.0 or calibration_split_ratio > 1.0:
        raise ValueError(
            f"--calibration-split-ratio must be in [0, 1], got {args.calibration_split_ratio!r}"
        )
    thinning_probability = 1.0 - calibration_split_ratio
    if args.missing_type == "heterogeneous" and not 0.0 < thinning_probability < 1.0:
        raise ValueError(
            "heterogeneous missing-probability MLE requires 0 < 1 - calibration_split_ratio < 1; "
            f"got calibration_split_ratio={calibration_split_ratio!r}."
        )
    if (
        args.missing_type == "heterogeneous"
        and args.hetero_model == "logistic"
        and (not math.isfinite(float(args.logistic_hetero_a)) or float(args.logistic_hetero_a) < 0.0)
    ):
        raise ValueError(f"--logistic-hetero-a must be finite and nonnegative, got {args.logistic_hetero_a!r}")
    mle_lambda = float(args.mle_lambda)
    if not math.isfinite(mle_lambda) or mle_lambda < 0.0:
        raise ValueError(f"--mle-lambda must be a finite nonnegative value, got {args.mle_lambda!r}")
    real_data_mode = args.real_data_npz is not None
    row_hetero_groups = None
    row_hetero_probs = None
    if (
        args.missing_type == "heterogeneous"
        and args.hetero_model == "row_hetero"
        and not real_data_mode
    ):
        row_hetero_groups = parse_row_hetero_groups(args.row_hetero_groups, int(args.n))
        row_hetero_probs = parse_row_hetero_probs(args.row_hetero_probs, len(row_hetero_groups))
    eta_fixed = 0.5
    randomized_majority = base.is_randomized_majority_score(args.score)
    rand_threshold_seed = None
    rand_threshold_u = None
    vote_threshold = eta_fixed
    if randomized_majority:
        rand_threshold_seed = int(args.rand_threshold_seed) if args.rand_threshold_seed is not None else base.derive_rand_threshold_seed(data_seed, mask_seed, subset_seed, 1_000_003)
        rand_threshold_u = float(np.random.default_rng(rand_threshold_seed).uniform())
        vote_threshold = 0.5 + 0.5 * rand_threshold_u

    if real_data_mode:
        with np.load(str(args.real_data_npz), allow_pickle=False) as real_data:
            X = np.asarray(real_data["X"], dtype=float)
            base_observed = np.asarray(real_data["base_observed"], dtype=bool)
        if X.shape != base_observed.shape or X.ndim != 2:
            raise ValueError("real-data X and base_observed must be equal-shaped matrices")
        if not np.all(np.isfinite(X)):
            raise ValueError("real-data X must be finite; fill unavailable entries and mark them false in base_observed")
        args.n, args.m = X.shape
        Y = np.zeros(args.n, dtype=float)
        beta_true = np.zeros(args.m, dtype=float)
        rng_mask = np.random.default_rng(mask_seed)
        if args.missing_type == "homogeneous":
            observation_probabilities = np.full(X.shape, float(args.p_obs), dtype=float)
        elif args.hetero_model == "logistic":
            hetero_a = float(args.logistic_hetero_a)
            missing_gamma = rng_mask.uniform(-hetero_a, hetero_a, size=args.n)
            missing_delta = rng_mask.uniform(-hetero_a, hetero_a, size=args.m)
            eta = float(args.logistic_tau) + missing_gamma[:, None] + missing_delta[None, :]
            observation_probabilities = 1.0 / (1.0 + np.exp(-np.clip(eta, -700.0, 700.0)))
        else:
            if row_hetero_groups is None or row_hetero_probs is None:
                row_hetero_groups = parse_row_hetero_groups(args.row_hetero_groups, int(args.n))
                row_hetero_probs = parse_row_hetero_probs(args.row_hetero_probs, len(row_hetero_groups))
            observation_probabilities = row_hetero_probability_matrix(
                args.n,
                args.m,
                row_hetero_groups,
                row_hetero_probs,
            )
        generated_observed = rng_mask.uniform(size=X.shape) < observation_probabilities
        M_obs = base_observed & generated_observed
        generation_info = {
            "p_obs": float(args.p_obs),
            "missing_type": args.missing_type,
            "hetero_model": args.hetero_model,
            "logistic_tau": float(args.logistic_tau) if args.hetero_model == "logistic" else None,
            "logistic_hetero_a": float(args.logistic_hetero_a) if args.hetero_model == "logistic" else None,
            "observation_probabilities": observation_probabilities,
        }
        data_rank = -1  # Unknown for real data; ALS rank remains the hypothesized rank.
    else:
        generation_kwargs = dict(
            n=args.n,
            m=args.m,
            p_obs=args.p_obs,
            missing_type=args.missing_type,
            hetero_model=args.hetero_model,
            missing_a=args.missing_a,
            missing_b=args.missing_b,
            logistic_tau=args.logistic_tau,
            logistic_hetero_a=args.logistic_hetero_a,
            row_hetero_groups=row_hetero_groups,
            row_hetero_probs=row_hetero_probs,
            seed=data_seed,
            mask_seed=mask_seed,
            rank=data_rank,
            sigma_x=args.sigma_x,
            noise_model=noise_model,
            noise_parameter=noise_parameter,
            noise_constant=noise_constant,
            sigma_y=args.sigma_y,
            response_beta=response_beta,
            entry_lower_bound=args.entry_lower_bound,
            entry_upper_bound=args.entry_upper_bound,
            return_generation_info=True,
        )
        X, Y, M_obs, beta_true, generation_info = base.generate_regression_data(
            **generation_kwargs,
        )
    functional_entry_mask = (
        spec.entry_mask_func(args, X, Y, M_obs)
        if spec.entry_mask_func is not None
        else all_entry_mask_like(X)
    )
    functional_entry_mask = validate_entry_mask(functional_entry_mask, X.shape, "functional entry mask")
    all_entry_mask = all_entry_mask_like(X)
    use_functional_entry_scope = (
        args.cmc_entry_scope == "functional"
        and not np.array_equal(functional_entry_mask, all_entry_mask)
    )
    cmc_entry_mask = functional_entry_mask if use_functional_entry_scope else all_entry_mask
    cmc_scope_label = "functional" if use_functional_entry_scope else "full"
    cmc_sampling_M_obs = M_obs | ~cmc_entry_mask
    split_obs_idx = base.idx_from_mask(M_obs & cmc_entry_mask)
    outside_cmc_obs_idx = base.idx_from_mask(M_obs & ~cmc_entry_mask)
    n_missing = int(np.count_nonzero(~M_obs))
    n_missing_cmc = int(np.count_nonzero(~cmc_sampling_M_obs))
    n_observed_cmc = int(split_obs_idx.shape[0])
    subset_r_fraction_max = majority_subset_r_max(
        n_missing_cmc,
        n_observed_cmc,
        args.alpha,
        calibration_split_ratio=calibration_split_ratio,
    )
    subset_r_fraction_max_label = "majority_subset_r_max"
    subset_uses_majority_vote = not (is_baseline or is_als_baseline or is_full_method or is_bonferroni)
    subset_r_fixed_requested = int(args.subset_r)
    subset_r_fraction_requested = args.subset_r_fraction
    subset_r_fraction_candidate = None
    if subset_r_fraction_requested is not None:
        subset_r_fraction_requested = float(subset_r_fraction_requested)
        if (
            not math.isfinite(subset_r_fraction_requested)
            or subset_r_fraction_requested <= 0.0
            or subset_r_fraction_requested > 1.0
        ):
            raise ValueError(
                f"--subset-r-fraction must satisfy 0 < fraction <= 1; "
                f"got {subset_r_fraction_requested!r}."
            )
        if subset_r_fraction_max < 1 and subset_uses_majority_vote:
            raise ValueError(
                "fraction-mode subset_r has no feasible positive value for majority-vote CMC: "
                f"N_T_mis={n_missing_cmc}, N_T_obs={n_observed_cmc}, "
                f"ceil(2/alpha - 1)={int(math.ceil(2.0 / float(args.alpha) - 1.0))}, "
                f"calibration_split_ratio={calibration_split_ratio:.6g}, "
                f"alpha={float(args.alpha):.6g}."
            )
        subset_r_fraction_candidate = max(1, int(math.ceil(subset_r_fraction_requested * max(1, subset_r_fraction_max))))
    subset_r_mode = args.subset_r_mode or ("fraction" if subset_r_fraction_requested is not None else "fixed")
    if subset_r_mode == "fixed":
        subset_r_requested = subset_r_fixed_requested
    elif subset_r_mode == "fraction":
        if subset_r_fraction_candidate is None:
            raise ValueError("--subset-r-mode fraction requires --subset-r-fraction")
        subset_r_requested = subset_r_fraction_candidate
    elif subset_r_mode == "mixed":
        if subset_r_fraction_candidate is None:
            raise ValueError("--subset-r-mode mixed requires --subset-r-fraction")
        subset_r_requested = min(subset_r_fixed_requested, subset_r_fraction_candidate)
    else:
        raise AssertionError(subset_r_mode)
    subset_r_input_mode = "CMC-Bonf" if is_bonferroni else subset_r_mode
    if is_bonferroni:
        # CMC-Bonf uses every CMC-scope missing entry exactly once as a
        # deterministic singleton; user r/n_sub settings do not apply.
        subset_r_requested = 1
    if n_missing_cmc <= 0 and not (is_baseline or is_als_baseline):
        raise ValueError(
            f"{args.score} requires at least one missing entry in the CMC scope, "
            f"but N_mis_scope=0. Use --cmc-entry-scope full or lower p_obs."
        )
    effective_subset_r = (
        max(1, n_missing_cmc) if is_als_baseline
        else (n_missing_cmc if is_full_method else (1 if is_bonferroni else subset_r_requested))
    )
    effective_n_sub = (
        1 if (is_full_method or is_als_baseline)
        else (n_missing_cmc if is_bonferroni else int(args.n_sub))
    )
    if is_full_method and n_missing_cmc <= 0:
        raise ValueError(f"{args.score} requires at least one missing entry in the CMC scope, but N_mis_scope=0.")
    if is_baseline or is_als_baseline:
        subset_sampling_regime = "not_used"
    elif is_full_method:
        subset_sampling_regime = "full"
    elif is_bonferroni:
        subset_sampling_regime = "CMC-Bonf"
    else:
        subset_sampling_regime = structured_sampling_regime(cmc_sampling_M_obs, effective_subset_r, effective_n_sub)
    sample_subset_seed = subset_seed

    rng_split = np.random.default_rng(split_seed)
    rng_cal_subset = None if cal_subset_seed is None else np.random.default_rng(cal_subset_seed)
    split = base.make_train_cal_split(
        split_obs_idx,
        effective_subset_r,
        rng_split,
        rng_cal_subset,
        calibration_split_ratio=calibration_split_ratio,
    )
    completion_train_idx = combine_index_arrays(split["train_idx"], outside_cmc_obs_idx)
    if is_baseline or is_als_baseline:
        split_diagnostics = {
            "calibration_entry_count": 0,
            "train_cal_overlap_count": 0,
            "completion_train_observed": len(_index_set(completion_train_idx)),
        }
    else:
        split_diagnostics = validate_conformal_split(
            split_obs_idx=split_obs_idx,
            split=split,
            outside_cmc_obs_idx=outside_cmc_obs_idx,
            completion_train_idx=completion_train_idx,
            effective_subset_r=effective_subset_r,
        )
    estimated_observation_probabilities = None
    missing_probability_info: Dict[str, object] = {
        "mode": args.missing_type,
        "hetero_model": args.hetero_model if args.missing_type == "heterogeneous" else "homogeneous",
    }
    if args.missing_type == "heterogeneous":
        relevant_training_mask = np.zeros_like(M_obs, dtype=bool)
        relevant_train_idx = np.asarray(split["train_idx"], dtype=int)
        if relevant_train_idx.size:
            keep = cmc_entry_mask[relevant_train_idx[:, 0], relevant_train_idx[:, 1]]
            relevant_train_idx = relevant_train_idx[keep]
            relevant_training_mask[relevant_train_idx[:, 0], relevant_train_idx[:, 1]] = True
        if args.hetero_model == "row_hetero":
            if row_hetero_groups is None or row_hetero_probs is None:
                row_hetero_groups = parse_row_hetero_groups(args.row_hetero_groups, int(args.n))
                row_hetero_probs = parse_row_hetero_probs(args.row_hetero_probs, len(row_hetero_groups))
            estimated_observation_probabilities, fit_info = estimate_row_hetero_observation_probabilities(
                M_obs,
                cmc_entry_mask,
                relevant_training_mask,
                row_groups=row_hetero_groups,
                thinning_probability=thinning_probability,
            )
        elif real_data_mode and use_functional_entry_scope:
            # In the fixed KuaiRec analysis, only male/female x sports entries
            # are part of CMC. Fit the heterogeneous mechanism on that compact
            # submatrix instead of spending iterations on 3.6M irrelevant cells.
            active_rows = np.flatnonzero(np.any(cmc_entry_mask, axis=1))
            active_cols = np.flatnonzero(np.any(cmc_entry_mask, axis=0))
            ix = np.ix_(active_rows, active_cols)
            fitted_submatrix, fit_info = estimate_heterogeneous_observation_probabilities(
                M_obs[ix],
                cmc_entry_mask[ix],
                relevant_training_mask[ix],
                thinning_probability=thinning_probability,
                regularization_lambda=mle_lambda,
            )
            estimated_observation_probabilities = np.full(
                M_obs.shape, float(np.mean(fitted_submatrix)), dtype=float
            )
            estimated_observation_probabilities[ix] = fitted_submatrix
            fit_info["fit_scope"] = "functional_submatrix"
            fit_info["fit_rows"] = int(active_rows.size)
            fit_info["fit_columns"] = int(active_cols.size)
        else:
            estimated_observation_probabilities, fit_info = estimate_heterogeneous_observation_probabilities(
                M_obs,
                cmc_entry_mask,
                relevant_training_mask,
                thinning_probability=thinning_probability,
                regularization_lambda=mle_lambda,
            )
        missing_probability_info.update(fit_info)
        if not bool(fit_info["success"]):
            base.log(f"[warning] heterogeneous missing-probability fit: {fit_info['message']}")
    true_observation_probabilities = np.asarray(
        generation_info["observation_probabilities"],
        dtype=float,
    )
    if args.weight_source == "estimated":
        weighted_observation_probabilities = estimated_observation_probabilities
    elif args.weight_source == "true":
        weighted_observation_probabilities = true_observation_probabilities
    elif args.weight_source == "temperature":
        kappa = float(args.weight_kappa)
        if not math.isfinite(kappa) or kappa < 0.0:
            raise ValueError("weight-kappa must be a finite nonnegative value")
        probabilities = np.clip(
            np.asarray(estimated_observation_probabilities, dtype=float),
            1e-12,
            1.0 - 1e-12,
        )
        logits = np.log(probabilities) - np.log1p(-probabilities)
        centered_logits = logits - float(np.mean(logits))
        target_mean = float(np.mean(probabilities))
        lower, upper = -50.0, 50.0
        for _ in range(100):
            intercept = 0.5 * (lower + upper)
            trial = 1.0 / (
                1.0 + np.exp(-np.clip(intercept + kappa * centered_logits, -700.0, 700.0))
            )
            if float(np.mean(trial)) < target_mean:
                lower = intercept
            else:
                upper = intercept
        intercept = 0.5 * (lower + upper)
        weighted_observation_probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(intercept + kappa * centered_logits, -700.0, 700.0))
        )
    else:
        # Equal missing odds for equal-sized calibration/test blocks produce
        # the ordinary homogeneous conformal weights 1 / (n_cal + 1).
        weighted_observation_probabilities = np.full(X.shape, 0.5, dtype=float)
    if is_als:
        split = {"ncal": 0, "train_idx": base.idx_from_mask(M_obs), "cal_blocks": []}
        completion_train_idx = split["train_idx"]
        split_diagnostics = {
            "calibration_entry_count": 0,
            "train_cal_overlap_count": 0,
            "completion_train_observed": len(_index_set(completion_train_idx)),
        }
    completion_train_mask = np.zeros_like(M_obs, dtype=bool)
    if completion_train_idx.size > 0:
        completion_train_mask[completion_train_idx[:, 0], completion_train_idx[:, 1]] = True
    if not (is_baseline or is_als_baseline):
        base.log(
            "split diagnostics before completion fit: "
            f"effective_subset_r={effective_subset_r}, ncal={split['ncal']}, "
            f"calibration_entry_count={split_diagnostics['calibration_entry_count']}, "
            f"completion_train_observed={split_diagnostics['completion_train_observed']}, "
            f"train_cal_overlap_count={split_diagnostics['train_cal_overlap_count']}"
        )
    score_cache_group = "als" if is_als_baseline else "regular_full"
    cache_path = shared_completion_cache_path(
        args.shared_cache_dir,
        spec_name=spec.name,
        score_group=score_cache_group,
        X=X,
        M_obs=M_obs,
        cmc_entry_mask=cmc_entry_mask,
        completion_train_mask=completion_train_mask,
        data_seed=data_seed,
        mask_seed=mask_seed,
        split_seed=split_seed,
        cal_subset_seed=cal_subset_seed,
        calibration_split_ratio=calibration_split_ratio,
        als_rank=als_rank,
        mc_maxit=args.mc_maxit,
        mc_tol=args.mc_tol,
        entry_lower_bound=args.entry_lower_bound,
        entry_upper_bound=args.entry_upper_bound,
    )
    cached_completion = None if is_baseline else load_completion_cache(cache_path)
    if is_baseline:
        Xhat_cal = np.zeros_like(X, dtype=float)
        Xhat_cal[M_obs] = X[M_obs]
        Xhat_raw = Xhat_cal.copy()
        s_hat = np.ones_like(X, dtype=float)
        als_runtime = 0.0
        s_info = {
            "als_runtime": als_runtime,
            "p_obs_hat": float(np.mean(M_obs)),
            "sigma_hat": 0.0,
            "svd_rank_used": 0.0,
            "s_min": 1.0,
            "s_median": 1.0,
            "s_max": 1.0,
        }
        if spec.initialize_func is not None:
            Xhat_init = Xhat_cal
            if spec.baseline_initialize_with_completion:
                als_start = time.perf_counter()
                Xhat_init, _ = base.fit_als_matrix_completion_pair(
                    X,
                    completion_train_idx,
                    rank_max=als_rank,
                    maxit=args.mc_maxit,
                    tol=args.mc_tol,
                    entry_lower_bound=args.entry_lower_bound,
                    entry_upper_bound=args.entry_upper_bound,
                )
                als_runtime = time.perf_counter() - als_start
            spec.initialize_func(args, X, Y, M_obs, Xhat_init)
        grad_center_for_score = np.zeros_like(X, dtype=float)
    elif cached_completion is not None:
        (
            _cached_split,
            completion_train_idx,
            completion_train_mask,
            Xhat_cal,
            Xhat_raw,
            s_hat,
            s_info,
        ) = cached_completion
        base.log(f"Loaded shared ALS cache: {cache_path}")
        als_runtime = float(s_info.get("als_runtime", 0.0) or 0.0)
        if spec.initialize_func is not None:
            spec.initialize_func(args, X, Y, M_obs, Xhat_cal)
    else:
        als_start = time.perf_counter()
        Xhat_cal, Xhat_raw = base.fit_als_matrix_completion_pair(
            X,
            completion_train_idx,
            rank_max=als_rank,
            maxit=args.mc_maxit,
            tol=args.mc_tol,
            entry_lower_bound=args.entry_lower_bound,
            entry_upper_bound=args.entry_upper_bound,
        )
        als_runtime = time.perf_counter() - als_start
        s_hat, s_info = base.estimate_local_uncertainty(
            X,
            Xhat_cal,
            Xhat_raw,
            completion_train_idx,
            completion_train_mask if use_functional_entry_scope else M_obs,
            rank_for_svd=als_rank,
            observation_probabilities=estimated_observation_probabilities,
        )
        if spec.initialize_func is not None:
            spec.initialize_func(args, X, Y, M_obs, Xhat_cal)
        save_completion_cache(
            cache_path,
            split=split,
            completion_train_idx=completion_train_idx,
            completion_train_mask=completion_train_mask,
            Xhat_cal=Xhat_cal,
            Xhat_raw=Xhat_raw,
            s_hat=s_hat,
            s_info=s_info,
            effective_subset_r=effective_subset_r,
            als_runtime=als_runtime,
        )
        if cache_path is not None:
            base.log(f"Wrote shared ALS cache: {cache_path}")

    score_linearization_center = build_score_linearization_center(
        X,
        Xhat_cal,
        completion_train_mask,
    )
    if not (is_baseline or is_als_baseline):
        # Section 5.2: gradients are evaluated once at X_tilde, whose only
        # observed entries are the completion-training entries.
        grad_center_for_score = spec.gradient_func(
            score_linearization_center,
            Y,
            target_index=args.target_index,
        )

    grad_l2_scale_info = None

    center = Xhat_cal.copy()
    center[M_obs] = X[M_obs]
    X_plugin = center.copy()
    functional_true = spec.value_func(X)
    functional_plugin = spec.value_func(X_plugin)
    functional_center = spec.value_func(center)

    if is_als_baseline:
        missing_cells = missing_cells_from_mask(cmc_sampling_M_obs if use_functional_entry_scope else M_obs)
        direct_uncertainty_info = s_info
        parameter_source = "estimated"
        common_row = als_baseline_common_row(
            spec=spec,
            args=args,
            score_key=score_key,
            X=X,
            M_obs=M_obs,
            functional_true=functional_true,
            functional_plugin=functional_plugin,
            functional_center=functional_center,
            beta_true=beta_true,
            data_seed=data_seed,
            mask_seed=mask_seed,
            split_seed=split_seed,
            cal_subset_seed=cal_subset_seed,
            n_missing=n_missing,
            n_missing_cmc=n_missing_cmc,
            s_info=direct_uncertainty_info,
        )
        if is_als:
            error_lower_q, error_upper_q, distribution_mode = als_error_quantiles(
                spec=spec,
                center=center,
                Y=Y,
                cells=missing_cells,
                uncertainty_info=direct_uncertainty_info,
                alpha=float(args.alpha),
            )
            final_lower_bound = functional_center - error_upper_q
            final_upper_bound = functional_center - error_lower_q
            base.section("ALS interval")
            base.log(
                f"functional={spec.name}, score={args.score}, parameter_source={parameter_source}, "
                f"distribution_mode={distribution_mode}"
            )
            base.log(
                f"center_functional={functional_center:.6g}, "
                f"error_quantiles=[{error_lower_q:.6g}, {error_upper_q:.6g}]"
            )
            base.log(f"final {spec.name} interval: [{final_lower_bound}, {final_upper_bound}]")
            row = {
                **common_row,
                "q": error_upper_q,
                "als_distribution": distribution_mode,
                "als_parameter_source": parameter_source,
                "als_p_obs": float(direct_uncertainty_info["p_obs_hat"]),
                "als_sigma": float(direct_uncertainty_info["sigma_hat"]),
                "als_rank": int(direct_uncertainty_info["svd_rank_used"]),
                "als_error_lower_quantile": error_lower_q,
                "als_error_upper_quantile": error_upper_q,
                "lower_status": "als",
                "lower_value": final_lower_bound,
                "lower_bound": final_lower_bound,
                "lower_obj_bound": final_lower_bound,
                "lower_midpoint": final_lower_bound,
                "lower_gap": 0.0,
                "lower_runtime": 0.0,
                "upper_status": "als",
                "upper_value": final_upper_bound,
                "upper_bound": final_upper_bound,
                "upper_obj_bound": final_upper_bound,
                "upper_midpoint": final_upper_bound,
                "upper_gap": 0.0,
                "upper_runtime": 0.0,
            }
            if args.csv:
                write_single_interval_csv(args.csv, row)
                base.log(f"Wrote CSV: {args.csv}")
            return

    alpha = float(args.alpha)
    alpha_score = (
        alpha / float(n_missing_cmc) if is_bonferroni
        else (alpha if is_full_method else 0.5 * alpha)
    )
    if is_baseline:
        scores = np.asarray([], dtype=float)
        q_cal = math.inf
        q = math.inf
    else:
        scores = base.compute_calibration_scores(
            X,
            Xhat_cal,
            Y,
            split["cal_blocks"],
            args.score,
            s_hat=s_hat,
            target_index=args.target_index,
            ridge_lambda=args.ridge_lambda,
            grad_l2_t=args.grad_l2_t,
            grad_l2_scale_info=grad_l2_scale_info,
            functional_gradient=grad_center_for_score,
        )
        q_cal = base.conformal_quantile(scores, alpha_score)
        q = float(args.q_override) if args.q_override is not None else q_cal
    weighted_conformal_enabled = (
        args.missing_type == "heterogeneous"
        and weighted_observation_probabilities is not None
        and args.q_override is None
        and not is_baseline
        and scores.size > 0
    )
    empirical_slack_enabled = (
        args.missing_type == "heterogeneous"
        and weighted_observation_probabilities is not None
        and not is_baseline
    )

    center = Xhat_cal.copy()
    center[M_obs] = X[M_obs]
    X_plugin = Xhat_cal.copy()
    X_plugin[M_obs] = X[M_obs]
    functional_true = spec.value_func(X)
    functional_plugin = spec.value_func(X_plugin)
    functional_center = spec.value_func(center)

    if spec.vector_region_runner is not None:
        spec.vector_region_runner(
            spec=spec,
            args=args,
            score_key=score_key,
            is_baseline=is_baseline,
            is_full_method=is_full_method,
            is_bonferroni=is_bonferroni,
            X=X,
            Y=Y,
            M_obs=M_obs,
            cmc_sampling_M_obs=cmc_sampling_M_obs,
            cmc_entry_mask=cmc_entry_mask,
            functional_entry_mask=functional_entry_mask,
            cmc_scope_label=cmc_scope_label,
            center=center,
            X_plugin=X_plugin,
            split=split,
            completion_train_idx=completion_train_idx,
            s_hat=s_hat,
            grad_center=grad_center_for_score,
            q=q,
            scores=scores,
            weighted_conformal_enabled=weighted_conformal_enabled,
            estimated_observation_probabilities=estimated_observation_probabilities,
            alpha_score=alpha_score,
            effective_subset_r=effective_subset_r,
            effective_n_sub=effective_n_sub,
            sample_subset_seed=sample_subset_seed,
            vote_threshold=vote_threshold,
            rand_threshold_u=rand_threshold_u,
            rand_threshold_seed=rand_threshold_seed,
            seed_order=base.parse_seed_list(args.seed_list),
            data_seed=data_seed,
            mask_seed=mask_seed,
            split_seed=split_seed,
            cal_subset_seed=cal_subset_seed,
            als_runtime=als_runtime,
        )
        return

    base.section("1) Data and split")
    base.log(f"functional={spec.name}")
    if args.missing_type == "homogeneous":
        base.log(f"n={args.n}, m={args.m}, missing_type=homogeneous, p_obs={args.p_obs}")
    else:
        if args.hetero_model == "row_hetero":
            base.log(
                f"n={args.n}, m={args.m}, missing_type=heterogeneous, hetero_model=row_hetero, "
                f"row_hetero_groups={args.row_hetero_groups}, row_hetero_probs={args.row_hetero_probs}, "
                f"p_hat_range=[{missing_probability_info['p_hat_min']:.6g}, "
                f"{missing_probability_info['p_hat_max']:.6g}]"
            )
        else:
            base.log(
                f"n={args.n}, m={args.m}, missing_type=heterogeneous, hetero_model=logistic, "
                f"logistic_tau={args.logistic_tau}, logistic_hetero_a={args.logistic_hetero_a}, "
                f"MLE_lambda={args.mle_lambda}, "
                f"mle_thinning_probability={missing_probability_info['thinning_probability']:.6g}, "
                f"p_hat_range=[{missing_probability_info['p_hat_min']:.6g}, "
                f"{missing_probability_info['p_hat_max']:.6g}]"
            )
    base.log(f"ranks: data_rank={data_rank}, als_rank={als_rank}")
    cal_subset_seed_label = "split_rng" if cal_subset_seed is None else str(cal_subset_seed)
    sample_seed_label = "not_used" if (is_baseline or is_full_method or is_bonferroni) else str(subset_seed)
    rand_seed_label = "not_used" if not randomized_majority else str(rand_threshold_seed)
    base.log(f"seeds: data_seed={data_seed}, mask_seed={mask_seed}, split_seed={split_seed}, cal_subset_seed={cal_subset_seed_label}, sample_subset_seed={sample_seed_label}, rand_threshold_seed={rand_seed_label}")
    base.log(f"observed entries={int(M_obs.sum())}, missing entries={n_missing}")
    base.log(
        f"cmc_entry_scope={args.cmc_entry_scope} -> active_scope={cmc_scope_label}, "
        f"functional_entries={int(np.count_nonzero(functional_entry_mask))}, "
        f"cmc_entries={int(np.count_nonzero(cmc_entry_mask))}, "
        f"cmc_observed={n_observed_cmc}, cmc_missing={n_missing_cmc}"
    )
    if subset_r_fraction_requested is not None:
        if subset_r_input_mode == "mixed":
            base.log(
                f"subset_r_mode=mixed: fixed subset_r={subset_r_fixed_requested}, "
                f"fraction subset_r=ceil({subset_r_fraction_requested:.6g} * "
                f"{subset_r_fraction_max_label})={subset_r_fraction_candidate}; "
                f"selected subset_r=min(fixed, fraction)={subset_r_requested}; "
                f"{subset_r_fraction_max_label}={subset_r_fraction_max}"
            )
        else:
            base.log(
                f"subset_r_fraction={subset_r_fraction_requested:.6g} -> "
                f"requested subset_r=ceil(fraction * {subset_r_fraction_max_label})={subset_r_requested}; "
                f"{subset_r_fraction_max_label}={subset_r_fraction_max}"
            )
    else:
        base.log(f"requested subset_r={subset_r_requested}")
    base.log(
        f"G train observed entries={len(split['train_idx'])}, calibration blocks={split['ncal']}, "
        f"block size={effective_subset_r}, calibration_split_ratio={calibration_split_ratio:.6g}, "
        f"completion train observed entries={len(completion_train_idx)}"
    )
    if is_baseline:
        base.log("Bound method: uses all observed entries fixed at X and only entrywise bounds for missing entries; no matrix completion, calibration, or majority-vote constraints.")
    elif is_full_method:
        base.log(f"{args.score}: uses one full missing-entry subset, so requested subset_r={subset_r_requested}, n_sub={args.n_sub} are ignored for projection.")
    elif is_bonferroni:
        base.log(f"{args.score}: uses all {n_missing_cmc} CMC-scope missing entries as deterministic singleton constraints; requested subset_r and n_sub are ignored.")
    else:
        base.log(f"local scale: p_obs_hat={s_info['p_obs_hat']:.6g}, sigma_hat={s_info['sigma_hat']:.6g}, svd_rank_used={int(s_info['svd_rank_used'])}")
        base.log(f"local scale s_hat: min={s_info['s_min']:.6g}, median={s_info['s_median']:.6g}, max={s_info['s_max']:.6g}")

    base.section("2) Calibration threshold q")
    if is_baseline:
        base.log(f"score={args.score}, alpha={args.alpha}; Bound skips calibration q")
    elif is_full_method:
        base.log(f"score={args.score}, alpha={args.alpha}, full method calibration alpha_score=alpha={alpha_score:.6g}")
    elif is_bonferroni:
        base.log(f"score={args.score}, alpha={args.alpha}, N_mis={n_missing_cmc}, CMC-Bonf calibration alpha_score=alpha/N_mis={alpha_score:.6g}")
    elif randomized_majority:
        base.log(f"score={args.score}, alpha={args.alpha}, rand_U={rand_threshold_u:.6g}, vote_threshold=1/2+U/2={vote_threshold:.6g}, majority-vote alpha_score=alpha/2={alpha_score:.6g}")
    else:
        base.log(f"score={args.score}, alpha={args.alpha}, fixed_eta=1/2, majority-vote alpha_score=alpha/2={alpha_score:.6g}")
    if score_key == "Bound":
        base.log("Bound uses q=inf and skips all score constraints.")
    if weighted_conformal_enabled:
        base.log(
            "heterogeneous weighted conformal quantile enabled: q is computed "
            f"separately for each test subset using weight_source={args.weight_source}."
        )
    score_text = score_description(score_key, spec.name, args.grad_l2_t)
    if score_text is not None:
        base.log(score_text)
    if scores.size:
        base.log(f"scores: min={np.min(scores):.6g}, q25={np.quantile(scores, 0.25):.6g}, median={np.median(scores):.6g}, q75={np.quantile(scores, 0.75):.6g}, max={np.max(scores):.6g}")
        base.log(f"first scores={np.array2string(scores[:min(10, scores.size)], precision=4, separator=', ')}")
    else:
        base.log("scores: none")
    base.log(f"{'unweighted_reference_q' if weighted_conformal_enabled else 'q'}={q}")
    if not weighted_conformal_enabled and not np.isfinite(q):
        base.log("WARNING: q is infinite. Score constraints are skipped; only observed fixes and entrywise bounds remain.")

    base.section("3) Projection-region setup")
    if is_baseline:
        base.log("Bound: subset sampling skipped")
    elif is_full_method:
        base.log(f"full method: n_sub requested={args.n_sub}; effective_n_sub=1")
        base.log(f"subset sampling=full, regime=full; one subset contains all CMC-scope N_mis={n_missing_cmc} missing entries")
    elif is_bonferroni:
        base.log(f"CMC-Bonf: N_mis={n_missing_cmc}, singleton subset_r=1, alpha_score=alpha/N_mis={alpha_score:.6g}; all singleton constraints are enforced.")
    else:
        if subset_r_fraction_requested is not None:
            if subset_r_input_mode == "mixed":
                base.log(
                    f"n_sub={effective_n_sub}, subset_r={effective_subset_r} "
                    f"(from mixed min(fixed={subset_r_fixed_requested}, "
                    f"ceil({subset_r_fraction_requested:.6g} * {subset_r_fraction_max_label})="
                    f"{subset_r_fraction_candidate})), "
                    f"sample_subset_seed={sample_seed_label}"
                )
            else:
                base.log(
                    f"n_sub={effective_n_sub}, subset_r={effective_subset_r} "
                    f"(from subset_r_fraction={subset_r_fraction_requested:.6g}, "
                    f"{subset_r_fraction_max_label}={subset_r_fraction_max}), "
                    f"sample_subset_seed={sample_seed_label}"
                )
        else:
            base.log(f"n_sub={effective_n_sub}, subset_r={effective_subset_r}, sample_subset_seed={sample_seed_label}")
        base.log(
            f"subset sampling=structured, regime={subset_sampling_regime}; structured sampling uses disjoint subsets "
            "when n_sub*subset_r < CMC-scope N_mis and a randomized sampled-cover family otherwise; "
            "with marginal guarantee over the sampled subset family"
        )
    base.log(f"entry_bounds=[{args.entry_lower_bound}, {args.entry_upper_bound}]")
    base.log(f"true_{spec.name}={functional_true:.6g}, plugin_{spec.name}={functional_plugin:.6g}, center_{spec.name}={functional_center:.6g}")

    if args.run_label:
        base.section(f"4) Projection solves [{args.run_label}]")
    else:
        base.section("4) Projection solves")
    if spec.exact_bounds:
        base.log(f"bound-proof params: Threads={args.threads}, MIPFocus={args.mip_focus}, OBBT={args.obbt}, Cuts={args.cuts}, Presolve={args.presolve}, VarBranch={args.var_branch}, NumericFocus={args.numeric_focus}")
    else:
        base.log("NOTE: this functional uses a heuristic endpoint search; solver-certified bounds are not reported.")
    base.log(f"interval endpoint mode={args.interval_endpoint} ({base.interval_endpoint_label(args.interval_endpoint)})")
    if args.absolute_gap_tol is not None:
        base.log(f"absolute gap stopping tolerance={args.absolute_gap_tol}; relative MIPGap={'disabled' if args.relative_mip_gap is None else args.relative_mip_gap}")

    seed_order = base.parse_seed_list(args.seed_list)
    seed_time_limit = None if args.seed_time_limit is None else float(args.seed_time_limit)
    if seed_time_limit is not None and seed_time_limit > 0.0 and len(seed_order) > 1:
        base.log(f"Gurobi seed racing mode: seeds={','.join(str(seed) for seed in seed_order)}, seed_time_limit={seed_time_limit}s")
    else:
        base.log(f"single Gurobi seed mode: using seed={seed_order[0]}")

    base_solve_kwargs = dict(
        X=X,
        Y=Y,
        # Entries outside a functional CMC scope cannot affect the target or
        # its conformal constraints.  Treat them as fixed for every data mode,
        # rather than creating one projection variable per missing full-matrix
        # entry in synthetic scalability runs.
        M_obs=(cmc_sampling_M_obs if use_functional_entry_scope else M_obs),
        center=center,
        s_hat=s_hat,
        grad_center=grad_center_for_score,
        ridge_lambda=args.ridge_lambda,
        grad_l2_t=args.grad_l2_t,
        grad_l2_scale_info=grad_l2_scale_info,
        q=q,
        weighted_conformal_enabled=weighted_conformal_enabled,
        empirical_slack_enabled=empirical_slack_enabled,
        calibration_scores=scores,
        calibration_blocks=split["cal_blocks"],
        weighted_observation_probabilities=weighted_observation_probabilities,
        true_observation_probabilities=true_observation_probabilities,
        weight_source=args.weight_source,
        alpha_score=alpha_score,
        score=args.score,
        target_index=args.target_index,
        entry_lower_bound=args.entry_lower_bound,
        entry_upper_bound=args.entry_upper_bound,
        time_limit=(args.stage2_time_limit if args.stage2_time_limit is not None else args.solve_time_limit),
        threads=args.threads,
        mip_focus=args.mip_focus,
        gurobi_output=args.gurobi_output,
        progress=args.progress,
        progress_interval=args.progress_interval,
        numeric_focus=args.numeric_focus,
        obbt=args.obbt,
        cuts=args.cuts,
        presolve=args.presolve,
        var_branch=args.var_branch,
        feasibility_tol=args.feasibility_tol,
        optimality_tol=args.optimality_tol,
        absolute_gap_tol=args.absolute_gap_tol,
        relative_mip_gap=args.relative_mip_gap,
        interval_endpoint_mode=args.interval_endpoint,
        add_sse_bound=(not args.no_sse_bound),
        add_yte_identity=(not args.no_yte_identity),
        args=args,
    )
    task = {
        "spec": spec,
        "base_solve_kwargs": base_solve_kwargs,
        "M_obs": cmc_sampling_M_obs,
        "subset_r": effective_subset_r,
        "n_sub": effective_n_sub,
        "force_full_subset": is_full_method,
        "force_bonferroni_subsets": is_bonferroni,
        "sample_seed": sample_subset_seed,
        "eta_fixed": eta_fixed,
        "vote_threshold": vote_threshold,
        "rand_threshold_u": rand_threshold_u,
        "rand_threshold_seed": rand_threshold_seed,
        "seed_order": seed_order,
        "seed_time_limit": seed_time_limit,
        "log_file_prefix": args.log_file_prefix,
        "skip_subset_sampling": is_baseline,
    }
    if args.reuse_bound_result is not None:
        baseline_endpoint_results = json.loads(
            Path(args.reuse_bound_result).read_text(encoding="utf-8")
        )
        if not isinstance(baseline_endpoint_results, dict):
            raise ValueError("--reuse-bound-result must contain a JSON object")
        task["baseline_endpoint_results"] = baseline_endpoint_results
    batch_result = solve_subset_batch_worker(task)
    batch_results = [batch_result]

    def min_optional(values) -> Optional[float]:
        kept = [float(value) for value in values if value is not None]
        return min(kept) if kept else None

    def max_optional(values) -> Optional[float]:
        kept = [float(value) for value in values if value is not None]
        return max(kept) if kept else None

    final_lower_value = min_optional(result["lower"].value for result in batch_results)
    final_upper_value = max_optional(result["upper"].value for result in batch_results)
    final_lower_obj_bound = min_optional(result["lower"].obj_bound for result in batch_results)
    final_upper_obj_bound = max_optional(result["upper"].obj_bound for result in batch_results)
    final_lower_midpoint = min_optional(base.endpoint_midpoint(result["lower"]) for result in batch_results)
    final_upper_midpoint = max_optional(base.endpoint_midpoint(result["upper"]) for result in batch_results)
    final_lower_bound = min_optional(base.interval_endpoint_value(result["lower"], args.interval_endpoint) for result in batch_results)
    final_upper_bound = max_optional(base.interval_endpoint_value(result["upper"], args.interval_endpoint) for result in batch_results)

    base.section("5) Interval")
    base.log(f"final incumbent diagnostic {spec.name} interval: [{final_lower_value}, {final_upper_value}]")
    if spec.exact_bounds:
        base.log(f"final solver-certified outer {spec.name} interval: [{final_lower_obj_bound}, {final_upper_obj_bound}]")
    else:
        base.log("final solver-certified outer interval: not available for this heuristic endpoint solver")
    base.log(f"final midpoint diagnostic {spec.name} interval: [{final_lower_midpoint}, {final_upper_midpoint}]")
    base.log(f"final selected {args.interval_endpoint} {spec.name} interval: [{final_lower_bound}, {final_upper_bound}]")

    if args.csv:
        single_result = batch_results[0]
        lower_for_csv = single_result["lower"]
        upper_for_csv = single_result["upper"]
        coverage_diags = [result.get("coverage_diag", {}) for result in batch_results]
        row = {
            "method": spec.csv_method,
            "functional": spec.name,
            "projection_mode": projection_mode_label(
                is_baseline=is_baseline,
                is_als_baseline=is_als_baseline,
                is_bonferroni=is_bonferroni,
                is_full_method=is_full_method,
            ),
            "interval_endpoint": args.interval_endpoint,
            "score": args.score,
            "cmc_entry_scope": args.cmc_entry_scope,
            "cmc_active_scope": cmc_scope_label,
            "functional_entry_count": int(np.count_nonzero(functional_entry_mask)),
            "cmc_entry_count": int(np.count_nonzero(cmc_entry_mask)),
            "cmc_observed_count": n_observed_cmc,
            "cmc_missing_count": n_missing_cmc,
            "calibration_entry_count": split_diagnostics["calibration_entry_count"],
            "train_cal_overlap_count": split_diagnostics["train_cal_overlap_count"],
            "completion_train_observed": split_diagnostics["completion_train_observed"],
            "g_train_observed": len(split["train_idx"]),
            "n": args.n,
            "m": args.m,
            "p_obs": args.p_obs,
            "missing_type": args.missing_type,
            "hetero_model": args.hetero_model if args.missing_type == "heterogeneous" else "",
            "logistic_tau": args.logistic_tau if args.missing_type == "heterogeneous" and args.hetero_model == "logistic" else None,
            "logistic_hetero_a": args.logistic_hetero_a if args.missing_type == "heterogeneous" and args.hetero_model == "logistic" else None,
            "MLE_lambda": args.mle_lambda if args.missing_type == "heterogeneous" and args.hetero_model == "logistic" else None,
            "mle_thinning_probability": thinning_probability if args.missing_type == "heterogeneous" else None,
            "missing_a": None,
            "missing_b": None,
            "row_hetero_groups": args.row_hetero_groups if args.missing_type == "heterogeneous" and args.hetero_model == "row_hetero" else None,
            "row_hetero_probs": args.row_hetero_probs if args.missing_type == "heterogeneous" and args.hetero_model == "row_hetero" else None,
            "subset_r": effective_subset_r,
            "subset_r_requested": subset_r_requested,
            "subset_r_input_mode": subset_r_input_mode,
            "subset_r_fixed_requested": subset_r_fixed_requested if subset_r_input_mode in ("fixed", "mixed") else None,
            "subset_r_fraction": subset_r_fraction_requested,
            "subset_r_fraction_computed": subset_r_fraction_candidate,
            "subset_r_fraction_max": subset_r_fraction_max,
            "n_sub": effective_n_sub,
            "n_sub_requested": args.n_sub,
            "subset_sampling": None if is_baseline else ("full" if is_full_method else ("CMC-Bonf" if is_bonferroni else "structured")),
            "subset_sampling_regime": "" if is_baseline else ",".join(str(diag.get("sampling_regime", diag.get("structured_regime"))) for diag in coverage_diags),
            "subset_n_missing": None if is_baseline or not coverage_diags else coverage_diags[0].get("n_missing"),
            "subset_total_slots": "" if is_baseline else ",".join(str(diag.get("total_slots")) for diag in coverage_diags),
            "subset_covered_missing": "" if is_baseline else ",".join(str(diag.get("covered_missing")) for diag in coverage_diags),
            "subset_min_entry_degree": "" if is_baseline else ",".join(str(diag.get("min_entry_degree")) for diag in coverage_diags),
            "subset_max_entry_degree": "" if is_baseline else ",".join(str(diag.get("max_entry_degree")) for diag in coverage_diags),
            "subset_pairwise_disjoint": "" if is_baseline else ",".join(str(diag.get("pairwise_disjoint")) for diag in coverage_diags),
            "subset_all_missing_covered": "" if is_baseline else ",".join(str(diag.get("all_missing_covered")) for diag in coverage_diags),
            "eta": single_result.get("vote_threshold") if single_result is not None else vote_threshold,
            "vote_threshold": single_result.get("vote_threshold") if single_result is not None else vote_threshold,
            "rand_threshold_u": single_result.get("rand_threshold_u") if single_result is not None else rand_threshold_u,
            "rand_threshold_seed": single_result.get("rand_threshold_seed") if single_result is not None else rand_threshold_seed,
            "alpha": args.alpha,
            "alpha_score": alpha_score,
            "data_seed": data_seed,
            "mask_seed": mask_seed,
            "split_seed": split_seed,
            "cal_subset_seed": cal_subset_seed,
            "calibration_split_ratio": calibration_split_ratio,
            "ridge_lambda": None,
            "grad_l2_t": args.grad_l2_t if score_key == "grad-l2" else None,
            "sample_subset_seed": None if (is_baseline or is_full_method or is_bonferroni) else subset_seed,
            "sample_subset_seed_base": None if (is_baseline or is_full_method or is_bonferroni) else subset_seed,
            "ncal": split["ncal"],
            "q": q,
            "weighted_conformal": weighted_conformal_enabled,
            "weight_source": args.weight_source,
            "weight_kappa": float(args.weight_kappa) if args.weight_source == "temperature" else None,
            "empirical_slack": single_result.get("empirical_slack") if single_result is not None else None,
            "empirical_slack_mean": single_result.get("empirical_slack_mean") if single_result is not None else None,
            "empirical_slack_multiplier": single_result.get("empirical_slack_multiplier") if single_result is not None else None,
            "empirical_slack_test_subset_count": single_result.get("empirical_slack_test_subset_count") if single_result is not None else None,
            "subset_q_min": single_result.get("q_min") if single_result is not None else None,
            "subset_q_median": single_result.get("q_median") if single_result is not None else None,
            "subset_q_max": single_result.get("q_max") if single_result is not None else None,
            "subset_q_infinite_count": single_result.get("q_infinite_count") if single_result is not None else None,
            "bound_optimization_reused": bool(
                single_result.get("bound_optimization_reused", False)
            ) if single_result is not None else False,
            "required_count": single_result["required_count"] if single_result is not None else None,
            "required_counts": ",".join(str(result["required_count"]) for result in batch_results),
            "subset_true_active_count": single_result.get("true_active_count") if single_result is not None else None,
            "subset_true_vote_fraction": single_result.get("true_vote_fraction") if single_result is not None else None,
            "majority_region_true_covered": single_result.get("majority_region_true_covered") if single_result is not None else None,
            "true_functional": functional_true,
            "plugin_functional": functional_plugin,
            "center_functional": functional_center,
            "als_runtime": als_runtime,
            "beta_true_0": beta_true[0],
            "gurobi_seed": lower_for_csv.gurobi_seed if lower_for_csv is not None else seed_order[0],
            "upper_gurobi_seed": upper_for_csv.gurobi_seed if upper_for_csv is not None else seed_order[0],
            "threads": args.threads,
            "lower_seed": lower_for_csv.gurobi_seed if lower_for_csv is not None else None,
            "lower_screen_bound": lower_for_csv.screen_bound if lower_for_csv is not None else None,
            "lower_screen_runtime": lower_for_csv.screen_runtime if lower_for_csv is not None else None,
            "lower_status": lower_for_csv.status,
            "lower_value": final_lower_value,
            "lower_bound": final_lower_bound,
            "lower_obj_bound": final_lower_obj_bound,
            "lower_midpoint": final_lower_midpoint,
            "lower_gap": lower_for_csv.mip_gap if lower_for_csv is not None else None,
            "lower_runtime": lower_for_csv.runtime,
            "upper_seed": upper_for_csv.gurobi_seed if upper_for_csv is not None else None,
            "upper_screen_bound": upper_for_csv.screen_bound if upper_for_csv is not None else None,
            "upper_screen_runtime": upper_for_csv.screen_runtime if upper_for_csv is not None else None,
            "upper_status": upper_for_csv.status,
            "upper_value": final_upper_value,
            "upper_bound": final_upper_bound,
            "upper_obj_bound": final_upper_obj_bound,
            "upper_midpoint": final_upper_midpoint,
            "upper_gap": upper_for_csv.mip_gap if upper_for_csv is not None else None,
            "upper_runtime": upper_for_csv.runtime,
        }
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        base.log(f"Wrote CSV: {args.csv}")
