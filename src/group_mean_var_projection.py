#!/usr/bin/env python3
"""Two-dimensional group mean/variance-difference confidence-region projection."""

from __future__ import annotations

import argparse
import csv
import math
from typing import Dict, Optional, Sequence, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB

import functional_projection_common as common
from group_var_difference_projection import _build_group_masks
from majority_vote_projection import (
    full_missing_subset,
    majority_excesses_for_candidate,
    missing_subset_coverage_diagnostics,
    sample_missing_subset_family,
    singleton_missing_subsets,
    subset_required_count_from_vote_threshold,
    weighted_conformal_quantiles_for_subsets,
)


_MASK_1: Optional[np.ndarray] = None
_MASK_2: Optional[np.ndarray] = None


def add_group_mean_var_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--group-row-group-1", required=True)
    parser.add_argument("--group-row-group-2", required=True)
    parser.add_argument("--group-columns", required=True)
    parser.add_argument("--group-index-base", type=int, choices=(0, 1), default=1)


def initialize_group_mean_var(
    args: argparse.Namespace,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    Xhat_cal: np.ndarray,
) -> None:
    del Y, M_obs, Xhat_cal
    global _MASK_1, _MASK_2
    _MASK_1, _MASK_2 = _build_group_masks(args, X.shape)


def _masks() -> Tuple[np.ndarray, np.ndarray]:
    if _MASK_1 is None or _MASK_2 is None:
        raise RuntimeError("group mean/variance masks were not initialized")
    return _MASK_1, _MASK_2


def group_mean_var_entry_mask(
    args: argparse.Namespace,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
) -> np.ndarray:
    del Y, M_obs
    first, second = _build_group_masks(args, X.shape)
    return first | second


def group_mean_var_functional(Z: np.ndarray) -> np.ndarray:
    first, second = _masks()
    if first.shape != Z.shape or second.shape != Z.shape:
        raise ValueError("group masks do not match Z")
    mean_difference = float(np.mean(Z[first]) - np.mean(Z[second]))
    variance_difference = float(np.var(Z[first]) - np.var(Z[second]))
    return np.asarray([mean_difference, variance_difference], dtype=float)


def _scalar_placeholder(Z: np.ndarray) -> float:
    del Z
    return 0.0


def _zero_gradient(Z: np.ndarray, Y: np.ndarray, target_index: int = 0) -> np.ndarray:
    del Y, target_index
    return np.zeros_like(Z, dtype=float)


def _entry(
    X: np.ndarray,
    M_obs: np.ndarray,
    Z: Dict[Tuple[int, int], gp.Var],
    i: int,
    j: int,
):
    return float(X[i, j]) if M_obs[i, j] else Z[i, j]


def _add_mean_constraint(
    model: gp.Model,
    X: np.ndarray,
    M_obs: np.ndarray,
    Z: Dict[Tuple[int, int], gp.Var],
    mask: np.ndarray,
    mean: gp.Var,
    name: str,
) -> None:
    indices = np.argwhere(mask)
    expr = gp.LinExpr(-float(len(indices)) * mean)
    for i_raw, j_raw in indices:
        i, j = int(i_raw), int(j_raw)
        value = _entry(X, M_obs, Z, i, j)
        if isinstance(value, float):
            expr.addConstant(value)
        else:
            expr.add(value)
    model.addConstr(expr == 0.0, name=name)


def _add_variance_constraint(
    model: gp.Model,
    X: np.ndarray,
    M_obs: np.ndarray,
    Z: Dict[Tuple[int, int], gp.Var],
    mask: np.ndarray,
    mean: gp.Var,
    variance: gp.Var,
    name: str,
) -> None:
    indices = np.argwhere(mask)
    expr = gp.QuadExpr()
    for i_raw, j_raw in indices:
        i, j = int(i_raw), int(j_raw)
        diff = gp.LinExpr()
        value = _entry(X, M_obs, Z, i, j)
        if isinstance(value, float):
            diff.addConstant(value)
        else:
            diff.add(value)
        diff.add(-mean)
        expr.add((1.0 / float(len(indices))) * diff * diff)
    model.addQConstr(variance == expr, name=name)


def solve_group_mean_var_radius(
    *,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    center: np.ndarray,
    center_vector: np.ndarray,
    subsets: Sequence[Sequence[Tuple[int, int]]],
    required_count: int,
    q: object,
    score: str,
    s_hat: Optional[np.ndarray],
    grad_center: Optional[np.ndarray],
    entry_lower_bound: float,
    entry_upper_bound: float,
    time_limit: float,
    threads: int,
    mip_focus: int,
    gurobi_output: bool,
    progress: bool,
    progress_interval: float,
    numeric_focus: int,
    obbt: int,
    cuts: int,
    presolve: int,
    var_branch: int,
    gurobi_seed: int,
    feasibility_tol: float,
    optimality_tol: float,
    absolute_gap_tol: Optional[float],
    relative_mip_gap: Optional[float],
):
    first, second = _masks()
    n, m = X.shape
    model = gp.Model("group_mean_var_radius")
    common.apply_gurobi_solve_parameters(
        model, gurobi_output=gurobi_output, time_limit=time_limit, threads=threads,
        mip_focus=mip_focus, numeric_focus=numeric_focus, obbt=obbt, cuts=cuts,
        presolve=presolve, var_branch=var_branch, gurobi_seed=gurobi_seed,
        feasibility_tol=feasibility_tol, optimality_tol=optimality_tol,
        absolute_gap_tol=absolute_gap_tol, relative_mip_gap=relative_mip_gap,
        log_file=None,
    )
    Z: Dict[Tuple[int, int], gp.Var] = {}
    for i in range(n):
        for j in range(m):
            if not M_obs[i, j]:
                Z[i, j] = model.addVar(lb=float(entry_lower_bound), ub=float(entry_upper_bound), name=f"Z_{i}_{j}")
    # The base method deliberately has no CMC constraints: it keeps observed
    # entries fixed and permits every functional missing entry within its box.
    u_vars = []
    if subsets:
        u_vars = common.add_majority_region(
            model, Z, X=X, Y=Y, M_obs=M_obs, center=center, subsets=subsets,
            required_count=required_count, s_hat=s_hat, grad_center=grad_center,
            ridge_lambda=0.5, grad_l2_t=0.5, grad_l2_scale_info=None, target_index=0,
            q=q, score=score, entry_lower_bound=entry_lower_bound, entry_upper_bound=entry_upper_bound,
        )
    start = np.asarray(center, dtype=float).copy()
    start[M_obs] = X[M_obs]
    for (i, j), variable in Z.items():
        variable.Start = float(np.clip(start[i, j], entry_lower_bound, entry_upper_bound))

    variance_upper = (float(entry_upper_bound) - float(entry_lower_bound)) ** 2 / 4.0
    mean_1 = model.addVar(lb=float(entry_lower_bound), ub=float(entry_upper_bound), name="group_1_mean")
    mean_2 = model.addVar(lb=float(entry_lower_bound), ub=float(entry_upper_bound), name="group_2_mean")
    variance_1 = model.addVar(lb=0.0, ub=variance_upper, name="group_1_variance")
    variance_2 = model.addVar(lb=0.0, ub=variance_upper, name="group_2_variance")
    mean_1.Start, mean_2.Start = float(np.mean(start[first])), float(np.mean(start[second]))
    variance_1.Start, variance_2.Start = float(np.var(start[first])), float(np.var(start[second]))
    _add_mean_constraint(model, X, M_obs, Z, first, mean_1, "group_1_mean_definition")
    _add_mean_constraint(model, X, M_obs, Z, second, mean_2, "group_2_mean_definition")
    _add_variance_constraint(model, X, M_obs, Z, first, mean_1, variance_1, "group_1_variance_definition")
    _add_variance_constraint(model, X, M_obs, Z, second, mean_2, variance_2, "group_2_variance_definition")

    mean_delta = mean_1 - mean_2 - float(center_vector[0])
    variance_delta = variance_1 - variance_2 - float(center_vector[1])
    objective = gp.QuadExpr()
    objective.add(mean_delta * mean_delta)
    objective.add(variance_delta * variance_delta)
    model.setObjective(objective, GRB.MAXIMIZE)
    model.update()
    common.log(f"[radius] maximize squared group-mean-var distance, time_limit={time_limit}s, seed={gurobi_seed}")
    callback = common.make_progress_callback("radius", float(progress_interval), abs_gap_tol=absolute_gap_tol, emit_progress=(progress and not gurobi_output)) if progress and not gurobi_output else None
    model.optimize(callback) if callback is not None else model.optimize()
    state = common.FunctionalSolveState(model=model, endpoint="radius", u_vars=u_vars, gurobi_seed=gurobi_seed)
    return common.extract_functional_result_from_state(state)


def _radius(value: Optional[float]) -> Optional[float]:
    if value is None or not math.isfinite(float(value)):
        return None
    return math.sqrt(max(0.0, float(value)))


def run_group_mean_var_region(**context: object) -> None:
    args = context["args"]
    score_key = str(context["score_key"])
    is_baseline = bool(context["is_baseline"])
    is_bonferroni = bool(context["is_bonferroni"])
    if score_key not in ("Bound", "max", "l2"):
        raise ValueError("group_mean_var supports base and max/l2 CMC scores.")
    X, Y = np.asarray(context["X"], dtype=float), np.asarray(context["Y"], dtype=float)
    M_obs = np.asarray(context["M_obs"], dtype=bool)
    first, second = _masks()
    functional_mask = first | second
    if is_baseline:
        # Entries outside the functional cannot alter the objective, so fixing
        # them removes irrelevant variables without changing the base region.
        sampling_mask = M_obs
        projection_mask = M_obs | ~functional_mask
        subset_r, sample_seed = None, None
        subsets: Sequence[Sequence[Tuple[int, int]]] = []
        q: object = None
        vote_threshold, required_count = None, 0
    else:
        sampling_mask = np.asarray(context["cmc_sampling_M_obs"], dtype=bool)
        projection_mask = sampling_mask if str(context["cmc_scope_label"]) == "functional" else M_obs
        subset_r, n_sub, sample_seed = int(context["effective_subset_r"]), int(context["effective_n_sub"]), int(context["sample_subset_seed"])
        is_full = bool(context["is_full_method"])
        if is_bonferroni:
            subsets = singleton_missing_subsets(sampling_mask)
            subset_r, n_sub, sample_seed = 1, len(subsets), None
        else:
            subsets = full_missing_subset(sampling_mask) if is_full else sample_missing_subset_family(sampling_mask, subset_r, n_sub, sample_seed)
        q = context["q"]
        if bool(context["weighted_conformal_enabled"]) and subsets:
            q = weighted_conformal_quantiles_for_subsets(
                np.asarray(context["scores"], dtype=float), context["split"]["cal_blocks"], subsets,
                np.asarray(context["estimated_observation_probabilities"], dtype=float), float(context["alpha_score"]),
            )
        vote_threshold = float(context["vote_threshold"])
        required_count = len(subsets) if is_bonferroni else subset_required_count_from_vote_threshold(len(subsets), vote_threshold)
    center = np.asarray(context["center"], dtype=float)
    center_vector = group_mean_var_functional(center)
    true_vector = group_mean_var_functional(X)
    excesses, active_count = majority_excesses_for_candidate(
        X, Y=Y, center=center, subsets=subsets, q=q, score=str(args.score),
        s_hat=context["s_hat"], grad_center=context["grad_center"], ridge_lambda=0.5,
        grad_l2_t=0.5, grad_l2_scale_info=None, target_index=0,
    ) if subsets else (np.zeros(0), 0)
    del excesses
    true_vote_fraction = float(active_count) / float(len(subsets)) if subsets else None
    majority_covered = int(active_count >= required_count) if subsets else None
    result = solve_group_mean_var_radius(
        X=X, Y=Y, M_obs=projection_mask, center=center, center_vector=center_vector,
        subsets=subsets, required_count=required_count, q=q, score=str(args.score),
        s_hat=context["s_hat"], grad_center=context["grad_center"],
        entry_lower_bound=float(args.entry_lower_bound), entry_upper_bound=float(args.entry_upper_bound),
        time_limit=float(args.solve_time_limit), threads=int(args.threads), mip_focus=int(args.mip_focus),
        gurobi_output=bool(args.gurobi_output), progress=bool(args.progress), progress_interval=float(args.progress_interval),
        numeric_focus=int(args.numeric_focus), obbt=int(args.obbt), cuts=int(args.cuts), presolve=int(args.presolve),
        var_branch=int(args.var_branch), gurobi_seed=int(context["seed_order"][0]),
        feasibility_tol=float(args.feasibility_tol), optimality_tol=float(args.optimality_tol),
        absolute_gap_tol=args.absolute_gap_tol, relative_mip_gap=args.relative_mip_gap,
    )
    incumbent_radius, objbound_radius = _radius(result.value), _radius(result.obj_bound)
    midpoint_radius = None if incumbent_radius is None or objbound_radius is None else 0.5 * (incumbent_radius + objbound_radius)
    radius_by_mode = {"incumbent": incumbent_radius, "midpoint": midpoint_radius, "objbound": objbound_radius}
    selected_radius = radius_by_mode[str(args.interval_endpoint)]
    distance = float(np.linalg.norm(true_vector - center_vector))
    diag = missing_subset_coverage_diagnostics(sampling_mask, subsets, subset_r) if subsets else {}
    row = {
        "method": "group_mean_var_majority_projection", "functional": "group_mean_var",
        "projection_mode": "Bound" if is_baseline else ("CMC-Bonf" if is_bonferroni else ("full" if bool(context["is_full_method"]) else "majority")),
        "score": args.score, "region_radius_mode": args.interval_endpoint,
        "true_functional_mean": true_vector[0], "true_functional_var": true_vector[1],
        "center_functional_mean": center_vector[0], "center_functional_var": center_vector[1],
        "true_center_distance": distance, "radius": selected_radius,
        "incumbent_radius": incumbent_radius, "midpoint_radius": midpoint_radius, "objbound_radius": objbound_radius,
        "incumbent_coverage_indicator": None if incumbent_radius is None else int(distance <= incumbent_radius),
        "midpoint_coverage_indicator": None if midpoint_radius is None else int(distance <= midpoint_radius),
        "objbound_coverage_indicator": None if objbound_radius is None else int(distance <= objbound_radius),
        "coverage_indicator": None if selected_radius is None else int(distance <= selected_radius),
        "radius_status": result.status, "radius_value_squared": result.value, "radius_obj_bound_squared": result.obj_bound,
        "radius_relative_mip_gap": result.mip_gap, "radius_runtime": result.runtime,
        "data_seed": context["data_seed"], "mask_seed": context["mask_seed"], "split_seed": context["split_seed"],
        "cal_subset_seed": context["cal_subset_seed"], "sample_subset_seed": sample_seed,
        "n": args.n, "m": args.m, "p_obs": args.p_obs, "alpha": args.alpha,
        "ncal": context["split"]["ncal"], "q": q if not isinstance(q, (list, tuple, np.ndarray)) else None,
        "cmc_missing_count": int(np.count_nonzero(~sampling_mask)), "subset_r": subset_r, "n_sub": len(subsets),
        "required_count": required_count, "subset_true_active_count": active_count,
        "subset_true_vote_fraction": true_vote_fraction, "majority_region_true_covered": majority_covered,
        "vote_threshold": vote_threshold, "rand_threshold_u": context["rand_threshold_u"],
        "rand_threshold_seed": context["rand_threshold_seed"], "als_runtime": context["als_runtime"],
        "threads": args.threads, **diag,
    }
    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        common.log(f"Wrote CSV: {args.csv}")


SPEC = common.FunctionalSpec(
    name="group_mean_var",
    csv_method="group_mean_var_majority_projection",
    description="Disk confidence region for group mean/variance differences.",
    value_func=_scalar_placeholder,
    gradient_func=_zero_gradient,
    endpoint_solver=lambda **_: None,
    exact_bounds=True,
    add_extra_args=add_group_mean_var_args,
    initialize_func=initialize_group_mean_var,
    entry_mask_func=group_mean_var_entry_mask,
    vector_region_runner=run_group_mean_var_region,
)


if __name__ == "__main__":
    common.run_projection_main(SPEC)
