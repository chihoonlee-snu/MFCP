"""Build the majority-vote region and project functional endpoints over it."""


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

from projection_common_api import *
import projection_common_api as base
from projection_types import DirectResult, FunctionalSolveState, FunctionalSpec


def linear_entrywise_box_objective_bounds(
    coeff: np.ndarray,
    X: np.ndarray,
    M_obs: np.ndarray,
    entry_lower_bound: float,
    entry_upper_bound: float,
) -> Tuple[float, float]:
    """Exact objective bounds implied by observed fixes and entrywise box constraints."""
    lower = 0.0
    upper = 0.0
    lb = float(entry_lower_bound)
    ub = float(entry_upper_bound)
    n, m = coeff.shape
    for i in range(n):
        for j in range(m):
            c = float(coeff[i, j])
            if c == 0.0:
                continue
            if M_obs[i, j]:
                value = c * float(X[i, j])
                lower += value
                upper += value
            elif c > 0.0:
                lower += c * lb
                upper += c * ub
            else:
                lower += c * ub
                upper += c * lb
    return lower, upper


def extract_functional_result_from_state(
    state: FunctionalSolveState,
    *,
    screen_bound: Optional[float] = None,
    screen_value: Optional[float] = None,
    screen_runtime: Optional[float] = None,
    screened_out: bool = False,
    runtime_override: Optional[float] = None,
) -> base.DirectResult:
    model = state.model
    status = base.grb_status_name(model.Status)
    value = None
    obj_bound = None
    mip_gap = None
    active_count = None

    try:
        obj_bound = float(model.ObjBound)
    except (gp.GurobiError, AttributeError):
        obj_bound = None
    try:
        mip_gap = float(model.MIPGap)
    except (gp.GurobiError, AttributeError):
        mip_gap = None

    if model.SolCount > 0:
        try:
            value = float(model.ObjVal)
        except gp.GurobiError:
            value = None
        if state.u_vars:
            active_count = float(sum(u.X for u in state.u_vars))
        elif state.fixed_active_indices is not None:
            active_count = float(len(state.fixed_active_indices))
        if obj_bound is None and value is not None and model.Status == GRB.OPTIMAL:
            obj_bound = value

    return base.DirectResult(
        endpoint=state.endpoint,
        value=value,
        obj_bound=obj_bound,
        status=status,
        runtime=float(model.Runtime if runtime_override is None else runtime_override),
        mip_gap=mip_gap,
        active_vote_count=active_count,
        max_orthog_abs=None,
        gurobi_seed=state.gurobi_seed,
        screen_bound=screen_bound,
        screen_value=screen_value,
        screen_runtime=screen_runtime,
        screened_out=screened_out,
    )


def solve_linear_entry_functional_endpoint(
    *,
    linear_coefficients: np.ndarray,
    model_name: str,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    center: np.ndarray,
    subsets: Sequence[Sequence[Tuple[int, int]]],
    s_hat: Optional[np.ndarray] = None,
    grad_center: Optional[np.ndarray] = None,
    ridge_lambda: float = 0.5,
    grad_l2_t: float = 0.5,
    grad_l2_scale_info: Optional[Dict[str, object]] = None,
    required_count: int = 0,
    q: object = math.inf,
    score: str = "max",
    endpoint: str = "lower",
    target_index: int = 0,
    entry_lower_bound: float = -5.0,
    entry_upper_bound: float = 5.0,
    time_limit: float = 120.0,
    threads: int = 0,
    mip_focus: int = 1,
    gurobi_output: bool = False,
    progress: bool = True,
    progress_interval: float = 5.0,
    log_file: Optional[str] = None,
    numeric_focus: int = 1,
    obbt: int = -1,
    cuts: int = -1,
    presolve: int = -1,
    var_branch: int = -1,
    gurobi_seed: Optional[int] = None,
    feasibility_tol: float = 1e-6,
    absolute_gap_tol: Optional[float] = None,
    relative_mip_gap: Optional[float] = None,
    optimality_tol: float = 1e-6,
    interval_endpoint_mode: str = "objbound",
    fixed_active_indices: Optional[Sequence[int]] = None,
    return_state: bool = False,
    **_unused: object,
):
    """Optimize one endpoint of a linear matrix functional over the CMC region.

    This builds the missing-entry decision variables, adds majority-vote score
    constraints, and returns either a solver result or a resumable solve state.
    """
    n, m = X.shape
    coeff = np.asarray(linear_coefficients, dtype=float)
    if coeff.shape != X.shape:
        raise ValueError("linear_coefficients must have the same shape as X")
    if endpoint not in ("lower", "upper"):
        raise ValueError("endpoint must be 'lower' or 'upper'")
    box_lower, box_upper = linear_entrywise_box_objective_bounds(
        coeff,
        X,
        M_obs,
        entry_lower_bound,
        entry_upper_bound,
    )

    model = gp.Model(f"{model_name}_{endpoint}")
    base.apply_gurobi_solve_parameters(
        model,
        gurobi_output=gurobi_output,
        time_limit=time_limit,
        threads=threads,
        mip_focus=mip_focus,
        numeric_focus=numeric_focus,
        obbt=obbt,
        cuts=cuts,
        presolve=presolve,
        var_branch=var_branch,
        gurobi_seed=gurobi_seed,
        feasibility_tol=feasibility_tol,
        optimality_tol=optimality_tol,
        absolute_gap_tol=absolute_gap_tol,
        relative_mip_gap=relative_mip_gap,
        log_file=log_file,
    )

    Z: Dict[Tuple[int, int], gp.Var] = {}
    for i in range(n):
        for j in range(m):
            if not M_obs[i, j]:
                Z[i, j] = model.addVar(
                    lb=float(entry_lower_bound),
                    ub=float(entry_upper_bound),
                    vtype=GRB.CONTINUOUS,
                    name=f"Z_{i}_{j}",
                )

    if fixed_active_indices is None:
        u_vars = base.add_majority_region(
            model,
            Z,
            X=X,
            Y=Y,
            M_obs=M_obs,
            center=center,
            subsets=subsets,
            required_count=required_count,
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
    else:
        active_subsets = [subsets[int(k)] for k in fixed_active_indices]
        active_q = [q_for_subset(q, int(k)) for k in fixed_active_indices] if isinstance(q, (list, tuple, np.ndarray)) else q
        base.add_active_subset_region(
            model,
            Z,
            X=X,
            Y=Y,
            M_obs=M_obs,
            center=center,
            subsets=active_subsets,
            s_hat=s_hat,
            grad_center=grad_center,
            ridge_lambda=ridge_lambda,
            grad_l2_t=grad_l2_t,
            grad_l2_scale_info=grad_l2_scale_info,
            target_index=target_index,
            q=active_q,
            score=score,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
        )
        u_vars = []

    obj = gp.LinExpr()
    for i in range(n):
        for j in range(m):
            c = float(coeff[i, j])
            if c == 0.0:
                continue
            if M_obs[i, j]:
                obj.addConstant(c * float(X[i, j]))
            else:
                obj.add(c * Z[i, j])

    sense = GRB.MINIMIZE if endpoint == "lower" else GRB.MAXIMIZE
    model.setObjective(obj, sense)
    model.update()

    base.log(
        f"[{endpoint}] objective: {'minimize' if endpoint == 'lower' else 'maximize'} "
        f"{model_name}, time_limit={time_limit}s, seed={gurobi_seed}"
    )
    if absolute_gap_tol is not None:
        base.log(
            f"[{endpoint}] absolute gap stopping: |incumbent-bound| <= "
            f"{base.compact_float(absolute_gap_tol)}; relative MIPGap="
            f"{'disabled' if relative_mip_gap is None else base.compact_float(relative_mip_gap)}"
        )

    callback = (
        base.make_progress_callback(
            endpoint,
            float(progress_interval),
            abs_gap_tol=absolute_gap_tol,
            emit_progress=(progress and not gurobi_output),
        )
        if (progress and not gurobi_output)
        else None
    )
    if callback is not None:
        model.optimize(callback)
    else:
        model.optimize()

    state = FunctionalSolveState(
        model=model,
        endpoint=endpoint,
        u_vars=u_vars,
        gurobi_seed=gurobi_seed,
        fixed_active_indices=fixed_active_indices,
    )
    result = extract_functional_result_from_state(state)
    if result.obj_bound is not None:
        if endpoint == "lower":
            result.obj_bound = max(float(result.obj_bound), box_lower)
        else:
            result.obj_bound = min(float(result.obj_bound), box_upper)
    if return_state:
        return result, state
    return result


def candidate_subset_score(
    Z_candidate: np.ndarray,
    *,
    Y: np.ndarray,
    center: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    score: str,
    s_hat: Optional[np.ndarray],
    grad_center: Optional[np.ndarray],
    ridge_lambda: float,
    grad_l2_t: float,
    grad_l2_scale_info: Optional[Dict[str, object]],
    target_index: int,
) -> float:
    score_key = base.canonical_score_name(score)
    if score_key == "grad":
        return base.functional_grad_score(
            Z_candidate,
            center,
            grad_center,
            cells,
            s_hat=s_hat,
        )
    if score_key == "grad-l2":
        return base.grad_l2_score(
            Z_candidate,
            center,
            grad_center,
            cells,
            s_hat=s_hat,
            grad_l2_t=grad_l2_t,
        )
    idx = np.asarray(cells, dtype=int)
    residuals = Z_candidate[idx[:, 0], idx[:, 1]] - center[idx[:, 0], idx[:, 1]]
    scales = None if s_hat is None else s_hat[idx[:, 0], idx[:, 1]]
    return base.block_score(residuals, score_key, scales=scales)


def majority_excesses_for_candidate(
    Z_candidate: np.ndarray,
    *,
    Y: np.ndarray,
    center: np.ndarray,
    subsets: Sequence[Sequence[Tuple[int, int]]],
    q: object,
    score: str,
    s_hat: Optional[np.ndarray],
    grad_center: Optional[np.ndarray],
    ridge_lambda: float,
    grad_l2_t: float,
    grad_l2_scale_info: Optional[Dict[str, object]],
    target_index: int,
) -> Tuple[np.ndarray, int]:
    if len(subsets) == 0:
        return np.zeros(0, dtype=float), 0
    if not isinstance(q, (list, tuple, np.ndarray)) and not np.isfinite(float(q)):
        active = len(subsets) if math.isinf(float(q)) and float(q) > 0.0 else 0
        return np.zeros(len(subsets), dtype=float), active
    excesses = []
    active = 0
    for b, cells in enumerate(subsets):
        q_b = q_for_subset(q, b)
        if not np.isfinite(q_b):
            excesses.append(0.0)
            if math.isinf(q_b) and q_b > 0.0:
                active += 1
            continue
        val = candidate_subset_score(
            Z_candidate,
            Y=Y,
            center=center,
            cells=cells,
            score=score,
            s_hat=s_hat,
            grad_center=grad_center,
            ridge_lambda=ridge_lambda,
            grad_l2_t=grad_l2_t,
            grad_l2_scale_info=grad_l2_scale_info,
            target_index=target_index,
        )
        excess = max(0.0, float(val) - q_b)
        if excess <= 1e-8:
            active += 1
        excesses.append(excess)
    return np.asarray(excesses, dtype=float), active


def endpoint_log_file_name(log_file_prefix: Optional[str], endpoint: str) -> Optional[str]:
    if log_file_prefix is None:
        return None
    return f"{log_file_prefix}_{endpoint}.log"


def seed_race_key(endpoint: str, result: DirectResult) -> Tuple[int, float, int, float]:
    gap = absolute_bound_gap(result.value, result.obj_bound)
    finite_gap = gap is not None and math.isfinite(float(gap))
    bound = result.obj_bound
    finite_bound = bound is not None and math.isfinite(float(bound))
    if endpoint == "lower":
        bound_key = -float(bound) if finite_bound else math.inf
    elif endpoint == "upper":
        bound_key = float(bound) if finite_bound else math.inf
    else:
        raise ValueError("endpoint must be 'lower' or 'upper'")
    return (
        0 if finite_gap else 1,
        float(gap) if finite_gap else math.inf,
        0 if finite_bound else 1,
        bound_key,
    )


def continue_functional_solve_state(
    state: FunctionalSolveState,
    *,
    screen_result: DirectResult,
    remaining_time: float,
    progress: bool,
    progress_interval: float,
    gurobi_output: bool,
    interval_endpoint_mode: str,
    absolute_gap_tol: Optional[float],
    log_file: Optional[str],
) -> DirectResult:
    screen_runtime = float(screen_result.runtime)
    if log_file:
        state.model.Params.LogFile = log_file
    if remaining_time > 1e-9 and not absolute_gap_reached(screen_result.value, screen_result.obj_bound, absolute_gap_tol):
        state.model.Params.TimeLimit = float(remaining_time)
        callback = (
            make_progress_callback(
                state.endpoint,
                float(progress_interval),
                abs_gap_tol=absolute_gap_tol,
                emit_progress=(progress and not gurobi_output),
            )
            if (progress and not gurobi_output)
            else None
        )
        if callback is not None:
            state.model.optimize(callback)
        else:
            state.model.optimize()
        total_runtime = screen_runtime + float(state.model.Runtime)
    else:
        total_runtime = screen_runtime
    return extract_functional_result_from_state(
        state,
        screen_bound=screen_result.obj_bound,
        screen_value=screen_result.value,
        screen_runtime=screen_runtime,
        runtime_override=total_runtime,
    )


def solve_functional_endpoint_with_seed_race(
    spec: FunctionalSpec,
    solve_kwargs: Dict[str, object],
    *,
    endpoint: str,
    seed_order: Sequence[int],
    seed_time_limit: Optional[float],
    log_file_prefix: Optional[str],
) -> DirectResult:
    """Screen several Gurobi seeds, then continue the best endpoint solve."""
    total_time = float(solve_kwargs.get("time_limit", 120.0))
    race_limit = 0.0 if seed_time_limit is None else float(seed_time_limit)
    seeds = [int(seed) for seed in seed_order]
    if len(seeds) <= 1 or race_limit <= 0.0 or race_limit >= total_time:
        return spec.endpoint_solver(
            **solve_kwargs,
            endpoint=endpoint,
            log_file=endpoint_log_file_name(log_file_prefix, endpoint),
            gurobi_seed=int(seeds[0]),
        )

    log(
        f"[{endpoint}] seed racing: seeds={','.join(str(seed) for seed in seeds)}, "
        f"seed_time_limit={race_limit}s, continuation_time={max(0.0, total_time - race_limit):.3f}s"
    )
    screened: List[Tuple[DirectResult, FunctionalSolveState]] = []
    for seed in seeds:
        race_kwargs = dict(solve_kwargs)
        race_kwargs.update(
            endpoint=endpoint,
            time_limit=race_limit,
            log_file=endpoint_log_file_name(log_file_prefix, f"{endpoint}_seed{seed}_screen"),
            gurobi_seed=int(seed),
            return_state=True,
        )
        result, state = spec.endpoint_solver(**race_kwargs)
        gap = absolute_bound_gap(result.value, result.obj_bound)
        log(
            f"[{endpoint}] seed race result: seed={seed} | value={compact_float(result.value)} "
            f"| bound={compact_float(result.obj_bound)} | abs_gap={compact_float(gap)} "
            f"| status={result.status} | runtime={result.runtime:.3f}s"
        )
        screened.append((result, state))

    selected_result, selected_state = min(screened, key=lambda item: seed_race_key(endpoint, item[0]))
    selected_seed = selected_result.gurobi_seed
    remaining = max(0.0, total_time - race_limit)
    log(
        f"[{endpoint}] seed race selected seed={selected_seed} "
        f"with abs_gap={compact_float(absolute_bound_gap(selected_result.value, selected_result.obj_bound))}; "
        f"continuing for {remaining:.3f}s"
    )
    return continue_functional_solve_state(
        selected_state,
        screen_result=selected_result,
        remaining_time=remaining,
        progress=bool(solve_kwargs.get("progress", True)),
        progress_interval=float(solve_kwargs.get("progress_interval", 5.0)),
        gurobi_output=bool(solve_kwargs.get("gurobi_output", False)),
        interval_endpoint_mode=str(solve_kwargs.get("interval_endpoint_mode", "objbound")),
        absolute_gap_tol=solve_kwargs.get("absolute_gap_tol"),  # type: ignore[arg-type]
        log_file=endpoint_log_file_name(log_file_prefix, f"{endpoint}_seed{selected_seed}_continue"),
    )


@contextlib.contextmanager
def redirected_stdout_to_devnull(enabled: bool):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull:
        old_stdout_fd = os.dup(1)
        try:
            os.dup2(devnull.fileno(), 1)
            with contextlib.redirect_stdout(devnull):
                yield
        finally:
            os.dup2(old_stdout_fd, 1)
            os.close(old_stdout_fd)


def result_progress_fields(result: DirectResult) -> Dict[str, object]:
    return {
        "status": result.status,
        "value": result.value,
        "bound": result.obj_bound,
        "gap": result.mip_gap,
        "runtime": result.runtime,
        "active": result.active_vote_count,
        "seed": result.gurobi_seed,
    }


def format_endpoint_completed_event(event: Dict[str, object]) -> str:
    return (
        f"[subset batch] {event['endpoint']} completed: "
        f"status={event.get('status')} | value={compact_float(event.get('value'))} | "
        f"bound={compact_float(event.get('bound'))} | gap={compact_float(event.get('gap'))} | "
        f"runtime={float(event.get('runtime') or 0.0):.3f}s | seed={event.get('seed')}"
    )


def format_batch_event(event: Dict[str, object]) -> str:
    kind = event.get("kind")
    if kind == "started":
        coverage = ""
        if "n_missing" in event:
            coverage = (
                f", sampling={event.get('subset_sampling')}, regime={event.get('sampling_regime')}, "
                f"missing entries={event.get('n_missing')}, "
                f"total_slots={event.get('total_slots')}, covered={event.get('covered_missing')}, "
                f"entry degree range=[{event.get('min_entry_degree')},{event.get('max_entry_degree')}], "
                f"pairwise_disjoint={event.get('pairwise_disjoint')}, "
                f"all_missing_covered={event.get('all_missing_covered')}"
            )
        return (
            f"[subset batch] started: "
            f"sample_subset_seed={event['sample_seed']}, missing subsets={event['n_sub']}, "
            f"vote_threshold={compact_float(event.get('vote_threshold'))}, "
            f"required active count={event['required_count']}{coverage}"
        )
    if kind in ("lower_completed", "upper_completed"):
        return format_endpoint_completed_event(event)
    if kind == "completed":
        interval_endpoint = event.get("interval_endpoint", "objbound")
        return (
            f"[subset batch] completed: "
            f"inc=[{compact_float(event.get('lower_value'))}, {compact_float(event.get('upper_value'))}], "
            f"{interval_endpoint}=[{compact_float(event.get('lower_bound'))}, {compact_float(event.get('upper_bound'))}]"
        )
    return str(event)


def drain_progress_queue(progress_queue: object) -> None:
    while True:
        try:
            event = progress_queue.get_nowait()  # type: ignore[attr-defined]
        except queue_module.Empty:
            break
        log(format_batch_event(event))


def solve_subset_batch_worker(payload: Dict[str, object]) -> Dict[str, object]:
    """Solve both projection bounds for one sampled CMC subset family.

    The worker payload carries the functional, mask, calibration score settings,
    and seed schedule so subset batches can be evaluated in parallel.
    """
    spec: FunctionalSpec = payload["spec"]  # type: ignore[assignment]
    base_solve_kwargs: Dict[str, object] = dict(payload["base_solve_kwargs"])  # type: ignore[arg-type]
    M_obs = payload["M_obs"]  # type: ignore[assignment]
    subset_r = int(payload["subset_r"])
    n_sub = int(payload["n_sub"])
    sample_seed = int(payload["sample_seed"])
    eta_fixed = float(payload["eta_fixed"])
    vote_threshold = float(payload.get("vote_threshold", eta_fixed))
    rand_threshold_u = payload.get("rand_threshold_u")
    rand_threshold_seed = payload.get("rand_threshold_seed")
    seed_order = [int(seed) for seed in payload["seed_order"]]  # type: ignore[index]
    log_file_prefix = payload.get("log_file_prefix")
    progress_queue = payload.get("progress_queue")
    quiet = bool(payload.get("quiet", False))
    skip_subset_sampling = bool(payload.get("skip_subset_sampling", False))
    force_full_subset = bool(payload.get("force_full_subset", False))
    force_bonferroni_subsets = bool(payload.get("force_bonferroni_subsets", False))

    def emit(event: Dict[str, object]) -> None:
        if quiet and progress_queue is not None:
            progress_queue.put(event)  # type: ignore[attr-defined]

    def worker_log(message: str = "") -> None:
        if not quiet:
            log(message)

    def worker_section(title: str) -> None:
        if not quiet:
            section(title)

    if skip_subset_sampling:
        subsets = []
    elif force_bonferroni_subsets:
        subsets = base.singleton_missing_subsets(M_obs)
    elif force_full_subset:
        subsets = full_missing_subset(M_obs)
    else:
        subsets = sample_missing_subset_family(
            M_obs,
            subset_r,
            n_sub,
            sample_seed,
        )
    coverage_diag = (
        {}
        if skip_subset_sampling
        else missing_subset_coverage_diagnostics(M_obs, subsets, subset_r)
    )
    if coverage_diag:
        coverage_diag["sampling_regime"] = (
            "CMC-Bonf" if force_bonferroni_subsets
            else ("full" if force_full_subset else coverage_diag.get("structured_regime"))
        )
    q_for_subsets: object = base_solve_kwargs.get("q", math.inf)
    if bool(base_solve_kwargs.get("weighted_conformal_enabled", False)) and len(subsets):
        q_for_subsets = weighted_conformal_quantiles_for_subsets(
            np.asarray(base_solve_kwargs["calibration_scores"], dtype=float),
            base_solve_kwargs["calibration_blocks"],  # type: ignore[arg-type]
            subsets,
            np.asarray(base_solve_kwargs["weighted_observation_probabilities"], dtype=float),
            float(base_solve_kwargs["alpha_score"]),
        )
        base_solve_kwargs["q"] = q_for_subsets
    q_values = (
        np.asarray(q_for_subsets, dtype=float).reshape(-1)
        if isinstance(q_for_subsets, (list, tuple, np.ndarray))
        else np.asarray([float(q_for_subsets)], dtype=float)
    )
    finite_q_values = q_values[np.isfinite(q_values)]
    empirical_slack = None
    empirical_slack_mean = None
    empirical_slack_multiplier = None
    empirical_slack_test_subset_count = 0
    if bool(base_solve_kwargs.get("empirical_slack_enabled", False)) and len(subsets):
        true_probabilities = np.asarray(
            base_solve_kwargs["true_observation_probabilities"],
            dtype=float,
        )
        used_probabilities = np.asarray(
            base_solve_kwargs["weighted_observation_probabilities"],
            dtype=float,
        )
        calibration_blocks = base_solve_kwargs["calibration_blocks"]
        subset_slacks: List[float] = []
        for subset in subsets:
            true_weights = normalized_conformal_weights_for_subset(
                calibration_blocks,  # type: ignore[arg-type]
                subset,
                true_probabilities,
            )
            used_weights = normalized_conformal_weights_for_subset(
                calibration_blocks,  # type: ignore[arg-type]
                subset,
                used_probabilities,
            )
            if true_weights is None or used_weights is None:
                continue
            if true_weights.shape != used_weights.shape:
                raise ValueError("true and used conformal weight vectors must have equal length")
            subset_slacks.append(
                0.5 * float(np.sum(np.abs(true_weights - used_weights)))
            )
        empirical_slack_test_subset_count = len(subset_slacks)
        if subset_slacks:
            empirical_slack_mean = float(np.mean(subset_slacks))
            empirical_slack_multiplier = float(len(subsets) if force_bonferroni_subsets else 1)
            empirical_slack = empirical_slack_mean * empirical_slack_multiplier
            if str(base_solve_kwargs.get("weight_source", "estimated")) == "true":
                empirical_slack_mean = 0.0
                empirical_slack = 0.0
    baseline_endpoint_results = payload.get("baseline_endpoint_results")
    reuse_bound_optimization = (
        isinstance(baseline_endpoint_results, dict)
        and (force_full_subset or force_bonferroni_subsets)
        and q_values.size > 0
        and bool(np.all(np.isposinf(q_values)))
    )
    required_count = (
        len(subsets) if force_bonferroni_subsets
        else (subset_required_count_from_vote_threshold(len(subsets), vote_threshold) if len(subsets) else 0)
    )
    true_active_count = None
    true_vote_fraction = None
    majority_region_true_covered = None
    if len(subsets):
        _, true_active_count = majority_excesses_for_candidate(
            base_solve_kwargs["X"],  # type: ignore[index]
            Y=base_solve_kwargs["Y"],  # type: ignore[index]
            center=base_solve_kwargs["center"],  # type: ignore[index]
            subsets=subsets,
            q=q_for_subsets,
            score=str(base_solve_kwargs["score"]),
            s_hat=base_solve_kwargs.get("s_hat"),  # type: ignore[arg-type]
            grad_center=base_solve_kwargs.get("grad_center"),  # type: ignore[arg-type]
            ridge_lambda=float(base_solve_kwargs.get("ridge_lambda", 0.5)),
            grad_l2_t=float(base_solve_kwargs.get("grad_l2_t", 0.5)),
            grad_l2_scale_info=base_solve_kwargs.get("grad_l2_scale_info"),  # type: ignore[arg-type]
            target_index=int(base_solve_kwargs.get("target_index", 0)),
        )
        true_vote_fraction = float(true_active_count) / float(len(subsets))
        majority_region_true_covered = int(true_active_count >= required_count)
    started_event = {
        "kind": "started",
        "sample_seed": sample_seed,
        "n_sub": len(subsets),
        "required_count": required_count,
        "vote_threshold": vote_threshold,
        "rand_threshold_u": rand_threshold_u,
        "rand_threshold_seed": rand_threshold_seed,
        "subset_sampling": "CMC-Bonf" if force_bonferroni_subsets else ("full" if force_full_subset else "structured"),
        "true_active_count": true_active_count,
        "true_vote_fraction": true_vote_fraction,
        "majority_region_true_covered": majority_region_true_covered,
    }
    started_event.update(coverage_diag)
    emit(started_event)
    if skip_subset_sampling:
        worker_log("Bound method: subset sampling skipped; required active count=0")
    else:
        mode_label = "CMC-Bonf" if force_bonferroni_subsets else ("full" if force_full_subset else "structured")
        worker_log(
            f"subset sampling={mode_label}; sample_subset_seed={sample_seed}, "
            f"regime={coverage_diag['sampling_regime']}, missing entries={coverage_diag['n_missing']}, "
            f"missing subsets={len(subsets)}, total_slots={coverage_diag['total_slots']}, "
            f"subset_r={subset_r}, vote_threshold={compact_float(vote_threshold)}, "
            f"q_range=[{compact_float(float(np.min(finite_q_values)) if finite_q_values.size else math.inf)},"
            f"{compact_float(float(np.max(finite_q_values)) if finite_q_values.size else math.inf)}], "
            f"q_inf={int(np.count_nonzero(~np.isfinite(q_values)))}, "
            f"required active count={required_count}; "
            f"true active count={true_active_count}, true vote fraction={compact_float(true_vote_fraction)}, "
            f"true in majority region={majority_region_true_covered}; "
            f"covered missing entries={coverage_diag['covered_missing']}, "
            f"entry degree range=[{coverage_diag['min_entry_degree']},{coverage_diag['max_entry_degree']}], "
            f"pairwise_disjoint={coverage_diag['pairwise_disjoint']}, "
            f"all_missing_covered={coverage_diag['all_missing_covered']}"
        )
    common_solve_kwargs = dict(base_solve_kwargs, subsets=subsets, required_count=required_count)

    if reuse_bound_optimization:
        def reused_endpoint_result(endpoint: str) -> DirectResult:
            source = baseline_endpoint_results.get(endpoint, {})  # type: ignore[union-attr]
            if not isinstance(source, dict):
                raise ValueError(f"Bound endpoint result for {endpoint} must be a dictionary")

            def optional_float(key: str) -> Optional[float]:
                value = source.get(key)
                if value is None or value == "":
                    return None
                return float(value)

            return DirectResult(
                endpoint=endpoint,
                value=optional_float("value"),
                obj_bound=optional_float("obj_bound"),
                status=str(source.get("status", "UNKNOWN")),
                runtime=0.0,
                mip_gap=optional_float("mip_gap"),
                active_vote_count=float(len(subsets)),
                max_orthog_abs=optional_float("max_orthog_abs"),
                gurobi_seed=(
                    None
                    if source.get("gurobi_seed") in (None, "")
                    else int(float(source["gurobi_seed"]))
                ),
                screen_bound=optional_float("screen_bound"),
                screen_value=optional_float("screen_value"),
                screen_runtime=0.0,
                screened_out=bool(source.get("screened_out", False)),
            )

        worker_log(
            "q=+inf makes all MFCP-Full/CMC-Bonf score constraints inactive; "
            "reusing this seed's Bound endpoint optimization."
        )
        lower = reused_endpoint_result("lower")
    else:
        with redirected_stdout_to_devnull(quiet):
            lower = solve_functional_endpoint_with_seed_race(
                spec,
                common_solve_kwargs,
                endpoint="lower",
                seed_order=seed_order,
                seed_time_limit=payload.get("seed_time_limit"),  # type: ignore[arg-type]
                log_file_prefix=log_file_prefix if isinstance(log_file_prefix, str) else None,
            )
    emit(
        {
            "kind": "lower_completed",
            "endpoint": "lower",
            **result_progress_fields(lower),
        }
    )
    worker_log(
        f"[lower done] status={lower.status} | value={compact_float(lower.value)} | bound={compact_float(lower.obj_bound)} | "
        f"gap={compact_float(lower.mip_gap)} | runtime={lower.runtime:.3f}s | active={compact_float(lower.active_vote_count)}"
    )

    if reuse_bound_optimization:
        upper = reused_endpoint_result("upper")
    else:
        with redirected_stdout_to_devnull(quiet):
            upper = solve_functional_endpoint_with_seed_race(
                spec,
                common_solve_kwargs,
                endpoint="upper",
                seed_order=seed_order,
                seed_time_limit=payload.get("seed_time_limit"),  # type: ignore[arg-type]
                log_file_prefix=log_file_prefix if isinstance(log_file_prefix, str) else None,
            )
    emit(
        {
            "kind": "upper_completed",
            "endpoint": "upper",
            **result_progress_fields(upper),
        }
    )
    worker_log(
        f"[upper done] status={upper.status} | value={compact_float(upper.value)} | bound={compact_float(upper.obj_bound)} | "
        f"gap={compact_float(upper.mip_gap)} | runtime={upper.runtime:.3f}s | active={compact_float(upper.active_vote_count)}"
    )
    interval_endpoint_mode = str(common_solve_kwargs.get("interval_endpoint_mode", "objbound"))
    selected_lower_bound = interval_endpoint_value(lower, interval_endpoint_mode)
    selected_upper_bound = interval_endpoint_value(upper, interval_endpoint_mode)
    emit(
        {
            "kind": "completed",
            "lower_value": lower.value,
            "upper_value": upper.value,
            "lower_bound": selected_lower_bound,
            "upper_bound": selected_upper_bound,
            "interval_endpoint": interval_endpoint_mode,
        }
    )
    worker_log(
        f"[subset batch] incumbent interval=[{compact_float(lower.value)}, {compact_float(upper.value)}], "
        f"outer interval=[{compact_float(lower.obj_bound)}, {compact_float(upper.obj_bound)}], "
        f"selected {interval_endpoint_mode} interval=[{compact_float(selected_lower_bound)}, {compact_float(selected_upper_bound)}]"
    )
    return {
        "sample_seed": sample_seed,
        "n_sub": len(subsets),
        "q_min": float(np.min(finite_q_values)) if finite_q_values.size else math.inf,
        "q_median": float(np.median(finite_q_values)) if finite_q_values.size else math.inf,
        "q_max": float(np.max(finite_q_values)) if finite_q_values.size else math.inf,
        "q_infinite_count": int(np.count_nonzero(~np.isfinite(q_values))),
        "empirical_slack": empirical_slack,
        "empirical_slack_mean": empirical_slack_mean,
        "empirical_slack_multiplier": empirical_slack_multiplier,
        "empirical_slack_test_subset_count": empirical_slack_test_subset_count,
        "required_count": required_count,
        "vote_threshold": vote_threshold,
        "rand_threshold_u": rand_threshold_u,
        "rand_threshold_seed": rand_threshold_seed,
        "true_active_count": true_active_count,
        "true_vote_fraction": true_vote_fraction,
        "majority_region_true_covered": majority_region_true_covered,
        "coverage_diag": coverage_diag,
        "bound_optimization_reused": reuse_bound_optimization,
        "lower": lower,
        "upper": upper,
    }
