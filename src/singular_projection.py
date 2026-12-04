#!/usr/bin/env python3
"""Maximum singular value functional projection over the completion region."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

import gurobipy as gp
import numpy as np
from gurobipy import GRB

import functional_projection_common as common
from projection_types import DirectResult


def singular_functional(Z: np.ndarray) -> float:
    s = np.linalg.svd(Z, compute_uv=False)
    return float(s[0]) if s.size else 0.0


def singular_gradient_matrix(Z0: np.ndarray, Y: np.ndarray, target_index: int = 0) -> np.ndarray:
    del Y, target_index
    if Z0.size == 0:
        return np.zeros_like(Z0, dtype=float)
    U, s, Vt = np.linalg.svd(Z0, full_matrices=False)
    if s.size == 0:
        return np.zeros_like(Z0, dtype=float)
    return np.outer(U[:, 0], Vt[0, :])


def spectral_norm_upper_bound(X: np.ndarray, M_obs: np.ndarray, entry_lower_bound: float, entry_upper_bound: float) -> float:
    missing_abs = max(abs(float(entry_lower_bound)), abs(float(entry_upper_bound)))
    sq = 0.0
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            val_abs = abs(float(X[i, j])) if M_obs[i, j] else missing_abs
            sq += val_abs * val_abs
    return max(1.0, math.sqrt(sq))


def solve_singular_endpoint(
    *,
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
    q: float = math.inf,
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
    optimality_tol: float = 1e-6,
    absolute_gap_tol: Optional[float] = None,
    relative_mip_gap: Optional[float] = None,
    interval_endpoint_mode: str = "objbound",
    fixed_active_indices: Optional[Sequence[int]] = None,
    return_state: bool = False,
    **_unused: object,
):
    if endpoint not in ("lower", "upper"):
        raise ValueError("endpoint must be 'lower' or 'upper'")

    n, m = X.shape
    rank_dim = min(n, m)
    sigma_ub = spectral_norm_upper_bound(X, M_obs, entry_lower_bound, entry_upper_bound)

    model = gp.Model(f"max_singular_value_{endpoint}")
    common.apply_gurobi_solve_parameters(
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
        u_vars = common.add_majority_region(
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
        common.add_active_subset_region(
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
            q=q,
            score=score,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
        )
        u_vars = []

    Z_start = np.array(center, dtype=float, copy=True)
    Z_start[M_obs] = X[M_obs]
    for (i, j), var in Z.items():
        Z_start[i, j] = float(np.clip(Z_start[i, j], entry_lower_bound, entry_upper_bound))
        var.Start = float(Z_start[i, j])

    try:
        U0, s0, Vt0 = np.linalg.svd(Z_start, full_matrices=False)
    except np.linalg.LinAlgError:
        U0 = None
        s0 = None
        Vt0 = None

    def z_expr(i: int, j: int):
        return float(X[i, j]) if M_obs[i, j] else Z[i, j]

    if endpoint == "upper":
        # Exact but smaller upper-endpoint formulation:
        #     maximize t
        #     s.t. ||u||=||v||=1, Z v = t u, Z' u = t v.
        # At optimum, t is the largest singular value of the chosen Z.
        u_top = {
            i: model.addVar(lb=-1.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"u_top_{i}")
            for i in range(n)
        }
        v_top = {
            j: model.addVar(lb=-1.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"v_top_{j}")
            for j in range(m)
        }
        sigma_top = model.addVar(lb=0.0, ub=float(sigma_ub), vtype=GRB.CONTINUOUS, name="sigma_top")

        if U0 is not None and s0 is not None and Vt0 is not None and len(s0) > 0:
            sigma_top.Start = float(s0[0])
            for i in range(n):
                u_top[i].Start = float(U0[i, 0]) if U0.shape[1] > 0 else 0.0
            for j in range(m):
                v_top[j].Start = float(Vt0[0, j]) if Vt0.shape[0] > 0 else 0.0

        u_norm = gp.QuadExpr()
        v_norm = gp.QuadExpr()
        for i in range(n):
            u_norm.add(u_top[i] * u_top[i])
        for j in range(m):
            v_norm.add(v_top[j] * v_top[j])
        model.addQConstr(u_norm == 1.0, name="top_u_norm")
        model.addQConstr(v_norm == 1.0, name="top_v_norm")

        for i in range(n):
            lhs = gp.QuadExpr()
            for j in range(m):
                lhs.add(z_expr(i, j) * v_top[j])
            lhs.add(-sigma_top * u_top[i])
            model.addQConstr(lhs == 0.0, name=f"top_left_{i}")

        for j in range(m):
            lhs = gp.QuadExpr()
            for i in range(n):
                lhs.add(z_expr(i, j) * u_top[i])
            lhs.add(-sigma_top * v_top[j])
            model.addQConstr(lhs == 0.0, name=f"top_right_{j}")

        model.setObjective(sigma_top, GRB.MAXIMIZE)
        formulation_desc = "exact one-pair singular-vector QCQP"

    else:
        # The spectral-norm epigraph is exactly
        #   ||Z v||_2 <= t  for every unit vector v.
        # Add the most violated leading-right-singular-vector SOC iteratively.
        # Each finite master is a relaxation, so its ObjBound remains a valid
        # lower bound for the original endpoint problem.
        spectral_epigraph = model.addVar(
            lb=0.0,
            ub=float(sigma_ub),
            vtype=GRB.CONTINUOUS,
            name="spectral_epigraph",
        )
        if s0 is not None and len(s0) > 0:
            spectral_epigraph.Start = float(s0[0])

        def add_spectral_cut(v_vec: np.ndarray, cut_index: int) -> None:
            norm_squared = gp.QuadExpr()
            for i in range(n):
                row_expr = gp.LinExpr()
                for j in range(m):
                    coefficient = float(v_vec[j])
                    if coefficient == 0.0:
                        continue
                    if M_obs[i, j]:
                        row_expr.addConstant(coefficient * float(X[i, j]))
                    else:
                        row_expr.addTerms(coefficient, Z[i, j])
                norm_squared.add(row_expr * row_expr)
            model.addQConstr(
                norm_squared <= spectral_epigraph * spectral_epigraph,
                name=f"spectral_cut_{cut_index}",
            )

        cut_index = 0
        for j in range(m):
            basis_vector = np.zeros(m, dtype=float)
            basis_vector[j] = 1.0
            add_spectral_cut(basis_vector, cut_index)
            cut_index += 1
        if Vt0 is not None and Vt0.shape[0] > 0:
            add_spectral_cut(Vt0[0, :], cut_index)
            cut_index += 1
        model.setObjective(spectral_epigraph, GRB.MINIMIZE)
        formulation_desc = "exact singular-vector cutting-plane epigraph"

    model.update()

    common.log(
        f"[{endpoint}] objective: {'minimize' if endpoint == 'lower' else 'maximize'} "
        f"max_singular_value via {formulation_desc}, rank_dim={rank_dim}, time_limit={time_limit}s, seed={gurobi_seed}"
    )
    if absolute_gap_tol is not None:
        common.log(
            f"[{endpoint}] absolute gap stopping: |incumbent-bound| <= "
            f"{common.compact_float(absolute_gap_tol)}; relative MIPGap="
            f"{'disabled' if relative_mip_gap is None else common.compact_float(relative_mip_gap)}"
        )

    callback = (
        common.make_progress_callback(
            endpoint,
            float(progress_interval),
            abs_gap_tol=absolute_gap_tol,
            emit_progress=(progress and not gurobi_output),
        )
        if (progress and not gurobi_output)
        else None
    )
    if endpoint == "upper":
        if callback is not None:
            model.optimize(callback)
        else:
            model.optimize()
    else:
        solve_start = time.perf_counter()
        cut_tolerance = max(1e-7, 10.0 * float(feasibility_tol))
        best_feasible_value: Optional[float] = (
            float(s0[0]) if s0 is not None and len(s0) > 0 else None
        )
        best_obj_bound: Optional[float] = 0.0
        final_status = "LOADED"
        converged = False
        last_active_count: Optional[float] = (
            float(len(fixed_active_indices))
            if fixed_active_indices is not None
            else None
        )

        while True:
            remaining = float(time_limit) - (time.perf_counter() - solve_start)
            if remaining <= 0.05:
                break
            model.Params.TimeLimit = remaining
            if callback is not None:
                model.optimize(callback)
            else:
                model.optimize()
            final_status = common.grb_status_name(model.Status)
            try:
                current_obj_bound = float(model.ObjBound)
            except (gp.GurobiError, AttributeError):
                current_obj_bound = None
            if (
                current_obj_bound is not None
                and math.isfinite(current_obj_bound)
                and (
                    best_feasible_value is None
                    or current_obj_bound <= best_feasible_value + cut_tolerance
                )
                and (best_obj_bound is None or current_obj_bound > best_obj_bound)
            ):
                best_obj_bound = current_obj_bound
            if model.SolCount <= 0:
                break
            if u_vars:
                last_active_count = float(sum(var.X for var in u_vars))

            Z_candidate = np.array(X, dtype=float, copy=True)
            for (i, j), var in Z.items():
                Z_candidate[i, j] = float(var.X)
            try:
                U_candidate, s_candidate, Vt_candidate = np.linalg.svd(
                    Z_candidate,
                    full_matrices=False,
                )
            except np.linalg.LinAlgError:
                break
            if s_candidate.size == 0:
                candidate_value = 0.0
                violation = -float(spectral_epigraph.X)
            else:
                candidate_value = float(s_candidate[0])
                violation = candidate_value - float(spectral_epigraph.X)
            if best_feasible_value is None or candidate_value < best_feasible_value:
                best_feasible_value = candidate_value
            certified_abs_gap = (
                None
                if best_feasible_value is None or best_obj_bound is None
                else abs(best_feasible_value - best_obj_bound)
            )
            if cut_index <= m + 10 or cut_index % 10 == 0:
                common.log(
                    f"[lower cut {cut_index}] master={float(spectral_epigraph.X):.6g} "
                    f"| sigma_max={candidate_value:.6g} | violation={max(0.0, violation):.6g} "
                    f"| bound={common.compact_float(best_obj_bound)}"
                )
            if (
                absolute_gap_tol is not None
                and certified_abs_gap is not None
                and certified_abs_gap <= float(absolute_gap_tol)
            ):
                common.log(
                    f"[lower] terminating: certified absolute gap="
                    f"{common.compact_float(certified_abs_gap)} <= tolerance="
                    f"{common.compact_float(absolute_gap_tol)} "
                    f"(incumbent={common.compact_float(best_feasible_value)}, "
                    f"ObjBound={common.compact_float(best_obj_bound)})"
                )
                break
            if violation <= cut_tolerance:
                converged = True
                break
            add_spectral_cut(Vt_candidate[0, :], cut_index)
            cut_index += 1
            model.update()

        runtime = time.perf_counter() - solve_start
        if converged and model.Status == GRB.OPTIMAL:
            final_status = "OPTIMAL"
        elif runtime >= float(time_limit) - 1e-6:
            final_status = "TIME_LIMIT"
        relative_gap = None
        if best_feasible_value is not None and best_obj_bound is not None:
            relative_gap = abs(best_feasible_value - best_obj_bound) / max(
                abs(best_feasible_value),
                1e-10,
            )
        result = DirectResult(
            endpoint=endpoint,
            value=best_feasible_value,
            obj_bound=best_obj_bound,
            status=final_status,
            runtime=runtime,
            mip_gap=relative_gap,
            active_vote_count=last_active_count,
            max_orthog_abs=None,
            gurobi_seed=gurobi_seed,
        )
        state = common.FunctionalSolveState(
            model=model,
            endpoint=endpoint,
            u_vars=u_vars,
            gurobi_seed=gurobi_seed,
            fixed_active_indices=fixed_active_indices,
        )
        if return_state:
            return result, state
        return result

    state = common.FunctionalSolveState(
        model=model,
        endpoint=endpoint,
        u_vars=u_vars,
        gurobi_seed=gurobi_seed,
        fixed_active_indices=fixed_active_indices,
    )
    result = common.extract_functional_result_from_state(state)
    if return_state:
        return result, state
    return result


SPEC = common.FunctionalSpec(
    name="max_singular_value",
    csv_method="max_singular_value_majority_projection_v2_cutting_plane",
    description="Maximum singular value projection over majority-vote completion region.",
    value_func=singular_functional,
    gradient_func=singular_gradient_matrix,
    endpoint_solver=solve_singular_endpoint,
    exact_bounds=True,
)


if __name__ == "__main__":
    common.run_projection_main(SPEC)
