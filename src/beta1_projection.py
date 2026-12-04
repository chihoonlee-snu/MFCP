#!/usr/bin/env python3
"""OLS coefficient functional projection over the majority-vote region."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB

import functional_projection_common as common


_Y_FIXED: Optional[np.ndarray] = None
_TARGET_INDEX: Optional[int] = None


def _current_y() -> np.ndarray:
    if _Y_FIXED is None:
        raise RuntimeError("beta1 response was not initialized")
    return _Y_FIXED


def _current_target_index() -> int:
    if _TARGET_INDEX is None:
        raise RuntimeError("beta1 target index was not initialized")
    return _TARGET_INDEX


def initialize_beta1(
    args,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    Xhat_cal: np.ndarray,
) -> None:
    del M_obs, Xhat_cal
    target_index = int(args.target_index)
    if target_index < 0 or target_index >= X.shape[1]:
        raise ValueError(f"target-index must be in {{0,...,{X.shape[1] - 1}}}")
    global _Y_FIXED, _TARGET_INDEX
    _Y_FIXED = np.asarray(Y, dtype=float).copy()
    _TARGET_INDEX = target_index


def beta1_functional(Z: np.ndarray) -> float:
    Y = _current_y()
    target_index = _current_target_index()
    if Z.ndim != 2 or Z.shape[0] != Y.size:
        raise ValueError("Z must have one row per response value")
    return float(common.ols_beta(np.asarray(Z, dtype=float), Y)[target_index])


def beta1_gradient_matrix(
    Z0: np.ndarray,
    Y: np.ndarray,
    target_index: int = 0,
) -> np.ndarray:
    """Gradient of ``OLS(Z, Y)[target_index]`` with respect to entries of Z."""
    Z0 = np.asarray(Z0, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n, m = Z0.shape
    if Y.shape != (n,):
        raise ValueError("Y must be a vector with one value per row of Z0")
    if target_index < 0 or target_index >= m:
        raise ValueError(f"target_index must be in {{0,...,{m - 1}}}")

    gram = Z0.T @ Z0
    rhs = Z0.T @ Y
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(gram) @ rhs
    target = np.zeros(m)
    target[int(target_index)] = 1.0
    try:
        h = np.linalg.solve(gram, target)
    except np.linalg.LinAlgError:
        h = np.linalg.pinv(gram) @ target

    residual = Y - Z0 @ beta
    z_h = Z0 @ h
    return residual[:, None] * h[None, :] - z_h[:, None] * beta[None, :]


def _z_expression(
    X: np.ndarray,
    M_obs: np.ndarray,
    variables: Dict[Tuple[int, int], gp.Var],
    i: int,
    j: int,
):
    return float(X[i, j]) if M_obs[i, j] else variables[i, j]


def _certified_beta_region(
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Return coefficient bounds implied by fixed fully observed rows."""
    n, m = X.shape
    if Y.shape != (n,):
        raise ValueError("Y must have one response per row of X")
    fully_observed_rows = np.all(M_obs, axis=1)
    fixed_design = np.asarray(X[fully_observed_rows, :], dtype=float)
    fixed_response = np.asarray(Y[fully_observed_rows], dtype=float)
    fixed_rank = int(np.linalg.matrix_rank(fixed_design))
    if fixed_design.shape[0] < m or fixed_rank < m:
        raise ValueError(
            "Exact beta1 projection requires the fully observed rows to have "
            f"column rank m={m}; got {fixed_design.shape[0]} fully observed "
            f"rows with rank {fixed_rank}. No arbitrary beta bound is used."
        )

    fixed_gram = fixed_design.T @ fixed_design
    fixed_beta = np.linalg.solve(
        fixed_gram,
        fixed_design.T @ fixed_response,
    )
    fixed_residual = fixed_response - fixed_design @ fixed_beta
    radius_squared = max(
        0.0,
        float(np.dot(Y, Y) - np.dot(fixed_residual, fixed_residual)),
    )
    fixed_gram_inverse = np.linalg.inv(fixed_gram)
    coefficient_radii = np.sqrt(
        np.maximum(0.0, radius_squared * np.diag(fixed_gram_inverse))
    )
    return (
        fixed_beta - coefficient_radii,
        fixed_beta + coefficient_radii,
        fixed_beta,
        fixed_gram,
        radius_squared,
        int(fixed_design.shape[0]),
    )


def solve_beta1_endpoint(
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
    fixed_active_indices: Optional[Sequence[int]] = None,
    return_state: bool = False,
    **_unused: object,
):
    """Project the majority-vote completion region through one OLS coefficient."""
    if endpoint not in ("lower", "upper"):
        raise ValueError("endpoint must be 'lower' or 'upper'")
    if target_index < 0 or target_index >= X.shape[1]:
        raise ValueError("target-index is outside the design matrix columns")
    n, m = X.shape
    (
        coefficient_lower,
        coefficient_upper,
        fixed_beta,
        fixed_gram,
        ellipsoid_radius_squared,
        n_fully_observed_rows,
    ) = _certified_beta_region(X, Y, M_obs)
    model = gp.Model(f"ols_beta_{target_index}_{endpoint}")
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
        active_q = (
            [common.q_for_subset(q, int(k)) for k in fixed_active_indices]
            if isinstance(q, (list, tuple, np.ndarray))
            else q
        )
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
            q=active_q,
            score=score,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
        )
        u_vars = []

    start = np.asarray(center, dtype=float).copy()
    start[M_obs] = X[M_obs]
    for (i, j), variable in Z.items():
        start[i, j] = float(
            np.clip(start[i, j], entry_lower_bound, entry_upper_bound)
        )
        variable.Start = float(start[i, j])

    beta = [
        model.addVar(
            lb=float(coefficient_lower[j]),
            ub=float(coefficient_upper[j]),
            name=f"beta_{j}",
        )
        for j in range(m)
    ]

    beta_ellipsoid = gp.QuadExpr()
    for j in range(m):
        for k in range(m):
            coefficient = float(fixed_gram[j, k])
            if coefficient != 0.0:
                beta_ellipsoid.add(
                    coefficient
                    * (beta[j] - float(fixed_beta[j]))
                    * (beta[k] - float(fixed_beta[k]))
                )
    model.addQConstr(
        beta_ellipsoid <= ellipsoid_radius_squared + 1e-8,
        name="certified_beta_ellipsoid",
    )

    y_norm = max(float(np.linalg.norm(Y, ord=2)), 1e-8)
    residuals = []
    residual_bounds = []
    for i in range(n):
        lower = max(-y_norm, 0.5 * (float(Y[i]) - y_norm) - 1e-8)
        upper = min(y_norm, 0.5 * (float(Y[i]) + y_norm) + 1e-8)
        residuals.append(model.addVar(lb=lower, ub=upper, name=f"residual_{i}"))
        residual_bounds.append((lower, upper))

    beta_start = common.ols_beta(start, Y)
    residual_start = Y - start @ beta_start
    for j, variable in enumerate(beta):
        variable.Start = float(
            np.clip(beta_start[j], coefficient_lower[j], coefficient_upper[j])
        )
    for i, variable in enumerate(residuals):
        variable.Start = float(
            np.clip(residual_start[i], residual_bounds[i][0], residual_bounds[i][1])
        )

    for i in range(n):
        expression = gp.QuadExpr()
        expression.add(residuals[i])
        for j in range(m):
            expression.add(_z_expression(X, M_obs, Z, i, j) * beta[j])
        model.addQConstr(expression == float(Y[i]), name=f"residual_definition_{i}")

    for j in range(m):
        expression = gp.QuadExpr()
        for i in range(n):
            expression.add(_z_expression(X, M_obs, Z, i, j) * residuals[i])
        model.addQConstr(expression == 0.0, name=f"normal_equation_{j}")

    sse = gp.QuadExpr()
    yte = gp.LinExpr()
    for i in range(n):
        sse.add(residuals[i] * residuals[i])
        yte.add(float(Y[i]) * residuals[i])
    model.addQConstr(sse <= float(np.dot(Y, Y)), name="valid_sse_le_y2")
    model.addQConstr(sse == yte, name="valid_yte_eq_sse")

    sense = GRB.MINIMIZE if endpoint == "lower" else GRB.MAXIMIZE
    center_within_bounds = all(
        entry_lower_bound <= float(center[i, j]) <= entry_upper_bound
        for i, j in Z
    )
    if center_within_bounds:
        if endpoint == "lower":
            model.addConstr(
                beta[target_index] <= float(beta_start[target_index]) + 1e-8,
                name="valid_incumbent_cutoff",
            )
        else:
            model.addConstr(
                beta[target_index] >= float(beta_start[target_index]) - 1e-8,
                name="valid_incumbent_cutoff",
            )
    model.setObjective(beta[target_index], sense)
    model.update()

    common.log(
        f"[{endpoint}] objective: {'minimize' if endpoint == 'lower' else 'maximize'} "
        f"OLS beta[{target_index}], time_limit={time_limit}s, seed={gurobi_seed}"
    )
    common.log(
        f"[{endpoint}] certified beta bounds from {n_fully_observed_rows} fully "
        f"observed rows: target=[{coefficient_lower[target_index]:.6g}, "
        f"{coefficient_upper[target_index]:.6g}]"
    )
    callback = (
        common.make_progress_callback(
            endpoint,
            float(progress_interval),
            abs_gap_tol=absolute_gap_tol,
            emit_progress=(progress and not gurobi_output),
        )
        if progress and not gurobi_output
        else None
    )
    if callback is None:
        model.optimize()
    else:
        model.optimize(callback)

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
    name="beta1",
    csv_method="ols_beta_majority_projection",
    description="OLS coefficient projection over the majority-vote completion region.",
    value_func=beta1_functional,
    gradient_func=beta1_gradient_matrix,
    endpoint_solver=solve_beta1_endpoint,
    exact_bounds=True,
    initialize_func=initialize_beta1,
)


if __name__ == "__main__":
    common.run_projection_main(SPEC)
