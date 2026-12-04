#!/usr/bin/env python3
"""Group variance difference functional projection over the majority-vote region."""

from __future__ import annotations

import argparse
import math
from typing import Dict, Optional, Sequence, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB

import functional_projection_common as common


_GROUP_MASK_1: Optional[np.ndarray] = None
_GROUP_MASK_2: Optional[np.ndarray] = None


def _parse_index_list(value: object) -> Sequence[int]:
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    text = str(value).strip()
    if not text:
        return []
    text = text.strip("[](){}")
    if not text:
        return []
    parts = text.replace(",", " ").split()
    return [int(part) for part in parts]


def _validate_indices(name: str, values: Sequence[int], upper: int, index_base: int) -> Tuple[int, ...]:
    shifted = tuple(int(v) - index_base for v in values)
    if not shifted:
        raise ValueError(f"{name} must contain at least one index")
    if len(set(shifted)) != len(shifted):
        raise ValueError(f"{name} contains duplicate indices: {values!r}")
    bad = [v + index_base for v in shifted if v < 0 or v >= upper]
    if bad:
        raise ValueError(f"{name} indices out of range for size {upper} with index_base={index_base}: {bad}")
    return shifted


def _build_group_masks(args: argparse.Namespace, shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    n, m = shape
    index_base = int(args.group_index_base)
    group_1 = _validate_indices("group-row-group-1", _parse_index_list(args.group_row_group_1), n, index_base)
    group_2 = _validate_indices("group-row-group-2", _parse_index_list(args.group_row_group_2), n, index_base)
    columns = _validate_indices("group-columns", _parse_index_list(args.group_columns), m, index_base)
    overlap = sorted(set(group_1).intersection(group_2))
    if overlap:
        shown = [idx + index_base for idx in overlap]
        raise ValueError(f"group-row-group-1 and group-row-group-2 must be disjoint; overlap={shown}")

    mask_1 = np.zeros(shape, dtype=bool)
    mask_2 = np.zeros(shape, dtype=bool)
    for i in group_1:
        for j in columns:
            mask_1[i, j] = True
    for i in group_2:
        for j in columns:
            mask_2[i, j] = True
    return mask_1, mask_2


def _current_masks() -> Tuple[np.ndarray, np.ndarray]:
    if _GROUP_MASK_1 is None or _GROUP_MASK_2 is None:
        raise RuntimeError("group variance difference masks were not initialized")
    return _GROUP_MASK_1, _GROUP_MASK_2


def add_group_var_difference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--group-row-group-1", required=True, help="Row indices for group 1, e.g. 1,3,5,7.")
    parser.add_argument("--group-row-group-2", required=True, help="Row indices for group 2, e.g. 2,4,6,8.")
    parser.add_argument("--group-columns", required=True, help="Column indices used in both row groups, e.g. 2,4,5.")
    parser.add_argument("--group-index-base", type=int, choices=(0, 1), default=1, help="Index base for group rows/columns. Default: 1.")


def initialize_group_var_difference(
    args: argparse.Namespace,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    Xhat_cal: np.ndarray,
) -> None:
    del Y, M_obs, Xhat_cal
    global _GROUP_MASK_1, _GROUP_MASK_2

    _GROUP_MASK_1, _GROUP_MASK_2 = _build_group_masks(args, X.shape)


def group_var_difference_entry_mask(
    args: argparse.Namespace,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
) -> np.ndarray:
    del Y, M_obs
    mask_1, mask_2 = _build_group_masks(args, X.shape)
    return mask_1 | mask_2


def _variance_on_mask(Z: np.ndarray, mask: np.ndarray) -> float:
    values = Z[mask]
    return float(np.var(values))


def group_var_difference_functional(Z: np.ndarray) -> float:
    mask_1, mask_2 = _current_masks()
    if mask_1.shape != Z.shape or mask_2.shape != Z.shape:
        raise ValueError("group variance difference masks do not match Z shape")
    return _variance_on_mask(Z, mask_1) - _variance_on_mask(Z, mask_2)


def _add_mask_gradient(grad: np.ndarray, Z0: np.ndarray, mask: np.ndarray, sign: float) -> None:
    values = Z0[mask]
    scale = 2.0 / float(values.size)
    grad[mask] += float(sign) * scale * (values - float(np.mean(values)))


def group_var_difference_gradient_matrix(Z0: np.ndarray, Y: np.ndarray, target_index: int = 0) -> np.ndarray:
    del Y, target_index
    mask_1, mask_2 = _current_masks()
    if mask_1.shape != Z0.shape or mask_2.shape != Z0.shape:
        raise ValueError("group variance difference masks do not match Z0 shape")
    grad = np.zeros_like(Z0, dtype=float)
    _add_mask_gradient(grad, Z0, mask_1, +1.0)
    _add_mask_gradient(grad, Z0, mask_2, -1.0)
    return grad


def _add_mask_hessian(H: np.ndarray, cells: Sequence[Tuple[int, int]], mask: np.ndarray, sign: float) -> None:
    active = [idx for idx, (i, j) in enumerate(cells) if mask[int(i), int(j)]]
    if not active:
        return
    k = float(np.count_nonzero(mask))
    off_diag = float(sign) * (-2.0 / (k * k))
    diag_extra = float(sign) * (2.0 / k)
    for a in active:
        for b in active:
            H[a, b] += off_diag
        H[a, a] += diag_extra


def group_var_difference_hessian_for_cells(
    Z0: np.ndarray,
    Y: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    target_index: int = 0,
) -> np.ndarray:
    del Z0, Y, target_index
    cells = [(int(i), int(j)) for i, j in cells]
    r = len(cells)
    H = np.zeros((r, r), dtype=float)
    mask_1, mask_2 = _current_masks()
    _add_mask_hessian(H, cells, mask_1, +1.0)
    _add_mask_hessian(H, cells, mask_2, -1.0)
    return H


def _add_group_mean_constraint(
    *,
    model: gp.Model,
    Z: Dict[Tuple[int, int], gp.Var],
    X: np.ndarray,
    M_obs: np.ndarray,
    mask: np.ndarray,
    mu: gp.Var,
    name: str,
) -> None:
    idx = np.argwhere(mask)
    expr = gp.LinExpr()
    expr.add(-float(len(idx)) * mu)
    for i_raw, j_raw in idx:
        i = int(i_raw)
        j = int(j_raw)
        if M_obs[i, j]:
            expr.addConstant(float(X[i, j]))
        else:
            expr.add(Z[i, j])
    model.addConstr(expr == 0.0, name=name)


def _entry_expr(
    Z: Dict[Tuple[int, int], gp.Var],
    X: np.ndarray,
    M_obs: np.ndarray,
    i: int,
    j: int,
) -> gp.LinExpr:
    expr = gp.LinExpr()
    if M_obs[i, j]:
        expr.addConstant(float(X[i, j]))
    else:
        expr.add(Z[i, j])
    return expr


def _add_group_variance_objective_terms(
    *,
    obj: gp.QuadExpr,
    Z: Dict[Tuple[int, int], gp.Var],
    X: np.ndarray,
    M_obs: np.ndarray,
    mask: np.ndarray,
    mu: gp.Var,
    sign: float,
) -> None:
    idx = np.argwhere(mask)
    scale = float(sign) / float(len(idx))
    for i_raw, j_raw in idx:
        i = int(i_raw)
        j = int(j_raw)
        diff = _entry_expr(Z, X, M_obs, i, j)
        diff.add(-1.0 * mu)
        obj.add(scale * diff * diff)


def solve_group_var_difference_endpoint(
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

    mask_1, mask_2 = _current_masks()
    if mask_1.shape != X.shape or mask_2.shape != X.shape:
        raise ValueError("group variance difference masks do not match X shape")

    n, m = X.shape
    model = gp.Model(f"group_var_difference_{endpoint}")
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

    mu_1 = model.addVar(
        lb=float(entry_lower_bound),
        ub=float(entry_upper_bound),
        vtype=GRB.CONTINUOUS,
        name="group_1_mean",
    )
    mu_2 = model.addVar(
        lb=float(entry_lower_bound),
        ub=float(entry_upper_bound),
        vtype=GRB.CONTINUOUS,
        name="group_2_mean",
    )
    mu_1.Start = float(np.mean(Z_start[mask_1]))
    mu_2.Start = float(np.mean(Z_start[mask_2]))
    _add_group_mean_constraint(model=model, Z=Z, X=X, M_obs=M_obs, mask=mask_1, mu=mu_1, name="define_group_1_mean")
    _add_group_mean_constraint(model=model, Z=Z, X=X, M_obs=M_obs, mask=mask_2, mu=mu_2, name="define_group_2_mean")

    obj = gp.QuadExpr()
    _add_group_variance_objective_terms(obj=obj, Z=Z, X=X, M_obs=M_obs, mask=mask_1, mu=mu_1, sign=+1.0)
    _add_group_variance_objective_terms(obj=obj, Z=Z, X=X, M_obs=M_obs, mask=mask_2, mu=mu_2, sign=-1.0)

    sense = GRB.MINIMIZE if endpoint == "lower" else GRB.MAXIMIZE
    model.setObjective(obj, sense)
    model.update()

    common.log(
        f"[{endpoint}] objective: {'minimize' if endpoint == 'lower' else 'maximize'} "
        f"group_var_difference=var(group_1)-var(group_2), "
        f"group_1_entries={int(np.count_nonzero(mask_1))}, group_2_entries={int(np.count_nonzero(mask_2))}, "
        f"time_limit={time_limit}s, seed={gurobi_seed}"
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
    if callback is not None:
        model.optimize(callback)
    else:
        model.optimize()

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
    name="group_var_difference",
    csv_method="group_var_difference_majority_projection",
    description="Group variance difference projection over majority-vote completion region.",
    value_func=group_var_difference_functional,
    gradient_func=group_var_difference_gradient_matrix,
    hessian_func=group_var_difference_hessian_for_cells,
    endpoint_solver=solve_group_var_difference_endpoint,
    exact_bounds=True,
    add_extra_args=add_group_var_difference_args,
    initialize_func=initialize_group_var_difference,
    entry_mask_func=group_var_difference_entry_mask,
)


if __name__ == "__main__":
    common.run_projection_main(SPEC)
