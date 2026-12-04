#!/usr/bin/env python3
"""Group mean difference functional projection over the majority-vote region."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence, Tuple

import numpy as np

import functional_projection_common as common


_GROUP_COEFF: Optional[np.ndarray] = None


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


def _build_group_coeff(args: argparse.Namespace, shape: Tuple[int, int]) -> np.ndarray:
    n, m = shape
    index_base = int(args.group_index_base)
    group_1 = _validate_indices("group-row-group-1", _parse_index_list(args.group_row_group_1), n, index_base)
    group_2 = _validate_indices("group-row-group-2", _parse_index_list(args.group_row_group_2), n, index_base)
    columns = _validate_indices("group-columns", _parse_index_list(args.group_columns), m, index_base)
    overlap = sorted(set(group_1).intersection(group_2))
    if overlap:
        shown = [idx + index_base for idx in overlap]
        raise ValueError(f"group-row-group-1 and group-row-group-2 must be disjoint; overlap={shown}")

    coeff = np.zeros(shape, dtype=float)
    scale_1 = 1.0 / float(len(group_1) * len(columns))
    scale_2 = 1.0 / float(len(group_2) * len(columns))
    for i in group_1:
        for j in columns:
            coeff[i, j] += scale_1
    for i in group_2:
        for j in columns:
            coeff[i, j] -= scale_2
    return coeff


def _current_coeff() -> np.ndarray:
    if _GROUP_COEFF is None:
        raise RuntimeError("group mean difference coefficients were not initialized")
    return _GROUP_COEFF


def add_group_mean_difference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--group-row-group-1", required=True, help="Row indices for group 1, e.g. 1,3,5,7.")
    parser.add_argument("--group-row-group-2", required=True, help="Row indices for group 2, e.g. 2,4,6,8.")
    parser.add_argument("--group-columns", required=True, help="Column indices used in both row groups, e.g. 2,4,5.")
    parser.add_argument("--group-index-base", type=int, choices=(0, 1), default=1, help="Index base for group rows/columns. Default: 1.")


def initialize_group_mean_difference(
    args: argparse.Namespace,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
    Xhat_cal: np.ndarray,
) -> None:
    del Y, M_obs, Xhat_cal
    global _GROUP_COEFF

    _GROUP_COEFF = _build_group_coeff(args, X.shape)


def group_mean_difference_entry_mask(
    args: argparse.Namespace,
    X: np.ndarray,
    Y: np.ndarray,
    M_obs: np.ndarray,
) -> np.ndarray:
    del Y, M_obs
    return _build_group_coeff(args, X.shape) != 0.0


def group_mean_difference_functional(Z: np.ndarray) -> float:
    coeff = _current_coeff()
    if coeff.shape != Z.shape:
        raise ValueError("group mean difference coefficients do not match Z shape")
    return float(np.sum(coeff * Z))


def group_mean_difference_gradient_matrix(Z0: np.ndarray, Y: np.ndarray, target_index: int = 0) -> np.ndarray:
    del Y, target_index
    coeff = _current_coeff()
    if coeff.shape != Z0.shape:
        raise ValueError("group mean difference coefficients do not match Z0 shape")
    return coeff.copy()


def group_mean_difference_hessian_for_cells(
    Z0: np.ndarray,
    Y: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    target_index: int = 0,
) -> np.ndarray:
    del Z0, Y, target_index
    r = len(cells)
    return np.zeros((r, r), dtype=float)


def solve_group_mean_difference_endpoint(**kwargs):
    return common.solve_linear_entry_functional_endpoint(
        linear_coefficients=_current_coeff(),
        model_name="group_mean_difference",
        **kwargs,
    )


SPEC = common.FunctionalSpec(
    name="group_mean_difference",
    csv_method="group_mean_difference_majority_projection",
    description="Group mean difference projection over majority-vote completion region.",
    value_func=group_mean_difference_functional,
    gradient_func=group_mean_difference_gradient_matrix,
    hessian_func=group_mean_difference_hessian_for_cells,
    endpoint_solver=solve_group_mean_difference_endpoint,
    exact_bounds=True,
    add_extra_args=add_group_mean_difference_args,
    initialize_func=initialize_group_mean_difference,
    entry_mask_func=group_mean_difference_entry_mask,
)


if __name__ == "__main__":
    common.run_projection_main(SPEC)
