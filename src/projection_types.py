"""Shared dataclasses and public method identifiers for functional projection."""


from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import gurobipy as gp
import numpy as np


# These are the only accepted method identifiers in configuration files and on
# the command line.  They are also the names written to result files.
SCORE_CHOICES = [
    "Bound",
    "ALS",
    "CMC-Bonf",
    "MFCP-Maj-max",
    "MFCP-Maj-l2",
    "MFCP-Maj-grad",
    "MFCP-Maj-grad-l2",
    "MFCP-Full-max",
    "MFCP-Full-l2",
    "MFCP-Full-grad",
    "MFCP-Full-grad-l2",
]

FULL_SCORE_MAP = {
    "MFCP-Full-max": "max",
    "MFCP-Full-l2": "l2",
    "MFCP-Full-grad": "grad",
    "MFCP-Full-grad-l2": "grad-l2",
}

MAJORITY_SCORE_MAP = {
    "MFCP-Maj-max": "max",
    "MFCP-Maj-l2": "l2",
    "MFCP-Maj-grad": "grad",
    "MFCP-Maj-grad-l2": "grad-l2",
}

BONFERRONI_SCORE_MAP = {"CMC-Bonf": "max"}


def is_randomized_majority_score(score: str) -> bool:
    return str(score).strip() in MAJORITY_SCORE_MAP


def is_full_score_name(score: str) -> bool:
    return str(score).strip() in FULL_SCORE_MAP


def is_bonferroni_score(score: str) -> bool:
    return str(score).strip() in BONFERRONI_SCORE_MAP


def canonical_score_name(score: str) -> str:
    """Map a public method identifier to its mathematical score family."""
    score = str(score).strip()
    if score in FULL_SCORE_MAP:
        return FULL_SCORE_MAP[score]
    if score in MAJORITY_SCORE_MAP:
        return MAJORITY_SCORE_MAP[score]
    if score in BONFERRONI_SCORE_MAP:
        return BONFERRONI_SCORE_MAP[score]
    # Mathematical score families are accepted by low-level scoring helpers,
    # but not exposed as command-line or configuration method identifiers.
    if score in {"Bound", "ALS", "max", "l2", "grad", "grad-l2"}:
        return score
    raise ValueError(f"Unknown score: {score}")


ALS_SCORES = {"ALS"}
ALS_FUNCTIONALS = {
    "group_mean_difference", "group_var_difference"
}


@dataclass
class DirectResult:
    endpoint: str
    value: Optional[float]
    obj_bound: Optional[float]
    status: str
    runtime: float
    mip_gap: Optional[float]
    active_vote_count: Optional[float]
    max_orthog_abs: Optional[float]
    gurobi_seed: Optional[int] = None
    screen_bound: Optional[float] = None
    screen_value: Optional[float] = None
    screen_runtime: Optional[float] = None
    screened_out: bool = False


@dataclass
class DirectSolveState:
    model: gp.Model
    endpoint: str
    X: np.ndarray
    M_obs: np.ndarray
    Z: Dict[Tuple[int, int], gp.Var]
    beta: List[gp.Var]
    e: List[gp.Var]
    u_vars: List[gp.Var]
    target_index: int
    gurobi_seed: Optional[int]
    fixed_active_indices: Optional[Sequence[int]] = None


@dataclass
class FunctionalSolveState:
    model: gp.Model
    endpoint: str
    u_vars: List[gp.Var]
    gurobi_seed: Optional[int]
    fixed_active_indices: Optional[Sequence[int]] = None


@dataclass
class FunctionalSpec:
    name: str
    csv_method: str
    description: str
    value_func: Callable[[np.ndarray], float]
    gradient_func: Callable[[np.ndarray, np.ndarray, int], np.ndarray]
    endpoint_solver: Callable[..., DirectResult]
    hessian_func: Optional[Callable[[np.ndarray, np.ndarray, Sequence[Tuple[int, int]], int], np.ndarray]] = None
    exact_bounds: bool = True
    add_extra_args: Optional[Callable[[argparse.ArgumentParser], None]] = None
    initialize_func: Optional[Callable[[argparse.Namespace, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None]] = None
    baseline_initialize_with_completion: bool = False
    entry_mask_func: Optional[Callable[[argparse.Namespace, np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None
    vector_region_runner: Optional[Callable[..., None]] = None
