"""Logging, progress callbacks, solver status, and Gurobi runtime helpers."""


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

from projection_types import DirectResult, DirectSolveState

def grb_status_name(status_code: int) -> str:
    mapping = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
    }
    return mapping.get(status_code, f"STATUS_{status_code}")


def log(message: str = "") -> None:
    print(message, flush=True)


def section(title: str) -> None:
    line = "=" * 72
    log("\n" + line)
    log(title)
    log(line)


def compact_float(x: Optional[float]) -> str:
    if x is None:
        return "None"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return f"{float(x):.6g}"


def callback_finite_value(value: Optional[float]) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or abs(x) >= 1e100:
        return None
    return x


def callback_interval_endpoint_value(
    incumbent: Optional[float],
    obj_bound: Optional[float],
    mode: str,
) -> Optional[float]:
    if mode == "objbound":
        return callback_finite_value(obj_bound)
    if mode == "midpoint":
        value = callback_finite_value(incumbent)
        bound = callback_finite_value(obj_bound)
        if value is None or bound is None:
            return None
        return 0.5 * (value + bound)
    if mode == "incumbent":
        return callback_finite_value(incumbent)
    raise ValueError("interval endpoint must be 'objbound', 'midpoint', or 'incumbent'")


def make_progress_callback(
    label: str,
    interval_sec: float,
    abs_gap_tol: Optional[float] = None,
    emit_progress: bool = True,
):
    state = {"last": 0.0, "terminated_by_abs_gap": False}

    def callback(model: gp.Model, where: int) -> None:
        try:
            if where == GRB.Callback.MIP:
                objbst = model.cbGet(GRB.Callback.MIP_OBJBST)
                objbnd = model.cbGet(GRB.Callback.MIP_OBJBND)
                nodcnt = model.cbGet(GRB.Callback.MIP_NODCNT)
                solcnt = model.cbGet(GRB.Callback.MIP_SOLCNT)
                runtime = model.cbGet(GRB.Callback.RUNTIME)
                rel_gap = None
                abs_gap = None
                if abs(objbst) < 1e100 and abs(objbnd) < 1e100:
                    abs_gap = abs(float(objbst) - float(objbnd))
                    if abs(objbst) > 1e-12:
                        rel_gap = abs_gap / max(1e-12, abs(objbst))
                if abs_gap_tol is not None and abs_gap is not None and abs_gap <= float(abs_gap_tol):
                    state["terminated_by_abs_gap"] = True
                    log(
                        f"[{label}] terminating: absolute bound gap={compact_float(abs_gap)} "
                        f"<= tolerance={compact_float(abs_gap_tol)}"
                    )
                    model.terminate()
                    return
                if not emit_progress:
                    return
                now = time.time()
                if now - state["last"] < interval_sec:
                    return
                rel_txt = "NA" if rel_gap is None else f"{100.0 * rel_gap:.2f}%"
                abs_txt = "NA" if abs_gap is None else compact_float(abs_gap)
                log(
                    f"[{label}] {runtime:8.1f}s | nodes={nodcnt:9.0f} | sols={solcnt:4.0f} | "
                    f"inc={compact_float(objbst)} | bound={compact_float(objbnd)} | "
                    f"abs_gap={abs_txt} | rel_gap={rel_txt}"
                )
                state["last"] = now
        except gp.GurobiError:
            pass

    return callback


def extract_direct_result_from_state(
    state: DirectSolveState,
    *,
    screen_bound: Optional[float] = None,
    screen_value: Optional[float] = None,
    screen_runtime: Optional[float] = None,
    screened_out: bool = False,
    runtime_override: Optional[float] = None,
) -> DirectResult:
    model = state.model
    X = state.X
    M_obs = state.M_obs
    Z = state.Z
    e = state.e
    n, m = X.shape

    status = grb_status_name(model.Status)
    value = None
    obj_bound = None
    mip_gap = None
    active_count = None
    max_orthog_abs = None

    try:
        obj_bound = float(model.ObjBound)
    except gp.GurobiError:
        obj_bound = None
    try:
        mip_gap = float(model.MIPGap)
    except gp.GurobiError:
        mip_gap = None

    if model.SolCount > 0:
        value = float(state.beta[state.target_index].X)
        if state.u_vars:
            active_count = float(sum(u.X for u in state.u_vars))
        elif state.fixed_active_indices is not None:
            active_count = float(len(state.fixed_active_indices))
        else:
            active_count = None
        vals = []
        for j in range(m):
            s_val = 0.0
            for i in range(n):
                zij = float(X[i, j]) if M_obs[i, j] else float(Z[i, j].X)
                s_val += zij * float(e[i].X)
            vals.append(abs(s_val))
        max_orthog_abs = float(max(vals)) if vals else 0.0

    return DirectResult(
        endpoint=state.endpoint,
        value=value,
        obj_bound=obj_bound,
        status=status,
        runtime=float(model.Runtime if runtime_override is None else runtime_override),
        mip_gap=mip_gap,
        active_vote_count=active_count,
        max_orthog_abs=max_orthog_abs,
        gurobi_seed=state.gurobi_seed,
        screen_bound=screen_bound,
        screen_value=screen_value,
        screen_runtime=screen_runtime,
        screened_out=screened_out,
    )


def is_better_bound(endpoint: str, new_bound: Optional[float], old_bound: Optional[float], tol: float = 1e-9) -> bool:
    """Endpoint-aware comparison of solver-certified bounds.

    lower endpoint: larger bound is better.
    upper endpoint: smaller bound is better.
    """
    if new_bound is None or not math.isfinite(float(new_bound)):
        return False
    if old_bound is None or not math.isfinite(float(old_bound)):
        return True
    if endpoint == "lower":
        return float(new_bound) > float(old_bound) + float(tol)
    if endpoint == "upper":
        return float(new_bound) < float(old_bound) - float(tol)
    raise ValueError("endpoint must be 'lower' or 'upper'")


def bound_direction_text(endpoint: str) -> str:
    return "larger is better" if endpoint == "lower" else "smaller is better"


def absolute_bound_gap(value: Optional[float], bound: Optional[float]) -> Optional[float]:
    """Return absolute incumbent-bound gap if both values are finite."""
    if value is None or bound is None:
        return None
    try:
        v = float(value)
        b = float(bound)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(v) and math.isfinite(b)):
        return None
    return abs(v - b)


def absolute_gap_reached(value: Optional[float], bound: Optional[float], tol: Optional[float]) -> bool:
    if tol is None:
        return False
    gap = absolute_bound_gap(value, bound)
    return gap is not None and gap <= float(tol)


def finite_optional(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and abs(x) < 1e100 else None


def endpoint_midpoint(result: DirectResult) -> Optional[float]:
    value = finite_optional(result.value)
    bound = finite_optional(result.obj_bound)
    if value is None or bound is None:
        return None
    return 0.5 * (value + bound)


def interval_endpoint_value(result: DirectResult, mode: str) -> Optional[float]:
    if mode == "objbound":
        return finite_optional(result.obj_bound)
    if mode == "midpoint":
        return endpoint_midpoint(result)
    if mode == "incumbent":
        return finite_optional(result.value)
    raise ValueError("interval endpoint must be 'objbound', 'midpoint', or 'incumbent'")


def interval_endpoint_label(mode: str) -> str:
    if mode == "objbound":
        return "solver-certified ObjBound"
    if mode == "midpoint":
        return "incumbent/ObjBound midpoint"
    if mode == "incumbent":
        return "final incumbent value"
    raise ValueError("interval endpoint must be 'objbound', 'midpoint', or 'incumbent'")


def parse_seed_list(seed_list_text: Optional[str]) -> List[int]:
    if seed_list_text is None or str(seed_list_text).strip() == "":
        raise ValueError("--gurobi-seed-list must contain at least one integer seed")
    seeds: List[int] = []
    for part in str(seed_list_text).replace(";", ",").split(","):
        part = part.strip()
        if part:
            seeds.append(int(part))
    if not seeds:
        raise ValueError("--gurobi-seed-list must contain at least one integer seed")
    return seeds


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y", "on"):
        return True
    if text in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError("expected a boolean value: true/false")


def apply_gurobi_locked_parameters(
    model: gp.Model,
    *,
    gurobi_output: bool,
    time_limit: float,
    threads: int,
    gurobi_seed: Optional[int],
    feasibility_tol: float,
    optimality_tol: float,
    absolute_gap_tol: Optional[float],
    relative_mip_gap: Optional[float],
    log_file: Optional[str],
) -> None:
    model.Params.OutputFlag = 1 if gurobi_output else 0
    model.Params.NonConvex = 2
    model.Params.TimeLimit = float(time_limit)
    if int(threads) >= 0:
        model.Params.Threads = int(threads)
    if gurobi_seed is not None:
        model.Params.Seed = int(gurobi_seed)
    model.Params.FeasibilityTol = float(feasibility_tol)
    model.Params.OptimalityTol = float(optimality_tol)
    if absolute_gap_tol is not None:
        model.Params.MIPGapAbs = float(absolute_gap_tol)
        if relative_mip_gap is None:
            model.Params.MIPGap = 0.0
    if relative_mip_gap is not None:
        model.Params.MIPGap = float(relative_mip_gap)
    if log_file:
        model.Params.LogFile = log_file


def apply_gurobi_solve_parameters(
    model: gp.Model,
    *,
    gurobi_output: bool,
    time_limit: float,
    threads: int,
    mip_focus: int,
    numeric_focus: int,
    obbt: int,
    cuts: int,
    presolve: int,
    var_branch: int,
    gurobi_seed: Optional[int],
    feasibility_tol: float,
    optimality_tol: float,
    absolute_gap_tol: Optional[float],
    relative_mip_gap: Optional[float],
    log_file: Optional[str],
) -> None:
    apply_gurobi_locked_parameters(
        model,
        gurobi_output=gurobi_output,
        time_limit=time_limit,
        threads=threads,
        gurobi_seed=gurobi_seed,
        feasibility_tol=feasibility_tol,
        optimality_tol=optimality_tol,
        absolute_gap_tol=absolute_gap_tol,
        relative_mip_gap=relative_mip_gap,
        log_file=log_file,
    )
    model.Params.MIPFocus = int(mip_focus)
    model.Params.NumericFocus = int(numeric_focus)
    if int(obbt) >= -1:
        model.Params.OBBT = int(obbt)
    if int(cuts) >= -1:
        model.Params.Cuts = int(cuts)
    if int(presolve) >= -1:
        model.Params.Presolve = int(presolve)
    if int(var_branch) >= -1:
        model.Params.VarBranch = int(var_branch)
