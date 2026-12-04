#!/usr/bin/env python3
"""Joint beta1/singular simulations with method-specific CV-selected ALS ranks.

Each projection subprocess selects its ALS rank using exactly the entries that
the method passes to matrix completion.  Candidate ranks are always
1, ..., min(n, m); users configure the number of fixed entrywise CV folds in
RUN_CONFIG.  This file also acts as the projection worker so the existing
simulation and projection files do not need to be modified.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import queue
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import als_projection
import simulation as standard
import simulation_config
import simulation_joint as joint
import simulation_process
import simulation_reports
from simulation_config import (
    Method,
    add_interval_endpoint_argument,
    base_score_name,
    display_value,
    score_display_name,
    unpack_method,
)


ROOT = Path(__file__).resolve().parent
WORKER_FUNCTIONAL_FLAG = "--complex-worker-functional"
REUSE_BOUND_FLAG = "--reuse-bound-result"


# Keep every experiment control explicit, as in simulation_joint.py, so this
# file can be configured directly without consulting another runner.
RUN_CONFIG: Dict[str, object] = {
    "functional": "beta1",
    "python_exe": sys.executable,
    "outdir": None,
    "stop_on_error": True,
    "interval_endpoint": "midpoint",
    "cmc_entry_scope": "functional",
    "N": 100,
    "save_every": 10,  # Write XLSX/PNGs after this many completed seeds.
    "n": 100,
    "m": 5,
    "data_rank": 1,
    # Matrix-entry noise added to the low-rank signal.  Use either
    # ("gaussian", std, None) or ("t", df, constant), where t noise is
    # generated as constant * t_df.
    "noise_model": ("gaussian", 0.1, None),
    "entry_lower_bound": -10.0,
    "entry_upper_bound": 10.0,
    "missing_type": "homogeneous",
    "hetero_model": "logistic",
    "p_obs": [0.8, 0.98],
    "logistic_tau": [2.0, 4.0],
    "logistic_hetero_a": 0.25,
    "MLE_lambda": 1.0,
    "r_mode": "fraction",
    "r": 10,
    "r_fraction": 0.5,
    "n_sub": 20,
    "alpha": 0.1,
    "seed": 12345,
    "calibration_split_ratio": 0.4,
    "seed_time_limit": None,
    "solve_time_limit": 300,
    "absolute_gap_tol": 0.01,
    "relative_mip_gap": None,
    "optimization_by_p_obs": {
        0.8: {"solve_time_limit": 300.0, "absolute_gap_tol": 0.01, "relative_mip_gap": None},
        0.98: {"solve_time_limit": 60.0, "absolute_gap_tol": 1e-5, "relative_mip_gap": None},
    },
    "parallel_workers": 4,
    "gurobi_threads": 8,
    "mip_focus": 3,
    "numeric_focus": 2,
    "obbt": 2,
    # beta1 only: coefficients used to generate Y = X @ beta + response noise.
    "response_beta": [1.0, 2.0, -1.0],
    "group_row_group_1": list(range(0, 25)),
    "group_row_group_2": list(range(25, 50)),
    "group_columns": list(range(0, 10)),
    "group_index_base": 0,
    # Method-specific ALS-rank cross validation.
    "rank_cv_folds": 5,
    "rank_cv_seed": 12345,
    "rank_cv_init_seed": 12345,
    "mc_maxit": 200,
    "mc_tol": 1e-5,
}


# (score, ridge_lambda, score_parameter): ALS rank is estimated separately for every
# method and every generated (X, missing-mask) replicate.
METHODS: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("Bound", None, None),
    ("MFCP-Maj-l2", None, None),
    # ("MFCP-Maj-grad", None, None),
    ("MFCP-Maj-grad-l2", None, 0.5),
    ("CMC-Bonf", None, None),
    ("MFCP-Full-l2", None, None),
    # ("MFCP-Full-grad", None, None),
    ("MFCP-Full-grad-l2", None, 0.5),
]


def complex_method_label(method: Sequence[object]) -> str:
    score = str(method[0])
    score_parameter = method[2] if len(method) > 2 else None
    if score == "Bound":
        return "Bound"
    display_score = score_display_name(score)
    if base_score_name(score) == "grad-l2":
        t = 0.5 if score_parameter is None else float(score_parameter)
        return f"{display_score} (t = {display_value(t)}, ALS rank = CV)"
    return f"{display_score} (ALS rank = CV)"


def internal_method(method: Sequence[object]) -> Method:
    """Add a parser-compatible placeholder rank; the worker replaces it."""
    if len(method) != 3:
        raise ValueError("complex methods must be (score, ridge_lambda, score_parameter)")
    return str(method[0]), method[1], method[2], 1


def _index_key(train_idx: np.ndarray) -> bytes:
    indices = np.asarray(train_idx, dtype=np.int64).reshape((-1, 2))
    return indices.tobytes()


def make_fixed_training_folds(
    train_idx: np.ndarray,
    n_folds: int,
    seed: int,
) -> List[np.ndarray]:
    """Build fixed entry folds without emptying any training row or column."""
    indices = np.asarray(train_idx, dtype=int).reshape((-1, 2))
    n_entries = len(indices)
    if n_folds < 2:
        raise ValueError("rank_cv_folds must be at least 2")
    if n_folds > n_entries:
        raise ValueError(
            f"rank_cv_folds={n_folds} exceeds completion training entries={n_entries}"
        )
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(n_entries)
    labels = np.empty(n_entries, dtype=int)
    labels[permutation] = np.arange(n_entries, dtype=int) % int(n_folds)

    row_degree = np.bincount(indices[:, 0], minlength=int(np.max(indices[:, 0])) + 1)
    col_degree = np.bincount(indices[:, 1], minlength=int(np.max(indices[:, 1])) + 1)
    protected = (row_degree[indices[:, 0]] <= 1) | (col_degree[indices[:, 1]] <= 1)
    labels[protected] = -1

    # If a random fold contains every entry of a row or column, keep one of
    # those entries permanently in training. This avoids cold-start CV errors.
    changed = True
    while changed:
        changed = False
        for fold_index in range(int(n_folds)):
            heldout = np.flatnonzero(labels == fold_index)
            if heldout.size == 0:
                continue
            heldout_rows = np.bincount(
                indices[heldout, 0], minlength=len(row_degree)
            )
            heldout_cols = np.bincount(
                indices[heldout, 1], minlength=len(col_degree)
            )
            bad_rows = set(
                np.flatnonzero((row_degree > 0) & (heldout_rows >= row_degree))
            )
            bad_cols = set(
                np.flatnonzero((col_degree > 0) & (heldout_cols >= col_degree))
            )
            if not bad_rows and not bad_cols:
                continue
            for position in heldout:
                row, column = indices[position]
                if int(row) in bad_rows or int(column) in bad_cols:
                    labels[position] = -1
                    changed = True
                    bad_rows.discard(int(row))
                    bad_cols.discard(int(column))
                    if not bad_rows and not bad_cols:
                        break

    folds = [
        np.flatnonzero(labels == fold_index).astype(np.int64, copy=False)
        for fold_index in range(int(n_folds))
    ]
    if any(fold.size == 0 for fold in folds):
        raise ValueError(
            "rank-CV could not build nonempty row/column-safe folds; "
            "reduce rank_cv_folds or allocate more completion training entries"
        )
    return folds


def kuai_als_solve_weighted_columns(
    matrix: np.ndarray,
    left_factor: np.ndarray,
    observed: np.ndarray,
    *,
    rank: int,
) -> np.ndarray:
    """One KuaiRec-style ALS side update."""
    right_factor = np.zeros((matrix.shape[1], rank), dtype=float)
    for column in range(matrix.shape[1]):
        weighted_left = observed[:, column:column + 1].astype(float, copy=False) * left_factor
        lhs = weighted_left.T @ weighted_left
        rhs = weighted_left.T @ matrix[:, column:column + 1]
        right_factor[column] = (np.linalg.pinv(lhs, rcond=1e-3) @ rhs).ravel()
    return right_factor


def fit_kuai_als_completion(
    X: np.ndarray,
    train_idx: np.ndarray,
    *,
    rank: int,
    maxit: int,
    tol: float,
    entry_lower_bound: float,
    entry_upper_bound: float,
    seed: int,
) -> np.ndarray:
    """KuaiRec rank-CV ALS, adapted from a boolean mask to training indices."""
    n, m = X.shape
    fitted_rank = max(1, min(int(rank), n, m))
    observed = np.zeros((n, m), dtype=bool)
    indices = np.asarray(train_idx, dtype=int).reshape((-1, 2))
    if indices.size:
        observed[indices[:, 0], indices[:, 1]] = True
    matrix = np.zeros((n, m), dtype=float)
    matrix[observed] = X[observed]
    omega = observed.astype(float)

    rng = np.random.default_rng(int(seed))
    left = rng.standard_normal((n, fitted_rank))
    right = rng.standard_normal((m, fitted_rank))
    previous = left @ right.T
    for _ in range(int(maxit)):
        left = kuai_als_solve_weighted_columns(
            matrix.T, right, omega.T, rank=fitted_rank
        )
        right = kuai_als_solve_weighted_columns(
            matrix, left, omega, rank=fitted_rank
        )
        current = left @ right.T
        denominator = np.linalg.norm(current, ord="fro")
        relative_change = (
            np.linalg.norm(current - previous, ord="fro") / denominator
            if denominator > 0.0 else math.inf
        )
        previous = current
        if relative_change <= float(tol):
            break
    return np.clip(left @ right.T, entry_lower_bound, entry_upper_bound)


def evaluate_rank_on_training_folds(
    X: np.ndarray,
    train_idx: np.ndarray,
    folds: Sequence[np.ndarray],
    *,
    rank: int,
    maxit: int,
    tol: float,
    entry_lower_bound: float,
    entry_upper_bound: float,
    init_seed: int,
) -> Tuple[float, List[float]]:
    del init_seed
    indices = np.asarray(train_idx, dtype=int).reshape((-1, 2))
    total_sse = 0.0
    fold_sse_values: List[float] = []
    all_positions = np.arange(len(indices), dtype=int)
    for fold_index, heldout_positions in enumerate(folds, start=1):
        keep = np.ones(len(indices), dtype=bool)
        keep[np.asarray(heldout_positions, dtype=int)] = False
        fold_train_idx = indices[all_positions[keep]]
        heldout_idx = indices[np.asarray(heldout_positions, dtype=int)]
        completion, _ = als_projection.fit_als_matrix_completion_pair(
            X,
            fold_train_idx,
            rank_max=int(rank),
            maxit=int(maxit),
            tol=float(tol),
            entry_lower_bound=float(entry_lower_bound),
            entry_upper_bound=float(entry_upper_bound),
        )
        residual = completion[heldout_idx[:, 0], heldout_idx[:, 1]] - X[
            heldout_idx[:, 0], heldout_idx[:, 1]
        ]
        fold_sse = float(residual @ residual)
        fold_sse_values.append(fold_sse)
        total_sse += fold_sse
    return total_sse, fold_sse_values


def estimate_rank_from_completion_training_entries(
    X: np.ndarray,
    train_idx: np.ndarray,
    *,
    folds: int,
    seed: int,
    init_seed: int,
    maxit: int,
    tol: float,
    entry_lower_bound: float,
    entry_upper_bound: float,
) -> Dict[str, object]:
    """Select 1..min(n,m) by fixed-fold held-out MSE."""
    indices = np.asarray(train_idx, dtype=int).reshape((-1, 2))
    fixed_folds = make_fixed_training_folds(indices, int(folds), int(seed))
    n_candidates = min(X.shape)
    rows: List[Dict[str, object]] = []
    started = time.perf_counter()
    for rank in range(1, n_candidates + 1):
        rank_started = time.perf_counter()
        total_sse, fold_sse = evaluate_rank_on_training_folds(
            X,
            indices,
            fixed_folds,
            rank=rank,
            maxit=maxit,
            tol=tol,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
            init_seed=init_seed,
        )
        n_heldout = int(sum(len(fold) for fold in fixed_folds))
        cv_mse = total_sse / n_heldout
        rows.append({
            "rank": rank,
            "cv_sse": total_sse,
            "cv_mse": cv_mse,
            "cv_rmse": math.sqrt(cv_mse),
            "seconds": time.perf_counter() - rank_started,
            "fold_sse": fold_sse,
        })
        print(
            f"rank-CV rank={rank}/{n_candidates} cv_mse={cv_mse:.10g}",
            flush=True,
        )
    best = min(rows, key=lambda row: float(row["cv_mse"]))
    return {
        "estimated_als_rank": int(best["rank"]),
        "rank_cv_best_mse": float(best["cv_mse"]),
        "rank_cv_best_rmse": float(best["cv_rmse"]),
        "rank_cv_folds": int(folds),
        "rank_cv_training_entries": len(indices),
        "rank_cv_validation_entries": int(sum(len(fold) for fold in fixed_folds)),
        "rank_cv_seconds": time.perf_counter() - started,
        "rank_cv_curve": rows,
    }


def _pop_worker_option(argv: List[str], flag: str) -> str:
    try:
        index = argv.index(flag)
    except ValueError as exc:
        raise ValueError(f"missing worker option {flag}") from exc
    if index + 1 >= len(argv):
        raise ValueError(f"worker option {flag} requires a value")
    value = argv[index + 1]
    del argv[index:index + 2]
    return value


def _pop_optional_worker_option(argv: List[str], flag: str) -> Optional[str]:
    if flag not in argv:
        return None
    return _pop_worker_option(argv, flag)


def _remove_option_if_present(argv: List[str], flag: str) -> None:
    while flag in argv:
        index = argv.index(flag)
        del argv[index:index + 2]


def run_projection_worker() -> None:
    """Patch only this worker process, then run the regular projection CLI."""
    argv = list(sys.argv)
    functional = _pop_worker_option(argv, WORKER_FUNCTIONAL_FLAG)
    rank_cv_folds = int(_pop_worker_option(argv, "--rank-cv-folds"))
    rank_cv_seed = int(_pop_worker_option(argv, "--rank-cv-seed"))
    rank_cv_init_seed = int(_pop_worker_option(argv, "--rank-cv-init-seed"))
    rank_cv_maxit = int(_pop_worker_option(argv, "--rank-cv-maxit"))
    rank_cv_tol = float(_pop_worker_option(argv, "--rank-cv-tol"))
    rank_cv_output = Path(_pop_worker_option(argv, "--rank-cv-output"))
    reuse_bound_path = _pop_optional_worker_option(argv, REUSE_BOUND_FLAG)
    _remove_option_if_present(argv, "--shared-cache-dir")
    sys.argv = argv

    import projection_cli

    if reuse_bound_path is not None:
        baseline_endpoint_results = json.loads(
            Path(reuse_bound_path).read_text(encoding="utf-8")
        )
        original_batch_solver = projection_cli.solve_subset_batch_worker

        def solve_with_bound_reuse(payload: Dict[str, object]) -> Dict[str, object]:
            task = dict(payload)
            task["baseline_endpoint_results"] = baseline_endpoint_results
            return original_batch_solver(task)

        projection_cli.solve_subset_batch_worker = solve_with_bound_reuse

    original_fit = projection_cli.base.fit_als_matrix_completion_pair
    original_uncertainty = projection_cli.base.estimate_local_uncertainty
    rank_results: Dict[bytes, Dict[str, object]] = {}
    last_result: Optional[Dict[str, object]] = None

    def result_for(
        X: np.ndarray,
        train_idx: np.ndarray,
        *,
        maxit: int,
        tol: float,
        entry_lower_bound: float,
        entry_upper_bound: float,
    ) -> Dict[str, object]:
        nonlocal last_result
        key = _index_key(train_idx)
        result = rank_results.get(key)
        if result is None:
            result = estimate_rank_from_completion_training_entries(
                np.asarray(X, dtype=float),
                np.asarray(train_idx, dtype=int),
                folds=rank_cv_folds,
                seed=rank_cv_seed,
                init_seed=rank_cv_init_seed,
                maxit=rank_cv_maxit if rank_cv_maxit > 0 else int(maxit),
                tol=rank_cv_tol if rank_cv_tol > 0.0 else float(tol),
                entry_lower_bound=float(entry_lower_bound),
                entry_upper_bound=float(entry_upper_bound),
            )
            rank_results[key] = result
            print(
                f"selected ALS rank={result['estimated_als_rank']} from "
                f"{result['rank_cv_training_entries']} completion training entries",
                flush=True,
            )
            rank_cv_output.parent.mkdir(parents=True, exist_ok=True)
            rank_cv_output.write_text(
                json.dumps(result, ensure_ascii=False),
                encoding="utf-8",
            )
        last_result = result
        return result

    def cv_selected_fit(
        X: np.ndarray,
        train_idx: np.ndarray,
        rank_max: Optional[int] = None,
        maxit: int = 200,
        tol: float = 1e-5,
        entry_lower_bound: float = -5.0,
        entry_upper_bound: float = 5.0,
    ):
        del rank_max
        result = result_for(
            X,
            train_idx,
            maxit=maxit,
            tol=tol,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
        )
        return original_fit(
            X,
            train_idx,
            rank_max=int(result["estimated_als_rank"]),
            maxit=maxit,
            tol=tol,
            entry_lower_bound=entry_lower_bound,
            entry_upper_bound=entry_upper_bound,
        )

    def cv_selected_uncertainty(
        X: np.ndarray,
        Xhat_for_svd: np.ndarray,
        Xhat_raw_for_sigma: np.ndarray,
        train_idx: np.ndarray,
        M_obs: np.ndarray,
        *,
        rank_for_svd: int,
        observation_probabilities=None,
    ):
        del rank_for_svd
        key = _index_key(train_idx)
        result = rank_results.get(key) or last_result
        if result is None:
            raise RuntimeError("rank CV did not run before local uncertainty estimation")
        return original_uncertainty(
            X,
            Xhat_for_svd,
            Xhat_raw_for_sigma,
            train_idx,
            M_obs,
            rank_for_svd=int(result["estimated_als_rank"]),
            observation_probabilities=observation_probabilities,
        )

    projection_cli.base.fit_als_matrix_completion_pair = cv_selected_fit
    projection_cli.base.estimate_local_uncertainty = cv_selected_uncertainty

    if functional == "beta1":
        from beta1_projection import SPEC
    elif functional == "singular":
        from singular_projection import SPEC
    else:
        raise ValueError("simulation_complex worker supports only beta1 and singular")
    projection_cli.run_projection_main(SPEC)


def build_complex_command(
    config: Dict[str, object],
    method: Method,
    csv_path: Path,
    rank_cv_output: Path,
    *,
    data_seed: int,
    mask_seed: int,
) -> List[str]:
    command = simulation_process.build_command(
        config,
        method,
        csv_path,
        data_seed=data_seed,
        mask_seed=mask_seed,
    )
    command.extend([
        WORKER_FUNCTIONAL_FLAG, str(config["functional"]),
        "--rank-cv-folds", str(config["rank_cv_folds"]),
        "--rank-cv-seed", str(config["rank_cv_seed"]),
        "--rank-cv-init-seed", str(config["rank_cv_init_seed"]),
        "--rank-cv-maxit", str(config.get("mc_maxit", 200)),
        "--rank-cv-tol", str(config.get("mc_tol", 1e-5)),
        "--rank-cv-output", str(rank_cv_output),
    ])
    return command


def run_complex_projection(
    config: Dict[str, object],
    method: Method,
    *,
    data_seed: int,
    mask_seed: int,
    tmpdir: Path,
    baseline_result: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    label = complex_method_label(method)
    safe_label = "".join(char if char.isalnum() else "_" for char in label)
    csv_path = tmpdir / f"{safe_label}_d{data_seed}_m{mask_seed}.csv"
    rank_cv_path = tmpdir / f"{safe_label}_d{data_seed}_m{mask_seed}_rank_cv.json"
    command = build_complex_command(
        config,
        method,
        csv_path,
        rank_cv_path,
        data_seed=data_seed,
        mask_seed=mask_seed,
    )
    if baseline_result is not None:
        def endpoint_payload(endpoint: str) -> Dict[str, object]:
            seed_key = "lower_seed" if endpoint == "lower" else "upper_seed"
            return {
                "value": standard.to_float(baseline_result.get(f"{endpoint}_value")),
                "obj_bound": standard.to_float(
                    baseline_result.get(f"{endpoint}_obj_bound")
                ),
                "status": str(baseline_result.get(f"{endpoint}_status", "UNKNOWN")),
                "mip_gap": standard.to_float(baseline_result.get(f"{endpoint}_gap")),
                "gurobi_seed": standard.to_float(baseline_result.get(seed_key)),
                "screen_bound": standard.to_float(
                    baseline_result.get(f"{endpoint}_screen_bound")
                ),
                "screen_runtime": standard.to_float(
                    baseline_result.get(f"{endpoint}_screen_runtime")
                ),
            }

        reuse_path = tmpdir / f"bound_reuse_d{data_seed}_m{mask_seed}.json"
        reuse_path.write_text(
            json.dumps(
                {
                    "lower": endpoint_payload("lower"),
                    "upper": endpoint_payload("upper"),
                },
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        command.extend([REUSE_BOUND_FLAG, str(reuse_path)])
    print("=" * 80, flush=True)
    print(
        f"Running score={label} data_seed={data_seed} mask_seed={mask_seed}",
        flush=True,
    )
    print("Command:", " ".join(command), flush=True)
    environment = simulation_process.subprocess_env_with_thread_limits(config)
    completed = simulation_process.run_managed_subprocess(
        command,
        env=environment,
    )
    if completed.returncode != 0 and bool(config.get("stop_on_error", True)):
        raise RuntimeError(
            f"Complex projection failed for {label} with return code {completed.returncode}"
        )
    row = simulation_reports.read_one_row_csv(csv_path) if csv_path.exists() else {}
    if rank_cv_path.exists():
        rank_result = json.loads(rank_cv_path.read_text(encoding="utf-8"))
        mse_by_rank = ",".join(
            f"{int(rank_row['rank'])}:{float(rank_row['cv_mse']):.10g}"
            for rank_row in rank_result["rank_cv_curve"]
        )
        row.update({
            "estimated_als_rank": rank_result["estimated_als_rank"],
            "rank_cv_best_mse": rank_result["rank_cv_best_mse"],
            "rank_cv_best_rmse": rank_result["rank_cv_best_rmse"],
            "rank_cv_folds": rank_result["rank_cv_folds"],
            "rank_cv_training_entries": rank_result["rank_cv_training_entries"],
            "rank_cv_validation_entries": rank_result["rank_cv_validation_entries"],
            "rank_cv_seconds": rank_result["rank_cv_seconds"],
            "rank_cv_mse_by_rank": mse_by_rank,
        })
    else:
        # Bound has no matrix completion, hence no rank to estimate.
        row.update({
            "estimated_als_rank": None,
            "rank_cv_folds": int(config["rank_cv_folds"]),
            "rank_cv_training_entries": None,
            "rank_cv_validation_entries": None,
            "rank_cv_seconds": 0.0,
            "rank_cv_mse_by_rank": "",
        })
    row["return_code"] = completed.returncode
    row["command"] = " ".join(command)
    return row


def run_complex_replicate_batch(
    setting: Dict[str, object],
    methods: Sequence[Method],
    *,
    data_seed: int,
    mask_seed: int,
    tmpdir: Path,
    slot_queue: "queue.Queue[int]",
    threads_per_worker: int,
) -> List[Tuple[str, Dict[str, object]]]:
    simulation_process.raise_if_shutdown_requested()
    slot = slot_queue.get()
    try:
        worker_setting = dict(setting)
        worker_setting["threads"] = int(threads_per_worker)
        results: List[Tuple[str, Dict[str, object]]] = []
        baseline_result: Optional[Dict[str, object]] = None
        for method in methods:
            simulation_process.raise_if_shutdown_requested()
            method_result = run_complex_projection(
                worker_setting,
                method,
                data_seed=data_seed,
                mask_seed=mask_seed,
                tmpdir=tmpdir,
                baseline_result=baseline_result,
            )
            results.append(
                (
                    complex_method_label(method),
                    method_result,
                )
            )
            if str(method[0]).strip().lower() == "Bound":
                baseline_result = method_result
        return results
    finally:
        slot_queue.put(slot)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functional", choices=("beta1", "singular"), default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--rank-cv-folds", type=int, default=None)
    parser.add_argument("--cmc-entry-scope", choices=("full", "functional"), default=None)
    add_interval_endpoint_argument(parser)
    return parser.parse_args(argv)


def normalize_config(config: Dict[str, object]) -> Dict[str, object]:
    original_outdir = config.get("outdir")
    functional = str(config.get("functional", "beta1"))
    if functional not in {"beta1", "singular"}:
        raise ValueError("complex experiments support only beta1 or singular")
    validation_config = dict(config)
    validation_config["functional"] = "group_mean_difference"
    normalized = joint.normalize_config(validation_config)
    normalized["functional"] = functional
    folds = int(normalized.get("rank_cv_folds", 10))
    if folds < 2:
        raise ValueError("rank_cv_folds must be at least 2")
    normalized["rank_cv_folds"] = folds
    normalized["rank_cv_seed"] = int(normalized.get("rank_cv_seed", 12345))
    normalized["rank_cv_init_seed"] = int(normalized.get("rank_cv_init_seed", 12345))
    if original_outdir is None:
        normalized["outdir"] = str(
            ROOT / f"{normalized['functional']}_complex_simulation_results"
        )
    normalized["projection_script"] = str(Path(__file__).resolve())
    return normalized


def install_runtime_adapters() -> None:
    """Make the imported joint reporting machinery use rank-free labels."""
    joint.SIMULATION_EXPERIMENT = "simulation_complex"
    joint.run_simulation_replicate_batch = run_complex_replicate_batch
    joint.method_label = complex_method_label
    joint.method_rank_suffix = lambda methods: "_alsrank_cv"
    simulation_reports.method_label = complex_method_label
    simulation_config.method_label = complex_method_label


def main(argv: Optional[Sequence[str]] = None) -> None:
    simulation_process.install_interrupt_handlers()
    args = parse_args(argv)
    config = copy.deepcopy(RUN_CONFIG)
    for key in ("functional", "N", "rank_cv_folds", "cmc_entry_scope", "interval_endpoint"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config = normalize_config(config)
    install_runtime_adapters()
    methods = [internal_method(method) for method in METHODS]
    joint.run_joint_auto(str(config["functional"]), config, methods)


if __name__ == "__main__":
    if WORKER_FUNCTIONAL_FLAG in sys.argv:
        run_projection_worker()
    else:
        main()
