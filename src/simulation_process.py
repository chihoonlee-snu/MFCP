"""Projection subprocess construction and execution helpers."""


from __future__ import annotations

import atexit
import csv
import concurrent.futures
import itertools
import json
import math
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from simulation_config import (
    FRACTION_R_MODE,
    MIXED_R_MODE,
    Method,
    base_score_name,
    format_float_list,
    format_index_list,
    format_range_list,
    method_label,
    method_uses_compress,
    observation_probability,
    observation_setting_label,
    projection_dimension,
    r_mode,
    r_setting_label,
    subset_size,
    unpack_method,
)
from simulation_reports import read_one_row_csv


THREAD_LIMIT_ENV_VARS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "NUMBA_NUM_THREADS",
]

_ACTIVE_SUBPROCESSES: set[subprocess.Popen] = set()
_ACTIVE_SUBPROCESSES_LOCK = threading.Lock()
_SHUTDOWN_REQUESTED = threading.Event()
_INTERRUPT_HANDLERS_INSTALLED = False


def shutdown_requested() -> bool:
    return _SHUTDOWN_REQUESTED.is_set()


def raise_if_shutdown_requested() -> None:
    if shutdown_requested():
        raise InterruptedError("Simulation shutdown requested")


def _signal_process_group(process: subprocess.Popen, sig: int) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, sig)
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_all_subprocesses(grace_seconds: float = 2.0) -> None:
    """Terminate every active projection process group, then force-kill stragglers."""
    _SHUTDOWN_REQUESTED.set()
    with _ACTIVE_SUBPROCESSES_LOCK:
        processes = list(_ACTIVE_SUBPROCESSES)
    if not processes:
        return

    for process in processes:
        _signal_process_group(process, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while time.monotonic() < deadline:
        if all(process.poll() is not None for process in processes):
            break
        time.sleep(0.05)
    for process in processes:
        if process.poll() is None:
            _signal_process_group(
                process,
                int(getattr(signal, "SIGKILL", signal.SIGTERM)),
            )


def _simulation_signal_handler(signum: int, _frame: object) -> None:
    repeated = shutdown_requested()
    print(
        f"\nReceived signal {signum}; stopping all projection workers...",
        file=sys.stderr,
        flush=True,
    )
    terminate_all_subprocesses(grace_seconds=0.2 if repeated else 2.0)
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + int(signum))


def install_interrupt_handlers() -> None:
    """Install main-process handlers that stop all active child process groups."""
    global _INTERRUPT_HANDLERS_INSTALLED
    if _INTERRUPT_HANDLERS_INSTALLED:
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Interrupt handlers must be installed from the main thread")
    signal.signal(signal.SIGINT, _simulation_signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _simulation_signal_handler)
    atexit.register(terminate_all_subprocesses, 0.5)
    _INTERRUPT_HANDLERS_INSTALLED = True


def run_managed_subprocess(
    command: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    **popen_kwargs: object,
) -> subprocess.CompletedProcess:
    """Run one child in its own process group and register it for global cleanup."""
    raise_if_shutdown_requested()
    child_kwargs = dict(popen_kwargs)
    if os.name == "posix":
        child_kwargs.setdefault("start_new_session", True)
    elif os.name == "nt":
        creation_flags = int(child_kwargs.get("creationflags", 0))
        child_kwargs["creationflags"] = (
            creation_flags | int(subprocess.CREATE_NEW_PROCESS_GROUP)
        )

    process = subprocess.Popen(list(command), env=env, **child_kwargs)
    with _ACTIVE_SUBPROCESSES_LOCK:
        _ACTIVE_SUBPROCESSES.add(process)
    try:
        # Close the small spawn/register race if Ctrl+C arrived in between.
        if shutdown_requested():
            _signal_process_group(process, signal.SIGTERM)
        return_code = process.wait()
    finally:
        with _ACTIVE_SUBPROCESSES_LOCK:
            _ACTIVE_SUBPROCESSES.discard(process)
    if shutdown_requested():
        raise InterruptedError("Projection subprocess stopped by simulation shutdown")
    return subprocess.CompletedProcess(list(command), return_code)


def subprocess_env_with_thread_limits(config: Dict[str, object]) -> Dict[str, str]:
    env = os.environ.copy()
    threads = int(config.get("threads", 0))
    if threads > 0:
        value = str(threads)
        for name in THREAD_LIMIT_ENV_VARS:
            env[name] = value
        env["OMP_DYNAMIC"] = "FALSE"
        env["MKL_DYNAMIC"] = "FALSE"
    return env


def build_command(
    config: Dict[str, object],
    method: Method,
    csv_path: Path,
    *,
    data_seed: int,
    mask_seed: int,
) -> List[str]:
    score, ridge_lambda, score_parameter, als_rank = unpack_method(method)
    cmd = [
        str(config.get("python_exe", sys.executable)),
        str(config["projection_script"]),
        "--score", score,
        "--n", str(config["n"]),
        "--m", str(projection_dimension(config)),
        "--p-obs", str(observation_probability(config)),
        "--missing-type", str(config.get("missing_type", "homogeneous")),
        "--hetero-model", str(config.get("hetero_model", "logistic")),
        "--n-sub", str(config["n_sub"]),
        "--alpha", str(config["alpha"]),
        "--data-seed", str(data_seed),
        "--mask-seed", str(mask_seed),
        "--split-seed", str(config.get("split_seed", 123)),
        "--sample-subset-seed", str(config.get("sample_subset_seed", 321)),
        "--gurobi-seed-list", str(config.get("gurobi_seed_list", "7,123,23,0,1,2,3,4,5,11")),
        "--solve-time-limit", str(config.get("solve_time_limit", 120)),
        "--threads", str(config.get("threads", 0)),
        "--mip-focus", str(config.get("mip_focus", 1)),
        "--obbt", str(config.get("obbt", -1)),
        "--als-rank", str(als_rank),
        "--csv", str(csv_path),
        "--shared-cache-dir", str(csv_path.parent / "shared_cache"),
    ]
    mode = r_mode(config)
    if mode == FRACTION_R_MODE:
        cmd.extend(["--subset-r-fraction", str(config["r_fraction"])])
        cmd.extend(["--subset-r-mode", "fraction"])
    elif mode == MIXED_R_MODE:
        cmd.extend(["--subset-r", str(config["r"])])
        cmd.extend(["--subset-r-fraction", str(config["r_fraction"])])
        cmd.extend(["--subset-r-mode", "mixed"])
    else:
        cmd.extend(["--subset-r", str(subset_size(config))])
        cmd.extend(["--subset-r-mode", "fixed"])
    optional_keys = [
        ("cal_subset_seed", "--cal-subset-seed"),
        ("calibration_split_ratio", "--calibration-split-ratio"),
        ("rand_threshold_seed", "--rand-threshold-seed"),
        ("absolute_gap_tol", "--absolute-gap-tol"),
        ("relative_mip_gap", "--relative-mip-gap"),
        ("numeric_focus", "--numeric-focus"),
        ("cuts", "--cuts"),
        ("presolve", "--presolve"),
        ("var_branch", "--var-branch"),
        ("mc_maxit", "--mc-maxit"),
        ("mc_tol", "--mc-tol"),
        ("entry_lower_bound", "--entry-lower-bound"),
        ("entry_upper_bound", "--entry-upper-bound"),
        ("seed_time_limit", "--seed-time-limit"),
        ("interval_endpoint", "--interval-endpoint"),
        ("cmc_entry_scope", "--cmc-entry-scope"),
        ("weight_source", "--weight-source"),
        ("weight_kappa", "--weight-kappa"),
        ("run_label", "--run-label"),
    ]
    missing_type = str(config.get("missing_type", "homogeneous")).strip().lower()
    hetero_model = str(config.get("hetero_model", "logistic")).strip().lower()
    if missing_type == "heterogeneous":
        if hetero_model == "logistic":
            if config.get("logistic_tau") is not None:
                cmd.extend(["--logistic-tau", str(config["logistic_tau"])])
            if config.get("logistic_hetero_a") is not None:
                cmd.extend(["--logistic-hetero-a", str(config["logistic_hetero_a"])])
            if config.get("MLE_lambda") is not None:
                cmd.extend(["--mle-lambda", str(config["MLE_lambda"])])
        elif hetero_model == "row_hetero":
            cmd.extend(["--row-hetero-groups", format_range_list(config["row_hetero_groups"])])
            cmd.extend(["--row-hetero-probs", format_float_list(config["row_hetero_probs"])])
    if "data_rank" in config and config["data_rank"] is not None:
        cmd.extend(["--data-rank", str(config["data_rank"])])
    elif "rank" in config and config["rank"] is not None:
        cmd.extend(["--rank", str(config["rank"])])
    noise_kind, noise_parameter, noise_constant = config.get(
        "noise_model", ("gaussian", 0.1, None)
    )
    cmd.extend(["--noise-model", str(noise_kind), "--noise-parameter", str(noise_parameter)])
    if noise_constant is not None:
        cmd.extend(["--noise-constant", str(noise_constant)])
    for key, flag in optional_keys:
        if key in config and config[key] is not None:
            cmd.extend([flag, str(config[key])])
    functional = str(config.get("functional", "")).lower()
    if functional == "beta1":
        if config.get("response_beta") is not None:
            cmd.extend(["--response-beta", format_float_list(config["response_beta"])])
    if functional in ("group_mean_difference", "group_var_difference", "group_mean_var"):
        required_group_keys = ("group_row_group_1", "group_row_group_2", "group_columns")
        missing_group_keys = [key for key in required_group_keys if key not in config or config[key] is None]
        if missing_group_keys:
            raise ValueError(f"{functional} requires config keys: {', '.join(missing_group_keys)}")
        cmd.extend(["--group-row-group-1", format_index_list(config["group_row_group_1"])])
        cmd.extend(["--group-row-group-2", format_index_list(config["group_row_group_2"])])
        cmd.extend(["--group-columns", format_index_list(config["group_columns"])])
        if config.get("group_index_base") is not None:
            cmd.extend(["--group-index-base", str(config["group_index_base"])])
    if method_uses_compress(score) and score_parameter is not None:
        cmd.extend(["--compress-c", str(score_parameter)])
    if base_score_name(score) == "grad-l2":
        t = score_parameter if score_parameter is not None else config.get("grad_l2_t", 0.5)
        cmd.extend(["--grad-l2-t", str(t)])
    if not bool(config.get("progress", True)):
        cmd.append("--no-progress")
    return cmd


def run_projection(
    config: Dict[str, object],
    method: Method,
    *,
    data_seed: int,
    mask_seed: int,
    tmpdir: Path,
    run_label: Optional[str] = None,
    baseline_result: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Launch one projection CLI process and return its single result row.

    A Bound interval can be supplied for reuse so downstream methods do not
    repeat the same unconstrained endpoint optimization.
    """
    csv_path = tmpdir / f"{method_label(method)}_d{data_seed}_m{mask_seed}.csv"
    command_config = dict(config)
    if run_label is not None:
        command_config["run_label"] = run_label
    cmd = build_command(
        command_config,
        method,
        csv_path,
        data_seed=data_seed,
        mask_seed=mask_seed,
    )
    if baseline_result is not None:
        def endpoint_payload(endpoint: str) -> Dict[str, object]:
            seed_key = "lower_seed" if endpoint == "lower" else "upper_seed"
            return {
                "value": baseline_result.get(f"{endpoint}_value"),
                "obj_bound": baseline_result.get(f"{endpoint}_obj_bound"),
                "status": baseline_result.get(f"{endpoint}_status", "UNKNOWN"),
                "mip_gap": baseline_result.get(f"{endpoint}_gap"),
                "gurobi_seed": baseline_result.get(seed_key),
                "screen_bound": baseline_result.get(f"{endpoint}_screen_bound"),
                "screen_runtime": baseline_result.get(f"{endpoint}_screen_runtime"),
            }

        reuse_path = tmpdir / f"bound_reuse_d{data_seed}_m{mask_seed}.json"
        reuse_path.write_text(
            json.dumps(
                {
                    "lower": endpoint_payload("lower"),
                    "upper": endpoint_payload("upper"),
                }
            ),
            encoding="utf-8",
        )
        cmd.extend(["--reuse-bound-result", str(reuse_path)])
    print("=" * 80, flush=True)
    if run_label:
        print(run_label, flush=True)
    print(
        f"Running score={method_label(method)} data_seed={data_seed} mask_seed={mask_seed} "
        f"n={config['n']} m={projection_dimension(config)} {observation_setting_label(config)} {r_setting_label(config)} "
        f"n_sub={config['n_sub']} alpha={config['alpha']}",
        flush=True,
    )
    print("Command:", " ".join(cmd), flush=True)
    env = subprocess_env_with_thread_limits(config)
    if int(config.get("threads", 0)) > 0:
        print(
            "Thread env:",
            ", ".join(f"{name}={env[name]}" for name in THREAD_LIMIT_ENV_VARS if name in env),
            flush=True,
        )
    completed = run_managed_subprocess(cmd, env=env)
    if completed.returncode != 0:
        if bool(config.get("stop_on_error", True)):
            raise RuntimeError(f"Projection failed for {method_label(method)} with return code {completed.returncode}")
    row = read_one_row_csv(csv_path) if csv_path.exists() else {}
    row["return_code"] = completed.returncode
    row["command"] = " ".join(cmd)
    return row


def run_simulation_replicate_batch(
    setting: Dict[str, object],
    methods: Sequence[Method],
    *,
    data_seed: int,
    mask_seed: int,
    tmpdir: Path,
    slot_queue: "queue.Queue[int]",
    threads_per_worker: int,
) -> List[Tuple[str, Dict[str, object]]]:
    """Run all methods for one independent (data, mask) replicate in one CPU slot."""
    raise_if_shutdown_requested()
    slot = slot_queue.get()
    try:
        worker_setting = dict(setting)
        worker_setting["threads"] = int(threads_per_worker)
        results: List[Tuple[str, Dict[str, object]]] = []
        baseline_result: Optional[Dict[str, object]] = None
        for method in methods:
            raise_if_shutdown_requested()
            method_result = run_projection(
                worker_setting,
                method,
                data_seed=data_seed,
                mask_seed=mask_seed,
                tmpdir=tmpdir,
                baseline_result=baseline_result,
            )
            results.append(
                (
                    method_label(method),
                    method_result,
                )
            )
            if str(method[0]).strip().lower() == "Bound":
                baseline_result = method_result
        return results
    finally:
        slot_queue.put(slot)


def simulation_parallel_config(config: Dict[str, object]) -> Tuple[int, int]:
    workers = int(config.get("parallel_workers", 1))
    threads = int(config.get("gurobi_threads", 1))
    if workers < 1 or threads < 1:
        raise ValueError("parallel_workers and gurobi_threads must be positive")
    return workers, threads
