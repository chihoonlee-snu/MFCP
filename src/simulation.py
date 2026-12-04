#!/usr/bin/env python3
"""Unified simulation runner for functional projection experiments."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import math
import os
import queue
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from simulation_config import (
    Method,
    add_interval_endpoint_argument,
    as_list,
    compact_value,
    display_value,
    interval_endpoint_mode,
    interval_endpoint_suffix,
    interval_label,
    is_heterogeneous,
    iter_one_varying,
    method_label,
    method_rank_suffix,
    missingness_suffix,
    noise_model_suffix,
    new_setting_name,
    r_axis_name_fragment,
    r_grid_key,
    score_display_name,
)
from projection_types import is_full_score_name, is_randomized_majority_score
from simulation_process import (
    install_interrupt_handlers,
    run_simulation_replicate_batch,
    simulation_parallel_config,
)
from simulation_reports import (
    certified_covered,
    certified_length,
    completed_index_keys,
    current_method_labels,
    deduplicate_rows,
    endpoint_abs_gap,
    endpoint_interval_length,
    existing_replicate_rows_for_target,
    final_tolerance_gap,
    length_values_by_method,
    method_series_from_replicate_rows,
    method_series_from_summary_rows,
    new_setting_fields,
    numeric_values_by_method,
    plot_average_length_lines,
    plot_points_or_boxplot,
    read_xlsx,
    replace_existing_method_rows,
    to_float,
    write_xlsx,
)


ROOT = Path(__file__).resolve().parent

RUN_CONFIG: Dict[str, object] = {
    "functional": "group_mean_difference",
    "python_exe": sys.executable,
    "outdir": None,  # None -> <functional>_simulation_results
    "stop_on_error": True,
    "interval_endpoint": "midpoint",
    "cmc_entry_scope": "functional",  # full or functional
    # Select one estimand per run.  avg_cov averages data-conditional empirical
    # coverages; avg_len averages interval lengths for one fixed generated data set.
    "output_mode": "avg_cov",  # avg_cov or avg_len
    "N_data": 20,  # avg_cov only: independently generated complete data matrices
    "N_mask": 100,  # avg_cov only: missingness masks per fixed data matrix
    "N_len": 200,  # avg_len only: missingness masks for one fixed data matrix
    "n": 1000,
    "m": 1000,
    "data_rank": 5,  # latent rank used when generating X
    # Matrix-entry noise added to the low-rank signal.  Use either
    # ("gaussian", std, None) or ("t", df, constant), where t noise is
    # generated as constant * t_df.
    "noise_model": ("gaussian", 0.1, None),
    "entry_lower_bound": -10.0,  # lower clipping bound used during X generation and projection
    "entry_upper_bound": 10.0,  # upper clipping bound used during X generation and projection
    "missing_type": "homogeneous",  # homogeneous -> p_obs; heterogeneous -> hetero_model-specific settings
    "hetero_model": "logistic",  # logistic -> logistic_tau; row_hetero -> row_hetero_groups + row_hetero_prob_settings
    "p_obs": [0.8, 0.98],  # observation probability; vector selects *_p_obs
    "logistic_tau": [2.5, 4.0],  # logistic heterogeneous: logit(p_ij)=tau+gamma_i+delta_j
    "logistic_hetero_a": 0.25,  # logistic heterogeneous: gamma_i, delta_j iid U[-a,a]
    "MLE_lambda": 1.0,  # logistic heterogeneous MLE ridge penalty on gamma/delta
    # "row_hetero_groups": [(0, 25), (25, 50), (50, 100)],  # row_hetero: Python-style [start, end) row ranges
    # "row_hetero_prob_settings": [
    #     (0.95, 0.90, 0.85),
    #     (0.98, 0.97, 0.96)
    # ],  # row_hetero: one run per probability tuple, length must equal number of groups
    "r_mode": "fraction",  # fixed -> use r; fraction -> use ceil(r_fraction * majority-vote feasible max r)
    "r": 10,  # subset size; vector selects *_r
    "r_fraction": 0.8,  # vector selects *_r_fraction when r_mode == "fraction"
    "n_sub": 20,  # number of sampled subsets; vector selects *_nsub
    "alpha": 0.1,
    # Base seed.  Data and mask seeds are derived separately for each run.
    "seed": 12345,
    "calibration_split_ratio": 0.8,
    "seed_time_limit": None,  # e.g. 60: race each Gurobi seed for 60s, then continue the smallest abs_gap seed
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
    # beta1 only:
    # group_mean_difference/group_var_difference only.
    "group_row_group_1": list(range(0, 25)),
    "group_row_group_2": list(range(25, 50)),
    "group_columns": list(range(0, 10)),
    "group_index_base": 0
}


METHODS: List[Tuple[str, Optional[float], Optional[float], int]] = [
    # (score, ridge_lambda, score_parameter, als_rank)
    ("Bound", None, None, 5),
    ("ALS", None, None, 5),
    ("MFCP-Maj-l2", None, None, 5),
    ("MFCP-Maj-grad", None, None, 5),
    ("MFCP-Maj-grad-l2", None, 0.5, 5),
    ("CMC-Bonf", None, None, 5),
    ("MFCP-Full-l2", None, None, 5),
    ("MFCP-Full-grad", None, None, 5),
    ("MFCP-Full-grad-l2", None, 0.5, 5),
    ("ALS", None, None, 25),
    ("MFCP-Maj-l2", None, None, 25),
    ("MFCP-Maj-grad", None, None, 25),
    ("MFCP-Maj-grad-l2", None, 0.5, 25),
    ("CMC-Bonf", None, None, 25),
    ("MFCP-Full-l2", None, None, 25),
    ("MFCP-Full-grad", None, None, 25),
    ("MFCP-Full-grad-l2", None, 0.5, 25)
]

ALS_METHODS = {"ALS"}
ALS_BASELINE_METHODS = ALS_METHODS
ALS_FUNCTIONALS = {"group_mean_difference", "group_var_difference"}
PUBLICATION_METHOD_LABELS = {
    "MFCP-Maj-l2": "MFCP-Maj-l2",
    "MFCP-Maj-grad-l2": "MFCP-Maj-grad-l2 (t = 0.5)",
}


def methods_for_functional(functional: str) -> List[Tuple[str, Optional[float], Optional[float], int]]:
    methods = list(METHODS)
    if functional not in ALS_FUNCTIONALS:
        methods = [method for method in methods if method[0] not in ALS_METHODS]
    if functional == "beta1":
        methods = [method for method in methods if method[0] not in ALS_BASELINE_METHODS]
    return methods


def publication_method_series(
    method_series: Dict[str, List[Optional[float]]],
) -> Dict[str, List[Optional[float]]]:
    """Keep the two requested randomized scores and use publication labels."""
    selected: Dict[str, List[Optional[float]]] = {}
    for method_key, display_label in PUBLICATION_METHOD_LABELS.items():
        source_prefix = score_display_name(method_key)
        for label, values in method_series.items():
            if label.startswith(source_prefix):
                selected[display_label] = values
                break
    return selected


def total_endpoint_runtime(row: Dict[str, object]) -> Optional[float]:
    lower_runtime = to_float(row.get("lower_runtime"))
    upper_runtime = to_float(row.get("upper_runtime"))
    if lower_runtime is None or upper_runtime is None:
        return None
    return lower_runtime + upper_runtime


PROJECTION_SCRIPTS = {
    "group_mean_difference": ROOT / "group_mean_difference_projection.py",
    "group_var_difference": ROOT / "group_var_difference_projection.py",
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--functional", choices=sorted(PROJECTION_SCRIPTS), default=None)
    parser.add_argument("--cmc-entry-scope", choices=("full", "functional"), default=None)
    add_interval_endpoint_argument(parser)
    parser.add_argument("--output-mode", choices=("avg_cov", "avg_len"), default=None)
    parser.add_argument("--N-data", dest="N_data", type=int, default=None)
    parser.add_argument("--N-mask", dest="N_mask", type=int, default=None)
    parser.add_argument("--N-len", dest="N_len", type=int, default=None)
    return parser.parse_args(argv)


def varying_key(config: Dict[str, object]) -> str:
    mode = str(config.get("r_mode", "fixed")).strip().lower()
    if mode in ("fixed", "integer", "int"):
        r_keys = ("r",)
    elif mode in ("fraction", "frac"):
        r_keys = ("r_fraction",)
    elif mode in ("mixed", "min"):
        r_keys = ("r", "r_fraction")
    else:
        raise ValueError(f"r_mode must be 'fixed', 'fraction', or 'mixed', got {mode!r}")

    missing_type = str(config.get("missing_type", "homogeneous")).strip().lower()
    if missing_type == "heterogeneous":
        axis_keys = (*r_keys, "n_sub")
    else:
        axis_keys = ("p_obs", *r_keys, "n_sub")

    candidates = [key for key in axis_keys if len(as_list(config.get(key))) > 1]
    if len(candidates) > 1:
        allowed = ", ".join(axis_keys)
        raise ValueError(f"Only one of {allowed} can be a vector; got {candidates}.")
    if candidates:
        return candidates[0]
    if missing_type == "heterogeneous":
        hetero_model = str(config.get("hetero_model", "logistic")).strip().lower()
        return "row_hetero_probs" if hetero_model == "row_hetero" else "logistic_tau"
    return "p_obs"


def normalize_config(config: Dict[str, object]) -> Dict[str, object]:
    cfg = copy.deepcopy(config)
    try:
        cfg["seed"] = int(cfg.get("seed", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("seed must be an integer") from exc
    raw_noise_model = cfg.get("noise_model", ("gaussian", 0.1, None))
    if not isinstance(raw_noise_model, (list, tuple)) or len(raw_noise_model) != 3:
        raise ValueError(
            "noise_model must be ('gaussian', std, None) or ('t', df, constant)"
        )
    noise_kind = str(raw_noise_model[0]).strip().lower()
    try:
        noise_parameter = float(raw_noise_model[1])
    except (TypeError, ValueError) as exc:
        raise ValueError("noise_model parameter must be numeric") from exc
    if not math.isfinite(noise_parameter):
        raise ValueError("noise_model parameter must be finite")
    if noise_kind == "gaussian":
        if noise_parameter < 0.0 or raw_noise_model[2] is not None:
            raise ValueError("Gaussian noise_model must be ('gaussian', std >= 0, None)")
        cfg["noise_model"] = ("gaussian", noise_parameter, None)
    elif noise_kind == "t":
        try:
            noise_constant = float(raw_noise_model[2])
        except (TypeError, ValueError) as exc:
            raise ValueError("t noise_model constant must be numeric") from exc
        if noise_parameter <= 0.0 or not math.isfinite(noise_constant) or noise_constant < 0.0:
            raise ValueError("t noise_model must be ('t', df > 0, constant >= 0)")
        cfg["noise_model"] = ("t", noise_parameter, noise_constant)
    else:
        raise ValueError("noise_model kind must be 'gaussian' or 't'")
    raw_optimization_by_p_obs = cfg.get("optimization_by_p_obs")
    if raw_optimization_by_p_obs is not None:
        if not isinstance(raw_optimization_by_p_obs, dict):
            raise ValueError("optimization_by_p_obs must map p_obs values to solver settings")
        normalized_optimization_by_p_obs = {}
        for raw_p_obs, raw_solver_settings in raw_optimization_by_p_obs.items():
            if not isinstance(raw_solver_settings, dict):
                raise ValueError("each optimization_by_p_obs value must be a dictionary")
            p_obs = float(raw_p_obs)
            solve_time_limit = float(raw_solver_settings["solve_time_limit"])
            if solve_time_limit <= 0.0:
                raise ValueError("optimization_by_p_obs solve_time_limit must be positive")
            absolute_gap_tol = raw_solver_settings.get("absolute_gap_tol")
            if absolute_gap_tol is not None:
                absolute_gap_tol = float(absolute_gap_tol)
            relative_mip_gap = raw_solver_settings.get("relative_mip_gap")
            if relative_mip_gap is not None:
                relative_mip_gap = float(relative_mip_gap)
            normalized_optimization_by_p_obs[p_obs] = {
                "solve_time_limit": solve_time_limit,
                "absolute_gap_tol": absolute_gap_tol,
                "relative_mip_gap": relative_mip_gap,
            }
        cfg["optimization_by_p_obs"] = normalized_optimization_by_p_obs
    raw_optimization_by_logistic_tau = cfg.get("optimization_by_logistic_tau")
    if raw_optimization_by_logistic_tau is not None:
        if not isinstance(raw_optimization_by_logistic_tau, dict):
            raise ValueError(
                "optimization_by_logistic_tau must map logistic_tau values to solver settings"
            )
        normalized_optimization_by_logistic_tau = {}
        for raw_tau, raw_solver_settings in raw_optimization_by_logistic_tau.items():
            if not isinstance(raw_solver_settings, dict):
                raise ValueError(
                    "each optimization_by_logistic_tau value must be a dictionary"
                )
            tau = float(raw_tau)
            solve_time_limit = float(raw_solver_settings["solve_time_limit"])
            if solve_time_limit <= 0.0:
                raise ValueError(
                    "optimization_by_logistic_tau solve_time_limit must be positive"
                )
            absolute_gap_tol = raw_solver_settings.get("absolute_gap_tol")
            if absolute_gap_tol is not None:
                absolute_gap_tol = float(absolute_gap_tol)
            relative_mip_gap = raw_solver_settings.get("relative_mip_gap")
            if relative_mip_gap is not None:
                relative_mip_gap = float(relative_mip_gap)
            normalized_optimization_by_logistic_tau[tau] = {
                "solve_time_limit": solve_time_limit,
                "absolute_gap_tol": absolute_gap_tol,
                "relative_mip_gap": relative_mip_gap,
            }
        cfg["optimization_by_logistic_tau"] = normalized_optimization_by_logistic_tau
    output_mode = str(cfg.get("output_mode", "avg_cov")).strip().lower()
    if output_mode not in ("avg_cov", "avg_len"):
        raise ValueError("output_mode must be 'avg_cov' or 'avg_len'")
    cfg["output_mode"] = output_mode
    for key in ("N_data", "N_mask", "N_len"):
        try:
            cfg[key] = int(cfg.get(key, 1))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer") from exc
        if int(cfg[key]) < 1:
            raise ValueError(f"{key} must be >= 1")
    functional = str(cfg["functional"])
    if functional not in PROJECTION_SCRIPTS:
        raise ValueError(f"Unknown functional: {functional!r}")

    missing_type = str(cfg.get("missing_type", "homogeneous")).strip().lower()
    if missing_type not in ("homogeneous", "heterogeneous"):
        raise ValueError(f"missing_type must be 'homogeneous' or 'heterogeneous', got {missing_type!r}")
    cfg["missing_type"] = missing_type
    if missing_type == "heterogeneous":
        hetero_model = str(cfg.get("hetero_model", "logistic")).strip().lower()
        if hetero_model not in ("logistic", "row_hetero"):
            raise ValueError(f"hetero_model must be 'logistic' or 'row_hetero', got {hetero_model!r}.")
        cfg["hetero_model"] = hetero_model
        if hetero_model == "logistic":
            taus = [float(x) for x in as_list(cfg.get("logistic_tau", 0.0))]
            if not taus:
                raise ValueError("logistic_tau must contain at least one value.")
            if any(not math.isfinite(tau) for tau in taus):
                raise ValueError("logistic_tau values must be finite.")
            mle_lambda = float(cfg.get("MLE_lambda", cfg.get("mle_lambda", 0.0)))
            if not math.isfinite(mle_lambda) or mle_lambda < 0.0:
                raise ValueError("MLE_lambda must be a finite nonnegative value.")
            logistic_hetero_a = float(cfg.get("logistic_hetero_a", 0.5))
            if not math.isfinite(logistic_hetero_a) or logistic_hetero_a < 0.0:
                raise ValueError("logistic_hetero_a must be a finite nonnegative value.")
            cfg["logistic_tau_values"] = taus
            cfg["logistic_tau"] = taus[0]
            cfg["logistic_hetero_a"] = logistic_hetero_a
            cfg["MLE_lambda"] = mle_lambda
        else:
            raw_groups = cfg.get("row_hetero_groups")
            raw_settings = cfg.get("row_hetero_prob_settings")
            if raw_groups is None or raw_settings is None:
                raise ValueError(
                    "missing_type='heterogeneous' with hetero_model='row_hetero' requires "
                    "row_hetero_groups and row_hetero_prob_settings."
                )
            groups: List[Tuple[int, int]] = []
            for index, group in enumerate(raw_groups):
                if not isinstance(group, (list, tuple)) or len(group) != 2:
                    raise ValueError(f"row_hetero_groups[{index}] must be a two-element (start, end) pair.")
                start, end = int(group[0]), int(group[1])
                if start < 0 or end <= start or end > int(cfg["n"]):
                    raise ValueError(
                        f"row_hetero_groups[{index}]={group!r} must satisfy 0 <= start < end <= n."
                    )
                groups.append((start, end))
            if not groups:
                raise ValueError("row_hetero_groups must contain at least one row range.")
            prob_settings: List[Tuple[float, ...]] = []
            for index, setting in enumerate(raw_settings):
                if not isinstance(setting, (list, tuple)):
                    raise ValueError(f"row_hetero_prob_settings[{index}] must be a sequence of probabilities.")
                probs = tuple(float(x) for x in setting)
                if len(probs) != len(groups):
                    raise ValueError(
                        f"row_hetero_prob_settings[{index}] has length {len(probs)}, "
                        f"but row_hetero_groups has length {len(groups)}."
                    )
                if any((not 0.0 < p < 1.0) for p in probs):
                    raise ValueError(f"row_hetero_prob_settings[{index}] probabilities must be in (0, 1).")
                prob_settings.append(probs)
            if not prob_settings:
                raise ValueError("row_hetero_prob_settings must contain at least one probability tuple.")
            cfg["row_hetero_groups"] = groups
            cfg["row_hetero_prob_settings"] = prob_settings
            cfg["row_hetero_probs"] = prob_settings[0]
        # Scalar placeholder used by the shared result-grid code.
        cfg["p_obs"] = 0.5

    if "subset_r" in cfg and "r" not in cfg:
        cfg["r"] = cfg.pop("subset_r")

    r_mode = str(cfg.get("r_mode", "fixed")).strip().lower()
    if r_mode in ("fixed", "integer", "int"):
        cfg["r_mode"] = "fixed"
        if "r" not in cfg:
            raise ValueError("r_mode='fixed' requires config key 'r'.")
    elif r_mode in ("fraction", "frac"):
        cfg["r_mode"] = "fraction"
        if "r_fraction" not in cfg:
            raise ValueError("r_mode='fraction' requires config key 'r_fraction'.")
    elif r_mode in ("mixed", "min"):
        cfg["r_mode"] = "mixed"
        missing = [key for key in ("r", "r_fraction") if key not in cfg]
        if missing:
            raise ValueError(f"r_mode='mixed' requires config keys: {', '.join(missing)}.")
    else:
        raise ValueError(f"r_mode must be 'fixed', 'fraction', or 'mixed', got {r_mode!r}")

    cfg["projection_script"] = str(PROJECTION_SCRIPTS[functional])
    cfg["python_exe"] = str(cfg.get("python_exe", sys.executable))
    workers = int(cfg.get("parallel_workers", 1))
    threads = int(cfg.get("gurobi_threads", 1))
    if workers < 1 or threads < 1:
        raise ValueError("parallel_workers and gurobi_threads must be positive")
    cfg["parallel_workers"] = workers
    cfg["gurobi_threads"] = threads
    cfg["parallel_total_cores"] = workers * threads
    if cfg.get("outdir") is None:
        cfg["outdir"] = str(ROOT / f"{functional}_simulation_results")
    return cfg


def with_p_obs_optimization_settings(setting: Dict[str, object]) -> Dict[str, object]:
    if str(setting.get("missing_type", "homogeneous")).strip().lower() == "heterogeneous":
        settings_by_tau = setting.get("optimization_by_logistic_tau")
        if settings_by_tau is None:
            return setting
        if str(setting.get("hetero_model", "logistic")).strip().lower() != "logistic":
            return setting
        tau = float(setting["logistic_tau"])
        matched = next(
            (
                solver_settings
                for configured_tau, solver_settings in settings_by_tau.items()
                if math.isclose(float(configured_tau), tau, rel_tol=0.0, abs_tol=1e-12)
            ),
            None,
        )
        if matched is None:
            raise ValueError(
                f"No optimization_by_logistic_tau setting was provided for logistic_tau={tau}"
            )
        resolved = dict(setting)
        resolved.update(matched)
        return resolved
    settings_by_p_obs = setting.get("optimization_by_p_obs")
    if settings_by_p_obs is None:
        return setting
    p_obs = float(setting["p_obs"])
    matched = next(
        (
            solver_settings
            for configured_p_obs, solver_settings in settings_by_p_obs.items()
            if math.isclose(float(configured_p_obs), p_obs, rel_tol=0.0, abs_tol=1e-12)
        ),
        None,
    )
    if matched is None:
        raise ValueError(f"No optimization_by_p_obs setting was provided for p_obs={p_obs}")
    resolved = dict(setting)
    resolved.update(matched)
    return resolved


def iter_missingness_settings(config: Dict[str, object]):
    """Expand heterogeneous settings; homogeneous settings pass through once."""
    if str(config.get("missing_type", "homogeneous")).strip().lower() != "heterogeneous":
        yield config
        return
    hetero_model = str(config.get("hetero_model", "logistic")).strip().lower()
    if hetero_model == "row_hetero":
        for probs in config["row_hetero_prob_settings"]:
            setting = copy.deepcopy(config)
            setting["row_hetero_probs"] = tuple(float(x) for x in probs)
            # Prevent a nested runner from treating the full setting list as another axis.
            setting["row_hetero_prob_settings"] = [setting["row_hetero_probs"]]
            yield setting
        return
    for tau in config["logistic_tau_values"]:
        setting = copy.deepcopy(config)
        setting["logistic_tau"] = float(tau)
        # Prevent a nested runner from treating the full tau list as another axis.
        setting["logistic_tau_values"] = [float(tau)]
        yield setting


def num_missingness_settings(config: Dict[str, object]) -> int:
    if str(config.get("missing_type", "homogeneous")).strip().lower() != "heterogeneous":
        return 1
    hetero_model = str(config.get("hetero_model", "logistic")).strip().lower()
    if hetero_model == "row_hetero":
        return len(config.get("row_hetero_prob_settings", []))
    return len(config.get("logistic_tau_values", []))


SIMULATION_EXPERIMENT = "simulation"


def coverage_standard_error(n_covered: int, n_attempted: int) -> Optional[float]:
    if n_attempted <= 0:
        return None
    p_hat = float(n_covered) / float(n_attempted)
    return math.sqrt(p_hat * (1.0 - p_hat) / float(n_attempted))


def collect_simulation_rows_for_setting(
    setting: Dict[str, object],
    methods: Sequence[Method],
    *,
    on_replicate_complete: Optional[Callable[..., None]] = None,
    existing_replicate_rows: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[
    List[Dict[str, object]],
    Dict[str, List[float]],
    Dict[str, List[float]],
    Dict[str, List[float]],
    Dict[str, List[int]],
]:
    rows: List[Dict[str, object]] = [dict(row) for row in (existing_replicate_rows or [])]
    method_lengths: Dict[str, List[float]] = {method_label(method): [] for method in methods}
    # In avg_cov mode each value is one data-conditional empirical coverage,
    # not one mask-level 0/1 coverage indicator.
    method_coverage: Dict[str, List[float]] = {method_label(method): [] for method in methods}
    coverage_indicators: Dict[str, Dict[int, List[int]]] = {
        method_label(method): {} for method in methods
    }
    completed_masks_by_data: Dict[int, Set[int]] = {}
    method_subset_votes: Dict[str, List[float]] = {method_label(method): [] for method in methods}
    method_majority_coverage: Dict[str, List[int]] = {method_label(method): [] for method in methods}
    output_mode_for_existing = str(setting["output_mode"])
    for existing_row in rows:
        label = str(existing_row.get("method", ""))
        if label not in method_lengths:
            continue
        existing_length = to_float(existing_row.get("interval_length"))
        if existing_length is None:
            existing_length = to_float(existing_row.get("certified_length"))
        if existing_length is not None:
            method_lengths[label].append(float(existing_length))
        existing_coverage = to_float(existing_row.get("coverage_indicator"))
        if existing_coverage is not None and output_mode_for_existing == "avg_cov":
            try:
                existing_data_index = int(float(existing_row.get("data_index", 0)))
            except (TypeError, ValueError):
                existing_data_index = 0
            coverage_indicators[label].setdefault(existing_data_index, []).append(int(bool(round(existing_coverage))))
        existing_vote = to_float(existing_row.get("subset_cmc_vote_fraction"))
        if existing_vote is not None:
            method_subset_votes[label].append(float(existing_vote))
        existing_majority = to_float(existing_row.get("majority_region_coverage_indicator"))
        if existing_majority is not None:
            method_majority_coverage[label].append(int(bool(round(existing_majority))))
        try:
            existing_data_index = int(float(existing_row.get("data_index", 0)))
            existing_mask_index = int(float(existing_row.get("mask_index", existing_row.get("replicate_index", 0))))
            completed_masks_by_data.setdefault(existing_data_index, set()).add(existing_mask_index)
        except (TypeError, ValueError):
            pass
    completed_replicate_keys = completed_index_keys(rows, methods, ("replicate_index",))
    parallel_workers, threads_per_worker = simulation_parallel_config(setting)
    slot_queue: "queue.Queue[int]" = queue.Queue()
    for slot in range(parallel_workers):
        slot_queue.put(slot)
    print(
        f"simulation parallelism: workers={parallel_workers}, "
        f"threads_per_worker={threads_per_worker}, "
        f"total_threads={parallel_workers * threads_per_worker}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="projection_simulation_") as tmp, \
         concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as executor:
        tmpdir = Path(tmp)
        output_mode = str(setting["output_mode"])
        n_data = int(setting["N_data"]) if output_mode == "avg_cov" else 1
        n_masks = int(setting["N_mask"]) if output_mode == "avg_cov" else int(setting["N_len"])
        for data_idx in range(n_data):
            # Do not submit any work for the next data set until every mask
            # for this data set has completed and its progress files are saved.
            futures: Dict[concurrent.futures.Future, Tuple[int, int, int, int, int]] = {}
            for mask_idx in range(n_masks):
                replicate_index = data_idx * n_masks + mask_idx
                replicate_seed = int(setting["seed"]) + replicate_index
                if (replicate_index,) in completed_replicate_keys:
                    print(f"Skipping completed replicate_index={replicate_index}", flush=True)
                    continue
                # One seed controls every source of randomness for this replicate.
                data_seed = replicate_seed
                mask_seed = replicate_seed
                replicate_setting = dict(setting)
                replicate_setting.update({
                    "split_seed": replicate_seed,
                    "cal_subset_seed": replicate_seed,
                    "sample_subset_seed": replicate_seed,
                    "rand_threshold_seed": replicate_seed,
                    "gurobi_seed_list": str(replicate_seed),
                })
                future = executor.submit(
                    run_simulation_replicate_batch,
                    replicate_setting,
                    methods,
                    data_seed=data_seed,
                    mask_seed=mask_seed,
                    tmpdir=tmpdir,
                    slot_queue=slot_queue,
                    threads_per_worker=threads_per_worker,
                )
                futures[future] = (data_idx, mask_idx, replicate_seed, data_seed, mask_seed)
            for future in concurrent.futures.as_completed(futures):
                completed_data_idx, mask_idx, replicate_seed, completed_data_seed, mask_seed = futures[future]
                for label, row in future.result():
                    if row.get("status") == "skipped":
                        continue
                    length = certified_length(row)
                    incumbent_length = endpoint_interval_length(row, "incumbent")
                    midpoint_length = endpoint_interval_length(row, "midpoint")
                    objbound_length = endpoint_interval_length(row, "objbound")
                    if length is not None:
                        method_lengths[label].append(length)
                    covered = certified_covered(row)
                    coverage_indicator = None if covered is None else int(bool(covered))
                    if coverage_indicator is not None and output_mode == "avg_cov":
                        coverage_indicators[label].setdefault(completed_data_idx, []).append(coverage_indicator)
                    score = row.get("score")
                    subset_vote = (
                        to_float(row.get("subset_true_vote_fraction"))
                        if score_supports_subset_cmc(score)
                        else None
                    )
                    if subset_vote is not None:
                        method_subset_votes[label].append(float(subset_vote))
                    majority_region_covered = (
                        to_float(row.get("majority_region_true_covered"))
                        if score_supports_majority_region(score)
                        else None
                    )
                    majority_region_indicator = None
                    if majority_region_covered is not None:
                        majority_region_indicator = int(bool(round(majority_region_covered)))
                        method_majority_coverage[label].append(majority_region_indicator)
                    rows.append({
                    "row_type": "replicate",
                    "method": label,
                    "interval_endpoint": interval_endpoint_mode(setting),
                    "replicate_index": completed_data_idx * n_masks + mask_idx,
                    "data_index": completed_data_idx,
                    "mask_index": mask_idx,
                    "output_mode": output_mode,
                    "N_data": n_data if output_mode == "avg_cov" else None,
                    "N_mask": n_masks if output_mode == "avg_cov" else None,
                    "N_len": n_masks if output_mode == "avg_len" else None,
                    "seed": replicate_seed,
                    "data_seed": completed_data_seed,
                    "mask_seed": mask_seed,
                    "interval_length": length,
                    "certified_length": length,
                    "incumbent_interval_length": incumbent_length,
                    "midpoint_interval_length": midpoint_length,
                    "objbound_interval_length": objbound_length,
                    "coverage_indicator": coverage_indicator,
                    "subset_cmc_vote_fraction": subset_vote,
                    "majority_region_coverage_indicator": majority_region_indicator,
                    "true_functional": row.get("true_functional"),
                    "plugin_functional": row.get("plugin_functional"),
                    "final_interval_lower": row.get("lower_bound"),
                    "final_interval_upper": row.get("upper_bound"),
                    "final_certified_lower": row.get("lower_bound"),
                    "final_certified_upper": row.get("upper_bound"),
                    "lower_status": row.get("lower_status"),
                    "upper_status": row.get("upper_status"),
                    "lower_abs_gap": endpoint_abs_gap(row, "lower"),
                    "upper_abs_gap": endpoint_abs_gap(row, "upper"),
                    "final_tolerance_gap": final_tolerance_gap(row),
                    "lower_gurobi_seed": row.get("gurobi_seed"),
                    "upper_gurobi_seed": row.get("upper_gurobi_seed"),
                    # Elapsed Gurobi solve time (seconds) for the lower and
                    # upper endpoints.  The corresponding status columns are
                    # intentionally kept unchanged (e.g. TIME_LIMIT).
                    "lower_runtime": row.get("lower_runtime"),
                    "upper_runtime": row.get("upper_runtime"),
                    "lower_screen_runtime": row.get("lower_screen_runtime"),
                    "upper_screen_runtime": row.get("upper_screen_runtime"),
                    "subset_r_effective": row.get("subset_r"),
                    "subset_r_input_mode": row.get("subset_r_input_mode"),
                    "subset_r_fixed_requested": row.get("subset_r_fixed_requested"),
                    "subset_r_fraction": row.get("subset_r_fraction"),
                    "subset_r_fraction_computed": row.get("subset_r_fraction_computed"),
                    "subset_r_fraction_max": row.get("subset_r_fraction_max"),
                    "weighted_conformal": row.get("weighted_conformal"),
                    "subset_q_min": row.get("subset_q_min"),
                    "subset_q_median": row.get("subset_q_median"),
                    "subset_q_max": row.get("subset_q_max"),
                    "subset_q_infinite_count": row.get("subset_q_infinite_count"),
                    "cmc_observed_count": row.get("cmc_observed_count"),
                    "cmc_missing_count": row.get("cmc_missing_count"),
                    **new_setting_fields(setting),
                        "threads": threads_per_worker,
                    })
                completed_masks_by_data.setdefault(completed_data_idx, set()).add(mask_idx)
            if output_mode == "avg_cov":
                for label, per_data in coverage_indicators.items():
                    method_coverage[label] = [
                        float(sum(indicators)) / float(n_masks)
                        for _, indicators in sorted(per_data.items())
                        if len(indicators) == n_masks
                    ]
            # One avg_cov observation is only defined after all N_mask masks
            # for its fixed complete data matrix have completed.  Persisting
            # earlier would redraw the same data-level coverage point before
            # it exists.
            data_block_complete = len(completed_masks_by_data[data_idx]) == n_masks
            if on_replicate_complete is not None and (output_mode != "avg_cov" or data_block_complete):
                on_replicate_complete(
                    rows,
                    method_lengths,
                    method_coverage,
                    method_subset_votes,
                    method_majority_coverage,
                )
    return rows, method_lengths, method_coverage, method_subset_votes, method_majority_coverage


def average_or_none(values: Sequence[float]) -> Optional[float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return (sum(finite) / len(finite)) if finite else None


def sample_standard_deviation(values: Sequence[float]) -> Optional[float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if len(finite) < 2:
        return None
    mean = sum(finite) / len(finite)
    return math.sqrt(sum((value - mean) ** 2 for value in finite) / (len(finite) - 1))


def score_supports_subset_cmc(score: object) -> bool:
    """Whether this public method reports its subset-wise CMC diagnostic."""
    return (
        is_randomized_majority_score(str(score))
        or is_full_score_name(str(score))
    )


def score_supports_majority_region(score: object) -> bool:
    """Whether this public method has a randomized majority-vote region."""
    return is_randomized_majority_score(str(score))


def run_simulation_for_varying_axis(
    functional_label: str,
    config: Dict[str, object],
    methods: Sequence[Method],
    *,
    varying_key: str,
    xlabel: str,
) -> None:
    output_mode = str(config["output_mode"])
    n_reps = int(config["N_data"]) * int(config["N_mask"]) if output_mode == "avg_cov" else int(config["N_len"])
    mode = str(config.get("r_mode", "fixed")).strip().lower()
    if mode in ("mixed", "min"):
        r_keys = ("r", "r_fraction")
    elif mode in ("fraction", "frac"):
        r_keys = ("r_fraction",)
    else:
        r_keys = ("r",)
    if is_heterogeneous(config):
        axis_keys = (*r_keys, "n_sub")
    else:
        axis_keys = ("p_obs", *r_keys, "n_sub")
    scalar_required = [key for key in axis_keys if key != varying_key]
    non_scalar = [key for key in scalar_required if len(as_list(config.get(key))) != 1]
    if non_scalar:
        raise ValueError(
            f"simulation by {varying_key} expects scalar {', '.join(non_scalar)}"
        )

    parallel_workers, threads_per_worker = simulation_parallel_config(config)
    parallel_total_cores = int(config["parallel_total_cores"])
    outdir = Path(str(config["outdir"]))
    outdir.mkdir(parents=True, exist_ok=True)
    pobs_fragment = "" if is_heterogeneous(config) else f"_pobs_{compact_value(config['p_obs'])}"
    base_name = (
        f"{functional_label}_simulation_{varying_key}"
        f"{method_rank_suffix(methods)}"
        f"_mode_{output_mode}"
        f"_n_{compact_value(config['n'])}"
        f"_m_{compact_value(config['m'])}"
        f"{pobs_fragment}"
        f"{r_axis_name_fragment(config, varying_key)}"
        f"_nsub_{compact_value('varying' if varying_key == 'n_sub' else config['n_sub'])}"
        f"_alpha_{compact_value(config['alpha'])}"
        f"_workers_{compact_value(parallel_workers)}"
        f"_totalcores_{compact_value(parallel_total_cores)}"
        f"_threadsperworker_{compact_value(threads_per_worker)}"
        f"{missingness_suffix(config)}"
        f"{interval_endpoint_suffix(config)}"
        f"{noise_model_suffix(config)}"
    )
    xlsx_path = outdir / f"{base_name}.xlsx"
    existing_rows = read_xlsx(xlsx_path)
    merged_rows = deduplicate_rows(existing_rows)
    written_png_paths: List[Path] = []

    def persist_progress(
        setting: Dict[str, object],
        setting_rows: Sequence[Dict[str, object]],
        method_lengths: Dict[str, List[float]],
        method_coverage: Dict[str, List[int]],
        method_subset_votes: Dict[str, List[float]],
        method_majority_coverage: Dict[str, List[int]],
    ) -> None:
        """Write partial XLSX/PNGs immediately after one completed replicate."""
        nonlocal merged_rows
        progress_rows: List[Dict[str, object]] = [
            {"functional": functional_label, "experiment": SIMULATION_EXPERIMENT, **row}
            for row in setting_rows
        ]
        for method in methods:
            label = method_label(method)
            endpoint_lengths = {
                endpoint: [
                    to_float(row.get(f"{endpoint}_interval_length"))
                    for row in setting_rows
                    if str(row.get("method", "")) == label
                    and to_float(row.get(f"{endpoint}_interval_length")) is not None
                ]
                for endpoint in ("incumbent", "midpoint", "objbound")
            }
            coverage_values = method_coverage[label]
            majority_values = method_majority_coverage[label]
            n_attempted, majority_n = len(coverage_values), len(majority_values)
            majority_covered = int(sum(majority_values))
            progress_rows.append({
                "row_type": "summary", "functional": functional_label,
                "experiment": SIMULATION_EXPERIMENT, "method": label,
                "interval_endpoint": interval_endpoint_mode(setting), "output_mode": output_mode,
                "N": n_reps, "N_data": setting["N_data"] if output_mode == "avg_cov" else None,
                "N_mask": setting["N_mask"] if output_mode == "avg_cov" else None,
                "N_len": setting["N_len"] if output_mode == "avg_len" else None,
                "average_interval_length": average_or_none(method_lengths[label]),
                "interval_length_std": sample_standard_deviation(method_lengths[label]),
                "average_certified_length": average_or_none(method_lengths[label]),
                "average_incumbent_interval_length": average_or_none(endpoint_lengths["incumbent"]),
                "average_midpoint_interval_length": average_or_none(endpoint_lengths["midpoint"]),
                "average_objbound_interval_length": average_or_none(endpoint_lengths["objbound"]),
                "n_successful_length": len(method_lengths[label]),
                "coverage_rate": average_or_none(coverage_values) if output_mode == "avg_cov" else None,
                "coverage_mean": average_or_none(coverage_values) if output_mode == "avg_cov" else None,
                "coverage_std": sample_standard_deviation(coverage_values) if output_mode == "avg_cov" else None,
                "n_data_completed": n_attempted if output_mode == "avg_cov" else None,
                "n_covered": None, "n_attempted": None,
                "coverage_standard_error": None,
                "subset_cmc_coverage_mean": average_or_none(method_subset_votes[label]),
                "subset_cmc_coverage_std": sample_standard_deviation(method_subset_votes[label]),
                "subset_cmc_average_vote_fraction": average_or_none(method_subset_votes[label]),
                "subset_cmc_vote_fraction_std": sample_standard_deviation(method_subset_votes[label]),
                "subset_cmc_n_attempted": len(method_subset_votes[label]),
                "majority_region_n_covered": majority_covered,
                "majority_region_n_attempted": majority_n,
                "majority_region_coverage_rate": (majority_covered / majority_n) if majority_n else None,
                "majority_region_coverage_standard_error": coverage_standard_error(majority_covered, majority_n),
                **new_setting_fields(setting),
                "parallel_workers": parallel_workers,
                "parallel_total_cores": parallel_total_cores,
                "threads_per_worker": threads_per_worker,
                "threads": threads_per_worker,
            })
        merged_rows, _ = replace_existing_method_rows(
            merged_rows, progress_rows, experiment=SIMULATION_EXPERIMENT,
            methods=methods, n_reps=n_reps, setting=setting, setting_keys=(varying_key,),
        )
        merged_rows = deduplicate_rows(merged_rows)
        write_xlsx(xlsx_path, merged_rows, sheet_name="simulation")
        setting_base_name = (
            f"{new_setting_name(functional_label, setting, 'simulation', varying_key)}"
            f"{method_rank_suffix(methods)}"
            f"_mode_{output_mode}"
            f"{noise_model_suffix(setting)}"
        )
        setting_label = f"{varying_key}={display_value(setting[varying_key])}"
        if output_mode == "avg_len":
            plot_points_or_boxplot(outdir / f"{setting_base_name}_length_by_method.png", f"{functional_label} {interval_label(setting)} length, {setting_label}", f"{interval_label(setting)} length", length_values_by_method(progress_rows, experiment=SIMULATION_EXPERIMENT), boxplot=(n_reps > 1))
        else:
            plot_points_or_boxplot(outdir / f"{setting_base_name}_coverage_by_method.png", f"{functional_label} final interval coverage, {setting_label}", "coverage rate", numeric_values_by_method(progress_rows, column="coverage_rate", experiment=SIMULATION_EXPERIMENT), boxplot=False, target=1.0 - float(setting["alpha"]), coverage_scale=True)
        if output_mode == "avg_cov":
            last_mask_index = int(setting["N_mask"]) - 1
            n_done = len({row["data_index"] for row in setting_rows if row.get("mask_index") == last_mask_index})
            print(f"Updated {xlsx_path} and coverage PNG after {n_done}/{setting['N_data']} completed data sets", flush=True)
        else:
            n_done = len({row["replicate_index"] for row in setting_rows})
            print(f"Updated {xlsx_path} after {n_done}/{n_reps} completed runs", flush=True)

    for unresolved_setting in iter_one_varying(config, varying_key):
        setting = with_p_obs_optimization_settings(unresolved_setting)
        (
            setting_rows,
            method_lengths,
            method_coverage,
            method_subset_votes,
            method_majority_coverage,
        ) = collect_simulation_rows_for_setting(
            setting,
            methods,
            existing_replicate_rows=existing_replicate_rows_for_target(
                merged_rows,
                experiment=SIMULATION_EXPERIMENT,
                methods=methods,
                setting=setting,
                setting_keys=(varying_key,),
            ),
            on_replicate_complete=lambda rows, lengths, coverage, votes, majority: persist_progress(
                setting, rows, lengths, coverage, votes, majority
            ),
        )
        new_rows: List[Dict[str, object]] = [{
            "functional": functional_label,
            "experiment": SIMULATION_EXPERIMENT,
            **row,
        } for row in setting_rows]
        for method in methods:
            label = method_label(method)
            endpoint_lengths = {
                endpoint: [
                    to_float(row.get(f"{endpoint}_interval_length"))
                    for row in setting_rows
                    if str(row.get("method", "")) == label
                    and to_float(row.get(f"{endpoint}_interval_length")) is not None
                ]
                for endpoint in ("incumbent", "midpoint", "objbound")
            }
            coverage_values = method_coverage[label]
            majority_values = method_majority_coverage[label]
            majority_n = len(majority_values)
            majority_covered = int(sum(majority_values))
            majority_rate = (majority_covered / majority_n) if majority_n else None
            new_rows.append({
                "row_type": "summary",
                "functional": functional_label,
                "experiment": SIMULATION_EXPERIMENT,
                "method": label,
                "interval_endpoint": interval_endpoint_mode(setting),
                "output_mode": output_mode,
                "N": n_reps,
                "N_data": setting["N_data"] if output_mode == "avg_cov" else None,
                "N_mask": setting["N_mask"] if output_mode == "avg_cov" else None,
                "N_len": setting["N_len"] if output_mode == "avg_len" else None,
                "average_interval_length": average_or_none(method_lengths[label]),
                "interval_length_std": sample_standard_deviation(method_lengths[label]),
                "average_certified_length": average_or_none(method_lengths[label]),
                "average_incumbent_interval_length": average_or_none(endpoint_lengths["incumbent"]),
                "average_midpoint_interval_length": average_or_none(endpoint_lengths["midpoint"]),
                "average_objbound_interval_length": average_or_none(endpoint_lengths["objbound"]),
                "n_successful_length": len(method_lengths[label]),
                "coverage_rate": average_or_none(coverage_values) if output_mode == "avg_cov" else None,
                "coverage_mean": average_or_none(coverage_values) if output_mode == "avg_cov" else None,
                "coverage_std": sample_standard_deviation(coverage_values) if output_mode == "avg_cov" else None,
                "n_data_completed": len(coverage_values) if output_mode == "avg_cov" else None,
                "n_covered": None,
                "n_attempted": None,
                "coverage_standard_error": None,
                "subset_cmc_coverage_mean": average_or_none(method_subset_votes[label]),
                "subset_cmc_coverage_std": sample_standard_deviation(method_subset_votes[label]),
                "subset_cmc_average_vote_fraction": average_or_none(method_subset_votes[label]),
                "subset_cmc_vote_fraction_std": sample_standard_deviation(method_subset_votes[label]),
                "subset_cmc_n_attempted": len(method_subset_votes[label]),
                "majority_region_n_covered": majority_covered,
                "majority_region_n_attempted": majority_n,
                "majority_region_coverage_rate": majority_rate,
                "majority_region_coverage_standard_error": coverage_standard_error(majority_covered, majority_n),
                **new_setting_fields(setting),
                "parallel_workers": parallel_workers,
                "parallel_total_cores": parallel_total_cores,
                "threads_per_worker": threads_per_worker,
                "threads": threads_per_worker,
            })
            if output_mode == "avg_cov":
                print(
                    f"{label}: average empirical coverage={average_or_none(coverage_values)}, "
                    f"std={sample_standard_deviation(coverage_values)}, "
                    f"completed_data={len(coverage_values)}/{setting['N_data']}",
                    flush=True,
                )
            else:
                print(
                    f"{label}: average interval length={average_or_none(method_lengths[label])}, "
                    f"std={sample_standard_deviation(method_lengths[label])}, "
                    f"completed_masks={len(method_lengths[label])}/{setting['N_len']}",
                    flush=True,
                )
        merged_rows, removed = replace_existing_method_rows(
            merged_rows,
            new_rows,
            experiment=SIMULATION_EXPERIMENT,
            methods=methods,
            n_reps=n_reps,
            setting=setting,
            setting_keys=(varying_key,),
        )
        merged_rows = deduplicate_rows(merged_rows)
        if removed:
            print(
                f"Replaced {removed} existing rows for {varying_key}={display_value(setting[varying_key])} "
                f"and methods={', '.join(sorted(current_method_labels(methods)))} in {xlsx_path}",
                flush=True,
            )
        setting_base_name = (
            f"{new_setting_name(functional_label, setting, 'simulation', varying_key)}"
            f"{method_rank_suffix(methods)}"
            f"_mode_{output_mode}"
            f"{noise_model_suffix(setting)}"
        )
        setting_label = f"{varying_key}={display_value(setting[varying_key])}"
        if output_mode == "avg_len":
            length_png_path = outdir / f"{setting_base_name}_length_by_method.png"
            plot_points_or_boxplot(length_png_path, f"{functional_label} {interval_label(setting)} length, {setting_label}", f"{interval_label(setting)} length", length_values_by_method(new_rows, experiment=SIMULATION_EXPERIMENT), boxplot=(n_reps > 1))
            written_png_paths.append(length_png_path)
        else:
            coverage_png_path = outdir / f"{setting_base_name}_coverage_by_method.png"
            plot_points_or_boxplot(coverage_png_path, f"{functional_label} final interval coverage, {setting_label}", "coverage rate", numeric_values_by_method(new_rows, column="coverage_rate", experiment=SIMULATION_EXPERIMENT), boxplot=False, target=1.0 - float(setting["alpha"]), coverage_scale=True)
            written_png_paths.append(coverage_png_path)

    rows = deduplicate_rows(merged_rows)
    write_xlsx(xlsx_path, rows, sheet_name="simulation")
    if varying_key in ("r_fraction", "n_sub"):
        x_values, method_series = method_series_from_summary_rows(
            rows,
            varying_key=varying_key,
            methods=methods,
        )
        method_series = publication_method_series(method_series)
        mean_length_png_path = outdir / f"{base_name}_mean_interval_length_by_{varying_key}.png"
        plot_average_length_lines(
            mean_length_png_path,
            "",
            xlabel,
            f"mean {interval_label(config)} length",
            x_values,
            method_series,
            legend_loc="upper right",
        )
        written_png_paths.append(mean_length_png_path)
        x_values, runtime_series = method_series_from_replicate_rows(
            rows,
            varying_key=varying_key,
            methods=methods,
            value_getter=total_endpoint_runtime,
        )
        mean_runtime_png_path = outdir / f"{base_name}_mean_total_runtime_by_{varying_key}.png"
        plot_average_length_lines(
            mean_runtime_png_path,
            "",
            xlabel,
            "mean lower + upper runtime (s)",
            x_values,
            publication_method_series(runtime_series),
            legend_loc="upper left",
            show_legend=False,
        )
        written_png_paths.append(mean_runtime_png_path)
    print(f"Wrote {xlsx_path}", flush=True)
    for png_path in written_png_paths:
        print(f"Wrote {png_path}", flush=True)


def run_simulation_auto(
    functional: str,
    config: Dict[str, object],
    methods: Sequence[Tuple[str, Optional[float], Optional[float], int]],
) -> None:
    if num_missingness_settings(config) > 1:
        for setting in iter_missingness_settings(config):
            run_simulation_auto(functional, setting, methods)
        return
    key = varying_key(config)
    if key == "p_obs":
        run_simulation_for_varying_axis(functional, config, methods, varying_key="p_obs", xlabel="p_obs")
    elif key == "r":
        run_simulation_for_varying_axis(functional, config, methods, varying_key="r", xlabel="r")
    elif key == "r_fraction":
        run_simulation_for_varying_axis(functional, config, methods, varying_key="r_fraction", xlabel=r"r fraction ($r/r_{\max}$)")
    elif key == "n_sub":
        run_simulation_for_varying_axis(functional, config, methods, varying_key="n_sub", xlabel="n_sub")
    elif key == "logistic_tau":
        run_simulation_for_varying_axis(functional, config, methods, varying_key="logistic_tau", xlabel="logistic_tau")
    elif key == "row_hetero_probs":
        run_simulation_for_varying_axis(functional, config, methods, varying_key="row_hetero_probs", xlabel="row_hetero_probs")
    else:
        raise AssertionError(key)

def main(argv: Optional[Sequence[str]] = None) -> None:
    install_interrupt_handlers()
    args = parse_args(argv)
    base_config = copy.deepcopy(RUN_CONFIG)
    if args.functional is not None:
        base_config["functional"] = args.functional
    if args.cmc_entry_scope is not None:
        base_config["cmc_entry_scope"] = args.cmc_entry_scope
    if args.interval_endpoint is not None:
        base_config["interval_endpoint"] = args.interval_endpoint
    for key in ("output_mode", "N_data", "N_mask", "N_len"):
        value = getattr(args, key)
        if value is not None:
            base_config[key] = value

    config = normalize_config(base_config)
    functional = str(config["functional"])
    methods = methods_for_functional(functional)
    run_simulation_auto(functional, config, methods)


if __name__ == "__main__":
    main()
