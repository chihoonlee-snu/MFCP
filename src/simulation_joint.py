#!/usr/bin/env python3
"""Joint data-and-mask simulation runner.

Unlike ``simulation.py``, each repetition generates a fresh complete data
matrix *and* a fresh missingness mask.  Consequently one ``N`` controls both
the final-interval coverage and interval-length averages.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import math
import queue
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import simulation as standard  # Shared validation/reporting helpers only.
from simulation_config import (
    Method,
    add_interval_endpoint_argument,
    as_list,
    compact_value,
    display_value,
    interval_endpoint_mode,
    interval_endpoint_suffix,
    is_heterogeneous,
    iter_one_varying,
    method_label,
    method_rank_suffix,
    missingness_suffix,
    noise_model_suffix,
    new_setting_name,
    r_axis_name_fragment,
)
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
    existing_replicate_rows_for_target,
    length_values_by_method,
    new_setting_fields,
    numeric_values_by_method,
    plot_points_or_boxplot,
    read_xlsx,
    replace_existing_method_rows,
    write_xlsx,
)


ROOT = Path(__file__).resolve().parent

ENDPOINT_SUFFIXES = {
    "incumbent": "value",
    "midpoint": "midpoint",
    "objbound": "obj_bound",
}
ENDPOINT_DIAGNOSTICS_VERSION = 1


def endpoint_interval_bounds(
    row: Dict[str, object],
    endpoint: str,
) -> Optional[Tuple[float, float]]:
    """Return finite lower/upper bounds for one endpoint convention."""
    try:
        suffix = ENDPOINT_SUFFIXES[endpoint]
    except KeyError as exc:
        raise ValueError(f"unknown interval endpoint: {endpoint}") from exc
    lower = standard.to_float(row.get(f"lower_{suffix}"))
    upper = standard.to_float(row.get(f"upper_{suffix}"))
    if lower is None or upper is None:
        return None
    return min(lower, upper), max(lower, upper)


def endpoint_interval_length(row: Dict[str, object], endpoint: str) -> Optional[float]:
    bounds = endpoint_interval_bounds(row, endpoint)
    return None if bounds is None else bounds[1] - bounds[0]


def endpoint_coverage_indicator(row: Dict[str, object], endpoint: str) -> Optional[int]:
    bounds = endpoint_interval_bounds(row, endpoint)
    true_value = standard.to_float(row.get("true_functional"))
    if bounds is None or true_value is None:
        return None
    scale = max(1.0, abs(bounds[0]), abs(bounds[1]), abs(true_value))
    tolerance = 1e-12 * scale
    return int(bounds[0] - tolerance <= true_value <= bounds[1] + tolerance)


def endpoint_optimization_abs_gap(row: Dict[str, object], side: str) -> Optional[float]:
    """Return |incumbent - ObjBound| for a lower or upper optimization."""
    incumbent = standard.to_float(row.get(f"{side}_value"))
    obj_bound = standard.to_float(row.get(f"{side}_obj_bound"))
    if incumbent is None or obj_bound is None:
        return None
    return abs(incumbent - obj_bound)


def total_endpoint_runtime(row: Dict[str, object]) -> Optional[float]:
    runtimes = [
        value
        for value in (
            standard.to_float(row.get("lower_runtime")),
            standard.to_float(row.get("upper_runtime")),
        )
        if value is not None
    ]
    return sum(runtimes) if runtimes else None


def projection_result_excel_fields(result: Dict[str, object]) -> Dict[str, object]:
    """Preserve every projection CSV field and add endpoint diagnostics."""
    fields = dict(result)
    lower_abs_gap = endpoint_optimization_abs_gap(result, "lower")
    upper_abs_gap = endpoint_optimization_abs_gap(result, "upper")
    finite_abs_gaps = [gap for gap in (lower_abs_gap, upper_abs_gap) if gap is not None]
    fields.update({
        "endpoint_diagnostics_version": ENDPOINT_DIAGNOSTICS_VERSION,
        "incumbent_interval_lower": result.get("lower_value"),
        "incumbent_interval_upper": result.get("upper_value"),
        "midpoint_interval_lower": result.get("lower_midpoint"),
        "midpoint_interval_upper": result.get("upper_midpoint"),
        "objbound_interval_lower": result.get("lower_obj_bound"),
        "objbound_interval_upper": result.get("upper_obj_bound"),
        "incumbent_interval_length": endpoint_interval_length(result, "incumbent"),
        "midpoint_interval_length": endpoint_interval_length(result, "midpoint"),
        "objbound_interval_length": endpoint_interval_length(result, "objbound"),
        "incumbent_coverage_indicator": endpoint_coverage_indicator(result, "incumbent"),
        "midpoint_coverage_indicator": endpoint_coverage_indicator(result, "midpoint"),
        "objbound_coverage_indicator": endpoint_coverage_indicator(result, "objbound"),
        # lower_gap/upper_gap from the projection are Gurobi's relative MIPGap.
        "lower_relative_mip_gap": result.get("lower_gap"),
        "upper_relative_mip_gap": result.get("upper_gap"),
        "lower_optimization_abs_gap": lower_abs_gap,
        "upper_optimization_abs_gap": upper_abs_gap,
        "final_optimization_abs_gap": max(finite_abs_gaps) if finite_abs_gaps else None,
        "total_endpoint_runtime": total_endpoint_runtime(result),
        "matrix_completion_runtime": result.get("als_runtime"),
        "time_limit_hit": (
            str(result.get("lower_status", "")).upper() == "TIME_LIMIT"
            or str(result.get("upper_status", "")).upper() == "TIME_LIMIT"
        ),
    })
    return fields


def has_complete_endpoint_diagnostics(row: Dict[str, object]) -> bool:
    """Whether an existing row can populate every endpoint column."""
    if int(standard.to_float(row.get("endpoint_diagnostics_version")) or 0) < ENDPOINT_DIAGNOSTICS_VERSION:
        return False
    required = (
        "lower_value",
        "upper_value",
        "lower_midpoint",
        "upper_midpoint",
        "lower_obj_bound",
        "upper_obj_bound",
    )
    return all(key in row and row.get(key) not in (None, "") for key in required)


# Keep the experiment controls local, deliberately mirroring simulation.py.
# The only design change is that N replaces output_mode/N_data/N_mask/N_len:
# every repetition has one newly generated data matrix and one new mask, and
# contributes to both coverage and length summaries.
RUN_CONFIG: Dict[str, object] = {
    "functional": "group_mean_difference",
    "python_exe": sys.executable,
    "outdir": None,
    "stop_on_error": True,
    "interval_endpoint": "midpoint",
    "cmc_entry_scope": "functional",
    "N": 200,
    "save_every": 10,  # Write XLSX/PNGs after this many completed seeds.
    "n": 500,
    "m": 500,
    "data_rank": 20,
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
    "r_fraction": 0.8,
    "n_sub": 20,
    "alpha": 0.1,
    "seed": 12345,
    "calibration_split_ratio": 0.8,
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
}

METHODS: List[Tuple[str, Optional[float], Optional[float], int]] = [
    ("Bound", None, None, 20),
    ("ALS", None, None, 20),
    ("MFCP-Maj-l2", None, None, 20),
    ("MFCP-Maj-grad", None, None, 20),
    ("MFCP-Maj-grad-l2", None, 0.5, 20),
    ("CMC-Bonf", None, None, 20),
    ("MFCP-Full-l2", None, None, 20),
    ("MFCP-Full-grad", None, None, 20),
    ("MFCP-Full-grad-l2", None, 0.5, 20),
    ("ALS", None, None, 40),
    ("MFCP-Maj-l2", None, None, 40),
    ("MFCP-Maj-grad", None, None, 40),
    ("MFCP-Maj-grad-l2", None, 0.5, 40),
    ("CMC-Bonf", None, None, 40),
    ("MFCP-Full-l2", None, None, 40),
    ("MFCP-Full-grad", None, None, 40),
    ("MFCP-Full-grad-l2", None, 0.5, 40),
]

ALS_METHODS = {"ALS"}
ALS_BASELINE_METHODS = ALS_METHODS
ALS_FUNCTIONALS = {"group_mean_difference", "group_var_difference"}
PROJECTION_SCRIPTS = standard.PROJECTION_SCRIPTS


def methods_for_functional(functional: str) -> List[Tuple[str, Optional[float], Optional[float], int]]:
    methods = list(METHODS)
    if functional not in ALS_FUNCTIONALS:
        methods = [method for method in methods if method[0] not in ALS_METHODS]
    if functional == "beta1":
        methods = [method for method in methods if method[0] not in ALS_BASELINE_METHODS]
    return methods


def varying_key(config: Dict[str, object]) -> str:
    return standard.varying_key(config)


SIMULATION_EXPERIMENT = "simulation_joint"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functional", choices=sorted(PROJECTION_SCRIPTS), default=None)
    parser.add_argument("--N", type=int, default=None, help="Number of independent (data, mask) pairs.")
    parser.add_argument("--cmc-entry-scope", choices=("full", "functional"), default=None)
    add_interval_endpoint_argument(parser)
    return parser.parse_args(argv)


def normalize_config(config: Dict[str, object]) -> Dict[str, object]:
    # Validate the shared scalar parameters with one data/mask repeat.
    validation_config = dict(config)
    validation_config.setdefault("output_mode", "avg_len")
    validation_config.setdefault("N_data", 1)
    validation_config.setdefault("N_mask", 1)
    validation_config.setdefault("N_len", 1)
    cfg = standard.normalize_config(validation_config)
    try:
        cfg["N"] = int(cfg.get("N", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("N must be an integer") from exc
    if int(cfg["N"]) < 1:
        raise ValueError("N must be >= 1")
    return cfg


def joint_rows_for_setting(
    setting: Dict[str, object],
    methods: Sequence[Method],
    *,
    on_replicate_complete: Optional[Callable[..., None]] = None,
    existing_replicate_rows: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[
    List[Dict[str, object]],
    Dict[str, List[float]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, List[int]],
]:
    """Run N independent data/mask pairs and collect both estimands."""
    n_reps = int(setting["N"])
    lengths = {method_label(method): [] for method in methods}
    coverage = {method_label(method): [] for method in methods}
    subset_votes = {method_label(method): [] for method in methods}
    majority_coverage = {method_label(method): [] for method in methods}
    existing_rows = [dict(row) for row in (existing_replicate_rows or [])]
    diagnostic_rows: List[Dict[str, object]] = [
        row for row in existing_rows if has_complete_endpoint_diagnostics(row)
    ]
    completed_replicate_keys = completed_index_keys(
        diagnostic_rows,
        methods,
        ("replicate_index",),
    )
    completed_indices = {
        int(float(key[0]))
        for key in completed_replicate_keys
        if key and key[0] not in (None, "")
    }
    rows: List[Dict[str, object]] = [
        row
        for row in diagnostic_rows
        if int(float(row["replicate_index"])) in completed_indices
    ]
    rows_to_rerun = len(existing_rows) - len(rows)
    if rows_to_rerun:
        print(
            f"Re-running {rows_to_rerun} incomplete replicate rows because their "
            "Excel output does not contain a complete all-method endpoint diagnostic block.",
            flush=True,
        )

    for existing_row in rows:
        label = str(existing_row.get("method", ""))
        if label not in lengths:
            continue
        existing_length = standard.to_float(existing_row.get("interval_length"))
        if existing_length is None:
            existing_length = standard.to_float(existing_row.get("certified_length"))
        if existing_length is not None:
            lengths[label].append(float(existing_length))
        existing_coverage = standard.to_float(existing_row.get("coverage_indicator"))
        if existing_coverage is not None:
            coverage[label].append(int(bool(round(existing_coverage))))
        existing_vote = standard.to_float(existing_row.get("subset_cmc_vote_fraction"))
        if existing_vote is not None:
            subset_votes[label].append(float(existing_vote))
        existing_majority = standard.to_float(existing_row.get("majority_region_coverage_indicator"))
        if existing_majority is not None:
            majority_coverage[label].append(int(bool(round(existing_majority))))

    workers, threads_per_worker = simulation_parallel_config(setting)
    slots: "queue.Queue[int]" = queue.Queue()
    for slot in range(workers):
        slots.put(slot)
    print(
        f"joint simulation parallelism: workers={workers}, threads_per_worker={threads_per_worker}, "
        f"total_threads={workers * threads_per_worker}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="projection_joint_simulation_") as tmp, \
         concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for replicate_index in range(n_reps):
            replicate_seed = int(setting["seed"]) + replicate_index
            if replicate_index in completed_indices:
                print(f"Skipping completed replicate_index={replicate_index}", flush=True)
                continue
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
                tmpdir=Path(tmp),
                slot_queue=slots,
                threads_per_worker=threads_per_worker,
            )
            futures[future] = (replicate_index, data_seed, mask_seed)
        for future in concurrent.futures.as_completed(futures):
            replicate_index, data_seed, mask_seed = futures[future]
            for label, result in future.result():
                if result.get("status") == "skipped":
                    rows.append({
                        **projection_result_excel_fields(result),
                        "row_type": "replicate",
                        "method": label,
                        "replicate_index": replicate_index,
                        "data_seed": data_seed,
                        "mask_seed": mask_seed,
                        "interval_endpoint": interval_endpoint_mode(setting),
                        **new_setting_fields(setting),
                        "threads": threads_per_worker,
                    })
                    continue
                length = certified_length(result)
                incumbent_length = endpoint_interval_length(result, "incumbent")
                midpoint_length = endpoint_interval_length(result, "midpoint")
                objbound_length = endpoint_interval_length(result, "objbound")
                covered = certified_covered(result)
                indicator = None if covered is None else int(bool(covered))
                if length is not None:
                    lengths[label].append(float(length))
                if indicator is not None:
                    coverage[label].append(indicator)
                score = result.get("score")
                subset_vote = (
                    standard.to_float(result.get("subset_true_vote_fraction"))
                    if standard.score_supports_subset_cmc(score)
                    else None
                )
                if subset_vote is not None:
                    subset_votes[label].append(float(subset_vote))
                majority_region_covered = (
                    standard.to_float(result.get("majority_region_true_covered"))
                    if standard.score_supports_majority_region(score)
                    else None
                )
                majority_region_indicator = None
                if majority_region_covered is not None:
                    majority_region_indicator = int(bool(round(majority_region_covered)))
                    majority_coverage[label].append(majority_region_indicator)
                rows.append({
                    **projection_result_excel_fields(result),
                    "row_type": "replicate", "method": label,
                    "replicate_index": replicate_index, "data_seed": data_seed, "mask_seed": mask_seed,
                    "coverage_indicator": indicator, "interval_length": length,
                    "subset_cmc_vote_fraction": subset_vote,
                    "majority_region_coverage_indicator": majority_region_indicator,
                    "certified_length": length, "true_functional": result.get("true_functional"),
                    "incumbent_interval_length": incumbent_length,
                    "midpoint_interval_length": midpoint_length,
                    "objbound_interval_length": objbound_length,
                    "final_interval_lower": result.get("lower_bound"),
                    "final_interval_upper": result.get("upper_bound"),
                    "final_certified_lower": result.get("lower_bound"),
                    "final_certified_upper": result.get("upper_bound"),
                    "lower_status": result.get("lower_status"), "upper_status": result.get("upper_status"),
                    "lower_runtime": result.get("lower_runtime"), "upper_runtime": result.get("upper_runtime"),
                    "cmc_missing_count": result.get("cmc_missing_count"),
                    "subset_r_effective": result.get("subset_r"),
                    "subset_r_input_mode": result.get("subset_r_input_mode"),
                    "subset_q_min": result.get("subset_q_min"),
                    "subset_q_median": result.get("subset_q_median"),
                    "subset_q_max": result.get("subset_q_max"),
                    "subset_q_infinite_count": result.get("subset_q_infinite_count"),
                    "interval_endpoint": interval_endpoint_mode(setting),
                    **new_setting_fields(setting), "threads": threads_per_worker,
                })
            if on_replicate_complete is not None:
                on_replicate_complete(rows, lengths, coverage, subset_votes, majority_coverage)
    return rows, lengths, coverage, subset_votes, majority_coverage


def mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def diagnostic_summary(rows: Sequence[Dict[str, object]], label: str) -> Dict[str, Optional[float]]:
    """Summarize CMC size, selected r, and the n_sub threshold-q summaries."""
    method_rows = [row for row in rows if row.get("method") == label]

    def finite_values(key: str) -> List[float]:
        values: List[float] = []
        for row in method_rows:
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        return values

    def stats(key: str, prefix: str) -> Dict[str, Optional[float]]:
        values = finite_values(key)
        return {
            f"{prefix}_mean": mean(values),
            f"{prefix}_min": min(values) if values else None,
            f"{prefix}_max": max(values) if values else None,
        }

    infinite_counts = finite_values("subset_q_infinite_count")
    return {
        **stats("cmc_missing_count", "cmc_missing_count"),
        **stats("subset_r_effective", "subset_r_effective"),
        **stats("subset_q_min", "subset_q_min"),
        **stats("subset_q_median", "subset_q_median"),
        **stats("subset_q_max", "subset_q_max"),
        "subset_q_infinite_count_total": sum(infinite_counts) if infinite_counts else None,
    }


def subset_majority_summary(
    subset_values: Sequence[float],
    majority_values: Sequence[int],
) -> Dict[str, Optional[float]]:
    majority_n = len(majority_values)
    majority_covered = int(sum(majority_values))
    return {
        "subset_cmc_coverage_mean": mean(subset_values),
        "subset_cmc_coverage_std": standard.sample_standard_deviation(subset_values),
        "subset_cmc_average_vote_fraction": mean(subset_values),
        "subset_cmc_vote_fraction_std": standard.sample_standard_deviation(subset_values),
        "subset_cmc_n_attempted": len(subset_values),
        "majority_region_n_covered": majority_covered,
        "majority_region_n_attempted": majority_n,
        "majority_region_coverage_rate": (majority_covered / majority_n) if majority_n else None,
        "majority_region_coverage_standard_error": standard.coverage_standard_error(majority_covered, majority_n),
    }


def run_for_axis(functional: str, config: Dict[str, object], methods: Sequence[Method], varying_key: str) -> None:
    """Run and persist all joint replications for one missingness/grid setting.

    Existing complete rows are reused; new replicates are dispatched in
    parallel and merged into the Excel report and summary figures.
    """
    parallel_workers, threads_per_worker = simulation_parallel_config(config)
    parallel_total_cores = int(config["parallel_total_cores"])
    outdir = Path(str(config["outdir"]))
    outdir.mkdir(parents=True, exist_ok=True)
    pobs = "" if is_heterogeneous(config) else f"_pobs_{compact_value(config['p_obs'])}"
    base_name = (
        f"{functional}_joint_simulation_{varying_key}_n_{compact_value(config['n'])}"
        f"{method_rank_suffix(methods)}"
        f"_m_{compact_value(config['m'])}{pobs}{r_axis_name_fragment(config, varying_key)}"
        f"_nsub_{compact_value(config['n_sub'])}_N_{compact_value(config['N'])}"
        f"_alpha_{compact_value(config['alpha'])}{missingness_suffix(config)}{interval_endpoint_suffix(config)}"
        f"_workers_{compact_value(parallel_workers)}"
        f"_totalcores_{compact_value(parallel_total_cores)}"
        f"_threadsperworker_{compact_value(threads_per_worker)}"
        f"{noise_model_suffix(config)}"
    )
    xlsx_path = outdir / f"{base_name}.xlsx"
    merged_rows = deduplicate_rows(read_xlsx(xlsx_path))

    for unresolved_setting in iter_one_varying(config, varying_key):
        setting = standard.with_p_obs_optimization_settings(unresolved_setting)
        setting_base = (
            f"{new_setting_name(functional, setting, 'joint_simulation', varying_key)}"
            f"{method_rank_suffix(methods)}"
            f"{noise_model_suffix(setting)}"
        )

        def build_output_rows(
            replicate_rows: List[Dict[str, object]],
            lengths: Dict[str, List[float]],
            coverage: Dict[str, List[int]],
            subset_votes: Dict[str, List[float]],
            majority_coverage: Dict[str, List[int]],
        ) -> List[Dict[str, object]]:
            output_rows: List[Dict[str, object]] = [
                {"functional": functional, "experiment": SIMULATION_EXPERIMENT, **row}
                for row in replicate_rows
            ]
            for method in methods:
                label = method_label(method)
                method_replicates = [
                    row
                    for row in replicate_rows
                    if str(row.get("method", "")) == label
                    and str(row.get("row_type", "")) == "replicate"
                ]

                def numeric_method_values(key: str) -> List[float]:
                    return [
                        value
                        for value in (
                            standard.to_float(row.get(key))
                            for row in method_replicates
                        )
                        if value is not None
                    ]

                endpoint_lengths = {
                    endpoint: [
                        value
                        for value in (
                            standard.to_float(row.get(f"{endpoint}_interval_length"))
                            for row in method_replicates
                        )
                        if value is not None
                    ]
                    for endpoint in ENDPOINT_SUFFIXES
                }
                endpoint_coverages = {
                    endpoint: [
                        int(round(value))
                        for value in (
                            standard.to_float(row.get(f"{endpoint}_coverage_indicator"))
                            for row in method_replicates
                        )
                        if value is not None
                    ]
                    for endpoint in ENDPOINT_SUFFIXES
                }
                lower_abs_gaps = numeric_method_values("lower_optimization_abs_gap")
                upper_abs_gaps = numeric_method_values("upper_optimization_abs_gap")
                final_abs_gaps = numeric_method_values("final_optimization_abs_gap")
                lower_relative_gaps = numeric_method_values("lower_relative_mip_gap")
                upper_relative_gaps = numeric_method_values("upper_relative_mip_gap")
                lower_runtimes = numeric_method_values("lower_runtime")
                upper_runtimes = numeric_method_values("upper_runtime")
                total_runtimes = numeric_method_values("total_endpoint_runtime")
                matrix_completion_runtimes = numeric_method_values("matrix_completion_runtime")
                time_limit_hits = sum(bool(row.get("time_limit_hit")) for row in method_replicates)
                output_rows.append({
                    "row_type": "summary", "functional": functional, "experiment": SIMULATION_EXPERIMENT,
                    "method": label, "N": int(setting["N"]), "interval_endpoint": interval_endpoint_mode(setting),
                    "coverage_rate": mean(coverage[label]), "coverage_mean": mean(coverage[label]),
                    "n_covered": int(sum(coverage[label])), "n_attempted": len(coverage[label]),
                    "average_interval_length": mean(lengths[label]), "average_certified_length": mean(lengths[label]),
                    "average_incumbent_interval_length": mean(endpoint_lengths["incumbent"]),
                    "average_midpoint_interval_length": mean(endpoint_lengths["midpoint"]),
                    "average_objbound_interval_length": mean(endpoint_lengths["objbound"]),
                    "incumbent_coverage_rate": mean(endpoint_coverages["incumbent"]),
                    "midpoint_coverage_rate": mean(endpoint_coverages["midpoint"]),
                    "objbound_coverage_rate": mean(endpoint_coverages["objbound"]),
                    "incumbent_n_covered": int(sum(endpoint_coverages["incumbent"])),
                    "midpoint_n_covered": int(sum(endpoint_coverages["midpoint"])),
                    "objbound_n_covered": int(sum(endpoint_coverages["objbound"])),
                    "incumbent_n_attempted": len(endpoint_coverages["incumbent"]),
                    "midpoint_n_attempted": len(endpoint_coverages["midpoint"]),
                    "objbound_n_attempted": len(endpoint_coverages["objbound"]),
                    "average_lower_optimization_abs_gap": mean(lower_abs_gaps),
                    "average_upper_optimization_abs_gap": mean(upper_abs_gaps),
                    "average_final_optimization_abs_gap": mean(final_abs_gaps),
                    "maximum_final_optimization_abs_gap": max(final_abs_gaps) if final_abs_gaps else None,
                    "average_lower_relative_mip_gap": mean(lower_relative_gaps),
                    "average_upper_relative_mip_gap": mean(upper_relative_gaps),
                    "average_lower_runtime": mean(lower_runtimes),
                    "average_upper_runtime": mean(upper_runtimes),
                    "average_total_endpoint_runtime": mean(total_runtimes),
                    "average_matrix_completion_runtime": mean(matrix_completion_runtimes),
                    "time_limit_hit_count": time_limit_hits,
                    "time_limit_hit_rate": (
                        time_limit_hits / float(len(method_replicates))
                        if method_replicates else None
                    ),
                    "n_successful_length": len(lengths[label]), **new_setting_fields(setting),
                    **diagnostic_summary(replicate_rows, label),
                    **subset_majority_summary(subset_votes[label], majority_coverage[label]),
                    "parallel_workers": parallel_workers,
                    "parallel_total_cores": parallel_total_cores,
                    "threads_per_worker": threads_per_worker,
                    "threads": threads_per_worker,
                })
            return output_rows

        def write_progress(output_rows: List[Dict[str, object]]) -> None:
            nonlocal merged_rows
            merged_rows, _ = replace_existing_method_rows(
                merged_rows, output_rows, experiment=SIMULATION_EXPERIMENT, methods=methods,
                n_reps=int(setting["N"]), setting=setting, setting_keys=(varying_key,),
            )
            merged_rows = deduplicate_rows(merged_rows)
            write_xlsx(xlsx_path, merged_rows, sheet_name="joint_simulation")

        def write_plots(output_rows: List[Dict[str, object]]) -> None:
            plot_points_or_boxplot(
                outdir / f"{setting_base}_coverage_by_method.png", "Joint final interval coverage",
                "coverage rate", numeric_values_by_method(output_rows, column="coverage_rate", experiment=SIMULATION_EXPERIMENT),
                boxplot=False, target=1.0 - float(setting["alpha"]), coverage_scale=True,
            )
            plot_points_or_boxplot(
                outdir / f"{setting_base}_length_by_method.png", "Joint interval length",
                "interval length", length_values_by_method(output_rows, experiment=SIMULATION_EXPERIMENT), boxplot=False,
            )

        def persist_progress(
            partial_replicate_rows: List[Dict[str, object]],
            partial_lengths: Dict[str, List[float]],
            partial_coverage: Dict[str, List[int]],
            partial_subset_votes: Dict[str, List[float]],
            partial_majority_coverage: Dict[str, List[int]],
        ) -> None:
            completed = len({
                int(row["replicate_index"])
                for row in partial_replicate_rows
                if has_complete_endpoint_diagnostics(row)
            })
            save_every = max(1, int(setting.get("save_every", 10)))
            if completed % save_every != 0:
                return
            partial_rows = build_output_rows(
                partial_replicate_rows, partial_lengths, partial_coverage,
                partial_subset_votes, partial_majority_coverage,
            )
            write_progress(partial_rows)
            write_plots(partial_rows)
            print(f"Updated {xlsx_path} after {completed}/{setting['N']} completed seeds", flush=True)

        existing_rows = existing_replicate_rows_for_target(
            merged_rows,
            experiment=SIMULATION_EXPERIMENT,
            methods=methods,
            setting=setting,
            setting_keys=(varying_key,),
        )
        replicate_rows, lengths, coverage, subset_votes, majority_coverage = joint_rows_for_setting(
            setting,
            methods,
            existing_replicate_rows=existing_rows,
            on_replicate_complete=persist_progress,
        )
        new_rows = build_output_rows(replicate_rows, lengths, coverage, subset_votes, majority_coverage)
        write_progress(new_rows)
        write_plots(new_rows)
        completed = len({
            int(row["replicate_index"])
            for row in replicate_rows
            if has_complete_endpoint_diagnostics(row)
        })
        print(f"Updated {xlsx_path} after final {completed}/{setting['N']} completed seeds", flush=True)
        for method in methods:
            label = method_label(method)
            print(f"{label}: coverage={mean(coverage[label])}, average length={mean(lengths[label])}, N={len(coverage[label])}", flush=True)

    merged_rows = deduplicate_rows(merged_rows)
    write_xlsx(xlsx_path, merged_rows, sheet_name="joint_simulation")
    print(f"Wrote {xlsx_path}", flush=True)


def run_joint_auto(functional: str, config: Dict[str, object], methods: Sequence[Method]) -> None:
    if standard.num_missingness_settings(config) > 1:
        for setting in standard.iter_missingness_settings(config):
            run_joint_auto(functional, setting, methods)
        return
    run_for_axis(functional, config, methods, varying_key(config))


def main(argv: Optional[Sequence[str]] = None) -> None:
    install_interrupt_handlers()
    args = parse_args(argv)
    config = copy.deepcopy(RUN_CONFIG)
    for key in ("functional", "N", "cmc_entry_scope", "interval_endpoint"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config = normalize_config(config)
    functional = str(config["functional"])
    methods = methods_for_functional(functional)
    run_joint_auto(functional, config, methods)


if __name__ == "__main__":
    main()
