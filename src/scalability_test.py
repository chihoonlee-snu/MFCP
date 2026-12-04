#!/usr/bin/env python3
"""Scalability test runner for group mean difference average interval length."""

from __future__ import annotations

import copy
import concurrent.futures
import math
import queue
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from simulation_config import Method, as_list, format_index_list, method_label
from simulation_process import run_projection, simulation_parallel_config
from simulation_reports import deduplicate_rows, endpoint_abs_gap, final_tolerance_gap, read_xlsx, write_xlsx


ROOT = Path(__file__).resolve().parent

RUN_CONFIG: Dict[str, object] = {
    "functional": "group_mean_difference",
    "python_exe": sys.executable,
    "projection_script": str(ROOT / "group_mean_difference_projection.py"),
    "outdir": None,  # None -> <functional>_scalability_test_results
    "stop_on_error": True,
    "progress": True,
    "missing_type": "homogeneous",
    "cmc_entry_scope": "functional",
    "N_mask": 50,
    "size_pairs": [(100, 100), (1000, 1000), (10000, 10000)],
    # group_columns values are prefix lengths, so 10 means range(0, 10).
    # With cmc_entry_scope="functional", this also determines the CMC-scope
    # N_T_obs/N_T_mis used by projection_cli.py for r_fraction's max:
    # min(N_T_mis, floor(N_T_obs * calibration_split_ratio / ceil(2/alpha - 1))).
    "group_columns": 10,
    # If you want size scaling instead, switch to multiple size_pairs and keep group_columns scalar.
    "group_row_group_1": list(range(0, 25)),
    "group_row_group_2": list(range(25, 50)),
    "group_index_base": 0,
    "data_rank": 5,
    "entry_lower_bound": -10.0,
    "entry_upper_bound": 10.0,
    "p_obs": 0.8,
    "r_mode": "fraction",
    "r_fraction": 0.8,
    "n_sub": 25,
    "alpha": 0.1,
    "seed": 12345,
    "data_seed": 12345,
    "mask_seed": 12345,
    "split_seed": 12345,
    "cal_subset_seed": 12345,
    "calibration_split_ratio": 0.8,
    "sample_subset_seed": 12345,
    "gurobi_seed_list": "12345",
    "parallel_workers": 1,
    "gurobi_threads": 8,
    "mip_focus": 3,
    "numeric_focus": 1,
    "obbt": 2,
    "optimization_cases": [
        {
            "name": "fixed_timelimit",
            "solve_time_limit": 60,
            "absolute_gap_tol": None,
            "relative_mip_gap": 0.0,
        },
        {
            "name": "timelimit_or_tolerance",
            "solve_time_limit": 300,
            "absolute_gap_tol": 0.01,
            "relative_mip_gap": 0.0,
        },
    ],
}


METHODS: List[Tuple[str, Optional[float], Optional[float], int]] = [
    ("MFCP-Maj-grad-l2", None, 0.5, 5)
]

ENDPOINT_SUFFIXES = {
    "objbound": "obj_bound",
    "midpoint": "midpoint",
    "incumbent": "value",
}


def scalability_result_stem(config: Dict[str, object]) -> str:
    """Build a result filename from the two scalability axes."""
    size_pairs = normalize_size_pairs(config.get("size_pairs", [(100, 100)]))
    size_token = "-".join(f"{n}x{m}" for n, m in size_pairs)
    group_choices = "-".join(str(value) for value in normalize_group_column_choices(config.get("group_columns", [10])))
    return (
        f"{config.get('functional', 'group_mean_difference')}_scalability"
        f"_sizes_{size_token}_group_columns_{group_choices}"
    )


def average_or_none(values: Sequence[float]) -> Optional[float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return (sum(finite) / len(finite)) if finite else None


def normalize_size_pairs(value: object) -> List[Tuple[int, int]]:
    if isinstance(value, (list, tuple)) and value:
        if len(value) == 2 and all(not isinstance(item, (list, tuple)) for item in value):
            return [(int(value[0]), int(value[1]))]
        pairs: List[Tuple[int, int]] = []
        for index, item in enumerate(value):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"size_pairs[{index}] must be an (n, m) pair, got {item!r}")
            pairs.append((int(item[0]), int(item[1])))
        return pairs
    raise ValueError("size_pairs must be a pair or a list of (n, m) pairs")


def normalize_group_column_choices(value: object) -> List[int]:
    choices = [int(item) for item in as_list(value)]
    if not choices:
        raise ValueError("group_columns must contain at least one value")
    if any(choice <= 0 for choice in choices):
        raise ValueError("group_columns values must be positive prefix lengths")
    return choices


def normalize_group_rows(value: object, *, n: int, name: str) -> List[int]:
    rows = [int(item) for item in as_list(value)]
    if not rows:
        raise ValueError(f"{name} must contain at least one row index")
    if any(row < 0 or row >= n for row in rows):
        raise ValueError(f"{name} contains row outside [0, {n - 1}]: {rows!r}")
    if len(set(rows)) != len(rows):
        raise ValueError(f"{name} contains duplicate rows: {rows!r}")
    return rows


def build_group_columns(m: int, choice: int) -> List[int]:
    if choice > m:
        raise ValueError(f"group_columns choice {choice} exceeds m={m}")
    return list(range(0, choice))


def normalize_optimization_cases(value: object) -> List[Dict[str, object]]:
    raw_cases = as_list(value)
    cases: List[Dict[str, object]] = []
    for index, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValueError(f"optimization_cases[{index}] must be a dict, got {item!r}")
        if "solve_time_limit" not in item:
            raise ValueError(f"optimization_cases[{index}] must define solve_time_limit")
        case = dict(item)
        case["name"] = str(case.get("name", f"case_{index}"))
        case["solve_time_limit"] = float(case["solve_time_limit"])
        if case.get("absolute_gap_tol") is not None:
            case["absolute_gap_tol"] = float(case["absolute_gap_tol"])
        if case.get("relative_mip_gap") is not None:
            case["relative_mip_gap"] = float(case["relative_mip_gap"])
        cases.append(case)
    if not cases:
        raise ValueError("optimization_cases must contain at least one case")
    return cases


def expand_settings(config: Dict[str, object]) -> List[Dict[str, object]]:
    size_pairs = normalize_size_pairs(config.get("size_pairs", [(100, 100)]))
    group_choices = normalize_group_column_choices(config.get("group_columns", [10]))
    if len(size_pairs) > 1 and len(group_choices) > 1:
        raise ValueError("size_pairs and group_columns cannot both be multi-valued at the same time")

    settings: List[Dict[str, object]] = []
    if len(size_pairs) > 1:
        group_choices = group_choices[:1]
    elif len(group_choices) > 1:
        size_pairs = size_pairs[:1]

    for n, m in size_pairs:
        for group_choice in group_choices:
            setting = copy.deepcopy(config)
            setting["n"] = int(n)
            setting["m"] = int(m)
            setting["group_columns_choice"] = int(group_choice)
            setting["group_columns"] = build_group_columns(int(m), int(group_choice))
            group_row_1 = normalize_group_rows(setting.get("group_row_group_1"), n=int(n), name="group_row_group_1")
            group_row_2 = normalize_group_rows(setting.get("group_row_group_2"), n=int(n), name="group_row_group_2")
            overlap = sorted(set(group_row_1).intersection(group_row_2))
            if overlap:
                raise ValueError(f"group_row_group_1 and group_row_group_2 overlap: {overlap!r}")
            setting["group_row_group_1"] = group_row_1
            setting["group_row_group_2"] = group_row_2
            setting["group_index_base"] = int(setting.get("group_index_base", 0))
            settings.append(setting)
    return settings


def endpoint_interval_bounds(row: Dict[str, object], endpoint: str) -> Optional[Tuple[float, float]]:
    suffix = ENDPOINT_SUFFIXES[endpoint]
    lower_key = f"lower_{suffix}"
    upper_key = f"upper_{suffix}"
    lower = row.get(lower_key)
    upper = row.get(upper_key)
    if lower in (None, "") or upper in (None, ""):
        return None
    try:
        lo = float(lower)
        hi = float(upper)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return (min(lo, hi), max(lo, hi))


def endpoint_interval_length(row: Dict[str, object], endpoint: str) -> Optional[float]:
    bounds = endpoint_interval_bounds(row, endpoint)
    if bounds is None:
        return None
    lo, hi = bounds
    return hi - lo


def endpoint_coverage_indicator(row: Dict[str, object], endpoint: str) -> Optional[int]:
    true_value = row.get("true_functional")
    if true_value in (None, ""):
        return None
    bounds = endpoint_interval_bounds(row, endpoint)
    if bounds is None:
        return None
    try:
        true_float = float(true_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(true_float):
        return None
    lo, hi = bounds
    return int(lo <= true_float <= hi)


def bernoulli_standard_error(values: Sequence[int]) -> Optional[float]:
    if not values:
        return None
    p_hat = float(sum(values)) / float(len(values))
    return math.sqrt(max(0.0, p_hat * (1.0 - p_hat) / float(len(values))))


def solve_time_reported(row: Dict[str, object], solve_time_limit: float) -> object:
    if str(row.get("lower_status", "")).upper() == "TIME_LIMIT" or str(row.get("upper_status", "")).upper() == "TIME_LIMIT":
        return float(solve_time_limit)
    lower_runtime = row.get("lower_runtime")
    upper_runtime = row.get("upper_runtime")
    runtimes = [float(x) for x in (lower_runtime, upper_runtime) if x not in (None, "")]
    return max(runtimes) if runtimes else None


def collect_rows_for_case_mask(
    setting: Dict[str, object],
    case: Dict[str, object],
    methods: Sequence[Method],
    *,
    mask_idx: int,
    n_masks: int,
    tmpdir: Path,
) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, List[float]]], Dict[str, Dict[str, List[int]]], Dict[str, List[float]]]:
    rows: List[Dict[str, object]] = []
    method_lengths: Dict[str, Dict[str, List[float]]] = {
        method_label(method): {endpoint: [] for endpoint in ENDPOINT_SUFFIXES}
        for method in methods
    }
    method_coverages: Dict[str, Dict[str, List[int]]] = {
        method_label(method): {endpoint: [] for endpoint in ENDPOINT_SUFFIXES}
        for method in methods
    }
    method_als_runtimes: Dict[str, List[float]] = {method_label(method): [] for method in methods}
    run_setting = copy.deepcopy(setting)
    run_setting["solve_time_limit"] = float(case["solve_time_limit"])
    run_setting["absolute_gap_tol"] = case.get("absolute_gap_tol")
    run_setting["relative_mip_gap"] = case.get("relative_mip_gap", 0.0)
    run_setting["optimization_case"] = case["name"]

    base_seed = int(run_setting.get("seed", run_setting.get("mask_seed", run_setting.get("data_seed", 0))))
    data_seed = int(run_setting.get("data_seed", base_seed))
    mask_seed = base_seed + mask_idx
    run_setting.update({
        "split_seed": mask_seed,
        "cal_subset_seed": mask_seed,
        "sample_subset_seed": mask_seed,
        "rand_threshold_seed": mask_seed,
        "gurobi_seed_list": str(mask_seed),
    })

    for method in methods:
        label = method_label(method)
        row = run_projection(
            run_setting,
            method,
            data_seed=data_seed,
            mask_seed=mask_seed,
            tmpdir=tmpdir,
            run_label=(
                f"scalability case={case['name']} | mask={mask_idx + 1}/{n_masks} | "
                f"n={run_setting['n']} m={run_setting['m']} group_columns={run_setting['group_columns_choice']}"
            ),
        )
        if row.get("status") == "skipped":
            rows.append({
                "row_type": "replicate",
                "status": "skipped",
                "functional": run_setting["functional"],
                "experiment": "scalability_avg_len",
                "optimization_case": case["name"],
                "method": label,
                "mask_index": mask_idx,
                "data_seed": data_seed,
                "mask_seed": mask_seed,
                "matrix_completion_runtime_sec": float(row.get("als_runtime") or 0.0),
                "time_reported": "skipped",
                **setting_row_fields(run_setting),
            })
            continue

        als_runtime = float(row.get("als_runtime") or 0.0)
        method_als_runtimes[label].append(als_runtime)
        lengths: Dict[str, Optional[float]] = {endpoint: endpoint_interval_length(row, endpoint) for endpoint in ENDPOINT_SUFFIXES}
        coverages: Dict[str, Optional[int]] = {endpoint: endpoint_coverage_indicator(row, endpoint) for endpoint in ENDPOINT_SUFFIXES}
        for endpoint, length in lengths.items():
            if length is not None:
                method_lengths[label][endpoint].append(float(length))
        for endpoint, covered in coverages.items():
            if covered is not None:
                method_coverages[label][endpoint].append(int(covered))

        time_reported = solve_time_reported(row, float(run_setting["solve_time_limit"]))
        rows.append({
            "row_type": "replicate",
            "functional": run_setting["functional"],
            "experiment": "scalability_avg_len",
            "optimization_case": case["name"],
            "method": label,
            "mask_index": mask_idx,
            "data_seed": data_seed,
            "mask_seed": mask_seed,
            "matrix_completion_runtime_sec": als_runtime,
            "time_reported": time_reported,
            "time_limit_hit": str(row.get("lower_status", "")).upper() == "TIME_LIMIT" or str(row.get("upper_status", "")).upper() == "TIME_LIMIT",
            "objbound_interval_length": lengths["objbound"],
            "midpoint_interval_length": lengths["midpoint"],
            "incumbent_interval_length": lengths["incumbent"],
            "objbound_coverage_indicator": coverages["objbound"],
            "midpoint_coverage_indicator": coverages["midpoint"],
            "incumbent_coverage_indicator": coverages["incumbent"],
            "lower_status": row.get("lower_status"),
            "upper_status": row.get("upper_status"),
            "lower_runtime": row.get("lower_runtime"),
            "upper_runtime": row.get("upper_runtime"),
            "lower_abs_gap": endpoint_abs_gap(row, "lower"),
            "upper_abs_gap": endpoint_abs_gap(row, "upper"),
            "final_tolerance_gap": final_tolerance_gap(row),
            "lower_obj_bound": row.get("lower_obj_bound"),
            "upper_obj_bound": row.get("upper_obj_bound"),
            "lower_midpoint": row.get("lower_midpoint"),
            "upper_midpoint": row.get("upper_midpoint"),
            "lower_value": row.get("lower_value"),
            "upper_value": row.get("upper_value"),
            "true_functional": row.get("true_functional"),
            "plugin_functional": row.get("plugin_functional"),
            "gurobi_seed": row.get("gurobi_seed"),
            "upper_gurobi_seed": row.get("upper_gurobi_seed"),
            "subset_r_effective": row.get("subset_r"),
            "subset_r_requested": row.get("subset_r_requested"),
            "subset_r_input_mode": row.get("subset_r_input_mode"),
            "subset_r_fixed_requested": row.get("subset_r_fixed_requested"),
            "subset_r_fraction": row.get("subset_r_fraction"),
            "subset_r_fraction_computed": row.get("subset_r_fraction_computed"),
            "subset_r_fraction_max": row.get("subset_r_fraction_max"),
            "threads": run_setting.get("threads", 0),
            "solve_time_limit": run_setting.get("solve_time_limit"),
            "absolute_gap_tol": run_setting.get("absolute_gap_tol"),
            "relative_mip_gap": run_setting.get("relative_mip_gap"),
            **setting_row_fields(run_setting),
        })

    return rows, method_lengths, method_coverages, method_als_runtimes



def same_setting_value(left: object, right: object) -> bool:
    try:
        left_float = float(left)
        right_float = float(right)
        return math.isclose(left_float, right_float, rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(left) == str(right)


def row_matches_scalability_setting(row: Dict[str, object], setting: Dict[str, object]) -> bool:
    if str(row.get("experiment", "")) != "scalability_avg_len":
        return False
    if str(row.get("functional", "")) != str(setting.get("functional", "")):
        return False
    for key in ("n", "m", "group_columns_choice", "p_obs", "r_fraction", "n_sub", "data_rank"):
        if not same_setting_value(row.get(key, ""), setting.get(key, "")):
            return False
    for key in ("missing_type", "cmc_entry_scope"):
        if str(row.get(key, "")) != str(setting.get(key, "")):
            return False
    return True


def existing_scalability_replicate_rows(
    rows: Sequence[Dict[str, object]],
    setting: Dict[str, object],
    cases: Sequence[Dict[str, object]],
    methods: Sequence[Method],
) -> List[Dict[str, object]]:
    case_names = {str(case["name"]) for case in cases}
    labels = {method_label(method) for method in methods}
    return [
        dict(row)
        for row in rows
        if str(row.get("row_type", "")) == "replicate"
        and row_matches_scalability_setting(row, setting)
        and str(row.get("optimization_case", "")) in case_names
        and str(row.get("method", "")) in labels
    ]


def completed_scalability_masks(
    rows: Sequence[Dict[str, object]],
    cases: Sequence[Dict[str, object]],
    methods: Sequence[Method],
) -> set[int]:
    required = {(str(case["name"]), method_label(method)) for case in cases for method in methods}
    seen: Dict[int, set[Tuple[str, str]]] = {}
    for row in rows:
        try:
            mask_index = int(float(row.get("mask_index")))
        except (TypeError, ValueError):
            continue
        seen.setdefault(mask_index, set()).add((str(row.get("optimization_case", "")), str(row.get("method", ""))))
    return {mask_index for mask_index, got in seen.items() if required.issubset(got)}


def add_existing_scalability_metrics(
    rows: Sequence[Dict[str, object]],
    case_lengths: Dict[str, Dict[str, Dict[str, List[float]]]],
    case_coverages: Dict[str, Dict[str, Dict[str, List[int]]]],
    case_als_runtimes: Dict[str, Dict[str, List[float]]],
) -> None:
    for row in rows:
        case_name = str(row.get("optimization_case", ""))
        label = str(row.get("method", ""))
        if case_name not in case_lengths or label not in case_lengths[case_name]:
            continue
        als_runtime = row.get("matrix_completion_runtime_sec")
        if als_runtime not in (None, ""):
            try:
                case_als_runtimes[case_name][label].append(float(als_runtime))
            except (TypeError, ValueError):
                pass
        for endpoint in ENDPOINT_SUFFIXES:
            value = row.get(f"{endpoint}_interval_length")
            length: Optional[float]
            if value in (None, ""):
                length = endpoint_interval_length(row, endpoint)
            else:
                try:
                    length = float(value)
                except (TypeError, ValueError):
                    length = None
            if length is not None and math.isfinite(length):
                case_lengths[case_name][label][endpoint].append(length)
            covered = row.get(f"{endpoint}_coverage_indicator")
            if covered in (None, ""):
                coverage = endpoint_coverage_indicator(row, endpoint)
            else:
                try:
                    coverage = int(round(float(covered)))
                except (TypeError, ValueError):
                    coverage = None
            if coverage is not None:
                case_coverages[case_name][label][endpoint].append(int(coverage))

def run_scalability_mask_batch(
    setting: Dict[str, object],
    cases: Sequence[Dict[str, object]],
    methods: Sequence[Method],
    *,
    mask_idx: int,
    n_masks: int,
    tmpdir: Path,
    slot_queue: "queue.Queue[int]",
    threads_per_worker: int,
) -> Tuple[
    int,
    List[Dict[str, object]],
    Dict[str, List[Dict[str, object]]],
    Dict[str, Dict[str, Dict[str, List[float]]]],
    Dict[str, Dict[str, Dict[str, List[int]]]],
    Dict[str, Dict[str, List[float]]],
]:
    """Run all optimization cases for one mask sequentially in one parallel CPU slot."""
    slot = slot_queue.get()
    try:
        worker_setting = copy.deepcopy(setting)
        worker_setting["threads"] = int(threads_per_worker)
        labels = [method_label(method) for method in methods]
        rows_for_mask: List[Dict[str, object]] = []
        case_rows: Dict[str, List[Dict[str, object]]] = {str(case["name"]): [] for case in cases}
        case_lengths: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            str(case["name"]): {label: {endpoint: [] for endpoint in ENDPOINT_SUFFIXES} for label in labels}
            for case in cases
        }
        case_coverages: Dict[str, Dict[str, Dict[str, List[int]]]] = {
            str(case["name"]): {label: {endpoint: [] for endpoint in ENDPOINT_SUFFIXES} for label in labels}
            for case in cases
        }
        case_als_runtimes: Dict[str, Dict[str, List[float]]] = {
            str(case["name"]): {label: [] for label in labels}
            for case in cases
        }

        print("=" * 80, flush=True)
        print(
            f"mask start: {mask_idx + 1}/{n_masks} | n={worker_setting['n']} | m={worker_setting['m']} "
            f"| group_columns={worker_setting['group_columns_choice']} | worker_slot={slot} "
            f"| threads={threads_per_worker}",
            flush=True,
        )
        for case in cases:
            case_name = str(case["name"])
            setting_with_case = copy.deepcopy(worker_setting)
            setting_with_case["solve_time_limit"] = float(case["solve_time_limit"])
            setting_with_case["absolute_gap_tol"] = case.get("absolute_gap_tol")
            setting_with_case["relative_mip_gap"] = case.get("relative_mip_gap", 0.0)
            setting_with_case["optimization_case"] = case_name

            print(
                f"case start: {case_name} | mask={mask_idx + 1}/{n_masks} | "
                f"time_limit={setting_with_case['solve_time_limit']} | "
                f"abs_gap_tol={setting_with_case['absolute_gap_tol']} | worker_slot={slot}",
                flush=True,
            )
            rows, method_lengths, method_coverages, method_als_runtimes = collect_rows_for_case_mask(
                setting_with_case,
                case,
                methods,
                mask_idx=mask_idx,
                n_masks=n_masks,
                tmpdir=tmpdir,
            )
            rows_for_mask.extend(rows)
            case_rows[case_name].extend(rows)
            for label in labels:
                case_als_runtimes[case_name][label].extend(method_als_runtimes[label])
                for endpoint in ENDPOINT_SUFFIXES:
                    case_lengths[case_name][label][endpoint].extend(method_lengths[label][endpoint])
                    case_coverages[case_name][label][endpoint].extend(method_coverages[label][endpoint])
            print(
                f"case done: {case_name} | mask={mask_idx + 1}/{n_masks} | worker_slot={slot}",
                flush=True,
            )
        return mask_idx, rows_for_mask, case_rows, case_lengths, case_coverages, case_als_runtimes
    finally:
        slot_queue.put(slot)


def setting_row_fields(setting: Dict[str, object]) -> Dict[str, object]:
    return {
        "n": setting["n"],
        "m": setting["m"],
        "group_columns_choice": setting.get("group_columns_choice"),
        "group_columns": format_index_list(setting.get("group_columns", [])),
        "group_row_group_1": format_index_list(setting.get("group_row_group_1", [])),
        "group_row_group_2": format_index_list(setting.get("group_row_group_2", [])),
        "group_index_base": setting.get("group_index_base", 0),
        "missing_type": setting.get("missing_type", "homogeneous"),
        "cmc_entry_scope": setting.get("cmc_entry_scope", "functional"),
        "p_obs": setting.get("p_obs"),
        "r_mode": setting.get("r_mode"),
        "r_fraction": setting.get("r_fraction"),
        "n_sub": setting.get("n_sub"),
        "alpha": setting.get("alpha"),
        "data_rank": setting.get("data_rank"),
        "threads": setting.get("threads", 0),
    }


def summarize_rows(
    rows: Sequence[Dict[str, object]],
    method_lengths: Dict[str, Dict[str, List[float]]],
    method_coverages: Dict[str, Dict[str, List[int]]],
    method_als_runtimes: Dict[str, List[float]],
    *,
    setting: Dict[str, object],
    case: Dict[str, object],
    methods: Sequence[Method],
    n_masks: int,
) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    for method in methods:
        label = method_label(method)
        lengths = method_lengths[label]
        coverages = method_coverages[label]
        als_times = method_als_runtimes[label]
        if not any(lengths.values()) and not any(coverages.values()) and not als_times:
            continue
        replicate_rows = [row for row in rows if row.get("method") == label and row.get("row_type") == "replicate"]
        time_limit_hits = [row for row in replicate_rows if row.get("time_limit_hit")]
        subset_r_values = sorted({
            row["subset_r_effective"]
            for row in replicate_rows
            if row.get("subset_r_effective") not in (None, "")
        }, key=str)
        summaries.append({
            "row_type": "summary",
            "functional": setting["functional"],
            "experiment": "scalability_avg_len",
            "optimization_case": case["name"],
            "method": label,
            "N_mask": n_masks,
            "n_successful": len(replicate_rows),
            "time_limit_hit_count": len(time_limit_hits),
            "time_limit_hit_rate": (len(time_limit_hits) / float(n_masks)) if n_masks else None,
            "average_matrix_completion_runtime_sec": average_or_none(als_times),
            "minimum_matrix_completion_runtime_sec": min(als_times) if als_times else None,
            "maximum_matrix_completion_runtime_sec": max(als_times) if als_times else None,
            "average_objbound_interval_length": average_or_none(lengths["objbound"]),
            "average_midpoint_interval_length": average_or_none(lengths["midpoint"]),
            "average_incumbent_interval_length": average_or_none(lengths["incumbent"]),
            "objbound_coverage_rate": average_or_none(coverages["objbound"]),
            "midpoint_coverage_rate": average_or_none(coverages["midpoint"]),
            "incumbent_coverage_rate": average_or_none(coverages["incumbent"]),
            "objbound_n_covered": int(sum(coverages["objbound"])),
            "midpoint_n_covered": int(sum(coverages["midpoint"])),
            "incumbent_n_covered": int(sum(coverages["incumbent"])),
            "objbound_n_attempted": len(coverages["objbound"]),
            "midpoint_n_attempted": len(coverages["midpoint"]),
            "incumbent_n_attempted": len(coverages["incumbent"]),
            "objbound_coverage_standard_error": bernoulli_standard_error(coverages["objbound"]),
            "midpoint_coverage_standard_error": bernoulli_standard_error(coverages["midpoint"]),
            "incumbent_coverage_standard_error": bernoulli_standard_error(coverages["incumbent"]),
            # Normally this is one integer.  Preserve all values if it varies
            # across masks so the summary never hides the actual value used.
            "subset_r_effective": (
                subset_r_values[0] if len(subset_r_values) == 1
                else format_index_list(subset_r_values)
            ),
            "solve_time_limit": case["solve_time_limit"],
            "absolute_gap_tol": case.get("absolute_gap_tol"),
            "relative_mip_gap": case.get("relative_mip_gap"),
            **setting_row_fields(setting),
        })
    return summaries


def main() -> None:
    config = copy.deepcopy(RUN_CONFIG)
    workers = int(config.get("parallel_workers", 1))
    threads = int(config.get("gurobi_threads", 1))
    if workers < 1 or threads < 1:
        raise ValueError("parallel_workers and gurobi_threads must be positive")
    config["parallel_total_cores"] = workers * threads
    config.setdefault("projection_script", str(ROOT / "group_mean_difference_projection.py"))
    n_masks = int(config.get("N_mask", 1))
    if n_masks < 1:
        raise ValueError("N_mask must be at least 1")
    settings = expand_settings(config)
    cases = normalize_optimization_cases(config.get("optimization_cases", []))
    methods = list(METHODS)
    outdir = Path(str(config["outdir"])) if config.get("outdir") is not None else ROOT / "group_mean_difference_scalability_test_results"
    outdir.mkdir(parents=True, exist_ok=True)
    xlsx_path = outdir / f"{scalability_result_stem(config)}.xlsx"

    all_rows: List[Dict[str, object]] = deduplicate_rows(read_xlsx(xlsx_path))
    for setting in settings:
        setting["functional"] = config["functional"]
        setting["experiment"] = "scalability_avg_len"
        parallel_workers, threads_per_worker = simulation_parallel_config(setting)
        slot_queue: "queue.Queue[int]" = queue.Queue()
        for slot in range(parallel_workers):
            slot_queue.put(slot)
        print(
            f"scalability parallelism: workers={parallel_workers}, "
            f"threads_per_worker={threads_per_worker}, "
            f"total_threads={parallel_workers * threads_per_worker}",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="projection_scalability_") as tmp:
            tmpdir = Path(tmp)
            labels = [method_label(method) for method in methods]
            existing_rows = existing_scalability_replicate_rows(all_rows, setting, cases, methods)
            completed_masks = completed_scalability_masks(existing_rows, cases, methods)
            case_rows: Dict[str, List[Dict[str, object]]] = {
                str(case["name"]): [row for row in existing_rows if str(row.get("optimization_case", "")) == str(case["name"])]
                for case in cases
            }
            case_lengths: Dict[str, Dict[str, Dict[str, List[float]]]] = {
                str(case["name"]): {label: {endpoint: [] for endpoint in ENDPOINT_SUFFIXES} for label in labels}
                for case in cases
            }
            case_coverages: Dict[str, Dict[str, Dict[str, List[int]]]] = {
                str(case["name"]): {label: {endpoint: [] for endpoint in ENDPOINT_SUFFIXES} for label in labels}
                for case in cases
            }
            case_als_runtimes: Dict[str, Dict[str, List[float]]] = {
                str(case["name"]): {label: [] for label in labels}
                for case in cases
            }
            add_existing_scalability_metrics(existing_rows, case_lengths, case_coverages, case_als_runtimes)

            futures = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                for mask_idx in range(n_masks):
                    if mask_idx in completed_masks:
                        print(
                            f"Skipping completed scalability mask={mask_idx + 1}/{n_masks} | "
                            f"n={setting['n']} m={setting['m']} group_columns={setting['group_columns_choice']}",
                            flush=True,
                        )
                        continue
                    futures.append(
                        executor.submit(
                            run_scalability_mask_batch,
                            setting,
                            cases,
                            methods,
                            mask_idx=mask_idx,
                            n_masks=n_masks,
                            tmpdir=tmpdir,
                            slot_queue=slot_queue,
                            threads_per_worker=threads_per_worker,
                        )
                    )
                for future in futures:
                    _, rows, mask_case_rows, mask_case_lengths, mask_case_coverages, mask_case_als_runtimes = future.result()
                    all_rows.extend(rows)
                    all_rows = deduplicate_rows(all_rows)
                    for case in cases:
                        case_name = str(case["name"])
                        case_rows[case_name].extend(mask_case_rows[case_name])
                        for label in labels:
                            case_als_runtimes[case_name][label].extend(mask_case_als_runtimes[case_name][label])
                            for endpoint in ENDPOINT_SUFFIXES:
                                case_lengths[case_name][label][endpoint].extend(
                                    mask_case_lengths[case_name][label][endpoint]
                                )
                                case_coverages[case_name][label][endpoint].extend(
                                    mask_case_coverages[case_name][label][endpoint]
                                )

            for case in cases:
                case_name = str(case["name"])
                setting_with_case = copy.deepcopy(setting)
                setting_with_case["solve_time_limit"] = float(case["solve_time_limit"])
                setting_with_case["absolute_gap_tol"] = case.get("absolute_gap_tol")
                setting_with_case["relative_mip_gap"] = case.get("relative_mip_gap", 0.0)
                setting_with_case["optimization_case"] = case_name
                all_rows.extend(
                    summarize_rows(
                        case_rows[case_name],
                        case_lengths[case_name],
                        case_coverages[case_name],
                        case_als_runtimes[case_name],
                        setting=setting_with_case,
                        case=case,
                        methods=methods,
                        n_masks=n_masks,
                    )
                )
                all_rows = deduplicate_rows(all_rows)
            write_xlsx(xlsx_path, all_rows, sheet_name="scalability")

    all_rows = deduplicate_rows(all_rows)
    write_xlsx(xlsx_path, all_rows, sheet_name="scalability")
    print(f"Wrote {xlsx_path}", flush=True)


if __name__ == "__main__":
    main()
