#!/usr/bin/env python3
"""Joint simulation runner for the group mean/variance disk confidence region."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import math
import queue
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import simulation as standard
from simulation_config import (
    Method, add_interval_endpoint_argument, compact_value, interval_endpoint_mode,
    is_heterogeneous, iter_one_varying, method_label, method_rank_suffix,
    missingness_suffix, noise_model_suffix, r_axis_name_fragment,
)
from simulation_process import (
    install_interrupt_handlers,
    run_simulation_replicate_batch,
    simulation_parallel_config,
)
from simulation_reports import plot_points_or_boxplot, read_xlsx, to_float, write_xlsx


ROOT = Path(__file__).resolve().parent
FUNCTIONAL = "group_mean_var"
SIMULATION_EXPERIMENT = "simulation_vector"

RUN_CONFIG: Dict[str, object] = {
    "python_exe": sys.executable,
    "projection_script": str(ROOT / "group_mean_var_projection.py"),
    "outdir": None,
    "N": 200,
    "save_every": 1,  # Write XLSX and both PNGs after this many completed seeds.
    "n": 500,
    "m": 500,
    "p_obs": [0.8, 0.98],
    "missing_type": "homogeneous",
    "hetero_model": "logistic",
    "logistic_tau": [2.0, 4.0],
    "logistic_hetero_a": 0.25,
    "MLE_lambda": 1.0,
    "r_mode": "fraction",
    "r": 10,
    "r_fraction": 0.8,
    "n_sub": 20,
    "alpha": 0.1,
    "calibration_split_ratio": 0.8,
    "data_rank": 20,
    "mc_maxit": 30,
    "mc_tol": 1e-5,
    "entry_lower_bound": -10.0,
    "entry_upper_bound": 10.0,
    "noise_model": ("gaussian", 0.1, None),
    "interval_endpoint": "objbound",  # Selected disk radius: incumbent, midpoint, or ObjBound.
    "solve_time_limit": 60.0,
    "absolute_gap_tol": 1e-5,
    "relative_mip_gap": None,
    "optimization_by_p_obs": {
        0.8: {"solve_time_limit": 300.0, "absolute_gap_tol": 0.01, "relative_mip_gap": None},
        0.98: {"solve_time_limit": 60.0, "absolute_gap_tol": 1e-5, "relative_mip_gap": None},
    },
    "seed": 12345,
    "parallel_workers": 5,
    "gurobi_threads": 8,
    "mip_focus": 3,
    "numeric_focus": 2,
    "obbt": 2,
    "cmc_entry_scope": "functional",
    "group_row_group_1": list(range(0, 25)),
    "group_row_group_2": list(range(25, 50)),
    "group_columns": list(range(0, 10)),
    "group_index_base": 0,
}

# Base box region plus randomized majority-vote CMC with max/l2 scores.
METHODS: List[Tuple[str, Optional[float], Optional[float], int]] = [
    ("Bound", None, None, 20),
    ("MFCP-Maj-max", None, None, 20),
    ("MFCP-Maj-l2", None, None, 20),
    ("CMC-Bonf", None, None, 20),
    ("MFCP-Full-max", None, None, 20),
    ("MFCP-Full-l2", None, None, 20),
    ("MFCP-Maj-max", None, None, 40),
    ("MFCP-Maj-l2", None, None, 40),
    ("CMC-Bonf", None, None, 40),
    ("MFCP-Full-max", None, None, 40),
    ("MFCP-Full-l2", None, None, 40),
]


def vector_method_label(method: Method) -> str:
    return method_label(method)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--cmc-entry-scope", choices=("full", "functional"), default=None)
    add_interval_endpoint_argument(parser)
    return parser.parse_args(argv)


def normalize_config(config: Dict[str, object]) -> Dict[str, object]:
    # Reuse the scalar runner's validation without registering this vector-only
    # functional in simulation.py or simulation_joint.py.
    validation = dict(config)
    validation["functional"] = "group_var_difference"
    validation.setdefault("output_mode", "avg_len")
    validation.setdefault("N_data", 1)
    validation.setdefault("N_mask", 1)
    validation.setdefault("N_len", 1)
    cfg = standard.normalize_config(validation)
    cfg["functional"] = FUNCTIONAL
    cfg["projection_script"] = str(ROOT / "group_mean_var_projection.py")
    cfg["outdir"] = str(config.get("outdir") or (ROOT / "vector_simulation_results"))
    cfg["N"] = int(config.get("N", 1))
    if cfg["N"] < 1:
        raise ValueError("N must be >= 1")
    cfg["save_every"] = int(config.get("save_every", 1))
    if cfg["save_every"] < 1:
        raise ValueError("save_every must be >= 1")
    workers = int(config.get("parallel_workers", 1))
    threads = int(config.get("gurobi_threads", 1))
    if workers < 1 or threads < 1:
        raise ValueError("parallel_workers and gurobi_threads must be positive")
    cfg["parallel_workers"] = workers
    cfg["parallel_total_cores"] = workers * threads
    raw_optimization_by_p_obs = config.get("optimization_by_p_obs")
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
    return cfg


def with_p_obs_optimization_settings(setting: Dict[str, object]) -> Dict[str, object]:
    settings_by_p_obs = setting.get("optimization_by_p_obs")
    if settings_by_p_obs is None:
        return setting
    p_obs = float(setting["p_obs"])
    matched = next(
        (solver_settings for configured_p_obs, solver_settings in settings_by_p_obs.items()
         if math.isclose(float(configured_p_obs), p_obs, rel_tol=0.0, abs_tol=1e-12)),
        None,
    )
    if matched is None:
        raise ValueError(f"No optimization_by_p_obs setting was provided for p_obs={p_obs}")
    resolved = dict(setting)
    resolved.update(matched)
    return resolved


def _radius(value: object) -> Optional[float]:
    parsed = to_float(value)
    return parsed if parsed is not None and parsed >= 0.0 else None


def _coverage(row: Dict[str, object], endpoint: str) -> Optional[int]:
    value = to_float(row.get(f"{endpoint}_coverage_indicator"))
    return None if value is None else int(bool(round(value)))


def _summary_rows(
    setting: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    workers: int,
    threads_per_worker: int,
) -> List[Dict[str, object]]:
    output = [dict(row) for row in rows]
    for method in METHODS:
        label = vector_method_label(method)
        method_rows = [row for row in rows if row.get("method") == label]
        values = lambda key: [x for x in (to_float(row.get(key)) for row in method_rows) if x is not None]
        selected = values("radius")
        coverage = [_coverage(row, str(setting["interval_endpoint"])) for row in method_rows]
        coverage = [x for x in coverage if x is not None]
        summary = {
            "row_type": "summary", "functional": FUNCTIONAL, "experiment": SIMULATION_EXPERIMENT,
            "method": label, "N": int(setting["N"]), "region_radius_mode": interval_endpoint_mode(setting),
            "average_radius": (sum(selected) / len(selected)) if selected else None,
            "average_incumbent_radius": (sum(values("incumbent_radius")) / len(values("incumbent_radius"))) if values("incumbent_radius") else None,
            "average_midpoint_radius": (sum(values("midpoint_radius")) / len(values("midpoint_radius"))) if values("midpoint_radius") else None,
            "average_objbound_radius": (sum(values("objbound_radius")) / len(values("objbound_radius"))) if values("objbound_radius") else None,
            "coverage_rate": (sum(coverage) / len(coverage)) if coverage else None,
            "n_covered": sum(coverage), "n_attempted": len(coverage),
            "incumbent_coverage_rate": _mean(values("incumbent_coverage_indicator")),
            "midpoint_coverage_rate": _mean(values("midpoint_coverage_indicator")),
            "objbound_coverage_rate": _mean(values("objbound_coverage_indicator")),
            "average_radius_runtime": _mean(values("radius_runtime")),
            "time_limit_hit_rate": _mean([int(str(row.get("radius_status", "")).upper() == "TIME_LIMIT") for row in method_rows]),
            "cmc_missing_count_mean": _mean(values("cmc_missing_count")),
            "subset_r_effective_mean": _mean(values("subset_r")),
            "parallel_workers": workers, "parallel_total_cores": int(setting["parallel_total_cores"]),
            "threads_per_worker": threads_per_worker, "threads": threads_per_worker,
            **{key: value for key, value in setting.items() if key not in ("projection_script", "python_exe")},
        }
        output.append(summary)
    return output


def _mean(values: Sequence[float]) -> Optional[float]:
    return (sum(float(x) for x in values) / len(values)) if values else None


def _write_outputs(
    outdir: Path,
    base_name: str,
    setting: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    workers: int,
    threads_per_worker: int,
) -> None:
    output = _summary_rows(setting, rows, workers, threads_per_worker)
    xlsx_path = outdir / f"{base_name}.xlsx"
    write_xlsx(xlsx_path, output, sheet_name="vector_simulation")
    radius_values = {
        vector_method_label(method): [float(v) for v in (to_float(row.get("radius")) for row in rows if row.get("method") == vector_method_label(method)) if v is not None]
        for method in METHODS
    }
    coverage_values = {
        vector_method_label(method): [int(v) for v in (_coverage(row, interval_endpoint_mode(setting)) for row in rows if row.get("method") == vector_method_label(method)) if v is not None]
        for method in METHODS
    }
    plot_points_or_boxplot(outdir / f"{base_name}_radius_by_method.png", "", "Mean radius", radius_values, boxplot=(int(setting["N"]) > 1))
    plot_points_or_boxplot(outdir / f"{base_name}_coverage_by_method.png", "", "Empirical coverage", coverage_values, boxplot=False, target=1.0 - float(setting["alpha"]), coverage_scale=True)


def run_setting(setting: Dict[str, object]) -> None:
    workers, threads_per_worker = simulation_parallel_config(setting)
    outdir = Path(str(setting["outdir"]))
    outdir.mkdir(parents=True, exist_ok=True)
    pobs = "" if is_heterogeneous(setting) else f"_pobs_{compact_value(setting['p_obs'])}"
    base_name = (
        f"group_mean_var_joint_simulation_n_{compact_value(setting['n'])}"
        f"{method_rank_suffix(METHODS)}_m_{compact_value(setting['m'])}{pobs}"
        f"{r_axis_name_fragment(setting, 'single')}_nsub_{compact_value(setting['n_sub'])}"
        f"_N_{compact_value(setting['N'])}_alpha_{compact_value(setting['alpha'])}"
        f"{missingness_suffix(setting)}_radius_{interval_endpoint_mode(setting)}"
        f"_workers_{workers}_totalcores_{compact_value(setting['parallel_total_cores'])}"
        f"_threadsperworker_{threads_per_worker}{noise_model_suffix(setting)}"
    )
    existing = [row for row in read_xlsx(outdir / f"{base_name}.xlsx") if row.get("row_type") == "replicate"]
    rows = [row for row in existing if all(row.get(key) not in (None, "") for key in ("radius", "objbound_radius", "coverage_indicator"))]
    done = {int(float(row["replicate_index"])) for row in rows}
    slots: "queue.Queue[int]" = queue.Queue()
    for slot in range(workers):
        slots.put(slot)
    print(f"vector simulation parallelism: workers={workers}, threads_per_worker={threads_per_worker}, total_threads={workers * threads_per_worker}", flush=True)
    output_labels = {method_label(method): vector_method_label(method) for method in METHODS}
    with tempfile.TemporaryDirectory(prefix="vector_projection_simulation_") as tmp, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for replicate_index in range(int(setting["N"])):
            if replicate_index in done:
                continue
            seed = int(setting["seed"]) + replicate_index
            replicate_setting = dict(setting)
            replicate_setting.update({"split_seed": seed, "cal_subset_seed": seed, "sample_subset_seed": seed, "rand_threshold_seed": seed, "gurobi_seed_list": str(seed)})
            future = executor.submit(run_simulation_replicate_batch, replicate_setting, METHODS, data_seed=seed, mask_seed=seed, tmpdir=Path(tmp), slot_queue=slots, threads_per_worker=threads_per_worker)
            futures[future] = (replicate_index, seed)
        for completed_now, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            replicate_index, seed = futures[future]
            for raw_label, result in future.result():
                label = output_labels[raw_label]
                radius = _radius(result.get("radius"))
                rows.append({
                    **result, "row_type": "replicate", "functional": FUNCTIONAL, "experiment": SIMULATION_EXPERIMENT,
                    "method": label, "replicate_index": replicate_index, "data_seed": seed, "mask_seed": seed,
                    "radius": radius, "coverage_indicator": _coverage(result, interval_endpoint_mode(setting)),
                    "region_radius_mode": interval_endpoint_mode(setting),
                    **{key: value for key, value in setting.items() if key not in ("projection_script", "python_exe")},
                    "threads": threads_per_worker,
                })
            completed_total = len({int(float(row["replicate_index"])) for row in rows})
            save_every = int(setting["save_every"])
            if completed_total % save_every == 0 or completed_now == len(futures):
                _write_outputs(outdir, base_name, setting, rows, workers, threads_per_worker)
                print(f"Updated vector Excel and radius/coverage PNG after {completed_total}/{setting['N']} completed seeds", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    install_interrupt_handlers()
    args = parse_args(argv)
    config = copy.deepcopy(RUN_CONFIG)
    for key in ("N", "save_every", "cmc_entry_scope", "interval_endpoint"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config = normalize_config(config)
    varying = standard.varying_key(config)
    for setting in iter_one_varying(config, varying):
        run_setting(with_p_obs_optimization_settings(setting))


if __name__ == "__main__":
    main()
