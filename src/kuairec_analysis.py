#!/usr/bin/env python3
"""KuaiRec real-data coverage/length analysis across hypothesized ALS ranks.

The compared methods are fixed as ALS and MFCP-Full-grad.
Hypothesized ALS ranks and all run-level choices belong to RUN_CONFIG.  The
functional and groups are fixed:

    mean(age-41+ male x medical-care videos)
    - mean(age-41+ female x medical-care videos).

The completion matrix contains the 55 health videos (first-level category 16)
for users of every age who observed all 13 medical-care videos (second-level
category 179).  Only the functional groups are restricted to age 41+.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import math
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from projection_types import SCORE_CHOICES
from simulation_config import score_display_name


ROOT = Path(__file__).resolve().parent
REAL_DATA_DIR = ROOT.parent / "data"
PROJECTION_SCRIPT = ROOT / "group_mean_difference_projection.py"


def local_score_choices() -> set[str]:
    return {str(score) for score in SCORE_CHOICES}
ANALYSIS_FIRST_CATEGORY_ID = 16
FUNCTIONAL_SECOND_CATEGORY_ID = 179
FUNCTIONAL_AGE_RANGES = ("41-49", "50+")
REQUIRED_DATA_FILES = (
    "small_matrix.csv",
    "user_features_raw.csv",
    "kuairec_caption_category.csv",
)

METHOD_SCORES: Tuple[str, str] = ("ALS", "MFCP-Full-grad")

RUN_CONFIG: Dict[str, object] = {
    "small_matrix_csv": str(
        REAL_DATA_DIR / "KuaiRec" / "KuaiRec 2.0" / "data" / "small_matrix.csv"
    ),
    "user_features_raw_csv": str(
        REAL_DATA_DIR / "KuaiRec" / "KuaiRec 2.0" / "data" / "user_features_raw.csv"
    ),
    "category_csv": str(
        REAL_DATA_DIR / "KuaiRec" / "KuaiRec 2.0" / "data" / "kuairec_caption_category.csv"
    ),
    "outdir": str(ROOT.parent / "results" / "real_data"),
    "als_ranks": [1, 2, 3],
    "N": 500,  # Independent seed/missing-mask repetitions.
    "save_every": 1,  # Update results.xlsx and both PNGs after this many completed seeds.
    "p_obs": 0.98,
    "alpha": 0.10,
    "r_mode": "fraction",  # fixed or fraction
    "r": 10,
    "r_fraction": 1,
    "n_sub": 50,
    "calibration_split_ratio": 0.8,
    "grad_l2_t": 0.5,
    "entry_lower_bound": 0.0,
    "entry_upper_bound": 10.0,
    "mc_maxit": 30,
    "mc_tol": 1e-5,
    "interval_endpoint": "objbound",
    "seed": 12345,
    "solve_time_limit": 30.0,
    "absolute_gap_tol": 0.01,
    "relative_mip_gap": None,
    "parallel_workers": 4,
    "gurobi_threads": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two masks and ranks 2/3 with lightweight smoke-test scores.",
    )
    return parser.parse_args()


def analysis_cache_path() -> Path:
    return ROOT.parent / "data" / "kuairec_health_cache.npz"


def resolve_kuairec_data_dir(config: Dict[str, object]) -> Path:
    data_dir = Path(str(config["small_matrix_csv"])).expanduser().resolve().parent
    missing = [name for name in REQUIRED_DATA_FILES if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing KuaiRec files in {data_dir}: {', '.join(missing)}"
        )
    return data_dir


def category_video_ids(
    category_path: Path, *, level_column: str, category_id: int
) -> set[int]:
    """Return category video IDs while repairing source unquoted line breaks."""
    result: set[int] = set()
    with category_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for fields in reader:
            if len(fields) == 3:
                continuation = next(reader)
                if len(continuation) != 8:
                    raise ValueError(
                        f"Unexpected malformed category record near line {reader.line_num}"
                    )
                fields = (
                    fields[:2]
                    + [fields[2] + "\n" + continuation[0]]
                    + continuation[1:]
                )
            if len(fields) != len(header):
                raise ValueError(f"Malformed category record near line {reader.line_num}")
            row = dict(zip(header, fields))
            if row[level_column] == str(category_id):
                result.add(int(row["video_id"]))
    return result


def build_or_load_dataset_cache(
    small_matrix_path: Path,
    user_features_path: Path,
    category_path: Path,
) -> Dict[str, np.ndarray]:
    """Build the fixed KuaiRec health-category matrix and cache its metadata.

    The cache records selected users, videos, group rows, functional columns,
    and the original observation mask used before artificial masking.
    """
    cache_path = analysis_cache_path()
    source_mtime = max(
        small_matrix_path.stat().st_mtime,
        user_features_path.stat().st_mtime,
        category_path.stat().st_mtime,
    )
    required = {
        "X", "base_observed", "user_ids", "video_ids",
        "male_rows", "female_rows", "functional_columns",
        "row_group_order_version",
    }
    if cache_path.exists() and cache_path.stat().st_mtime >= source_mtime:
        with np.load(cache_path, allow_pickle=False) as data:
            cached = {key: np.asarray(data[key]) for key in data.files}
        if cached["X"].dtype == np.float64 and required.issubset(cached):
            return cached
        print("Rebuilding analysis cache for the fixed health/medical setting.")

    print(f"Building analysis cache from CSV: {small_matrix_path}")
    first_ids = category_video_ids(
        category_path,
        level_column="first_level_category_id",
        category_id=ANALYSIS_FIRST_CATEGORY_ID,
    )
    functional_ids = category_video_ids(
        category_path,
        level_column="second_level_category_id",
        category_id=FUNCTIONAL_SECOND_CATEGORY_ID,
    )
    ratings = pd.read_csv(
        small_matrix_path, usecols=["user_id", "video_id", "watch_ratio"]
    )
    available_video_ids = set(ratings["video_id"].unique())
    video_ids = np.asarray(sorted(first_ids & available_video_ids), dtype=np.int64)
    functional_video_ids = set(functional_ids) & set(video_ids)
    if video_ids.size != 55 or len(functional_video_ids) != 13:
        raise ValueError(
            f"Unexpected health categories: first={video_ids.size}, "
            f"functional={len(functional_video_ids)}"
        )

    features = pd.read_csv(
        user_features_path, usecols=["user_id", "gender", "age_range"]
    ).drop_duplicates("user_id").set_index("user_id")
    eligible_features = features[features["gender"].isin(["M", "F"])]
    functional_ratings = ratings[ratings["video_id"].isin(functional_video_ids)]
    observed_counts = functional_ratings.groupby("user_id")["video_id"].nunique()
    complete_user_ids = set(
        observed_counts[observed_counts.eq(len(functional_video_ids))].index
    )
    selected_features = eligible_features[
        eligible_features.index.isin(complete_user_ids)
    ].sort_index()
    user_ids_array = selected_features.index.to_numpy(dtype=np.int64)
    selected_ratings = ratings[
        ratings["user_id"].isin(user_ids_array) & ratings["video_id"].isin(video_ids)
    ]
    matrix = selected_ratings.pivot(index="user_id", columns="video_id", values="watch_ratio")
    matrix = matrix.reindex(index=user_ids_array, columns=video_ids)
    values = matrix.to_numpy(dtype=np.float64)
    base_observed = np.isfinite(values)
    X = np.nan_to_num(np.clip(values, 0.0, 10.0), nan=0.0)
    genders = selected_features["gender"].to_numpy()
    age_ranges = selected_features["age_range"].to_numpy()
    functional_age = np.isin(age_ranges, FUNCTIONAL_AGE_RANGES)
    male_rows = np.flatnonzero((genders == "M") & functional_age).astype(np.int64)
    female_rows = np.flatnonzero((genders == "F") & functional_age).astype(np.int64)
    functional_columns = np.asarray(
        [i for i, video_id in enumerate(video_ids) if int(video_id) in functional_video_ids],
        dtype=np.int64,
    )
    if X.shape != (1405, 55) or male_rows.size != 30 or female_rows.size != 36:
        raise ValueError(
            f"Unexpected fixed dataset: X={X.shape}, male={male_rows.size}, "
            f"female={female_rows.size}"
        )
    if functional_columns.size != 13 or np.any(
        ~base_observed[:, functional_columns]
    ):
        raise ValueError("All 13 functional columns must be observed for all selected users")

    cached = sex_grouped_cache({
        "X": X,
        "base_observed": base_observed,
        "user_ids": user_ids_array,
        "video_ids": video_ids,
        "male_rows": male_rows,
        "female_rows": female_rows,
        "functional_columns": functional_columns,
    })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cached)
    print(f"Wrote sex-grouped analysis cache: {cache_path}")
    return cached


def sex_grouped_cache(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Place the two functional groups first and keep their indices contiguous."""
    X = np.asarray(arrays["X"], dtype=float)
    base_observed = np.asarray(arrays["base_observed"], dtype=bool)
    male_rows = np.asarray(arrays["male_rows"], dtype=int)
    female_rows = np.asarray(arrays["female_rows"], dtype=int)
    if X.shape != base_observed.shape:
        raise ValueError("X and base_observed must have matching shapes")
    if np.intersect1d(male_rows, female_rows).size:
        raise ValueError("male_rows and female_rows must be disjoint")
    target_rows = np.concatenate([male_rows, female_rows])
    if target_rows.size != np.unique(target_rows).size:
        raise ValueError("male_rows and female_rows must not contain duplicates")
    if np.any(target_rows < 0) or np.any(target_rows >= X.shape[0]):
        raise ValueError("sex-group row indices are outside the cache")
    remaining_rows = np.setdiff1d(np.arange(X.shape[0], dtype=int), target_rows, assume_unique=False)
    row_order = np.concatenate([target_rows, remaining_rows])
    if row_order.size != X.shape[0]:
        raise RuntimeError("sex-group row ordering did not cover the cache")

    return {
        "X": X[row_order],
        "base_observed": base_observed[row_order],
        "user_ids": np.asarray(arrays["user_ids"])[row_order],
        "video_ids": np.asarray(arrays["video_ids"]),
        "male_rows": np.arange(male_rows.size, dtype=np.int64),
        "female_rows": np.arange(male_rows.size, male_rows.size + female_rows.size, dtype=np.int64),
        "functional_columns": np.asarray(arrays["functional_columns"], dtype=np.int64),
        "row_group_order_version": np.asarray(1, dtype=np.int8),
    }


def r_config_fragment(config: Dict[str, object]) -> str:
    mode = str(config.get("r_mode", "fixed")).strip().lower()
    if mode == "fixed":
        return f"r{compact_value(config['r'])}"
    if mode == "fraction":
        return f"rf{compact_value(config['r_fraction'])}"
    raise ValueError(f"r_mode must be 'fixed' or 'fraction', got {mode!r}")


def append_subset_r_argument(command: List[str], config: Dict[str, object]) -> None:
    mode = str(config.get("r_mode", "fixed")).strip().lower()
    if mode == "fixed":
        command.extend(["--subset-r", str(config["r"])])
        return
    if mode == "fraction":
        command.extend(["--subset-r-fraction", str(config["r_fraction"])])
        return
    raise ValueError(f"r_mode must be 'fixed' or 'fraction', got {mode!r}")


def validate_missingness_config(config: Dict[str, object]) -> None:
    p_obs = float(config["p_obs"])
    if not 0.0 < p_obs < 1.0:
        raise ValueError("p_obs must lie in (0, 1)")


def setting_specs(config: Dict[str, object]) -> List[Dict[str, object]]:
    p_obs = float(config["p_obs"])
    return [{"label": f"homogeneous_p{p_obs:g}".replace(".", "p")}]


def comma_indices(values: np.ndarray) -> str:
    return ",".join(str(int(value)) for value in values)


def compact_value(value: object) -> str:
    text = f"{value:g}" if isinstance(value, float) else str(value)
    return text.replace("-", "m").replace(".", "d")


def simulation_parallel_config(config: Dict[str, object]) -> Tuple[int, int]:
    workers = int(config.get("parallel_workers", 1))
    threads = int(config.get("gurobi_threads", 1))
    if workers < 1 or threads < 1:
        raise ValueError("parallel_workers and gurobi_threads must be positive")
    return workers, threads


def validate_configs(config: Dict[str, object]) -> None:
    supported_scores = local_score_choices()
    unknown = [score for score in METHOD_SCORES if score not in supported_scores]
    if unknown:
        raise ValueError(f"The fixed method score is unavailable: {unknown}")
    if not PROJECTION_SCRIPT.is_file():
        raise FileNotFoundError(f"Current projection runner was not found: {PROJECTION_SCRIPT}")
    ranks = [int(value) for value in config["als_ranks"]]  # type: ignore[arg-type]
    if not ranks or any(value < 1 for value in ranks):
        raise ValueError("RUN_CONFIG['als_ranks'] must contain positive integers")
    if int(config["N"]) < 1:
        raise ValueError("RUN_CONFIG['N'] must be positive")
    if int(config.get("save_every", 1)) < 1:
        raise ValueError("RUN_CONFIG['save_every'] must be positive")
    mode = str(config.get("r_mode", "fixed")).strip().lower()
    if mode == "fixed" and int(config["r"]) < 1:
        raise ValueError("r must be positive when r_mode='fixed'")
    if mode == "fraction" and not 0.0 < float(config["r_fraction"]) <= 1.0:
        raise ValueError("r_fraction must lie in (0, 1] when r_mode='fraction'")
    interval_endpoint = str(config.get("interval_endpoint", "objbound")).strip().lower()
    if interval_endpoint not in {"objbound", "midpoint", "incumbent"}:
        raise ValueError("interval_endpoint must be objbound, midpoint, or incumbent")
    config["interval_endpoint"] = interval_endpoint
    for name in ("absolute_gap_tol", "relative_mip_gap"):
        value = config.get(name)
        if value is not None and float(value) < 0.0:
            raise ValueError(f"{name} must be nonnegative or None")
    calibration_ratio = float(config.get("calibration_split_ratio", 0.5))
    if not 0.0 <= calibration_ratio <= 1.0:
        raise ValueError("calibration_split_ratio must lie in [0, 1]")


def run_one_interval(
    *,
    config: Dict[str, object],
    dataset_cache: Path,
    groups: Dict[str, np.ndarray],
    score: str,
    als_rank: int,
    seed_index: int,
    replicate_seed: int,
    setting: Dict[str, object],
    temporary_dir: Path,
    threads_per_worker: int,
) -> Dict[str, object]:
    """Run one real-data method/rank/seed interval in an isolated subprocess."""
    run_stem = f"score-{score}_rank-{als_rank}_seed-{replicate_seed:04d}"
    csv_path = temporary_dir / f"{run_stem}.csv"

    command = [
        str(config["python_exe"]),
        str(PROJECTION_SCRIPT),
        "--real-data-npz", str(dataset_cache),
        "--score", score,
        "--als-rank", str(als_rank),
        "--missing-type", "homogeneous",
        "--p-obs", str(config["p_obs"]),
        "--n-sub", str(config["n_sub"]),
        "--alpha", str(config["alpha"]),
        "--calibration-split-ratio", str(config.get("calibration_split_ratio", 0.5)),
        "--grad-l2-t", str(config["grad_l2_t"]),
        "--entry-lower-bound", str(config["entry_lower_bound"]),
        "--entry-upper-bound", str(config["entry_upper_bound"]),
        "--mc-maxit", str(config["mc_maxit"]),
        "--mc-tol", str(config["mc_tol"]),
        "--mask-seed", str(replicate_seed),
        "--data-seed", str(replicate_seed),
        "--split-seed", str(replicate_seed),
        "--cal-subset-seed", str(replicate_seed),
        "--sample-subset-seed", str(replicate_seed),
        "--rand-threshold-seed", str(replicate_seed),
        "--interval-endpoint", str(config["interval_endpoint"]),
        "--solve-time-limit", str(config["solve_time_limit"]),
        "--threads", str(threads_per_worker),
        "--gurobi-seed-list", str(replicate_seed),
        "--cmc-entry-scope", "functional",
        "--group-row-group-1", comma_indices(groups["male_rows"]),
        "--group-row-group-2", comma_indices(groups["female_rows"]),
        "--group-columns", comma_indices(groups["functional_columns"]),
        "--group-index-base", "0",
        "--shared-cache-dir", str(temporary_dir / "completion_cache"),
        "--csv", str(csv_path),
    ]
    if config.get("absolute_gap_tol") is not None:
        command.extend(["--absolute-gap-tol", str(config["absolute_gap_tol"])])
    if config.get("relative_mip_gap") is not None:
        command.extend(["--relative-mip-gap", str(config["relative_mip_gap"])])
    append_subset_r_argument(command, config)

    # Stream the projection process live.  The result CSV stays in the
    # temporary directory only until this worker has read its single row.
    tail: deque[str] = deque(maxlen=30)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    if process.stdout is None:
        raise RuntimeError("Failed to capture projection-process output")
    for line in process.stdout:
        print(line, end="", flush=True)
        tail.append(line.rstrip("\r\n"))
    returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(f"Interval run failed: {run_stem}\n" + "\n".join(tail))

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        result = next(csv.DictReader(f))
    if str(result.get("status", "")).strip().lower() == "skipped":
        raise RuntimeError(
            f"Interval run was skipped: {run_stem}; "
            f"reason={result.get('skip_reason')}, ncal={result.get('ncal')}, q={result.get('q')}. "
            "For MFCP-Full-* scores with alpha=0.1, increase p_obs (0.96 is recommended) "
            "so enough full-size calibration blocks are available."
        )
    def optional_float(key: str) -> Optional[float]:
        try:
            value = float(result[key])
        except (KeyError, TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    lower = float(result["lower_bound"])
    upper = float(result["upper_bound"])
    truth = float(result["true_functional"])
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise ValueError(f"Invalid interval for {run_stem}: [{lower}, {upper}]")
    lower_value, upper_value = optional_float("lower_value"), optional_float("upper_value")
    lower_midpoint, upper_midpoint = optional_float("lower_midpoint"), optional_float("upper_midpoint")
    lower_obj_bound, upper_obj_bound = optional_float("lower_obj_bound"), optional_float("upper_obj_bound")

    def interval_length_for(endpoint_lower: Optional[float], endpoint_upper: Optional[float]) -> Optional[float]:
        if endpoint_lower is None or endpoint_upper is None:
            return None
        return endpoint_upper - endpoint_lower

    lower_runtime = optional_float("lower_runtime")
    upper_runtime = optional_float("upper_runtime")
    total_runtime = (
        lower_runtime + upper_runtime
        if lower_runtime is not None and upper_runtime is not None
        else None
    )
    lower_status = str(result.get("lower_status", ""))
    upper_status = str(result.get("upper_status", ""))
    return {
        "method": score_display_name(score),
        "score": score,
        "als_rank": als_rank,
        "seed_index": seed_index,
        "seed": replicate_seed,
        "missing_type": "homogeneous",
        "true_functional": truth,
        "lower": lower,
        "upper": upper,
        "coverage_indicator": int(lower <= truth <= upper),
        "interval_length": upper - lower,
        "incumbent_interval_length": interval_length_for(lower_value, upper_value),
        "midpoint_interval_length": interval_length_for(lower_midpoint, upper_midpoint),
        "objbound_interval_length": interval_length_for(lower_obj_bound, upper_obj_bound),
        "lower_status": lower_status,
        "upper_status": upper_status,
        "lower_runtime": lower_runtime,
        "upper_runtime": upper_runtime,
        "total_runtime": total_runtime,
        "time_limit_indicator": int(
            lower_status.upper() == "TIME_LIMIT" or upper_status.upper() == "TIME_LIMIT"
        ),
    }


def save_metric_plot(
    summary: pd.DataFrame,
    *,
    metric: str,
    y_label: str,
    path: Path,
) -> None:
    plot_summary = summary.loc[summary["als_rank"] <= 16]
    with plt.rc_context(
        {
            "font.size": 24,
            "axes.labelsize": 28,
            "xtick.labelsize": 24,
            "ytick.labelsize": 24,
            "legend.fontsize": 28,
        }
    ):
        fig, axis = plt.subplots(figsize=(10.625, 6.25))
        for method, frame in plot_summary.groupby("method", sort=False):
            ordered = frame.sort_values("als_rank")
            axis.plot(
                ordered["als_rank"],
                ordered[metric],
                marker="o",
                linewidth=1.8,
                markersize=5,
                label=str(method),
            )
        if metric == "average_coverage":
            axis.axhline(0.9, color="red", linestyle="--", linewidth=1.5, zorder=1)
            coverage_ticks = np.unique(np.append(axis.get_yticks(), 1.0))
            axis.set_yticks(coverage_ticks)
        ranks = sorted(int(value) for value in plot_summary["als_rank"].unique())
        axis.set_xlabel("Hypothesized ALS rank", labelpad=10)
        axis.set_ylabel(y_label, labelpad=10)
        axis.set_xticks(ranks)
        axis.set_xticklabels([str(rank) for rank in ranks])
        axis.grid(True, axis="both", alpha=0.3)
        if metric not in {"average_interval_length", "average_total_runtime"}:
            axis.legend(loc="best")
        fig.tight_layout()
        fig.savefig(path, dpi=192)
        plt.close(fig)


def save_setting_outputs(
    rows: List[Dict[str, object]],
    setting_dir: Path,
) -> None:
    raw = pd.DataFrame(rows).sort_values(["seed_index", "als_rank", "method"])
    truths = raw["true_functional"].to_numpy(dtype=float)
    if not np.allclose(truths, truths[0], rtol=0.0, atol=1e-12):
        raise ValueError("The true functional changed across masks/ranks")

    summary = (
        raw.groupby(["method", "als_rank"], as_index=False)
        .agg(
            average_coverage=("coverage_indicator", "mean"),
            average_interval_length=("interval_length", "mean"),
            average_incumbent_interval_length=("incumbent_interval_length", "mean"),
            average_midpoint_interval_length=("midpoint_interval_length", "mean"),
            average_objbound_interval_length=("objbound_interval_length", "mean"),
            average_lower_runtime=("lower_runtime", "mean"),
            average_upper_runtime=("upper_runtime", "mean"),
            average_total_runtime=("total_runtime", "mean"),
            time_limit_proportion=("time_limit_indicator", "mean"),
            N_seed=("seed", "count"),
            true_functional=("true_functional", "first"),
        )
        .sort_values(["method", "als_rank"])
    )
    with pd.ExcelWriter(setting_dir / "results.xlsx", engine="openpyxl") as writer:
        raw.to_excel(writer, index=False, sheet_name="replicates")
        summary.to_excel(writer, index=False, sheet_name="summary")
    save_metric_plot(
        summary,
        metric="average_coverage",
        y_label="Empirical coverage",
        path=setting_dir / "empirical_coverage_by_als_rank.png",
    )
    save_metric_plot(
        summary,
        metric="average_interval_length",
        y_label="Average interval length",
        path=setting_dir / "mean_interval_length_by_als_rank.png",
    )
    print(summary.to_string(index=False))


def configure_console_streams() -> None:
    """Ensure streamed projection logs can be printed on Windows consoles."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def run_analysis(config: Dict[str, object]) -> None:
    """Execute the KuaiRec coverage and interval-length study from a config.

    The routine validates the downloaded files, builds the analysis cache, and
    evaluates each requested ALS rank and method across missingness seeds.
    """
    configure_console_streams()
    validate_configs(config)
    data_dir = resolve_kuairec_data_dir(config)
    small_matrix_path = data_dir / "small_matrix.csv"
    user_features_path = data_dir / "user_features_raw.csv"
    category_path = data_dir / "kuairec_caption_category.csv"
    config["small_matrix_csv"] = str(small_matrix_path)
    config["user_features_raw_csv"] = str(user_features_path)
    config["category_csv"] = str(category_path)
    print(f"KuaiRec data directory: {data_dir}", flush=True)
    arrays = build_or_load_dataset_cache(small_matrix_path, user_features_path, category_path)
    cache_path = analysis_cache_path()
    groups = {
        "male_rows": arrays["male_rows"],
        "female_rows": arrays["female_rows"],
        "functional_columns": arrays["functional_columns"],
    }
    X = arrays["X"]
    config["n"], config["m"] = int(X.shape[0]), int(X.shape[1])
    validate_missingness_config(config)
    functional_columns = arrays["functional_columns"].astype(int)
    males = arrays["male_rows"].astype(int)
    females = arrays["female_rows"].astype(int)
    true_functional = float(
        X[np.ix_(males, functional_columns)].mean()
        - X[np.ix_(females, functional_columns)].mean()
    )
    print(
        f"Fixed dataset: X={X.shape}; functional age=41+, "
        f"male={len(males)}, female={len(females)}, "
        f"medical_care={len(functional_columns)}, true functional={true_functional:.10f}"
    )

    outdir = Path(str(config["outdir"])).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    ranks = [int(value) for value in config["als_ranks"]]  # type: ignore[arg-type]
    n_seeds = int(config["N"])
    parallel_workers, threads_per_worker = simulation_parallel_config(config)
    print(
        f"real-data parallelism: workers={parallel_workers}, threads_per_worker={threads_per_worker}, "
        f"total_threads={parallel_workers * threads_per_worker}",
        flush=True,
    )

    for setting in setting_specs(config):
        label = str(setting["label"])
        setting_dir = outdir / label
        setting_dir.mkdir(parents=True, exist_ok=True)
        rows: List[Dict[str, object]] = []
        def run_one_seed(seed_index: int) -> List[Dict[str, object]]:
            replicate_seed = int(config["seed"]) + seed_index
            with tempfile.TemporaryDirectory(prefix=f"kuairec_seed_{replicate_seed}_") as temporary_dir_name:
                temporary_dir = Path(temporary_dir_name)
                seed_rows: List[Dict[str, object]] = []
                for rank in ranks:
                    for score in METHOD_SCORES:
                        seed_rows.append(
                            run_one_interval(
                                config=config,
                                dataset_cache=cache_path,
                                groups=groups,
                                score=score,
                                als_rank=rank,
                                seed_index=seed_index,
                                replicate_seed=replicate_seed,
                                setting=setting,
                                temporary_dir=temporary_dir,
                                threads_per_worker=threads_per_worker,
                            )
                        )
                return seed_rows

        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            futures = {
                executor.submit(run_one_seed, seed_index): seed_index
                for seed_index in range(n_seeds)
            }
            for completed_count, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                seed_index = futures[future]
                seed_rows = future.result()
                rows.extend(seed_rows)
                save_every = int(config.get("save_every", 1))
                if completed_count % save_every == 0 or completed_count == n_seeds:
                    save_setting_outputs(rows, setting_dir)
                    print(
                        f"[{label}] {completed_count}/{n_seeds} seeds complete: "
                        f"seed={int(config['seed']) + seed_index}; updated results.xlsx and both PNGs",
                        flush=True,
                    )


def main() -> None:
    configure_console_streams()
    args = parse_args()
    config = dict(RUN_CONFIG)
    config["python_exe"] = sys.executable
    if args.smoke:
        config.update(
            {
                "als_ranks": [2, 3],
                "N": 2,
                "p_obs": 0.995,
                "r_mode": "fixed",
                "r": 5,
                "n_sub": 3,
                "mc_maxit": 3,
                "outdir": str(ROOT.parent / "results" / "real_data_smoke"),
                "parallel_workers": 2,
                "gurobi_threads": 2,
                "solve_time_limit": 30.0,
            }
        )
    run_analysis(config)


if __name__ == "__main__":
    main()
