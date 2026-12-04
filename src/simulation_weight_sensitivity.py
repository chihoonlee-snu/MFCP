#!/usr/bin/env python3
"""Assess heterogeneous conformal-weight sensitivity to propensity temperature."""

from __future__ import annotations

import argparse
import copy
import math
import queue
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import simulation as standard
import simulation_config
import simulation_joint as joint
import simulation_process
import simulation_reports
from simulation_config import Method, add_interval_endpoint_argument


ROOT = Path(__file__).resolve().parent
WeightedMethod = Tuple[str, str, Optional[float], Optional[float], int]
_base_method_label = simulation_config.method_label
_base_diagnostic_summary = joint.diagnostic_summary

# These choices define this script and are intentionally not user-configurable.
_FIXED_EXPERIMENT_CONFIG: Dict[str, object] = {
    "functional": "group_mean_difference",
    "cmc_entry_scope": "functional",
    "missing_type": "heterogeneous",
    "hetero_model": "logistic",
    # Required by the shared simulation machinery but unused by logistic
    # heterogeneous generation and full-subset CMC, respectively.
    "p_obs": 0.5,
    "r_mode": "fixed",
    "r": 1,
    "r_fraction": None,
    "n_sub": 1,
}


RUN_CONFIG: Dict[str, object] = {
    "python_exe": sys.executable,
    "outdir": None,
    "stop_on_error": True,
    "interval_endpoint": "midpoint",
    "N": 200,
    "save_every": 10,
    "n": 500,
    "m": 500,
    "data_rank": 20,
    "als_rank": 20,
    "noise_model": ("gaussian", 0.1, None),
    "entry_lower_bound": -10.0,
    "entry_upper_bound": 10.0,
    "logistic_tau": [4.0, 4.5, 5.0],
    "logistic_hetero_a": 0.5,
    "MLE_lambda": 1.0,
    "alpha": 0.1,
    "seed": 12345,
    "calibration_split_ratio": 0.8,
    "seed_time_limit": None,
    "solve_time_limit": 60.0,
    "absolute_gap_tol": None,
    "relative_mip_gap": None,
    "parallel_workers": 4,
    "gurobi_threads": 1,
    "mip_focus": 3,
    "numeric_focus": 2,
    "obbt": 2,
    "group_row_group_1": list(range(0, 25)),
    "group_row_group_2": list(range(25, 50)),
    "group_columns": list(range(0, 10)),
    "group_index_base": 0,
    # kappa=0 gives homogeneous weights; kappa=1 reproduces the estimated
    # propensity weights; kappa>1 intentionally overstates heterogeneity.
    "kappa_values": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
}


def weighted_method_label(method: Sequence[object]) -> str:
    score, source, ridge_lambda, score_parameter, als_rank = method
    base_label = _base_method_label((score, ridge_lambda, score_parameter, als_rank))
    if str(score).strip().lower() == "Bound":
        return base_label
    return f"{base_label} [{source} weights]"


def internal_method(method: Sequence[object]) -> Method:
    score, _, ridge_lambda, score_parameter, als_rank = method
    return str(score), ridge_lambda, score_parameter, int(als_rank)


def configured_methods(config: Dict[str, object]) -> List[WeightedMethod]:
    raw_kappas = config.get("kappa_values", [])
    kappas = [float(value) for value in raw_kappas]  # type: ignore[union-attr]
    if not kappas:
        raise ValueError("kappa_values must contain at least one value")
    if any(not math.isfinite(kappa) or kappa < 0.0 for kappa in kappas):
        raise ValueError("kappa_values must be finite and nonnegative")
    if len(set(kappas)) != len(kappas):
        raise ValueError("kappa_values must not contain duplicates")
    als_rank = int(config["als_rank"])
    methods: List[WeightedMethod] = [("MFCP-Full-grad", "true", None, None, als_rank)]
    methods.extend(
        ("MFCP-Full-grad", f"kappa={kappa:g}", None, None, als_rank)
        for kappa in kappas
    )
    return methods


def run_weight_replicate_batch(
    setting: Dict[str, object],
    methods: Sequence[WeightedMethod],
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
        # Keep Bound internal: full CMC can reuse it exactly when q = infinity,
        # but sensitivity outputs should contain only MFCP-Full-grad methods.
        baseline_result = simulation_process.run_projection(
            worker_setting,
            ("Bound", None, None, int(setting["als_rank"])),
            data_seed=data_seed,
            mask_seed=mask_seed,
            tmpdir=tmpdir,
            baseline_result=None,
        )
        for method in methods:
            simulation_process.raise_if_shutdown_requested()
            score, source, _, _, _ = method
            method_setting = dict(worker_setting)
            if source.startswith("kappa="):
                method_setting["weight_source"] = "temperature"
                method_setting["weight_kappa"] = float(source.split("=", 1)[1])
            else:
                method_setting["weight_source"] = "true"
                method_setting.pop("weight_kappa", None)
            no_functional_missing = (
                baseline_result is not None
                and standard.to_float(baseline_result.get("cmc_missing_count")) == 0.0
            )
            if no_functional_missing:
                # The target depends only on observed entries, so every CMC
                # method has the same exact point interval as Bound.
                result = dict(baseline_result)
                result.update(
                    {
                        "score": str(score),
                        "weight_source": str(source),
                        "weight_kappa": (
                            float(source.split("=", 1)[1])
                            if source.startswith("kappa=")
                            else None
                        ),
                        "weighted_conformal": False,
                        "empirical_slack": 0.0,
                        "empirical_slack_mean": 0.0,
                        "empirical_slack_multiplier": 1.0,
                        "empirical_slack_test_subset_count": 0,
                        "bound_optimization_reused": True,
                    }
                )
            else:
                result = simulation_process.run_projection(
                    method_setting,
                    internal_method(method),
                    data_seed=data_seed,
                    mask_seed=mask_seed,
                    tmpdir=tmpdir,
                    baseline_result=baseline_result,
                )
                if source.startswith("kappa="):
                    result["weight_source"] = source
                    result["weight_kappa"] = float(source.split("=", 1)[1])
            results.append((weighted_method_label(method), result))
        return results
    finally:
        slot_queue.put(slot)


def weight_diagnostic_summary(
    rows: Sequence[Dict[str, object]],
    label: str,
) -> Dict[str, Optional[float]]:
    summary = _base_diagnostic_summary(rows, label)
    values = []
    for row in rows:
        if row.get("method") != label:
            continue
        value = standard.to_float(row.get("empirical_slack"))
        if value is not None and math.isfinite(value):
            values.append(float(value))
    summary.update({
        "average_empirical_slack": sum(values) / len(values) if values else None,
        "minimum_empirical_slack": min(values) if values else None,
        "maximum_empirical_slack": max(values) if values else None,
    })
    return summary


def empirical_slack_values_by_method(
    rows: Sequence[Dict[str, object]],
    *,
    experiment: str,
) -> Dict[str, List[float]]:
    values: Dict[str, List[float]] = {}
    for row in rows:
        if str(row.get("experiment", "")) != experiment:
            continue
        if str(row.get("row_type", "")) != "replicate":
            continue
        label = str(row.get("method", ""))
        value = standard.to_float(row.get("empirical_slack"))
        if label and value is not None and math.isfinite(value):
            values.setdefault(label, []).append(float(value))
    return values


def plot_kappa_sensitivity(
    path: Path,
    title: str,
    ylabel: str,
    method_values: Dict[str, List[float]],
    *,
    boxplot: bool,
    target: Optional[float] = None,
    coverage_scale: bool = False,
) -> None:
    del title, boxplot
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    def finite_mean(values: Sequence[float]) -> Optional[float]:
        finite = [float(value) for value in values if math.isfinite(float(value))]
        return sum(finite) / len(finite) if finite else None

    kappa_points: List[Tuple[float, float]] = []
    true_value: Optional[float] = None
    for label, values in method_values.items():
        value = finite_mean(values)
        if value is None:
            continue
        marker = "[kappa="
        if marker in label:
            raw_kappa = label.split(marker, 1)[1].split(" weights]", 1)[0]
            kappa_points.append((float(raw_kappa), value))
        elif "[true weights]" in label:
            true_value = value

    kappa_points.sort(key=lambda item: item[0])
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    if kappa_points:
        xs, ys = zip(*kappa_points)
        ax.plot(xs, ys, color="#0072B2", marker="o", linewidth=1.8, markersize=5.5)
        ax.set_xticks(list(xs))
    else:
        ax.text(0.5, 0.5, "No completed kappa values", ha="center", va="center", transform=ax.transAxes)

    if coverage_scale and true_value is not None:
        ax.axhline(true_value, color="#D55E00", linestyle="--", linewidth=1.8, label="True weight")
    if target is not None and math.isfinite(float(target)):
        ax.axhline(float(target), color="#333333", linestyle=":", linewidth=1.5, label=f"Target ({float(target):g})")

    ax.set_xlabel(r"$\kappa$", fontsize=17.28)
    ax.set_ylabel("Empirical coverage" if coverage_scale else "Empirical slack", fontsize=17.28)
    ax.tick_params(axis="both", labelsize=17.28)
    ax.grid(axis="y", alpha=0.3)
    if coverage_scale:
        ylim = simulation_reports.coverage_ylim(method_values, target)
        if ylim is not None:
            ax.set_ylim(*ylim)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", fontsize=14.4, framealpha=0.9)

    filename = path.name.replace("_coverage_by_method", "_coverage_by_kappa")
    filename = filename.replace("_length_by_method", "_empirical_slack_by_kappa")
    output_path = path.with_name(filename)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def normalize_config(config: Dict[str, object]) -> Dict[str, object]:
    prepared = dict(config)
    prepared.update(_FIXED_EXPERIMENT_CONFIG)
    if prepared.get("outdir") is None:
        prepared["outdir"] = str(ROOT / "kappa_sensitivity_results")
    normalized = joint.normalize_config(prepared)
    configured_methods(normalized)
    return normalized


def install_runtime_adapters() -> None:
    joint.SIMULATION_EXPERIMENT = "simulation_kappa_sensitivity"
    joint.run_simulation_replicate_batch = run_weight_replicate_batch
    joint.method_label = weighted_method_label
    joint.method_rank_suffix = lambda methods: "_kappa_sensitivity"
    joint.diagnostic_summary = weight_diagnostic_summary
    joint.plot_points_or_boxplot = plot_kappa_sensitivity
    joint.length_values_by_method = empirical_slack_values_by_method
    simulation_reports.method_label = weighted_method_label
    simulation_config.method_label = weighted_method_label


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--kappas", type=str, default=None)
    add_interval_endpoint_argument(parser)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    simulation_process.install_interrupt_handlers()
    args = parse_args(argv)
    config = copy.deepcopy(RUN_CONFIG)
    for key in ("N", "interval_endpoint"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.kappas is not None:
        config["kappa_values"] = [
            float(value.strip()) for value in args.kappas.split(",") if value.strip()
        ]
    config = normalize_config(config)
    install_runtime_adapters()
    methods = configured_methods(config)
    joint.run_joint_auto("group_mean_difference", config, methods)


if __name__ == "__main__":
    main()
