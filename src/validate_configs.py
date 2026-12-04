#!/usr/bin/env python3
"""Validate every JSON configuration without starting an experiment."""

from __future__ import annotations

import copy
import importlib
import math
import sys
from pathlib import Path

from projection_types import SCORE_CHOICES
from run_experiment import RUNNERS, apply_methods, load_config, resolve_paths
from simulation_config import unpack_method


ROOT = Path(__file__).resolve().parent.parent


def validate_methods(raw_methods: object, *, experiment: str, module: object) -> None:
    """Check method tuple shape, ALS rank, and supported score identifiers."""
    if raw_methods is None:
        return
    if not isinstance(raw_methods, list) or not raw_methods:
        raise ValueError("methods must be a nonempty JSON array when supplied")
    for index, raw_method in enumerate(raw_methods):
        if not isinstance(raw_method, list):
            raise ValueError(f"methods[{index}] must be a JSON array")
        if experiment == "complex":
            score, _, _, _ = module.internal_method(tuple(raw_method))
            score_parameter = raw_method[2] if len(raw_method) >= 3 else None
        else:
            score, _, _, _ = unpack_method(tuple(raw_method))
            score_parameter = raw_method[2] if len(raw_method) >= 3 else None
        if score not in SCORE_CHOICES:
            raise ValueError(f"methods[{index}] uses unsupported score {score!r}")
        if score.endswith("grad-l2"):
            if not isinstance(score_parameter, (int, float)) or isinstance(score_parameter, bool) or not 0 < float(score_parameter) <= 1:
                raise ValueError(f"methods[{index}] needs a grad-l2 t value in (0, 1]")


def _finite_positive(value: object, name: str, *, allow_zero: bool = False) -> None:
    """Require a finite numeric value in the expected nonnegative range."""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{name} must not be empty")
        for index, item in enumerate(value):
            _finite_positive(item, f"{name}[{index}]", allow_zero=allow_zero)
        return
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    if float(value) < 0 or (not allow_zero and float(value) == 0):
        comparison = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {comparison}")


def validate_common_values(config: dict[str, object], *, filename: str) -> None:
    """Check numeric settings and the paper-specific settings shared across runners."""
    alpha = config.get("alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < float(alpha) < 1:
        raise ValueError("alpha must be in (0, 1)")
    for key in ("N", "n", "m", "n_sub", "gurobi_threads"):
        if key in config:
            _finite_positive(config[key], key)
    for key in ("solve_time_limit", "absolute_gap_tol", "relative_mip_gap"):
        value = config.get(key)
        if value is not None:
            _finite_positive(value, key, allow_zero=True)
    for table_name in ("optimization_by_p_obs", "optimization_by_logistic_tau"):
        table = config.get(table_name, {})
        if table is not None:
            if not isinstance(table, dict):
                raise ValueError(f"{table_name} must be a mapping")
            for label, values in table.items():
                if not isinstance(values, dict):
                    raise ValueError(f"{table_name}[{label!r}] must be a mapping")
                for key in ("solve_time_limit", "absolute_gap_tol", "relative_mip_gap"):
                    if values.get(key) is not None:
                        _finite_positive(values[key], f"{table_name}[{label!r}].{key}", allow_zero=True)
    r_mode = str(config.get("r_mode", "fraction")).lower()
    if filename not in {"misspecification_figure_s5.json", "sensitivity.json"}:
        if r_mode not in {"fixed", "fraction", "mixed"}:
            raise ValueError("r_mode must be fixed, fraction, or mixed")
        if r_mode in {"fixed", "mixed"}:
            _finite_positive(config.get("r"), "r")
        if r_mode in {"fraction", "mixed"}:
            r_fraction = config.get("r_fraction")
            values = r_fraction if isinstance(r_fraction, (list, tuple)) else [r_fraction]
            if not values or any(
                not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < float(value) <= 1
                for value in values
            ):
                raise ValueError("r_fraction must be in (0, 1]")
    outdir = Path(str(config.get("outdir", "")))
    if not str(outdir) or (outdir.exists() and not outdir.is_dir()):
        raise ValueError("outdir must name a directory path")

    if filename in {"main_heterogeneous.json", "variance_heterogeneous.json", "bonferroni_heterogeneous.json"}:
        if r_mode != "mixed" or config.get("r") != 10 or float(config.get("r_fraction", 0)) != 0.5:
            raise ValueError(f"{filename} must use r_mode='mixed', r=10, r_fraction=0.5")
    if filename in {"beta1.json", "singular.json"}:
        if float(config.get("calibration_split_ratio", 0)) != 0.4 or config.get("gurobi_threads") != 8:
            raise ValueError(f"{filename} must use calibration_split_ratio=0.4 and gurobi_threads=8")


def validate_config_path(path: Path) -> str:
    """Load one config through the same runner-specific normalizer used at runtime."""
    payload = load_config(path)
    experiment = str(payload["experiment"])
    module = importlib.import_module(RUNNERS[experiment])
    config = copy.deepcopy(getattr(module, "RUN_CONFIG"))
    config.update(payload.get("run_config", {}))
    config["python_exe"] = sys.executable
    resolve_paths(config)
    validate_methods(payload.get("methods"), experiment=experiment, module=module)
    apply_methods(module, payload.get("methods"))

    if experiment == "scalability":
        module.normalize_size_pairs(config["size_pairs"])
        module.normalize_group_column_choices(config["group_columns"])
        module.normalize_optimization_cases(config["optimization_cases"])
        module.expand_settings(config)
    elif experiment == "real_data":
        module.validate_configs(config)
    else:
        module.normalize_config(config)
    validate_common_values(config, filename=path.name)
    return experiment


def main() -> None:
    paths = sorted((ROOT / "configs").glob("*.json"))
    if not paths:
        raise FileNotFoundError("No JSON configurations were found in configs/")
    for path in paths:
        experiment = validate_config_path(path)
        print(f"OK {path.name} ({experiment})")
    print(f"Validated {len(paths)} configuration files.")


if __name__ == "__main__":
    main()
