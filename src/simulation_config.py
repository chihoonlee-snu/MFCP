"""Configuration, naming, grid, and method helpers for simulation runs."""


from __future__ import annotations

import csv
import concurrent.futures
import itertools
import math
import os
import queue
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

Method = Tuple[str, Optional[float], Optional[float], int]

FIXED_R_MODE = "fixed"
FRACTION_R_MODE = "fraction"
MIXED_R_MODE = "mixed"
R_MODE_CHOICES = (FIXED_R_MODE, FRACTION_R_MODE, MIXED_R_MODE)
GRID_KEYS = ["n", "m", "p_obs", "r", "n_sub", "alpha"]
INTERVAL_ENDPOINT_CHOICES = ("objbound", "midpoint", "incumbent")

def as_list(value: object) -> List[object]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def r_mode(config: Dict[str, object]) -> str:
    mode = str(config.get("r_mode", FIXED_R_MODE)).strip().lower()
    if mode in ("fixed", "integer", "int"):
        return FIXED_R_MODE
    if mode in ("fraction", "frac"):
        return FRACTION_R_MODE
    if mode in ("mixed", "min"):
        return MIXED_R_MODE
    raise ValueError(f"r_mode must be one of {R_MODE_CHOICES}, got {mode!r}")


def r_grid_key(config: Dict[str, object]) -> str:
    return "r_fraction" if r_mode(config) == FRACTION_R_MODE else "r"


def grid_keys(config: Dict[str, object]) -> List[str]:
    keys = ["n", "m", "p_obs"]
    if r_mode(config) == MIXED_R_MODE:
        keys.extend(["r", "r_fraction"])
    else:
        keys.append(r_grid_key(config))
    keys.extend(["n_sub", "alpha"])
    return keys


def config_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y", "on"):
        return True
    if text in ("0", "false", "f", "no", "n", "off"):
        return False
    raise ValueError(f"expected a boolean config value, got {value!r}")


def format_index_list(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def format_range_list(value: object) -> str:
    if not isinstance(value, (list, tuple)):
        return str(value)
    pieces: List[str] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"expected row ranges like [(0, 25), (25, 50)], got {value!r}")
        pieces.append(f"{int(item[0])}:{int(item[1])}")
    return ",".join(pieces)


def format_float_list(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(float(item)) for item in value)
    return str(float(value))


def iter_grid(config: Dict[str, object]) -> Iterable[Dict[str, object]]:
    keys = grid_keys(config)
    values = [as_list(config[key]) for key in keys]
    for combo in itertools.product(*values):
        setting = dict(config)
        for key, value in zip(keys, combo):
            setting[key] = value
        yield setting


def iter_one_varying(config: Dict[str, object], varying_key: str) -> Iterable[Dict[str, object]]:
    values = as_list(config[varying_key])
    for value in values:
        setting = dict(config)
        setting[varying_key] = value
        yield setting


def compact_value(value: object) -> str:
    if isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return text.replace("-", "m").replace(".", "d")


def compact_functional_label(functional_label: str) -> str:
    aliases = {
        "group_mean_difference": "gmean",
        "group_var_difference": "gvar",
    }
    text = str(functional_label)
    return aliases.get(text, text)


def compact_key(key: str) -> str:
    aliases = {
        "p_obs": "p",
        "r": "r",
        "r_fraction": "rf",
        "n_sub": "ns",
    }
    return aliases.get(str(key), str(key))


def display_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def r_name_fragment(config: Dict[str, object]) -> str:
    mode = r_mode(config)
    if mode == FRACTION_R_MODE:
        return f"_rf{compact_value(config['r_fraction'])}"
    if mode == MIXED_R_MODE:
        return f"_r{compact_value(config['r'])}_rf{compact_value(config['r_fraction'])}"
    return f"_r{compact_value(config['r'])}"


def r_axis_name_fragment(config: Dict[str, object], varying_key: str) -> str:
    mode = r_mode(config)
    if mode == FRACTION_R_MODE:
        value = "varying" if varying_key == "r_fraction" else config["r_fraction"]
        return f"_rf{compact_value(value)}"
    if mode == MIXED_R_MODE:
        r_value = "varying" if varying_key == "r" else config["r"]
        rf_value = "varying" if varying_key == "r_fraction" else config["r_fraction"]
        return f"_r{compact_value(r_value)}_rf{compact_value(rf_value)}"
    value = "varying" if varying_key == "r" else config["r"]
    return f"_r{compact_value(value)}"


def r_axis_label(config: Dict[str, object]) -> str:
    mode = r_mode(config)
    if mode == FRACTION_R_MODE:
        return "r fraction"
    if mode == MIXED_R_MODE:
        return "mixed r"
    return "r"


def r_setting_label(config: Dict[str, object]) -> str:
    mode = r_mode(config)
    if mode == FRACTION_R_MODE:
        return f"r_fraction={display_value(config['r_fraction'])}"
    if mode == MIXED_R_MODE:
        return f"r=min({display_value(config['r'])}, fraction={display_value(config['r_fraction'])})"
    return f"r={display_value(config['r'])}"


def interval_endpoint_mode(config: Dict[str, object]) -> str:
    mode = str(config.get("interval_endpoint", "objbound")).strip().lower()
    if mode not in INTERVAL_ENDPOINT_CHOICES:
        raise ValueError(f"interval_endpoint must be one of {INTERVAL_ENDPOINT_CHOICES}, got {mode!r}")
    return mode


def interval_endpoint_suffix(config: Dict[str, object]) -> str:
    mode = interval_endpoint_mode(config)
    return "" if mode == "objbound" else f"_ep_{compact_value(mode)}"


def method_rank_suffix(methods: Sequence[Method]) -> str:
    ranks = sorted({int(method[3]) for method in methods})
    if not ranks:
        return ""
    return "_rank" + "_".join(compact_value(rank) for rank in ranks)


def cmc_entry_scope_suffix(config: Dict[str, object]) -> str:
    scope = str(config.get("cmc_entry_scope", "full")).strip().lower()
    return "" if scope in ("", "full") else f"_cmc_{compact_value(scope)[:4]}"


def calibration_split_suffix(config: Dict[str, object]) -> str:
    ratio = float(config.get("calibration_split_ratio", 0.5))
    return "" if math.isclose(ratio, 0.5, rel_tol=0.0, abs_tol=1e-12) else f"_cal{compact_value(ratio)}"


def missingness_suffix(config: Dict[str, object]) -> str:
    mode = str(config.get("missing_type", "homogeneous")).strip().lower()
    if mode == "heterogeneous":
        hetero_model = str(config.get("hetero_model", "logistic")).strip().lower()
        if hetero_model == "row_hetero":
            probs = config.get("row_hetero_probs", ())
            if not isinstance(probs, (list, tuple)):
                probs = [probs]
            prob_fragment = "_".join(f"p{compact_value(float(p))}" for p in probs)
            return f"_het_row_{prob_fragment}"
        return (
            f"_het_tau{compact_value(config.get('logistic_tau', 0.0))}"
            f"_heta{compact_value(config.get('logistic_hetero_a', 0.5))}"
            f"_mlelam{compact_value(config.get('MLE_lambda', 0.0))}"
        )
    return ""


def noise_model_suffix(config: Dict[str, object]) -> str:
    """Identify non-Gaussian output files without changing Gaussian names."""
    noise_model = config.get("noise_model", ("gaussian", 0.1, None))
    if isinstance(noise_model, (list, tuple)) and noise_model:
        kind = str(noise_model[0]).strip().lower()
    else:
        kind = str(noise_model).strip().lower()
    return "_heavy_tail" if kind == "t" else ""


def is_heterogeneous(config: Dict[str, object]) -> bool:
    return str(config.get("missing_type", "homogeneous")).strip().lower() == "heterogeneous"


def observation_name_suffix(config: Dict[str, object]) -> str:
    """Filename fragment for the actual missingness parameters."""
    if is_heterogeneous(config):
        return ""
    return f"_p{compact_value(config['p_obs'])}"


def observation_setting_label(config: Dict[str, object]) -> str:
    if is_heterogeneous(config):
        hetero_model = str(config.get("hetero_model", "logistic")).strip().lower()
        if hetero_model == "row_hetero":
            probs = config.get("row_hetero_probs", ())
            if not isinstance(probs, (list, tuple)):
                probs = [probs]
            return f"row_hetero probs=({', '.join(display_value(float(p)) for p in probs)})"
        return (
            f"tau={display_value(config.get('logistic_tau', 0.0))}, "
            f"a={display_value(config.get('logistic_hetero_a', 0.5))}, "
            f"MLE_lambda={display_value(config.get('MLE_lambda', 0.0))}"
        )
    return f"p_obs={display_value(config['p_obs'])}"


def add_interval_endpoint_argument(parser: object) -> None:
    parser.add_argument(
        "--interval-endpoint",
        choices=INTERVAL_ENDPOINT_CHOICES,
        default=None,
        help=(
            "Endpoint used for final interval coverage/length. "
            "objbound uses Gurobi ObjBound; midpoint uses (incumbent + ObjBound) / 2; "
            "incumbent uses the final incumbent value. "
            "If omitted, the script's RUN_CONFIG value is used."
        ),
    )


def interval_label(config: Dict[str, object]) -> str:
    mode = interval_endpoint_mode(config)
    if mode == "objbound":
        return "certified interval"
    if mode == "midpoint":
        return "midpoint interval"
    return "incumbent interval"


def setting_name(functional_label: str, config: Dict[str, object], experiment: str) -> str:
    label = compact_functional_label(functional_label)
    experiment_name = str(experiment).replace("average_coverage", "avgcov").replace("interval_length", "len")
    return (
        f"{label}_{experiment_name}"
        f"_n{compact_value(config['n'])}"
        f"_m{compact_value(config['m'])}"
        f"{observation_name_suffix(config)}"
        f"{r_name_fragment(config)}"
        f"_ns{compact_value(config['n_sub'])}"
        f"_a{compact_value(config['alpha'])}"
        f"_th{compact_value(config.get('threads', 0))}"
        f"{cmc_entry_scope_suffix(config)}"
        f"{calibration_split_suffix(config)}"
        f"{missingness_suffix(config)}"
        f"{interval_endpoint_suffix(config)}"
    )


def new_setting_name(functional_label: str, config: Dict[str, object], experiment: str, varying_key: str) -> str:
    label = compact_functional_label(functional_label)
    varying = compact_key(varying_key)
    varying_fragment = "" if is_heterogeneous(config) and varying_key == "p_obs" else f"_{varying}{compact_value(config[varying_key])}"
    return (
        f"{label}_{experiment}{varying_fragment}"
        f"_n{compact_value(config['n'])}"
        f"_m{compact_value(config['m'])}"
        f"{observation_name_suffix(config)}"
        f"{r_name_fragment(config)}"
        f"_ns{compact_value(config['n_sub'])}"
        f"_a{compact_value(config['alpha'])}"
        f"_th{compact_value(config.get('threads', 0))}"
        f"{cmc_entry_scope_suffix(config)}"
        f"{calibration_split_suffix(config)}"
        f"{missingness_suffix(config)}"
        f"{interval_endpoint_suffix(config)}"
    )


def projection_dimension(config: Dict[str, object]) -> object:
    return config["m"]


def observation_probability(config: Dict[str, object]) -> object:
    return config["p_obs"]


def subset_size(config: Dict[str, object]) -> object:
    return config[r_grid_key(config)]


def score_display_name(score: str) -> str:
    """Return the paper-facing name for an internal score identifier."""
    names = {
        "Bound": "Bound",
        "ALS": "ALS",
        "CMC-Bonf": "CMC-Bonf",
        "MFCP-Maj-max": "MFCP-Maj-max",
        "MFCP-Maj-l2": "MFCP-Maj-l2",
        "MFCP-Maj-grad": "MFCP-Maj-grad",
        "MFCP-Maj-grad-l2": "MFCP-Maj-grad-l2",
        "MFCP-Full-max": "MFCP-Full-max",
        "MFCP-Full-l2": "MFCP-Full-l2",
        "MFCP-Full-grad": "MFCP-Full-grad",
        "MFCP-Full-grad-l2": "MFCP-Full-grad-l2",
    }
    return names.get(str(score), str(score))


def method_label(method: Method) -> str:
    score, ridge_lambda, score_parameter, als_rank = unpack_method(method)
    base_score = base_score_name(score)
    display_score = score_display_name(score)
    if score == "Bound":
        return display_score
    if base_score == "grad-l2":
        t = score_parameter if score_parameter is not None else 0.5
        return f"{display_score} (t = {display_value(t)}, ALS rank = {als_rank})"
    return f"{display_score} (ALS rank = {als_rank})"


def unpack_method(method: Method) -> Tuple[str, Optional[float], Optional[float], int]:
    values = tuple(method)
    if len(values) == 4:
        score, ridge_lambda, score_parameter, als_rank = values
        if als_rank is None or int(als_rank) < 1:
            raise ValueError("method als_rank must be a positive integer")
        return str(score), ridge_lambda, score_parameter, int(als_rank)
    raise ValueError("method must be (score, ridge_lambda, score_parameter, als_rank)")


def base_score_name(score: str) -> str:
    score = str(score)
    for prefix in ("MFCP-Maj-", "MFCP-Full-"):
        if score.startswith(prefix):
            return score[len(prefix):]
    return score


def method_uses_compress(score: str) -> bool:
    return False


def method_uses_subset_cmc(method: Method) -> bool:
    score, _, _, _ = unpack_method(method)
    return score not in ("Bound", "ALS") and not str(score).startswith("MFCP-Full-")


def method_uses_region_coverage(method: Method) -> bool:
    score, _, _, _ = unpack_method(method)
    return score == "ALS" or method_uses_subset_cmc(method)
