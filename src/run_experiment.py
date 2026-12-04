#!/usr/bin/env python3
"""Run one reproducibility experiment from a JSON configuration file."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parent.parent
RUNNERS = {
    "standard": "simulation_joint",
    "complex": "simulation_complex",
    "vector": "simulation_vector",
    "sensitivity": "simulation_weight_sensitivity",
    "scalability": "scalability_test",
    "real_data": "kuairec_analysis",
}


def load_config(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("The configuration must be a JSON object")
    experiment = str(payload.get("experiment", ""))
    if experiment not in RUNNERS:
        raise ValueError(f"experiment must be one of: {', '.join(RUNNERS)}")
    run_config = payload.get("run_config", {})
    if not isinstance(run_config, dict):
        raise ValueError("run_config must be a JSON object")
    return payload


def resolve_paths(config: Dict[str, object]) -> None:
    for key in ("outdir", "small_matrix_csv", "user_features_raw_csv", "category_csv"):
        value = config.get(key)
        if value in (None, ""):
            continue
        path = Path(str(value))
        if not path.is_absolute():
            config[key] = str((ROOT / path).resolve())


def apply_methods(module: object, raw_methods: object) -> None:
    if raw_methods is None:
        return
    if not isinstance(raw_methods, list) or not raw_methods:
        raise ValueError("methods must be a nonempty JSON array")
    methods: List[tuple] = []
    for method in raw_methods:
        if not isinstance(method, list):
            raise ValueError("each method must be a JSON array")
        methods.append(tuple(method))
    setattr(module, "METHODS", methods)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    payload = load_config(args.config.resolve())
    module = importlib.import_module(RUNNERS[str(payload["experiment"])])
    config = copy.deepcopy(getattr(module, "RUN_CONFIG"))
    config.update(payload.get("run_config", {}))
    config["python_exe"] = sys.executable
    resolve_paths(config)
    setattr(module, "RUN_CONFIG", config)
    apply_methods(module, payload.get("methods"))

    experiment = str(payload["experiment"])
    if experiment == "scalability":
        module.main()
    elif experiment == "real_data":
        module.validate_configs(config)
        module.run_analysis(config)
    else:
        module.main([])


if __name__ == "__main__":
    main()
