
"""Validate project configuration and dependency versions."""

import re
from pathlib import Path
import yaml


def validate_config(config):
    """Check required configuration sections and values."""

    errors = []

    required_sections = [
        "data", "paths", "mlflow",
        "train", "retrain", "monitoring"
    ]

    required_keys = {
        "data": ["raw_dir", "train_path", "later_path", "holdout_path"],
        "paths": ["train", "later", "holdout", "model_out"],
        "mlflow": [
            "tracking_uri", "experiment_name",
            "registered_model_name"
        ],
        "train": ["test_size", "random_state", "runs"],
        "retrain": [
            "n_estimators", "max_depth",
            "train_fraction", "promote_if_better_by"
        ],
        "monitoring": ["psi_threshold", "bins", "report_path"]
    }

    # Check required sections.
    for section in required_sections:
        if not isinstance(config.get(section), dict):
            errors.append(f"Missing or invalid section: {section}")

    if errors:
        return errors

    # Check required keys.
    for section, keys in required_keys.items():
        for key in keys:
            if key not in config[section]:
                errors.append(f"Missing parameter: {section}.{key}")

    if errors:
        return errors

    # Check fields that must contain non-empty strings.
    string_fields = {
        "data": ["raw_dir", "train_path", "later_path", "holdout_path"],
        "paths": ["train", "later", "holdout", "model_out"],
        "mlflow": [
            "tracking_uri", "experiment_name",
            "registered_model_name"
        ],
        "monitoring": ["report_path"]
    }

    for section, keys in string_fields.items():
        for key in keys:
            value = config[section][key]

            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{section}.{key} must be a non-empty string"
                )

    # Check training parameters.
    train = config["train"]

    if (
        isinstance(train["test_size"], bool)
        or not isinstance(train["test_size"], (int, float))
        or not 0 < train["test_size"] < 1
    ):
        errors.append("train.test_size must be between 0 and 1")

    if (
        isinstance(train["random_state"], bool)
        or not isinstance(train["random_state"], int)
    ):
        errors.append("train.random_state must be an integer")

    if not isinstance(train["runs"], list) or not train["runs"]:
        errors.append("train.runs must be a non-empty list")
    else:
        for index, run in enumerate(train["runs"]):
            if not isinstance(run, dict):
                errors.append(f"train.runs[{index}] must be a dictionary")
                continue

            if (
                not isinstance(run.get("n_estimators"), int)
                or isinstance(run.get("n_estimators"), bool)
                or run["n_estimators"] <= 0
            ):
                errors.append(
                    f"train.runs[{index}].n_estimators must be positive"
                )

            depth = run.get("max_depth")

            if depth is not None and (
                not isinstance(depth, int)
                or isinstance(depth, bool)
                or depth <= 0
            ):
                errors.append(
                    f"train.runs[{index}].max_depth must be positive or null"
                )

    # Check retraining parameters.
    retrain = config["retrain"]

    if (
        not isinstance(retrain["n_estimators"], int)
        or isinstance(retrain["n_estimators"], bool)
        or retrain["n_estimators"] <= 0
    ):
        errors.append("retrain.n_estimators must be positive")

    depth = retrain["max_depth"]
    if depth is not None and (
        not isinstance(depth, int)
        or isinstance(depth, bool)
        or depth <= 0
    ):
        errors.append("retrain.max_depth must be positive or null")

    fraction = retrain["train_fraction"]
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not 0 < fraction < 1
    ):
        errors.append("retrain.train_fraction must be between 0 and 1")

    improvement = retrain["promote_if_better_by"]
    if (
        isinstance(improvement, bool)
        or not isinstance(improvement, (int, float))
        or improvement < 0
    ):
        errors.append("retrain.promote_if_better_by must be non-negative")

    # Check monitoring parameters.
    monitoring = config["monitoring"]

    threshold = monitoring["psi_threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or threshold <= 0
    ):
        errors.append("monitoring.psi_threshold must be positive")

    bins = monitoring["bins"]
    if (
        not isinstance(bins, int)
        or isinstance(bins, bool)
        or bins <= 0
    ):
        errors.append("monitoring.bins must be positive")

    return errors


def validate_requirements(file_path="requirements.txt"):
    """Check that dependencies are pinned and not duplicated."""

    errors = []
    seen = set()

    path = Path(file_path)

    if not path.exists():
        return [f"Requirements file not found: {file_path}"]

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith("-"):
                continue

            match = re.match(
                r"^([A-Za-z0-9_.-]+)==([^=<>!~;\s]+)$",
                line
            )

            if not match:
                errors.append(
                    f"Line {line_number}: dependency must use package==version"
                )
                continue

            package = match.group(1).lower().replace("_", "-")

            if package in seen:
                errors.append(f"Duplicate dependency: {package}")
            else:
                seen.add(package)

    return errors


if __name__ == "__main__":

    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config_errors = validate_config(config)
    dependency_errors = validate_requirements()

    print("Configuration validation:")
    print(
        config_errors if config_errors
        else "All configuration checks passed!"
    )

    print("\nDependency validation:")
    print(
        dependency_errors if dependency_errors
        else "All dependencies are pinned without duplicates!"
    )
