from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("configs/split_integral_flow.yaml")


def load_split_integral_config(path=DEFAULT_CONFIG_PATH):
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    weights = config.get("loss_weights") or {}
    normalized_weights = {
        "global": float(weights.get("global", weights.get("lambda_global", 1.0))),
        "first": float(weights.get("first", weights.get("lambda_first", 1.0))),
        "second": float(weights.get("second", weights.get("lambda_second", 1.0))),
    }
    if any(weight < 0 for weight in normalized_weights.values()):
        raise ValueError("Split-Integral Flow loss weights must be non-negative")

    min_time_gap = float(config.get("min_time_gap", 1e-4))
    if not 0.0 <= min_time_gap < 0.25:
        raise ValueError("min_time_gap must satisfy 0 <= min_time_gap < 0.25")

    return {
        "loss_weights": normalized_weights,
        "min_time_gap": min_time_gap,
    }
