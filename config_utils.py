"""Configuration loading for the Split-Integral Flow experiments.

Two loaders live here:

* :func:`load_split_integral_config` – the original small loader for the loss
  weights / ``min_time_gap`` YAML used by the Split-Integral Flow objective and
  by the unit tests.
* :func:`load_experiment_config` – the full experiment configuration used by
  ``train.py`` and ``evaluate.py`` (dataset, model, method, training schedule,
  output paths).
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from data_utils import DATASET_DEFAULTS, DATASET_NAMES

DEFAULT_CONFIG_PATH = Path("configs/split_integral_flow.yaml")

ROLES = ("student", "teacher")
STUDENT_METHODS = ("split_integral", "split_meanflow")
AMP_DTYPES = ("bf16", "fp16", "none")

MODEL_DEFAULTS = {
    "patch_size": 2,
    "dim": 384,
    "depth": 12,
    "num_heads": 6,
    "mlp_ratio": 4.0,
    "num_register_tokens": 0,
    "class_dropout_prob": 0.1,
    "learn_sigma": False,
    "use_cfg_embedding": True,
    "grad_checkpoint": False,
}

TRAIN_DEFAULTS = {
    "n_steps": 100000,
    "lr": 1.0e-4,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "amp_dtype": "bf16",
    "ema_decay": 0.9999,
    "log_every": 50,
    "sample_every": 5000,
    "ckpt_every": 5000,
    "keep_last_ckpts": 3,
    "n_sample_images": 64,
    "sample_steps": [1, 2, 4],
    "sample_cfg_scale": 1.0,
    "save_final": True,
    "log_label_sensitivity": True,
    "log_parameter_norms": True,
    "deterministic": False,
    "tensorboard": False,
    "comet_project": None,
}

METHOD_DEFAULTS = {
    "name": "split_integral",
    "loss_weights": {"global": 1.0, "first": 1.0, "second": 1.0},
    "min_time_gap": 1.0e-4,
    # Fraction of training paths anchored to the full interval [0, 1] (V3 §4.2).
    "full_interval_prob": 0.0,
    # SplitMeanFlow baseline only.
    "flow_ratio": 0.5,
    "teacher_checkpoint": None,
    "teacher_cfg_scale": 1.0,
    "sigma_min": 0.0,
    "use_immiscible": False,
    # Optional warm start from the teacher checkpoint.
    "init_from_teacher": False,
    # Allow a legacy (non-unified) teacher checkpoint, for compatibility experiments.
    "allow_legacy_teacher": False,
    # Optional SplitMeanFlow-style teacher boundary distillation (integral only).
    "use_teacher_boundary": False,
    "teacher_boundary_weight": 1.0,
}

TEACHER_DEFAULTS = {
    "sigma_min": 0.0,
    "lambda_weight": 0.0,
    "cfg_rate": 0.2,
    "use_immiscible": False,
    "immiscible_candidates": 4,
    "sampling_schedule": "linear",
}


# --------------------------------------------------------------------------- #
# Backwards-compatible objective config loader.
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Full experiment config loader.
# --------------------------------------------------------------------------- #
def _deep_update(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def apply_overrides(config: dict, overrides: dict | None) -> dict:
    """Apply dotted-key overrides such as ``{"train.n_steps": 50000}``."""
    result = copy.deepcopy(config)
    for dotted, value in (overrides or {}).items():
        keys = dotted.split(".")
        target = result
        for key in keys[:-1]:
            if not isinstance(target.get(key), dict):
                target[key] = {}
            target = target[key]
        target[keys[-1]] = value
    return result


def _defaults_for(role: str) -> dict:
    return {
        "role": role,
        "dataset": {
            "root": "./data",
            "batch_size": 128,
            "num_workers": 8,
            "download": True,
            "pin_memory": True,
            "prefetch_factor": 2,
        },
        "model": copy.deepcopy(MODEL_DEFAULTS),
        "train": copy.deepcopy(TRAIN_DEFAULTS),
        "method": copy.deepcopy(METHOD_DEFAULTS),
        "teacher": copy.deepcopy(TEACHER_DEFAULTS),
    }


def _apply_defaults(config: dict, config_path: Path | None = None) -> dict:
    role = config.get("role", "student")
    merged = _deep_update(_defaults_for(role), config)

    if "name" not in merged:
        stem = config_path.stem if config_path is not None else "experiment"
        merged["name"] = stem

    dataset = merged["dataset"]
    name = dataset.get("name", "cifar10")
    if name not in DATASET_NAMES:
        raise ValueError(
            f"unknown dataset {name!r}; supported datasets: {sorted(DATASET_NAMES)}"
        )
    for key, value in DATASET_DEFAULTS[name].items():
        dataset.setdefault(key, value)
    dataset["name"] = name

    output_dir = (
        merged["paths"].get("output_dir")
        if isinstance(merged.get("paths"), dict)
        else None
    )
    if not output_dir:
        merged["paths"] = dict(merged.get("paths") or {})
        merged["paths"]["output_dir"] = f"runs/{merged['name']}"
    merged["paths"].setdefault("checkpoint_dir", None)
    return merged


def _finalize_paths(config: dict) -> dict:
    """Derive ``paths.checkpoint_dir`` from the final ``paths.output_dir``."""
    paths = config["paths"]
    if not paths.get("checkpoint_dir"):
        paths["checkpoint_dir"] = (Path(paths["output_dir"]) / "checkpoints").as_posix()
    return config


def _validate(config: dict) -> None:
    role = config["role"]
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")

    dataset = config["dataset"]
    model = config["model"]
    train = config["train"]

    image_size = int(dataset["image_size"])
    patch_size = int(model["patch_size"])
    if image_size <= 0 or patch_size <= 0:
        raise ValueError("image_size and patch_size must be positive")
    if image_size % patch_size != 0:
        raise ValueError(
            f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
        )
    if int(dataset["channels"]) <= 0:
        raise ValueError("dataset.channels must be positive")
    if int(dataset["batch_size"]) <= 0:
        raise ValueError("dataset.batch_size must be positive")
    if int(dataset["num_workers"]) < 0:
        raise ValueError("dataset.num_workers must be non-negative")

    if int(train["n_steps"]) <= 0:
        raise ValueError("train.n_steps must be positive")
    if float(train["lr"]) <= 0:
        raise ValueError("train.lr must be positive")
    if not 0.0 <= float(train["ema_decay"]) < 1.0:
        raise ValueError("train.ema_decay must satisfy 0 <= ema_decay < 1")
    if train["amp_dtype"] not in AMP_DTYPES:
        raise ValueError(f"train.amp_dtype must be one of {AMP_DTYPES}")
    for key in ("log_every", "sample_every", "ckpt_every"):
        if int(train[key]) < 0:
            raise ValueError(f"train.{key} must be non-negative")
    sample_steps = [int(step) for step in train["sample_steps"]]
    if not sample_steps or any(step <= 0 for step in sample_steps):
        raise ValueError("train.sample_steps must be a non-empty list of positive ints")
    train["sample_steps"] = sample_steps

    if role != "student":
        return

    method = config["method"]
    method_name = method.get("name", "split_integral")
    if method_name not in STUDENT_METHODS:
        raise ValueError(
            f"method.name must be one of {STUDENT_METHODS}, got {method_name!r}"
        )
    weights = method.get("loss_weights") or {}
    normalized = {
        "global": float(weights.get("global", 1.0)),
        "first": float(weights.get("first", 1.0)),
        "second": float(weights.get("second", 1.0)),
    }
    if any(value < 0 for value in normalized.values()):
        raise ValueError("method.loss_weights must be non-negative")
    method["loss_weights"] = normalized
    min_time_gap = float(method.get("min_time_gap", 1e-4))
    if not 0.0 <= min_time_gap < 0.25:
        raise ValueError("method.min_time_gap must satisfy 0 <= min_time_gap < 0.25")
    method["min_time_gap"] = min_time_gap
    full_interval_prob = float(method.get("full_interval_prob", 0.0))
    if not 0.0 <= full_interval_prob <= 1.0:
        raise ValueError("method.full_interval_prob must be in [0, 1]")
    method["full_interval_prob"] = full_interval_prob
    if method_name == "split_meanflow":
        if not 0.0 <= float(method.get("flow_ratio", 0.5)) <= 1.0:
            raise ValueError("method.flow_ratio must be in [0, 1]")
        method.setdefault("teacher_checkpoint", None)
    if method_name == "split_integral" and bool(method.get("use_teacher_boundary")):
        if not method.get("teacher_checkpoint"):
            raise ValueError(
                "method.use_teacher_boundary requires method.teacher_checkpoint"
            )


def load_experiment_config(path, overrides: dict | None = None) -> dict:
    """Load, default, override and validate one experiment config."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"experiment config {path} must contain a mapping")
    config = _apply_defaults(raw, config_path=path)
    config = apply_overrides(config, overrides)
    config = _finalize_paths(config)
    _validate(config)
    return config


def config_to_yaml(config: dict) -> str:
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
