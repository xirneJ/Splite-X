"""Checkpoint metadata helpers shared by evaluation and inference."""

from __future__ import annotations

INTEGRAL_MODEL_TYPE = "split_integral_flow"
BASELINE_MODEL_TYPE = "split_meanflow"
TEACHER_MODEL_TYPE = "teacher_flow"

SUPPORTED_STUDENT_MODEL_TYPES = (INTEGRAL_MODEL_TYPE, BASELINE_MODEL_TYPE)


def checkpoint_model_type(checkpoint: dict) -> str | None:
    model_type = checkpoint.get("model_type")
    if model_type is None:
        config = checkpoint.get("config") or {}
        model_type = config.get("model_type")
    return model_type


def _pick(
    model_config: dict,
    legacy_config: dict,
    key: str,
    legacy_key: str | None = None,
    default=None,
):
    if key in model_config and model_config[key] is not None:
        return model_config[key]
    legacy_key = legacy_key or key
    if legacy_key in legacy_config and legacy_config[legacy_key] is not None:
        return legacy_config[legacy_key]
    return default


def architecture_from_checkpoint(checkpoint: dict) -> dict:
    """Resolve network hyper-parameters from ``model_config`` or legacy keys."""
    model_config = dict(checkpoint.get("model_config") or {})
    legacy = dict(checkpoint.get("config") or {})
    return {
        "image_size": int(_pick(model_config, legacy, "image_size", default=32)),
        "in_channels": int(_pick(model_config, legacy, "in_channels", "image_channels", 3)),
        "patch_size": int(_pick(model_config, legacy, "patch_size", default=2)),
        "dim": int(_pick(model_config, legacy, "dim", "model_dim", 384)),
        "depth": int(_pick(model_config, legacy, "depth", "model_depth", 12)),
        "num_heads": int(_pick(model_config, legacy, "num_heads", "model_num_heads", 6)),
        "num_register_tokens": int(_pick(model_config, legacy, "num_register_tokens", default=0)),
        "num_classes": _pick(model_config, legacy, "num_classes", default=10),
        "class_dropout_prob": float(_pick(model_config, legacy, "class_dropout_prob", default=0.1)),
        "use_cfg_embedding": bool(_pick(model_config, legacy, "use_cfg_embedding", default=True)),
        "learn_sigma": bool(_pick(model_config, legacy, "learn_sigma", default=False)),
    }


def checkpoint_state_dict(checkpoint: dict) -> dict:
    """Prefer EMA weights, then legacy EMA weights, then the raw model."""
    for key in ("ema", "ema_model", "model"):
        state = checkpoint.get(key)
        if state is not None:
            return state
    raise ValueError("checkpoint contains no model/ema weights")
