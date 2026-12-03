"""Unified training entry point for the Split-Integral Flow experiments.

Roles (selected by ``role`` in the YAML config):

* ``teacher`` – train the rectified-flow velocity teacher DiT.  The teacher is
  only needed by the SplitMeanFlow baseline.
* ``student`` – train either

  - ``method.name=split_integral``: Split-Integral Flow (direct interval
    integral, no teacher in the loss), or
  - ``method.name=split_meanflow``: the SplitMeanFlow baseline (mean velocity
    plus teacher distillation).

Examples
--------
Single GPU::

    python train.py --config configs/experiments/mnist_integral.yaml

Multi GPU (same config, batch size is per GPU)::

    torchrun --nproc_per_node=2 train.py --config configs/experiments/cifar_integral.yaml

Resume / override::

    python train.py --config ... --resume latest
    python train.py --config ... --set train.n_steps=50000 --set method.loss_weights.first=0.0
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy

import torch
import yaml

from baseline_splitmeanflow import (
    SplitMeanFlowBaseline,
    create_baseline_student_from_teacher,
)
from config_utils import load_experiment_config
from data_utils import build_dataloader
from dit import SMDiT
from paths_utils import ensure_project_caches, resolve_project_path
from splitmeanflow import SplitIntegralFlow, create_student_from_teacher
from teacher import (
    TEACHER_MODEL_TYPE,
    TeacherVelocityObjective,
    build_teacher_dit,
    load_teacher_model,
    teacher_model_config_from_dit,
)
from trainer import (
    Trainer,
    cleanup_distributed,
    requires_grad,
    seed_everything,
    setup_distributed,
    update_ema,
)

INTEGRAL_MODEL_TYPE = "split_integral_flow"
BASELINE_MODEL_TYPE = "split_meanflow"


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train a Split-Integral Flow student or a velocity teacher."
    )
    parser.add_argument("--config", required=True, help="Path to the experiment YAML")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        help="Resume from a checkpoint path, or 'latest' when passed without a value",
    )
    parser.add_argument("--data-root", default=None, help="Override dataset.root")
    parser.add_argument("--output-dir", default=None, help="Override paths.output_dir")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--n-steps", type=int, default=None, help="Override train.n_steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override dataset.batch_size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override dataset.num_workers")
    parser.add_argument("--device", default=None, help="cuda | cuda:1 | cpu")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted config override, e.g. --set method.loss_weights.first=0.0",
    )
    return parser.parse_args(argv)


def parse_set_overrides(items) -> dict:
    overrides = {}
    for item in items:
        key, separator, raw_value = item.partition("=")
        if not separator or not key.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError:
            value = raw_value
        overrides[key.strip()] = value
    return overrides


# --------------------------------------------------------------------------- #
# Model / objective builders.
# --------------------------------------------------------------------------- #
def resolve_device(requested: str | None) -> torch.device:
    requested = (requested or "cuda").lower()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    if requested.startswith("cuda"):
        print("[warn] CUDA was requested but is not available; using CPU")
    return torch.device("cpu")


def _student_common_kwargs(config: dict) -> dict:
    dataset = config["dataset"]
    model = config["model"]
    return dict(
        input_size=int(dataset["image_size"]),
        patch_size=int(model["patch_size"]),
        in_channels=int(dataset["channels"]),
        dim=int(model["dim"]),
        depth=int(model["depth"]),
        num_heads=int(model["num_heads"]),
        num_register_tokens=int(model["num_register_tokens"]),
        class_dropout_prob=float(model["class_dropout_prob"]),
        num_classes=dataset.get("num_classes"),
        learn_sigma=bool(model["learn_sigma"]),
        use_cfg_embedding=bool(model["use_cfg_embedding"]),
        grad_checkpoint=bool(model.get("grad_checkpoint", False)),
    )


def _check_model_matches_config(student, config: dict) -> None:
    dataset, model = config["dataset"], config["model"]
    expected = {
        "input_size": int(dataset["image_size"]),
        "patch_size": int(model["patch_size"]),
        "in_channels": int(dataset["channels"]),
        "dim": int(model["dim"]),
        "depth": int(model["depth"]),
        "num_heads": int(model["num_heads"]),
    }
    actual = {
        "input_size": int(student.x_embedder.img_size[0]),
        "patch_size": int(student.patch_size),
        "in_channels": int(student.in_channels),
        "dim": int(student.t_embedder.single_embedder.mlp[-1].out_features)
        if hasattr(student.t_embedder, "single_embedder")
        else int(student.t_embedder.mlp[-1].out_features),
        "depth": len(student.blocks),
        "num_heads": int(student.num_heads),
    }
    mismatches = {
        key: (actual[key], value)
        for key, value in expected.items()
        if actual[key] != value
    }
    if mismatches:
        raise ValueError(
            "teacher-initialized student architecture differs from the config; "
            f"(actual, config) = {mismatches}"
        )


def teacher_protocol_info(checkpoint_path) -> dict:
    """Read a teacher checkpoint's protocol metadata (V3 unified path check)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    teacher_config = (checkpoint.get("experiment_config") or {}).get("teacher") or {}
    sigma_min = teacher_config.get("sigma_min")
    lambda_weight = teacher_config.get("lambda_weight")
    legacy = (sigma_min not in (None, 0.0)) or (lambda_weight not in (None, 0.0))
    return {
        "sigma_min": sigma_min,
        "lambda_weight": lambda_weight,
        "legacy": bool(legacy),
    }


def enforce_teacher_protocol(checkpoint_path, allow_legacy: bool = False) -> dict:
    """Reject legacy (sigma_min != 0 / negative-contrast) teachers unless allowed."""
    info = teacher_protocol_info(checkpoint_path)
    if info["legacy"] and not allow_legacy:
        raise ValueError(
            f"teacher checkpoint {checkpoint_path} does not follow the V3 unified "
            f"protocol (teacher.sigma_min={info['sigma_min']!r}, "
            f"teacher.lambda_weight={info['lambda_weight']!r}). Retrain the unified "
            "teacher (configs/experiments/*_teacher.yaml) or set "
            "method.allow_legacy_teacher=true for a compatibility experiment."
        )
    return info


def _load_protocol_teacher(checkpoint_path, device, allow_legacy: bool):
    info = enforce_teacher_protocol(checkpoint_path, allow_legacy=allow_legacy)
    net = load_teacher_model(checkpoint_path, device=device)
    print(
        f"Loaded teacher from {checkpoint_path} "
        f"(V3 unified protocol: {not info['legacy']})"
    )
    return net


def build_student_and_objective(config: dict, device: torch.device):
    """Build the student network, its objective, and the checkpoint model type."""
    dataset = config["dataset"]
    model_config = config["model"]
    method = config["method"]
    method_name = method["name"]
    num_classes = dataset.get("num_classes")

    if method_name == "split_integral":
        teacher_checkpoint = method.get("teacher_checkpoint")
        teacher_checkpoint_path = (
            resolve_project_path(teacher_checkpoint) if teacher_checkpoint else None
        )
        use_teacher_boundary = bool(method.get("use_teacher_boundary", False))
        need_teacher = bool(method.get("init_from_teacher")) or use_teacher_boundary
        teacher = None
        if need_teacher:
            if teacher_checkpoint_path is None or not teacher_checkpoint_path.is_file():
                raise FileNotFoundError(
                    "method.init_from_teacher / method.use_teacher_boundary "
                    "require an existing method.teacher_checkpoint, got "
                    f"{teacher_checkpoint!r}"
                )
            teacher = _load_protocol_teacher(
                teacher_checkpoint_path,
                device,
                allow_legacy=bool(method.get("allow_legacy_teacher", False)),
            )
        if method.get("init_from_teacher"):
            student = create_student_from_teacher(
                teacher,
                class_dropout_prob=float(model_config["class_dropout_prob"]),
                output_mode="integral",
                grad_checkpoint=bool(model_config.get("grad_checkpoint", False)),
            ).to(device)
            _check_model_matches_config(student, config)
        else:
            student = SMDiT(output_mode="integral", **_student_common_kwargs(config)).to(device)
        objective = SplitIntegralFlow(
            student_net=student,
            device=device,
            channels=int(dataset["channels"]),
            image_size=int(dataset["image_size"]),
            num_classes=num_classes,
            loss_weights=method["loss_weights"],
            min_time_gap=float(method["min_time_gap"]),
            teacher_net=teacher if use_teacher_boundary else None,
            teacher_cfg_scale=float(method.get("teacher_cfg_scale", 1.0)),
            use_teacher_boundary=use_teacher_boundary,
            teacher_boundary_weight=float(method.get("teacher_boundary_weight", 1.0)),
            full_interval_prob=float(method.get("full_interval_prob", 0.0)),
        )
        return student, objective, INTEGRAL_MODEL_TYPE

    if method_name == "split_meanflow":
        teacher_checkpoint = method.get("teacher_checkpoint")
        teacher_checkpoint_path = (
            resolve_project_path(teacher_checkpoint) if teacher_checkpoint else None
        )
        if teacher_checkpoint_path is None or not teacher_checkpoint_path.is_file():
            raise FileNotFoundError(
                "method.name=split_meanflow requires a trained velocity teacher; "
                f"method.teacher_checkpoint was {teacher_checkpoint!r}. "
                "Train one first with role=teacher."
            )
        teacher = _load_protocol_teacher(
            teacher_checkpoint_path,
            device,
            allow_legacy=bool(method.get("allow_legacy_teacher", False)),
        )
        if method.get("init_from_teacher"):
            student = create_baseline_student_from_teacher(
                teacher,
                class_dropout_prob=float(model_config["class_dropout_prob"]),
            ).to(device)
            _check_model_matches_config(student, config)
        else:
            student = SMDiT(output_mode="velocity", **_student_common_kwargs(config)).to(device)
        objective = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=teacher,
            device=device,
            channels=int(dataset["channels"]),
            image_size=int(dataset["image_size"]),
            num_classes=num_classes,
            flow_ratio=float(method["flow_ratio"]),
            teacher_cfg_scale=float(method["teacher_cfg_scale"]),
            sigma_min=float(method["sigma_min"]),
            use_immiscible=bool(method["use_immiscible"]),
            full_interval_prob=float(method.get("full_interval_prob", 0.0)),
        )
        return student, objective, BASELINE_MODEL_TYPE

    raise ValueError(f"unsupported method {method_name!r}")


def build_ema_student(student, device: torch.device):
    ema_model = deepcopy(student).to(device)
    requires_grad(ema_model, False)
    ema_model.eval()
    update_ema(ema_model, student, decay=0.0)
    return ema_model


def build_sample_fn(method, config: dict):
    """Wrap an objective into ``fn(num_steps, cfg_scale, num_samples)``."""
    dataset = config["dataset"]
    num_classes = dataset.get("num_classes")

    @torch.no_grad()
    def sample_fn(num_steps: int, cfg_scale: float, num_samples: int):
        core = method.student
        was_training = core.training
        core.eval()
        try:
            if num_classes is not None and hasattr(method, "sample_each_class"):
                per_class = max(1, int(num_samples) // int(num_classes))
                return method.sample_each_class(
                    n_per_class=per_class,
                    num_steps=int(num_steps),
                    cfg_scale=float(cfg_scale),
                )
            return method.sample(
                batch_size=int(num_samples),
                num_steps=int(num_steps),
                cfg_scale=float(cfg_scale),
            )
        finally:
            if was_training:
                core.train()

    return sample_fn


def build_teacher(config: dict, device: torch.device):
    from model import RectifiedFlow

    dataset = config["dataset"]
    teacher_config = config["teacher"]
    net = build_teacher_dit(config["model"], dataset).to(device)
    objective = TeacherVelocityObjective(
        net=net,
        device=device,
        sigma_min=float(teacher_config["sigma_min"]),
        lambda_weight=float(teacher_config["lambda_weight"]),
        cfg_rate=float(teacher_config["cfg_rate"]),
        num_classes=dataset.get("num_classes"),
        use_immiscible=bool(teacher_config["use_immiscible"]),
        immiscible_candidates=int(teacher_config["immiscible_candidates"]),
    )
    ema_model = deepcopy(net).to(device)
    requires_grad(ema_model, False)
    ema_model.eval()
    update_ema(ema_model, net, decay=0.0)

    sampler = RectifiedFlow(
        ema_model,
        device=str(device),
        channels=int(dataset["channels"]),
        image_size=int(dataset["image_size"]),
        num_classes=dataset.get("num_classes"),
        use_logit_normal_cosine=(teacher_config.get("sampling_schedule", "cosine") == "cosine"),
    )

    @torch.no_grad()
    def sample_fn(num_steps: int, cfg_scale: float, num_samples: int):
        ema_model.eval()
        num_classes = dataset.get("num_classes")
        if num_classes is not None:
            per_class = max(1, int(num_samples) // int(num_classes))
            return sampler.sample_each_class(
                n_per_class=per_class,
                cfg_scale=float(cfg_scale),
                sample_steps=int(num_steps),
            )
        return sampler.sample(
            batch_size=int(num_samples),
            cfg_scale=float(cfg_scale),
            sample_steps=int(num_steps),
        )

    return net, ema_model, objective, {"ema": sample_fn}, teacher_model_config_from_dit(net)


# --------------------------------------------------------------------------- #
# Checkpoint metadata.
# --------------------------------------------------------------------------- #
def build_checkpoint_meta(
    config: dict, model_type: str, model_config: dict, method_name: str | None = None
) -> dict:
    dataset = config["dataset"]
    model = config["model"]
    if method_name is None:
        method_name = (config.get("method") or {}).get("name")
    legacy_config = {
        "model_type": model_type,
        "name": config.get("name"),
        "method": method_name,
        "image_size": int(dataset["image_size"]),
        "image_channels": int(dataset["channels"]),
        "num_classes": dataset.get("num_classes"),
        "patch_size": int(model["patch_size"]),
        "model_dim": int(model["dim"]),
        "model_depth": int(model["depth"]),
        "model_num_heads": int(model["num_heads"]),
        "num_register_tokens": int(model["num_register_tokens"]),
        "class_dropout_prob": float(model["class_dropout_prob"]),
        "use_cfg_embedding": bool(model["use_cfg_embedding"]),
        "min_time_gap": float((config.get("method") or {}).get("min_time_gap", 1e-4)),
        "loss_weights": (config.get("method") or {}).get("loss_weights"),
    }
    return {
        "model_type": model_type,
        "model_config": model_config,
        "config": legacy_config,
        "experiment_config": config,
    }


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    # Keep torch/HF/XDG caches inside the project directory.
    ensure_project_caches()
    args = parse_args(argv)
    overrides = parse_set_overrides(args.overrides)
    if args.data_root is not None:
        overrides["dataset.root"] = args.data_root
    if args.output_dir is not None:
        overrides["paths.output_dir"] = args.output_dir
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.n_steps is not None:
        overrides["train.n_steps"] = args.n_steps
    if args.batch_size is not None:
        overrides["dataset.batch_size"] = args.batch_size
    if args.num_workers is not None:
        overrides["dataset.num_workers"] = args.num_workers
    if args.device is not None:
        overrides["device"] = args.device

    config = load_experiment_config(args.config, overrides)
    role = config["role"]
    device, rank, world_size, is_main = setup_distributed()
    if world_size == 1:
        device = resolve_device(config.get("device", "cuda"))
    seed_everything(int(config.get("seed", 0)), deterministic=bool(config["train"].get("deterministic")))

    dataloader, _ = build_dataloader(
        config["dataset"],
        train=True,
        distributed=world_size > 1,
        rank=rank,
        world_size=world_size,
        drop_last=True,
    )

    if role == "teacher":
        net, ema_model, objective, sample_fns, model_config = build_teacher(config, device)
        checkpoint_meta = build_checkpoint_meta(
            config, TEACHER_MODEL_TYPE, model_config, method_name="teacher"
        )
    else:
        student, objective, model_type = build_student_and_objective(config, device)
        ema_model = build_ema_student(student, device)
        method_config = config["method"]
        dataset = config["dataset"]
        if model_type == INTEGRAL_MODEL_TYPE:
            ema_objective = SplitIntegralFlow(
                student_net=ema_model,
                device=device,
                channels=int(dataset["channels"]),
                image_size=int(dataset["image_size"]),
                num_classes=dataset.get("num_classes"),
                loss_weights=method_config["loss_weights"],
                min_time_gap=float(method_config["min_time_gap"]),
                full_interval_prob=float(method_config.get("full_interval_prob", 0.0)),
            )
            model_config = {
                "image_size": int(dataset["image_size"]),
                "in_channels": int(dataset["channels"]),
                "patch_size": int(config["model"]["patch_size"]),
                "dim": int(config["model"]["dim"]),
                "depth": int(config["model"]["depth"]),
                "num_heads": int(config["model"]["num_heads"]),
                "num_register_tokens": int(config["model"]["num_register_tokens"]),
                "num_classes": dataset.get("num_classes"),
                "learn_sigma": bool(config["model"]["learn_sigma"]),
                "class_dropout_prob": float(config["model"]["class_dropout_prob"]),
                "use_cfg_embedding": bool(config["model"]["use_cfg_embedding"]),
            }
        else:
            ema_objective = SplitMeanFlowBaseline(
                student_net=ema_model,
                teacher_net=objective.teacher,
                device=device,
                channels=int(dataset["channels"]),
                image_size=int(dataset["image_size"]),
                num_classes=dataset.get("num_classes"),
                flow_ratio=float(method_config["flow_ratio"]),
                teacher_cfg_scale=float(method_config["teacher_cfg_scale"]),
                sigma_min=float(method_config["sigma_min"]),
                use_immiscible=bool(method_config["use_immiscible"]),
                full_interval_prob=float(method_config.get("full_interval_prob", 0.0)),
            )
            model_config = {
                "image_size": int(dataset["image_size"]),
                "in_channels": int(dataset["channels"]),
                "patch_size": int(config["model"]["patch_size"]),
                "dim": int(config["model"]["dim"]),
                "depth": int(config["model"]["depth"]),
                "num_heads": int(config["model"]["num_heads"]),
                "num_register_tokens": int(config["model"]["num_register_tokens"]),
                "num_classes": dataset.get("num_classes"),
                "learn_sigma": bool(config["model"]["learn_sigma"]),
                "class_dropout_prob": float(config["model"]["class_dropout_prob"]),
                "use_cfg_embedding": bool(config["model"]["use_cfg_embedding"]),
            }
        net = student
        sample_fns = {
            "model": build_sample_fn(objective, config),
            "ema": build_sample_fn(ema_objective, config),
        }
        checkpoint_meta = build_checkpoint_meta(config, model_type, model_config)

    trainer = Trainer(
        config=config,
        model=net,
        ema_model=ema_model,
        objective=objective,
        dataloader=dataloader,
        device=device,
        rank=rank,
        world_size=world_size,
        is_main=is_main,
        sample_fns=sample_fns,
        checkpoint_meta=checkpoint_meta,
    )
    try:
        final_step = trainer.run(resume=args.resume)
    finally:
        cleanup_distributed()
    if is_main:
        print(f"Training finished at step {final_step}; checkpoints in {trainer.checkpoint_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
