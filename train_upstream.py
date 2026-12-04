"""Upstream-protocol training entry: teacher + MeanFlow baseline + Split-Integral.

Layers 1/2/3/6 follow the reference implementation (data pipeline, SMDiT
velocity head, z += dt*u sampling, upstream-style FID); layer 5 keeps the
reference optimizer/EMA/teacher recipe and only changes the student loss
(integral-space L0+L1+L2 instead of velocity composition).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torchvision.utils import make_grid, save_image

from baseline_splitmeanflow import create_baseline_student_from_teacher
from data_utils import build_dataloader, to_unit_interval
from dit import DiT, SMDiT
from paths_utils import ensure_project_caches, resolve_project_path
from trainer import seed_everything, unwrap_model
from upstream_splitflow import (
    UpstreamMeanFlowBaseline,
    UpstreamSplitIntegral,
    immiscible_noise,
)

TEACHER = "upstream_teacher"
MEANFLOW = "upstream_meanflow"
INTEGRAL = "upstream_integral"


def _teacher_loss(net, x0, labels, cfg, config, step_seed):
    train_cfg = config["teacher"]
    sigma_min = float(train_cfg.get("sigma_min", 1e-6))
    cfg_rate = float(train_cfg.get("cfg_rate", 0.2))
    batch = x0.shape[0]
    t = torch.rand(batch, device=x0.device)
    alpha = t.reshape(-1, 1, 1, 1)
    sigma = (1.0 - (1.0 - sigma_min) * t).reshape(-1, 1, 1, 1)
    z = (
        immiscible_noise(x0)
        if bool(train_cfg.get("use_immiscible", True))
        else torch.randn_like(x0)
    )
    x_t = sigma * z + alpha * x0
    positive = x0 - (1.0 - sigma_min) * z
    perm = torch.randperm(batch, device=x0.device)
    for i in range(batch):
        if int(perm[i]) == i:
            perm[i] = (i + 1) % batch
    negative = positive[perm]
    y = labels
    if cfg_rate > 0:
        drop = torch.rand(batch, device=x0.device) < cfg_rate
        y = torch.where(drop, torch.full_like(y, net.num_classes), y)
    pred = net(x_t, t, y)
    pos_loss = torch.nn.functional.mse_loss(pred.float(), positive.float())
    neg_loss = torch.nn.functional.mse_loss(pred.float(), negative.float())
    loss = pos_loss - float(train_cfg.get("lambda_weight", 0.001)) * neg_loss
    return loss, {"loss": loss.detach(), "positive_loss": pos_loss.detach(),
                  "negative_loss": neg_loss.detach()}


def build_teacher(model_cfg, dataset_cfg, device):
    return DiT(
        input_size=int(dataset_cfg["image_size"]),
        patch_size=int(model_cfg["patch_size"]),
        in_channels=int(dataset_cfg["channels"]),
        dim=int(model_cfg["dim"]),
        depth=int(model_cfg["depth"]),
        num_heads=int(model_cfg["num_heads"]),
        num_register_tokens=int(model_cfg.get("num_register_tokens", 0)),
        class_dropout_prob=float(model_cfg.get("class_dropout_prob", 0.1)),
        num_classes=dataset_cfg.get("num_classes"),
        learn_sigma=False,
    ).to(device)


def build_student(model_cfg, dataset_cfg, device, teacher_dit):
    return create_baseline_student_from_teacher(
        teacher_dit,
        class_dropout_prob=0.0,
    ).to(device)


def model_config_of(net):
    return {
        "image_size": int(net.x_embedder.img_size[0]),
        "in_channels": int(net.in_channels),
        "patch_size": int(net.patch_size),
        "dim": int(net.t_embedder.mlp[-1].out_features)
        if hasattr(net, "t_embedder") and hasattr(net.t_embedder, "mlp")
        else int(net.t_embedder.single_embedder.mlp[-1].out_features),
        "depth": len(net.blocks),
        "num_heads": int(net.num_heads),
        "num_register_tokens": 0,
        "num_classes": net.num_classes,
        "learn_sigma": bool(net.learn_sigma),
        "class_dropout_prob": 0.0 if isinstance(net, SMDiT) else 0.1,
        "use_cfg_embedding": bool(
            getattr(getattr(net, "y_embedder", None), "use_cfg_embedding", False)
        ),
    }


@torch.no_grad()
def update_ema(ema, model, decay):
    for ema_p, p in zip(ema.parameters(), model.parameters()):
        ema_p.data.lerp_(p.data, 1.0 - decay)


def _save_grid(objective, output_dir, step, n_sample, sample_steps, device):
    for num_steps in sample_steps:
        try:
            images = objective.sample_each_class(n_per_class=max(1, n_sample // 10),
                                                 num_steps=num_steps)
            grid = make_grid(images.detach().float().cpu(), nrow=10, normalize=True,
                             value_range=(-1.0, 1.0))
            path = output_dir / "samples" / f"step{step:07d}_ema_{num_steps}step.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_image(grid, path)
        except Exception as error:  # sampling must never kill training
            print(f"[warn] sampling failed ({num_steps}step): {error}")


def run(config, device, resume_path=None, overrides=None):
    overrides = overrides or {}
    dataset_cfg = dict(config["dataset"])
    model_cfg = dict(config["model"])
    train_cfg = dict(config["train"])
    method_cfg = dict(config.get("method") or {})
    for key, value in overrides.items():
        if key == "n_steps":
            train_cfg["n_steps"] = int(value)
        elif key == "batch_size":
            dataset_cfg["batch_size"] = int(value)
        elif key == "output_dir":
            config.setdefault("paths", {})["output_dir"] = value
    seed_everything(int(config.get("seed", 0)))
    output_dir = resolve_project_path(config.get("paths", {}).get("output_dir", "runs/upstream"))
    ckpt_dir = output_dir / "checkpoints"
    if device.type == "cuda":
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "samples").mkdir(parents=True, exist_ok=True)

    dataloader, _ = build_dataloader(dataset_cfg, train=True, drop_last=True)
    iterator = iter(dataloader)
    role = config["role"]
    n_steps = int(train_cfg["n_steps"])
    log_every = int(train_cfg.get("log_every", 50))
    ckpt_every = int(train_cfg.get("ckpt_every", 5000))
    sample_every = int(train_cfg.get("sample_every", 100000))
    amp_dtype = torch.bfloat16 if train_cfg.get("amp_dtype", "bf16") == "bf16" else torch.float16
    metrics_path = output_dir / "metrics.jsonl"
    start_step = 0
    metrics_fh = None

    if role == "teacher":
        net = build_teacher(model_cfg, dataset_cfg, device)
        ema = deepcopy(net).eval()
        update_ema(ema, net, decay=0.0)
        optimizer = torch.optim.Adam(net.parameters(), lr=float(train_cfg["lr"]),
                                     weight_decay=float(train_cfg["weight_decay"]))
        model_type = TEACHER
        loss_fn = lambda x0, y: _teacher_loss(net, x0, y, None, config, 0)
        sampler_net = net
    else:
        teacher_ckpt = resolve_project_path(method_cfg["teacher_checkpoint"])
        checkpoint = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)
        teacher_dit = build_teacher(model_cfg, dataset_cfg, device)
        state = checkpoint.get("ema") or checkpoint.get("model") or checkpoint.get("ema_model")
        teacher_dit.load_state_dict(state)
        teacher_dit.eval()
        student = build_student(model_cfg, dataset_cfg, device, teacher_dit)
        ema = deepcopy(student).eval()
        update_ema(ema, student, decay=0.0)
        for p in ema.parameters():
            p.requires_grad_(False)
        cls = UpstreamSplitIntegral if method_cfg["name"] == INTEGRAL else UpstreamMeanFlowBaseline
        objective = cls(
            student_net=student,
            teacher_net=teacher_dit,
            device=str(device),
            channels=int(dataset_cfg["channels"]),
            image_size=int(dataset_cfg["image_size"]),
            num_classes=dataset_cfg.get("num_classes"),
            flow_ratio=float(method_cfg.get("flow_ratio", 0.5)),
            fixed_interval_prob=float(method_cfg.get("fixed_interval_prob", 0.1)),
            teacher_cfg_scale=float(method_cfg.get("teacher_cfg_scale", 3.0)),
            time_sampling=method_cfg.get("time_sampling", "cosine"),
            sigma_min=float(method_cfg.get("sigma_min", 1e-6)),
            use_immiscible=bool(method_cfg.get("use_immiscible", True)),
            logit_normal_loc=float(method_cfg.get("logit_normal_loc", 0.0)),
            logit_normal_scale=float(method_cfg.get("logit_normal_scale", 1.0)),
            timestep_min=float(method_cfg.get("timestep_min", 1e-8)),
            timestep_max=float(method_cfg.get("timestep_max", 1.0 - 1e-8)),
        )
        optimizer = torch.optim.Adam(student.parameters(), lr=float(train_cfg["lr"]),
                                     weight_decay=float(train_cfg["weight_decay"]))
        model_type = INTEGRAL if method_cfg["name"] == INTEGRAL else MEANFLOW
        ema_objective = cls(
            student_net=ema, teacher_net=teacher_dit, device=str(device),
            channels=int(dataset_cfg["channels"]), image_size=int(dataset_cfg["image_size"]),
            num_classes=dataset_cfg.get("num_classes"),
            flow_ratio=0.0, teacher_cfg_scale=1.0,
            time_sampling=method_cfg.get("time_sampling", "cosine"),
            sigma_min=float(method_cfg.get("sigma_min", 1e-6)),
            use_immiscible=False,
        )
        net = student
        sampler_net = student

    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0)) + 1
        print(f"Resumed from {resume_path} at step {start_step}")

    ema_decay = float(train_cfg.get("ema_decay", 0.9999))
    clip = float(train_cfg.get("grad_clip", 1.0))
    running = {}
    last_time = time.time()
    for step in range(start_step, n_steps):
        try:
            x0, y = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            x0, y = next(iterator)
        x0 = x0.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype == torch.bfloat16):
            if role == "teacher":
                loss, components = _teacher_loss(net, x0, y, None, config, step)
            else:
                result = objective.compute_losses(x0, c=y)
                loss = result["loss"]
                components = {k: v.detach() for k, v in result.items()
                              if torch.is_tensor(v)}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=clip)
        optimizer.step()
        update_ema(ema, net, decay=ema_decay)

        if step % log_every == 0:
            record = {"step": step, "loss": float(loss.detach())}
            for key, value in components.items():
                record[key] = float(value)
            record["grad_norm"] = float(
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1e9)
            )
            record["seconds"] = time.time() - last_time
            last_time = time.time()
            if role != "teacher":
                probe = objective.conditioning_probe(x0, y)
                if probe and probe.get("label_sensitivity") is not None:
                    record["label_sensitivity"] = float(probe["label_sensitivity"])
            if metrics_fh is None:
                metrics_fh = open(metrics_path, "a", encoding="utf-8")
            metrics_fh.write(json.dumps(record) + "\n")
            metrics_fh.flush()
            print(f"step {step}: loss={record['loss']:.4f} gn={record['grad_norm']:.3f}", flush=True)
        if sample_every and step % sample_every == 0 and role != "teacher":
            _save_grid(ema_objective, output_dir, step, int(train_cfg.get("n_sample_images", 50)),
                       train_cfg.get("sample_steps", [1, 2, 4]), device)
        if ckpt_every and step > 0 and step % ckpt_every == 0:
            state = {"model": net.state_dict(), "ema": ema.state_dict(),
                     "optimizer": optimizer.state_dict(), "step": step, "seed": config.get("seed", 0),
                     "model_type": model_type, "model_config": model_config_of(net),
                     "experiment_config": config}
            torch.save(state, ckpt_dir / f"step_{step:07d}.pth")

    state = {"model": net.state_dict(), "ema": ema.state_dict(),
             "optimizer": optimizer.state_dict(), "step": n_steps - 1,
             "seed": config.get("seed", 0), "model_type": model_type,
             "model_config": model_config_of(net), "experiment_config": config}
    torch.save(state, ckpt_dir / "final.pth")
    if metrics_fh is not None:
        metrics_fh.close()
    print(f"Training finished at step {n_steps}; checkpoints in {ckpt_dir}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Upstream-protocol training")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    ensure_project_caches()
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.seed is not None:
        config["seed"] = args.seed
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    overrides = {}
    if args.n_steps is not None:
        overrides["n_steps"] = args.n_steps
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    return run(config, device, resume_path=args.resume, overrides=overrides)


if __name__ == "__main__":
    raise SystemExit(main())
