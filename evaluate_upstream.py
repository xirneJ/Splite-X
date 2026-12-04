"""FID evaluation for upstream-protocol checkpoints (teacher / meanflow / integral).

Sampling follows the reference implementation: teacher uses RectifiedFlow with
its cosine schedule; students integrate z += dt*u (no CFG embedding).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data_utils import build_dataset
from dit import DiT, SMDiT
from evaluate import (
    build_inception,
    compute_fid,
    dataset_statistics,
    generated_statistics,
)
from model import RectifiedFlow
from paths_utils import ensure_project_caches, resolve_project_path
from upstream_splitflow import UpstreamMeanFlowBaseline, UpstreamSplitIntegral

STUDENT_TYPES = {"upstream_meanflow", "upstream_integral"}


def build_net(checkpoint, device):
    cfg = checkpoint["model_config"]
    num_classes = cfg.get("num_classes")
    if checkpoint["model_type"] == "upstream_teacher":
        net = DiT(
            input_size=int(cfg["image_size"]), patch_size=int(cfg["patch_size"]),
            in_channels=int(cfg["in_channels"]), dim=int(cfg["dim"]),
            depth=int(cfg["depth"]), num_heads=int(cfg["num_heads"]),
            num_register_tokens=int(cfg.get("num_register_tokens", 0)),
            num_classes=num_classes, learn_sigma=bool(cfg.get("learn_sigma", False)),
            class_dropout_prob=float(cfg.get("class_dropout_prob", 0.1)),
        ).to(device)
    else:
        net = SMDiT(
            input_size=int(cfg["image_size"]), patch_size=int(cfg["patch_size"]),
            in_channels=int(cfg["in_channels"]), dim=int(cfg["dim"]),
            depth=int(cfg["depth"]), num_heads=int(cfg["num_heads"]),
            num_register_tokens=int(cfg.get("num_register_tokens", 0)),
            num_classes=num_classes, learn_sigma=bool(cfg.get("learn_sigma", False)),
            class_dropout_prob=float(cfg.get("class_dropout_prob", 0.0)),
            use_cfg_embedding=bool(cfg.get("use_cfg_embedding", False)),
            output_mode="velocity",
        ).to(device)
    state = checkpoint.get("ema")
    if state is None:
        state = checkpoint.get("model") or checkpoint.get("ema_model")
    net.load_state_dict(state)
    net.eval()
    return net


def make_generate(checkpoint, net, device, config):
    if checkpoint["model_type"] == "upstream_teacher":
        sampler = RectifiedFlow(
            net=net, device=str(device), channels=int(config["in_channels"]),
            image_size=int(config["image_size"]),
            num_classes=config.get("num_classes"),
            use_logit_normal_cosine=((checkpoint.get("experiment_config") or {})
                                     .get("teacher", {}).get("sampling_schedule", "cosine")
                                     != "linear"),
        )

        def generate(batch, labels, steps, cfg_scale):
            return sampler.sample(batch_size=batch, class_labels=labels,
                                  cfg_scale=float(cfg_scale), sample_steps=int(steps))
    else:
        cls = (UpstreamSplitIntegral if checkpoint["model_type"] == "upstream_integral"
               else UpstreamMeanFlowBaseline)
        objective = cls(
            student_net=net, teacher_net=None, device=str(device),
            channels=int(config["in_channels"]), image_size=int(config["image_size"]),
            num_classes=config.get("num_classes"), flow_ratio=0.0,
        )

        def generate(batch, labels, steps, cfg_scale):
            return objective.sample(batch_size=batch, class_labels=labels,
                                    num_steps=int(steps), cfg_scale=None)
    return generate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="FID for upstream-protocol checkpoints")
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--cfg-scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--stats-dir", default="./fid_stats")
    parser.add_argument("--inception-dim", type=int, default=2048)
    args = parser.parse_args(argv)
    ensure_project_caches()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results = []
    for raw in args.checkpoint:
        path = resolve_project_path(raw)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = checkpoint["model_config"]
        experiment = checkpoint.get("experiment_config") or {}
        dataset_cfg = dict(experiment.get("dataset") or {})
        dataset_cfg.setdefault("name", "cifar10")
        dataset_cfg.setdefault("root", "./data")
        dataset_cfg["batch_size"] = int(args.batch_size)
        dataset_cfg["num_workers"] = 4
        net = build_net(checkpoint, device)
        generate = make_generate(checkpoint, net, device, config)
        inception = build_inception(device, args.inception_dim)
        real_m, real_s = dataset_statistics(
            dataset_cfg, int(args.num_samples), int(args.batch_size), device,
            inception, resolve_project_path(args.stats_dir), int(args.inception_dim),
        )
        entry = {"checkpoint": str(path), "model_type": checkpoint["model_type"],
                 "num_samples": int(args.num_samples), "fid": {}}
        for steps in args.steps:
            for cfg_scale in args.cfg_scales:
                features = generated_statistics(
                    generate, int(args.num_samples), int(args.batch_size),
                    config.get("num_classes"), int(config["in_channels"]),
                    int(steps), float(cfg_scale), device, inception,
                    int(args.seed), int(args.inception_dim),
                )
                fid = compute_fid(real_m, real_s, features)
                entry["fid"][f"{steps}step_cfg{cfg_scale:g}"] = fid
                print(f"{path.parent.parent.name}/{path.name} | {steps}step cfg{cfg_scale:g} | FID={fid:.4f}")
        results.append(entry)
    output = resolve_project_path(args.output) if args.output else (
        resolve_project_path(args.checkpoint[0]).parent / "eval_fid_upstream.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
