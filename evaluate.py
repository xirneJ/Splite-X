"""Evaluate Split-Integral Flow / SplitMeanFlow checkpoints with FID.

FID is reported for every (sampling steps, CFG scale) pair.  The same fixed
noise and class labels are used for every pair of a checkpoint so the numbers
are paired comparisons rather than independent draws.

The real-dataset Inception statistics are cached under ``--stats-dir``; the
generated features are never cached because the checkpoint changes.

``--no-fid`` only runs the generation path (useful to smoke-test a checkpoint
without downloading Inception weights).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from baseline_splitmeanflow import SplitMeanFlowBaseline
from checkpoint_utils import (
    BASELINE_MODEL_TYPE,
    INTEGRAL_MODEL_TYPE,
    TEACHER_MODEL_TYPE,
    architecture_from_checkpoint,
    checkpoint_model_type,
    checkpoint_state_dict,
)
from data_utils import build_dataset, to_unit_interval
from dit import DiT, SMDiT
from model import RectifiedFlow
from paths_utils import ensure_project_caches, resolve_project_path
from splitmeanflow import SplitIntegralFlow


# --------------------------------------------------------------------------- #
# Checkpoint dispatch.
# --------------------------------------------------------------------------- #
def dataset_config_from_checkpoint(
    checkpoint: dict, arch: dict, data_root=None, batch_size: int = 256, num_workers: int = 0
) -> dict:
    experiment_config = checkpoint.get("experiment_config") or {}
    dataset_config = experiment_config.get("dataset")
    if dataset_config:
        dataset_config = dict(dataset_config)
    else:
        name = "mnist" if int(arch["in_channels"]) == 1 else "cifar10"
        dataset_config = {
            "name": name,
            "root": "./data",
            "image_size": int(arch["image_size"]),
            "channels": int(arch["in_channels"]),
            "num_classes": arch["num_classes"],
            "download": True,
            "horizontal_flip": False,
        }
    if data_root is not None:
        dataset_config["root"] = data_root
    # Real-dataset files are anchored to the project root, like training data.
    dataset_config["root"] = str(resolve_project_path(dataset_config["root"]))
    dataset_config["batch_size"] = int(batch_size)
    dataset_config["num_workers"] = int(num_workers)
    dataset_config["horizontal_flip"] = False
    return dataset_config


def build_evaluator(checkpoint_path, device, weights="ema"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_type = checkpoint_model_type(checkpoint)
    if model_type is None:
        raise ValueError(
            f"{checkpoint_path} has no model_type marker; "
            "cannot choose the sampling interface"
        )
    arch = architecture_from_checkpoint(checkpoint)
    if weights in ("ema", "model") and checkpoint.get(weights) is not None:
        state = checkpoint[weights]
    else:
        state = checkpoint_state_dict(checkpoint)

    num_register_tokens = int(arch["num_register_tokens"])
    if model_type == INTEGRAL_MODEL_TYPE:
        net = SMDiT(
            input_size=arch["image_size"],
            patch_size=arch["patch_size"],
            in_channels=arch["in_channels"],
            dim=arch["dim"],
            depth=arch["depth"],
            num_heads=arch["num_heads"],
            num_register_tokens=num_register_tokens,
            num_classes=arch["num_classes"],
            learn_sigma=arch["learn_sigma"],
            class_dropout_prob=arch["class_dropout_prob"],
            use_cfg_embedding=arch["use_cfg_embedding"],
            output_mode="integral",
        ).to(device)
        net.load_state_dict(state)
        net.eval()
        sampler = SplitIntegralFlow(
            student_net=net,
            device=device,
            channels=arch["in_channels"],
            image_size=arch["image_size"],
            num_classes=arch["num_classes"],
        )

        def generate(batch, labels, steps, cfg_scale):
            return sampler.sample(
                batch_size=batch,
                class_labels=labels,
                num_steps=int(steps),
                cfg_scale=float(cfg_scale),
            )

    elif model_type == BASELINE_MODEL_TYPE:
        net = SMDiT(
            input_size=arch["image_size"],
            patch_size=arch["patch_size"],
            in_channels=arch["in_channels"],
            dim=arch["dim"],
            depth=arch["depth"],
            num_heads=arch["num_heads"],
            num_register_tokens=num_register_tokens,
            num_classes=arch["num_classes"],
            learn_sigma=arch["learn_sigma"],
            class_dropout_prob=arch["class_dropout_prob"],
            use_cfg_embedding=arch["use_cfg_embedding"],
            output_mode="velocity",
        ).to(device)
        net.load_state_dict(state)
        net.eval()
        sampler = SplitMeanFlowBaseline(
            student_net=net,
            teacher_net=None,
            device=device,
            channels=arch["in_channels"],
            image_size=arch["image_size"],
            num_classes=arch["num_classes"],
            flow_ratio=0.0,
        )

        def generate(batch, labels, steps, cfg_scale):
            return sampler.sample(
                batch_size=batch,
                class_labels=labels,
                num_steps=int(steps),
                cfg_scale=float(cfg_scale),
            )

    elif model_type == TEACHER_MODEL_TYPE:
        net = DiT(
            input_size=arch["image_size"],
            patch_size=arch["patch_size"],
            in_channels=arch["in_channels"],
            dim=arch["dim"],
            depth=arch["depth"],
            num_heads=arch["num_heads"],
            num_register_tokens=num_register_tokens,
            num_classes=arch["num_classes"],
            learn_sigma=arch["learn_sigma"],
            class_dropout_prob=arch["class_dropout_prob"],
        ).to(device)
        net.load_state_dict(state)
        net.eval()
        teacher_config = (checkpoint.get("experiment_config") or {}).get("teacher") or {}
        sampler = RectifiedFlow(
            net,
            device=str(device),
            channels=arch["in_channels"],
            image_size=arch["image_size"],
            num_classes=arch["num_classes"],
            use_logit_normal_cosine=(teacher_config.get("sampling_schedule", "cosine") == "cosine"),
        )

        def generate(batch, labels, steps, cfg_scale):
            return sampler.sample(
                batch_size=batch,
                class_labels=labels,
                cfg_scale=float(cfg_scale),
                sample_steps=int(steps),
            )

    else:
        raise ValueError(f"unsupported checkpoint model_type {model_type!r}")

    return {
        "checkpoint": checkpoint,
        "model_type": model_type,
        "arch": arch,
        "net": net,
        "generate": generate,
        "dataset_config": dataset_config_from_checkpoint(checkpoint, arch),
    }


# --------------------------------------------------------------------------- #
# Inception features / FID.
# --------------------------------------------------------------------------- #
def build_inception(device, feature_dim: int = 2048):
    from pytorch_fid.inception import InceptionV3

    block_index = InceptionV3.BLOCK_INDEX_BY_DIM[feature_dim]
    return InceptionV3([block_index]).to(device)


@torch.inference_mode()
def inception_features(inception, images: torch.Tensor, channels: int) -> torch.Tensor:
    if int(channels) == 1:
        images = repeat(images, "b 1 ... -> b c ...", c=3)
    features = inception(images)[0]
    if features.size(2) != 1 or features.size(3) != 1:
        features = F.adaptive_avg_pool2d(features, output_size=(1, 1))
    return rearrange(features, "... 1 1 -> ...")


def dataset_statistics(
    dataset_config: dict,
    num_samples: int,
    batch_size: int,
    device,
    inception,
    stats_dir: Path,
    feature_dim: int,
):
    cache_path = stats_dir / (
        f"fid_stats_{dataset_config['name']}_"
        f"{dataset_config['image_size']}_{num_samples}_{feature_dim}.npz"
    )
    if cache_path.is_file():
        cached = np.load(cache_path)
        print(f"Loaded real-dataset FID statistics from {cache_path}")
        return cached["m2"], cached["s2"]

    stats_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset({**dataset_config, "horizontal_flip": False}, train=True)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    features = []
    collected = 0
    print(f"Computing Inception features for {num_samples} real images...")
    for images, _ in loader:
        images = to_unit_interval(images.to(device))
        features.append(inception_features(inception, images, dataset_config["channels"]).cpu())
        collected += images.shape[0]
        if collected >= num_samples:
            break
    stacked = torch.cat(features, dim=0)[:num_samples].numpy()
    m2 = np.mean(stacked, axis=0)
    s2 = np.cov(stacked, rowvar=False)
    np.savez_compressed(cache_path, m2=m2, s2=s2)
    print(f"Cached real-dataset FID statistics to {cache_path}")
    return m2, s2


@torch.inference_mode()
def generated_statistics(
    generate,
    num_samples: int,
    batch_size: int,
    num_classes,
    channels: int,
    steps: int,
    cfg_scale: float,
    device,
    inception,
    seed: int,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    features = []
    collected = 0
    while collected < num_samples:
        batch = min(batch_size, num_samples - collected)
        if num_classes is not None:
            labels = torch.randint(
                0, int(num_classes), (batch,), device=device, generator=generator
            )
        else:
            labels = None
        images = generate(batch, labels, steps, cfg_scale)
        images = to_unit_interval(images.to(device))
        features.append(inception_features(inception, images, channels).cpu())
        collected += batch
    return torch.cat(features, dim=0)[:num_samples].numpy()


def compute_fid(real_m, real_s, fake_features) -> float:
    """Fréchet distance between two Gaussian feature distributions.

    Implemented directly (instead of ``pytorch_fid.fid_score``) so the result
    does not depend on the scipy ``sqrtm(disp=...)`` API that was removed in
    newer scipy releases.
    """
    from scipy import linalg

    fake_m = np.mean(fake_features, axis=0)
    fake_s = np.cov(fake_features, rowvar=False)
    diff = real_m - fake_m
    covariance_mean = linalg.sqrtm(real_s @ fake_s)
    if np.iscomplexobj(covariance_mean):
        covariance_mean = covariance_mean.real
    fid = float(
        diff @ diff
        + np.trace(real_s + fake_s - 2.0 * covariance_mean)
    )
    if not math.isfinite(fid):
        raise RuntimeError(f"non-finite FID ({fid}); increase --num-samples")
    return fid


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #
def _output_stem(checkpoint_path) -> str:
    path = Path(checkpoint_path)
    run_name = path.parent.parent.name if path.parent.name == "checkpoints" else path.parent.name
    return f"{run_name}_{path.stem}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="FID evaluation for Split-Integral Flow checkpoints")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="Checkpoint path(s)")
    parser.add_argument("--data-root", default=None, help="Override the dataset root")
    parser.add_argument("--num-samples", type=int, default=10000, help="FID sample count")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--cfg-scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weights",
        choices=["ema", "model", "both"],
        default="ema",
        help="Evaluate the EMA weights (default), the online weights, or both",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--stats-dir", default="./fid_stats")
    parser.add_argument("--inception-dim", type=int, default=2048)
    parser.add_argument("--output", default=None, help="JSON output path")
    parser.add_argument("--no-fid", action="store_true", help="Only exercise the generation path")
    parser.add_argument("--grid-samples", type=int, default=64, help="Grid size when --no-fid")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    ensure_project_caches()
    args = parse_args(argv)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    stats_dir = resolve_project_path(args.stats_dir)
    first_checkpoint = resolve_project_path(args.checkpoint[0])
    output_path = (
        resolve_project_path(args.output)
        if args.output
        else first_checkpoint.parent / "eval_fid.json"
    )
    inception = None if args.no_fid else build_inception(device, args.inception_dim)

    weight_sets = (
        ["ema"] if args.weights == "ema"
        else ["model"] if args.weights == "model"
        else ["ema", "model"]
    )

    results = []
    for raw_checkpoint in args.checkpoint:
        checkpoint_path = resolve_project_path(raw_checkpoint)
        run_name = (
            checkpoint_path.parent.parent.name
            if checkpoint_path.parent.name == "checkpoints"
            else checkpoint_path.parent.name
        )
        label = f"{run_name}/{checkpoint_path.name}"
        for weights in weight_sets:
            evaluator = build_evaluator(checkpoint_path, device, weights=weights)
            arch = evaluator["arch"]
            dataset_config = evaluator["dataset_config"]
            dataset_config["batch_size"] = min(int(args.batch_size), int(args.num_samples))
            channels = int(arch["in_channels"])
            num_classes = arch["num_classes"]
            entry = {
                "checkpoint": str(checkpoint_path),
                "weights": weights,
                "model_type": evaluator["model_type"],
                "dataset": dataset_config["name"],
                "num_samples": int(args.num_samples),
                "fid": {},
            }

            if not args.no_fid:
                real_m, real_s = dataset_statistics(
                    dataset_config,
                    int(args.num_samples),
                    int(args.batch_size),
                    device,
                    inception,
                    stats_dir,
                    int(args.inception_dim),
                )
                for steps in args.steps:
                    for cfg_scale in args.cfg_scales:
                        features = generated_statistics(
                            evaluator["generate"],
                            int(args.num_samples),
                            int(args.batch_size),
                            num_classes,
                            channels,
                            int(steps),
                            float(cfg_scale),
                            device,
                            inception,
                            int(args.seed),
                        )
                        fid = compute_fid(real_m, real_s, features)
                        key = f"{steps}step_cfg{cfg_scale:g}"
                        entry["fid"][key] = fid
                        print(f"{label} [{weights}] | {key} | FID={fid:.4f}")
            else:
                # Generation smoke test: one fixed batch, saved as a grid.
                torch.manual_seed(int(args.seed))
                batch = min(int(args.grid_samples), int(args.num_samples))
                if num_classes is not None:
                    labels = torch.arange(batch, device=device) % int(num_classes)
                else:
                    labels = None
                images = evaluator["generate"](batch, labels, int(args.steps[0]), float(args.cfg_scales[0]))
                grid_images = to_unit_interval(images).cpu()
                if grid_images.shape[1] == 1:
                    grid_images = grid_images.repeat(1, 3, 1, 1)
                grid = make_grid(grid_images, nrow=int(math.ceil(math.sqrt(batch))))
                grid_path = output_path.parent / (
                    f"{_output_stem(checkpoint_path)}_{weights}_samples.png"
                )
                grid_path.parent.mkdir(parents=True, exist_ok=True)
                save_image(grid, grid_path)
                entry["samples_grid"] = str(grid_path)
                entry["generate_shape"] = list(images.shape)
                entry["fid"] = None
                print(
                    f"{label} [{weights}] | generated "
                    f"{tuple(images.shape)} -> {grid_path}"
                )

            results.append(entry)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
