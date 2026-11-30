"""Checkpoint inference for Split-Integral Flow and the SplitMeanFlow baseline.

The checkpoint's ``model_type`` marker selects the sampling interface:

* ``split_integral_flow`` – the network predicts the interval integral and the
  sampler subtracts it while walking ``t: 1 -> 0``.
* ``split_meanflow`` – the network predicts the mean velocity and the sampler
  integrates it while walking ``t: 0 -> 1``.

Old mean-velocity checkpoints without an explicit marker are rejected instead of
being silently interpreted through the wrong interface.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid, save_image

from baseline_splitmeanflow import SplitMeanFlowBaseline
from checkpoint_utils import (
    BASELINE_MODEL_TYPE,
    INTEGRAL_MODEL_TYPE,
    SUPPORTED_STUDENT_MODEL_TYPES,
    architecture_from_checkpoint,
    checkpoint_model_type,
    checkpoint_state_dict,
)
from dit import SMDiT
from paths_utils import ensure_project_caches, resolve_project_path
from splitmeanflow import SplitIntegralFlow


class DiTInference:
    def __init__(self, checkpoint_path, device="cuda"):
        self.device = device

        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model_type = checkpoint_model_type(checkpoint)
        if model_type not in SUPPORTED_STUDENT_MODEL_TYPES:
            raise ValueError(
                f"Unsupported checkpoint model_type={model_type!r}; "
                f"expected one of {list(SUPPORTED_STUDENT_MODEL_TYPES)}. "
                "Old mean-velocity checkpoints cannot be used by this sampler."
            )
        self.model_type = model_type
        arch = architecture_from_checkpoint(checkpoint)

        self.image_size = arch["image_size"]
        self.image_channels = arch["in_channels"]
        self.num_classes = arch["num_classes"]
        self.patch_size = arch["patch_size"]
        self.model_dim = arch["dim"]
        self.model_depth = arch["depth"]
        self.model_num_heads = arch["num_heads"]
        self.num_register_tokens = arch["num_register_tokens"]
        self.class_dropout_prob = arch["class_dropout_prob"]
        self.use_cfg_embedding = arch["use_cfg_embedding"]

        output_mode = "integral" if model_type == INTEGRAL_MODEL_TYPE else "velocity"
        print(f"Initializing SMDiT ({model_type}, output_mode={output_mode})...")
        self.model = SMDiT(
            input_size=self.image_size,
            patch_size=self.patch_size,
            in_channels=self.image_channels,
            dim=self.model_dim,
            depth=self.model_depth,
            num_heads=self.model_num_heads,
            num_register_tokens=self.num_register_tokens,
            num_classes=self.num_classes,
            learn_sigma=arch["learn_sigma"],
            class_dropout_prob=self.class_dropout_prob,
            use_cfg_embedding=self.use_cfg_embedding,
            output_mode=output_mode,
        ).to(device)
        self.model.load_state_dict(checkpoint_state_dict(checkpoint))
        self.model.eval()

        config = checkpoint.get("config") or {}
        if model_type == INTEGRAL_MODEL_TYPE:
            self.sampler = SplitIntegralFlow(
                student_net=self.model,
                device=device,
                channels=self.image_channels,
                image_size=self.image_size,
                num_classes=self.num_classes,
                min_time_gap=config.get("min_time_gap", 1e-4),
                cfg_scale=1.0,
            )
        else:
            self.sampler = SplitMeanFlowBaseline(
                student_net=self.model,
                teacher_net=None,
                device=device,
                channels=self.image_channels,
                image_size=self.image_size,
                num_classes=self.num_classes,
                flow_ratio=0.0,
                cfg_scale=1.0,
            )

        print("Model loaded successfully!")

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, num_samples=16, class_labels=None, cfg_scale=3.0,
               num_steps=50, seed=None):
        """Sample images from the model; returns a tensor in [0, 1]."""
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        print(f"Sampling {num_samples} images with CFG scale {cfg_scale}...")

        if class_labels is not None:
            if isinstance(class_labels, int):
                class_labels = torch.full((num_samples,), class_labels, device=self.device)
            elif isinstance(class_labels, list):
                class_labels = torch.tensor(class_labels, device=self.device)
            else:
                class_labels = class_labels.to(self.device)

            if len(class_labels) < num_samples:
                class_labels = class_labels.repeat(
                    num_samples // len(class_labels) + 1
                )
            class_labels = class_labels[:num_samples]

        images = self.sampler.sample(
            batch_size=num_samples,
            class_labels=class_labels,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
        )

        # Checkpoints and sampling operate in [-1, 1]; image utilities use [0, 1].
        return ((images + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def sample_all_classes(self, samples_per_class=10, cfg_scale=3.0,
                           num_steps=50, seed=None):
        """Sample images for all classes (0-9)."""
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        print(f"Sampling all classes with {samples_per_class} samples per class...")
        images = self.sampler.sample_each_class(
            n_per_class=samples_per_class,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
        )

        return ((images + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def sample_grid(self, rows=4, cols=4, cfg_scale=3.0, num_steps=50,
                    class_labels=None, seed=None):
        """Sample a grid of images."""
        num_samples = rows * cols
        images = self.sample(
            num_samples=num_samples,
            class_labels=class_labels,
            cfg_scale=cfg_scale,
            num_steps=num_steps,
            seed=seed,
        )
        return make_grid(images, nrow=cols, normalize=False)

    @torch.no_grad()
    def sample_trajectory(self, num_samples=4, class_labels=None, cfg_scale=3.0,
                          num_steps=50, seed=None):
        """Sample images and return the full trajectory for visualization."""
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        print(f"Sampling {num_samples} trajectories with CFG scale {cfg_scale}...")

        if class_labels is None:
            class_labels = torch.randint(
                0, self.num_classes, (num_samples,), device=self.device
            )
        elif isinstance(class_labels, int):
            class_labels = torch.full(
                (num_samples,), class_labels, device=self.device
            )
        elif isinstance(class_labels, list):
            class_labels = torch.tensor(class_labels, device=self.device)

        final_images, trajectory = self.sampler.sample(
            batch_size=num_samples,
            class_labels=class_labels,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            return_all_steps=True,
        )

        trajectory = ((trajectory + 1.0) * 0.5).clamp(0.0, 1.0)
        final_images = trajectory[-1]
        return final_images, trajectory

    # ------------------------------------------------------------------ outputs
    def save_samples(self, output_dir="outputs", num_samples=64,
                     cfg_scale=3.0, seed=42):
        """Generate and save sample images."""
        os.makedirs(output_dir, exist_ok=True)

        print("Generating class grid...")
        class_grid = self.sample_all_classes(
            samples_per_class=10,
            cfg_scale=cfg_scale,
            seed=seed,
        )
        grid = make_grid(class_grid, nrow=10, normalize=False)
        save_image(grid, os.path.join(output_dir, f"class_grid_cfg{cfg_scale}.png"))

        print("Generating random samples...")
        for cfg in [1.0, 2.0, 3.0, 5.0, 7.0]:
            random_grid = self.sample_grid(
                rows=8, cols=8, cfg_scale=cfg, seed=seed
            )
            save_image(random_grid, os.path.join(output_dir, f"random_grid_cfg{cfg}.png"))

        print("Generating trajectory visualization...")
        final_images, trajectory = self.sample_trajectory(
            num_samples=16,
            cfg_scale=cfg_scale,
            num_steps=50,
            seed=seed,
        )
        trajectory_indices = [0, len(trajectory)//4, len(trajectory)//2,
                              3*len(trajectory)//4, -1]
        trajectory_frames = [trajectory[idx].clamp(0, 1) for idx in trajectory_indices]
        trajectory_grid = make_grid(
            torch.cat(trajectory_frames, dim=0),
            nrow=len(trajectory_indices),
            normalize=False,
        )
        save_image(trajectory_grid, os.path.join(output_dir, "trajectory_visualization.png"))

        print(f"Samples saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Split-Integral Flow checkpoint inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Directory to save outputs")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    parser.add_argument("--num_samples", type=int, default=64,
                        help="Number of samples to generate")
    parser.add_argument("--cfg_scale", type=float, default=3.0,
                        help="Classifier-free guidance scale")
    parser.add_argument("--num_steps", type=int, default=50,
                        help="Number of sampling steps")
    parser.add_argument("--class_label", type=int, default=None,
                        help="Specific class to sample (0-9), or None for random")

    parser.add_argument("--action", type=str, default="sample",
                        choices=["sample", "grid", "all_classes", "trajectory", "all"],
                        help="What to generate")

    args = parser.parse_args()
    ensure_project_caches()
    # Keep checkpoints and generated images under the project root.
    args.checkpoint = str(resolve_project_path(args.checkpoint))
    args.output_dir = str(resolve_project_path(args.output_dir))
    model = DiTInference(args.checkpoint, device=args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.action == "sample":
        images = model.sample(
            num_samples=args.num_samples,
            class_labels=args.class_label,
            cfg_scale=args.cfg_scale,
            num_steps=args.num_steps,
            seed=args.seed,
        )
        for i, img in enumerate(images):
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            if img_np.shape[-1] == 1:
                img_np = img_np[..., 0]
            Image.fromarray(img_np).save(
                os.path.join(args.output_dir, f"sample_{i:04d}.png")
            )
        grid = make_grid(images, nrow=int(np.sqrt(args.num_samples)), normalize=False)
        save_image(grid, os.path.join(args.output_dir, "samples_grid.png"))

    elif args.action == "grid":
        grid = model.sample_grid(
            rows=8, cols=8,
            cfg_scale=args.cfg_scale,
            num_steps=args.num_steps,
            class_labels=args.class_label,
            seed=args.seed,
        )
        save_image(grid, os.path.join(args.output_dir, "grid.png"))

    elif args.action == "all_classes":
        images = model.sample_all_classes(
            samples_per_class=10,
            cfg_scale=args.cfg_scale,
            num_steps=args.num_steps,
            seed=args.seed,
        )
        grid = make_grid(images, nrow=10, normalize=False)
        save_image(grid, os.path.join(args.output_dir, "all_classes.png"))

    elif args.action == "trajectory":
        final_images, trajectory = model.sample_trajectory(
            num_samples=16,
            class_labels=args.class_label,
            cfg_scale=args.cfg_scale,
            num_steps=args.num_steps,
            seed=args.seed,
        )
        grid = make_grid(final_images, nrow=4, normalize=False)
        save_image(grid, os.path.join(args.output_dir, "trajectory_final.png"))
        for i, frame_idx in enumerate([0, len(trajectory)//4, len(trajectory)//2,
                                       3*len(trajectory)//4, -1]):
            frame = trajectory[frame_idx].clamp(0, 1)
            frame_grid = make_grid(frame, nrow=4, normalize=False)
            save_image(frame_grid, os.path.join(args.output_dir, f"trajectory_frame_{i}.png"))

    elif args.action == "all":
        model.save_samples(args.output_dir, num_samples=64,
                           cfg_scale=args.cfg_scale, seed=args.seed)

    print(f"\nGenerated images saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
