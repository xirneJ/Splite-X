"""Conditional-accuracy evaluation for generated samples (report V3 §11.2).

FID alone cannot tell whether the class condition is actually used.  This script
trains a small classifier on the real dataset (cached under ``runs/classifiers``)
and reports, for each checkpoint / NFE / CFG combination, the fraction of
generated samples that the classifier assigns to the *requested* class, plus the
worst per-class accuracy.

Usage::

    python classifier_eval.py \
        --checkpoint runs/unified_cifar_meanflow/checkpoints/final.pth \
                     runs/unified_cifar_integral_teacher/checkpoints/final.pth \
        --steps 1 2 4 --cfg-scales 1.0 2.0 --n-per-class 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_utils import build_dataset, dataset_defaults
from evaluate import build_evaluator
from paths_utils import ensure_project_caches, resolve_project_path


class SmallCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


def _checkpoint_dataset(dataset_config: dict) -> dict:
    defaults = dataset_defaults(dataset_config["name"])
    return {
        "name": dataset_config["name"],
        "root": dataset_config.get("root", "./data"),
        "image_size": int(dataset_config.get("image_size", defaults["image_size"])),
        "channels": int(dataset_config.get("channels", defaults["channels"])),
        "num_classes": dataset_config.get("num_classes", defaults["num_classes"]),
        "download": bool(dataset_config.get("download", True)),
        "horizontal_flip": False,
    }


def get_classifier(dataset_config: dict, device, cache_dir: Path):
    """Train (or load) a small classifier on the real dataset."""
    num_classes = int(dataset_config["num_classes"])
    channels = int(dataset_config["channels"])
    cache_path = cache_dir / (
        f"{dataset_config['name']}_{dataset_config['image_size']}_{num_classes}.pt"
    )
    net = SmallCNN(channels, num_classes).to(device)
    if cache_path.is_file():
        net.load_state_dict(torch.load(cache_path, map_location=device))
        net.eval()
        print(f"Loaded classifier from {cache_path}")
        return net

    train_dataset = build_dataset(dataset_config, train=True)
    test_dataset = build_dataset(dataset_config, train=False)
    loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0, drop_last=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for epoch in range(3):
        net.train()
        running = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(net(images), labels)
            loss.backward()
            optimizer.step()
            running += float(loss)
        print(f"[classifier] epoch {epoch + 1}/3 loss={running / max(1, len(loader)):.4f}")

    net.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in DataLoader(test_dataset, batch_size=512, num_workers=0):
            predicted = net(images.to(device)).argmax(dim=1).cpu()
            correct += int((predicted == labels).sum())
            total += labels.numel()
    accuracy = correct / max(1, total)
    print(f"[classifier] real test accuracy = {accuracy:.4f}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), cache_path)
    return net


@torch.no_grad()
def conditional_accuracy(evaluator, classifier, device, steps, cfg_scale, n_per_class):
    num_classes = int(evaluator["arch"]["num_classes"])
    labels = torch.arange(num_classes, device=device).repeat(n_per_class)
    images = evaluator["generate"](labels.numel(), labels, steps, cfg_scale)
    predictions = classifier(images).argmax(dim=1)
    correct = (predictions == labels).float()
    per_class = [
        float(correct[labels == c].mean()) for c in range(num_classes)
    ]
    return float(correct.mean()), min(per_class), per_class


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Conditional accuracy of generated samples")
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--cfg-scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--n-per-class", type=int, default=200)
    parser.add_argument("--weights", choices=["ema", "model", "both"], default="ema")
    parser.add_argument("--device", default=None)
    parser.add_argument("--cache-dir", default="runs/classifiers")
    args = parser.parse_args(argv)

    ensure_project_caches()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cache_dir = resolve_project_path(args.cache_dir)
    weight_sets = ["ema"] if args.weights == "ema" else (
        ["model"] if args.weights == "model" else ["ema", "model"]
    )

    print(f"{'checkpoint':<48}{'weights':>8}{'steps':>6}{'cfg':>6}{'cond_acc':>10}{'worst':>8}")
    for raw_checkpoint in args.checkpoint:
        checkpoint_path = resolve_project_path(raw_checkpoint)
        for weights in weight_sets:
            evaluator = build_evaluator(checkpoint_path, device, weights=weights)
            dataset_config = _checkpoint_dataset(evaluator["dataset_config"])
            classifier = get_classifier(dataset_config, device, cache_dir)
            run_name = (
                checkpoint_path.parent.parent.name
                if checkpoint_path.parent.name == "checkpoints"
                else checkpoint_path.parent.name
            )
            for steps in args.steps:
                for cfg_scale in args.cfg_scales:
                    accuracy, worst, _ = conditional_accuracy(
                        evaluator,
                        classifier,
                        device,
                        int(steps),
                        float(cfg_scale),
                        int(args.n_per_class),
                    )
                    print(
                        f"{run_name + '/' + checkpoint_path.stem:<48}"
                        f"{weights:>8}{steps:>6}{cfg_scale:>6.1f}"
                        f"{accuracy:>10.4f}{worst:>8.4f}"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
