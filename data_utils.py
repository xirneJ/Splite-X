"""Dataset and dataloader builders shared by training, evaluation and inference."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
from torchvision import datasets
from torchvision import transforms as T

from paths_utils import resolve_project_path

DATASET_DEFAULTS = {
    "cifar10": {
        "image_size": 32,
        "channels": 3,
        "num_classes": 10,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "horizontal_flip": True,
    },
    "mnist": {
        "image_size": 28,
        "channels": 1,
        "num_classes": 10,
        "mean": (0.5,),
        "std": (0.5,),
        "horizontal_flip": False,
    },
    "synthetic": {
        "image_size": 8,
        "channels": 3,
        "num_classes": 10,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "horizontal_flip": False,
        "num_samples": 256,
    },
}
DATASET_NAMES = tuple(DATASET_DEFAULTS)


def dataset_defaults(name: str) -> dict:
    if name not in DATASET_DEFAULTS:
        raise ValueError(
            f"unknown dataset {name!r}; supported datasets: {sorted(DATASET_NAMES)}"
        )
    return dict(DATASET_DEFAULTS[name])


def build_transform(dataset_config: dict, train: bool):
    name = dataset_config["name"]
    defaults = dataset_defaults(name)
    image_size = int(dataset_config["image_size"])
    steps = []
    native_size = int(defaults["image_size"])
    if image_size != native_size:
        steps.append(T.Resize((image_size, image_size)))
    if train and dataset_config.get("horizontal_flip"):
        steps.append(T.RandomHorizontalFlip())
    steps.append(T.ToTensor())
    steps.append(T.Normalize(defaults["mean"], defaults["std"]))
    return T.Compose(steps)


def build_dataset(dataset_config: dict, train: bool = True):
    name = dataset_config["name"]
    # Dataset files always live under the project root (or at an absolute path
    # explicitly provided by the user).
    root = str(resolve_project_path(dataset_config["root"]))
    download = bool(dataset_config.get("download", True))
    transform = build_transform(dataset_config, train)
    if name == "cifar10":
        return datasets.CIFAR10(
            root=root, train=train, download=download, transform=transform
        )
    if name == "mnist":
        return datasets.MNIST(
            root=root, train=train, download=download, transform=transform
        )
    if name == "synthetic":
        # Deterministic random tensors in [-1, 1]: CPU smoke tests without a
        # dataset download.
        num_samples = int(dataset_config.get("num_samples", 256))
        num_classes = dataset_config.get("num_classes")
        generator = torch.Generator().manual_seed(int(dataset_config.get("seed", 0)))
        images = (
            torch.rand(
                num_samples,
                int(dataset_config["channels"]),
                int(dataset_config["image_size"]),
                int(dataset_config["image_size"]),
                generator=generator,
            )
            * 2.0
            - 1.0
        )
        labels = (
            torch.randint(0, int(num_classes), (num_samples,), generator=generator)
            if num_classes is not None
            else torch.zeros(num_samples, dtype=torch.long)
        )
        return TensorDataset(images, labels)
    raise ValueError(f"unknown dataset {name!r}")


def build_dataloader(
    dataset_config: dict,
    train: bool = True,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    drop_last: bool = True,
):
    """Build a dataloader, sharding it across ranks when distributed."""
    dataset = build_dataset(dataset_config, train=train)
    sampler = None
    if train and distributed and world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=drop_last,
        )
    num_workers = int(dataset_config.get("num_workers", 0))
    kwargs = dict(
        batch_size=int(dataset_config["batch_size"]),
        sampler=sampler,
        shuffle=(train and sampler is None),
        num_workers=num_workers,
        pin_memory=bool(dataset_config.get("pin_memory", True)),
        drop_last=drop_last,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = int(dataset_config.get("prefetch_factor", 2))
    dataloader = DataLoader(dataset, **kwargs)
    return dataloader, sampler


def infinite_batches(dataloader):
    """Cycle a dataloader forever."""
    while True:
        for batch in dataloader:
            yield batch


def to_neg1_1(tensor: torch.Tensor) -> torch.Tensor:
    return tensor * 2.0 - 1.0


def to_unit_interval(tensor: torch.Tensor) -> torch.Tensor:
    return ((tensor + 1.0) * 0.5).clamp(0.0, 1.0)
