"""Velocity teacher: a rectified-flow DiT trained on the same data.

The teacher is used only by the SplitMeanFlow baseline for its zero-interval
boundary condition ``u(z_t, t, t) = v(z_t, t)``.  The Split-Integral Flow
student never uses the teacher in its loss, because its zero-interval boundary
``I(z_t, t, t) = 0`` holds by construction.

Teacher convention (inherited from the upstream implementation): time ``0`` is
noise and time ``1`` is data, ``x_t = sigma_t * noise + alpha_t * x0`` with
``alpha_t = t`` and ``sigma_t = 1 - (1 - sigma_min) t``, so the velocity target
is ``dx_t/dt = x0 - (1 - sigma_min) * noise`` and sampling integrates forward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from dit import DiT

TEACHER_MODEL_TYPE = "teacher_flow"


def build_teacher_dit(model_config: dict, dataset_config: dict) -> DiT:
    """Build the teacher DiT from the ``model``/``dataset`` config sections."""
    if bool(model_config.get("learn_sigma", False)):
        raise ValueError("the teacher velocity objective requires learn_sigma=False")
    return DiT(
        input_size=int(dataset_config["image_size"]),
        patch_size=int(model_config["patch_size"]),
        in_channels=int(dataset_config["channels"]),
        dim=int(model_config["dim"]),
        depth=int(model_config["depth"]),
        num_heads=int(model_config["num_heads"]),
        mlp_ratio=float(model_config.get("mlp_ratio", 4.0)),
        num_register_tokens=int(model_config.get("num_register_tokens", 0)),
        class_dropout_prob=float(model_config.get("class_dropout_prob", 0.1)),
        num_classes=dataset_config.get("num_classes"),
        learn_sigma=False,
    )


def teacher_model_config_from_dit(net: DiT) -> dict:
    """Architecture metadata stored inside a teacher checkpoint."""
    return {
        "image_size": int(net.x_embedder.img_size[0]),
        "in_channels": int(net.in_channels),
        "patch_size": int(net.patch_size),
        "dim": int(net.t_embedder.mlp[-1].out_features),
        "depth": len(net.blocks),
        "num_heads": int(net.num_heads),
        "num_register_tokens": 0,
        "num_classes": net.num_classes,
        "learn_sigma": bool(net.learn_sigma),
    }


class TeacherVelocityObjective(nn.Module):
    """Upstream-style rectified-flow teacher loss (immiscible + contrastive)."""

    def __init__(
        self,
        net: nn.Module,
        device="cuda",
        sigma_min: float = 1e-6,
        lambda_weight: float = 0.001,
        cfg_rate: float = 0.2,
        num_classes: int | None = 10,
        use_immiscible: bool = True,
        immiscible_candidates: int = 4,
    ):
        super().__init__()
        self.net = net
        self.device = device
        self.sigma_min = float(sigma_min)
        self.lambda_weight = float(lambda_weight)
        self.cfg_rate = float(cfg_rate)
        self.num_classes = num_classes
        self.use_cond = num_classes is not None
        self.use_immiscible = bool(use_immiscible)
        self.immiscible_candidates = int(immiscible_candidates)

    def _sample_noise(self, x0: torch.Tensor) -> torch.Tensor:
        if not self.use_immiscible:
            return torch.randn_like(x0)
        batch, candidates = x0.shape[0], self.immiscible_candidates
        if batch <= 1 or candidates <= 1:
            return torch.randn_like(x0)
        noise = torch.randn(
            batch, candidates, *x0.shape[1:], device=x0.device, dtype=x0.dtype
        )
        x_flat = x0.flatten(start_dim=1)
        noise_flat = noise.flatten(start_dim=2)
        distances = torch.norm(x_flat.unsqueeze(1) - noise_flat, dim=2)
        indices = distances.min(dim=1).indices
        batch_indices = torch.arange(batch, device=x0.device)
        return noise[batch_indices, indices]

    def compute_losses(
        self,
        x0: torch.Tensor,
        c: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        return_parts: bool = False,
    ) -> dict:
        batch = x0.shape[0]
        if batch == 0:
            raise ValueError("x0 must contain at least one sample")
        if noise is None:
            noise = self._sample_noise(x0)
        if noise.shape != x0.shape:
            raise ValueError(f"noise shape {noise.shape} must match x0 shape {x0.shape}")
        if c is not None:
            if not torch.is_tensor(c):
                c = torch.tensor(c, device=x0.device)
            c = c.to(device=x0.device, dtype=torch.long)

        t = torch.rand(batch, device=x0.device)
        view = lambda value: value.reshape(-1, *([1] * (x0.ndim - 1)))
        alpha = view(t).to(x0.dtype)
        sigma = view(1.0 - (1.0 - self.sigma_min) * t).to(x0.dtype)
        x_t = sigma * noise + alpha * x0
        positive_velocity = x0 - (1.0 - self.sigma_min) * noise

        if batch > 1:
            permutation = torch.randperm(batch, device=x0.device)
            collision = permutation == torch.arange(batch, device=x0.device)
            permutation = torch.where(
                collision,
                (permutation + 1) % batch,
                permutation,
            )
            negative_velocity = positive_velocity[permutation]
        else:
            negative_velocity = positive_velocity

        labels = c
        if self.cfg_rate > 0.0 and labels is not None:
            drop_mask = torch.rand(batch, device=x0.device) < self.cfg_rate
            labels = torch.where(drop_mask, self.num_classes, labels)

        prediction = self.net(x_t, t, labels)
        positive_loss = F.mse_loss(prediction.float(), positive_velocity.float())
        negative_loss = F.mse_loss(prediction.float(), negative_velocity.float())
        loss = positive_loss - self.lambda_weight * negative_loss

        result = {
            "loss": loss,
            "loss_positive": positive_loss.detach(),
            "loss_negative": negative_loss.detach(),
        }
        if return_parts:
            result["parts"] = {
                "t": t,
                "x_t": x_t,
                "prediction": prediction,
                "positive_velocity": positive_velocity,
                "negative_velocity": negative_velocity,
            }
        return result

    @torch.no_grad()
    def conditioning_probe(self, x0, c, noise=None):
        """label_sensitivity + uncond_gap probes (see the integral objective)."""
        if not self.use_cond or c is None:
            return None
        batch = x0.shape[0]
        if batch < 2:
            return None
        if noise is None:
            noise = self._sample_noise(x0)
        t = torch.rand(batch, device=x0.device)
        view = lambda value: value.reshape(-1, *([1] * (x0.ndim - 1)))
        alpha = view(t).to(x0.dtype)
        sigma = view(1.0 - (1.0 - self.sigma_min) * t).to(x0.dtype)
        x_t = sigma * noise + alpha * x0
        predicted = self.net(x_t, t, c)
        shifted = self.net(x_t, t, c.roll(1))
        scale = predicted.abs().mean().clamp_min(1e-6)
        result = {
            "label_sensitivity": float(
                ((predicted - shifted).abs().mean() / scale).item()
            )
        }
        try:
            null_labels = torch.full_like(c, int(self.num_classes))
            null_prediction = self.net(x_t, t, null_labels)
            result["uncond_gap"] = float(
                ((predicted - null_prediction).abs().mean() / scale).item()
            )
        except (IndexError, RuntimeError):
            result["uncond_gap"] = None
        return result

    @torch.no_grad()
    def label_sensitivity(self, x0, c, noise=None):
        """Relative prediction change when labels are rolled (float wrapper)."""
        probe = self.conditioning_probe(x0, c, noise=noise)
        return None if probe is None else probe["label_sensitivity"]


def load_teacher_model(checkpoint_path, device="cuda") -> nn.Module:
    """Load a frozen teacher DiT from a teacher checkpoint produced by :mod:`train`."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = dict(checkpoint.get("model_config") or {})
    if not model_config:
        raise ValueError(
            f"teacher checkpoint {checkpoint_path} has no 'model_config'; "
            "train the teacher with this repository's train.py so the architecture "
            "is recorded in the checkpoint"
        )
    net = DiT(
        input_size=int(model_config["image_size"]),
        patch_size=int(model_config["patch_size"]),
        in_channels=int(model_config["in_channels"]),
        dim=int(model_config["dim"]),
        depth=int(model_config["depth"]),
        num_heads=int(model_config["num_heads"]),
        mlp_ratio=float(model_config.get("mlp_ratio", 4.0)),
        num_register_tokens=int(model_config.get("num_register_tokens", 0)),
        class_dropout_prob=float(model_config.get("class_dropout_prob", 0.1)),
        num_classes=model_config.get("num_classes"),
        learn_sigma=bool(model_config.get("learn_sigma", False)),
    )
    state = checkpoint.get("ema_model")
    if state is None:
        state = checkpoint.get("ema")
    if state is None:
        state = checkpoint.get("model")
    if state is None:
        raise ValueError(f"no model/ema weights found in teacher checkpoint {checkpoint_path}")
    net.load_state_dict(state)
    net.to(device).eval()
    for parameter in net.parameters():
        parameter.requires_grad = False
    return net
