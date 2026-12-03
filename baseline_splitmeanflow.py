"""SplitMeanFlow baseline: mean-velocity parameterization + teacher distillation.

The experimental comparison in this repository is:

* ``split_meanflow`` (this module): the student predicts the *mean velocity*
  ``u(z_t, r, t)``. The zero-interval boundary ``u(z_t, t, t) == v(z_t, t)``
  is not known in closed form, so it is distilled from a pretrained velocity
  teacher. The interval-additivity target is the stop-gradient composition of
  two shorter-interval predictions.
* ``split_integral`` (:mod:`splitmeanflow`): the student predicts the
  *interval integral* ``I(z_t, r, t) = (t - r) g``. The zero-interval boundary
  is exact by construction because ``I(z_t, t, t) == 0``, so no teacher is
  needed at all.

This module follows the upstream SplitMeanFlow convention, which is the same
convention as the teacher in :mod:`model`: time ``0`` is noise and time ``1``
is data, so generation integrates forward from ``t=0`` to ``t=1``.  The
integral method in :mod:`splitmeanflow` uses the opposite convention
(``tau=1`` noise, ``tau=0`` data); each sampler is self-consistent and the two
methods are trained on the same data with the same network class.

The objective here is a cleaned-up reimplementation of the upstream
``SplitMeanFlow`` class (same losses and stop-gradient structure, without the
upstream debug prints and duplicate random branch).  ``flow_ratio`` selects,
per training step, between the teacher boundary loss and the interval
consistency loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from nn_utils import unwrap_model

_BASELINE_MODEL_TYPE = "split_meanflow"


def _time_view(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return value.to(dtype=reference.dtype, device=reference.device).reshape(
        -1, *([1] * (reference.ndim - 1))
    )


def _mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Keep the optimizer-facing loss in float32 under AMP.
    return F.mse_loss(prediction.float(), target.float())


def sample_velocity_times(batch_size: int, device, dtype=torch.float32):
    """Sample ordered endpoints ``r < t`` uniformly over the ordered simplex."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    uniform = torch.rand(batch_size, 2, device=device, dtype=dtype)
    r = uniform.min(dim=1).values
    t = uniform.max(dim=1).values
    # Keep the interval strictly positive under float rounding.
    tiny = torch.finfo(dtype).tiny
    t = torch.maximum(t, r + tiny)
    return r, t


class SplitMeanFlowBaseline(nn.Module):
    """Train a shared velocity-mode DiT with SplitMeanFlow losses."""

    def __init__(
        self,
        student_net: nn.Module,
        teacher_net: nn.Module | None = None,
        device: str | torch.device = "cuda",
        channels: int = 3,
        image_size: int = 32,
        num_classes: int | None = 10,
        flow_ratio: float = 0.5,
        teacher_cfg_scale: float = 1.0,
        sigma_min: float = 0.0,
        cfg_scale: float = 1.0,
        use_immiscible: bool = False,
        full_interval_prob: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= flow_ratio <= 1.0:
            raise ValueError("flow_ratio must be in [0, 1]")
        if not 0.0 <= full_interval_prob <= 1.0:
            raise ValueError("full_interval_prob must be in [0, 1]")
        if teacher_net is None and flow_ratio > 0.0:
            raise ValueError(
                "SplitMeanFlow baseline requires a teacher network for the "
                "boundary loss; pass teacher_net or set flow_ratio=0.0"
            )
        self.student = student_net
        self.teacher = teacher_net
        self.device = device
        self.channels = channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_cond = num_classes is not None
        self.flow_ratio = float(flow_ratio)
        self.teacher_cfg_scale = float(teacher_cfg_scale)
        self.sigma_min = float(sigma_min)
        self.cfg_scale = float(cfg_scale)
        self.use_immiscible = bool(use_immiscible)
        # Fraction of consistency paths anchored to the full interval r=0, t=1
        # (matches the integral student's full-interval anchors, V3 §4.2).
        self.full_interval_prob = float(full_interval_prob)

        if self.teacher is not None:
            for parameter in self.teacher.parameters():
                parameter.requires_grad = False
            self.teacher.eval()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _alpha(t: torch.Tensor) -> torch.Tensor:
        return t

    def _sigma(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - (1.0 - self.sigma_min) * t

    def _interpolate(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor):
        # Upstream convention: always mix with ``alpha_t = t`` on the data and
        # ``sigma_t = 1 - (1 - sigma_min) t`` on the noise.
        data_weight = _time_view(self._alpha(t), x0)
        noise_weight = _time_view(self._sigma(t), x0)
        return noise_weight * noise + data_weight * x0

    def _sample_noise(self, x0: torch.Tensor) -> torch.Tensor:
        if not self.use_immiscible:
            return torch.randn_like(x0)
        batch = x0.shape[0]
        if batch <= 1:
            return torch.randn_like(x0)
        candidates = torch.randn(
            batch, 4, *x0.shape[1:], device=x0.device, dtype=x0.dtype
        )
        x_flat = x0.flatten(start_dim=1)
        candidates_flat = candidates.flatten(start_dim=2)
        distances = torch.norm(x_flat.unsqueeze(1) - candidates_flat, dim=2)
        # Upstream picked the *closest* candidate despite the comment; keep that
        # behaviour so the baseline stays comparable to the released code.
        indices = distances.min(dim=1).indices
        batch_indices = torch.arange(batch, device=x0.device)
        return candidates[batch_indices, indices]

    def _shared_class_dropout(self, c: torch.Tensor | None, batch_size: int):
        """One label-dropout mask for all student calls of a training path."""
        core = unwrap_model(self.student)
        y_embedder = getattr(core, "y_embedder", None)
        if (
            c is not None
            and core.training
            and y_embedder is not None
            and y_embedder.dropout_prob > 0
        ):
            return (
                torch.rand(batch_size, device=c.device) < y_embedder.dropout_prob
            ).long()
        return None

    def _effective_labels(self, c, force_drop_ids):
        """Replace dropped labels with the CFG null class index."""
        if c is None or force_drop_ids is None:
            return c
        y_embedder = getattr(unwrap_model(self.student), "y_embedder", None)
        null_index = (
            int(y_embedder.num_classes)
            if y_embedder is not None
            else int(self.num_classes or 0)
        )
        return torch.where(
            force_drop_ids == 1, torch.full_like(c, null_index), c
        )

    # ----------------------------------------------------------------- objective
    def compute_losses(
        self,
        x0: torch.Tensor,
        c: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        return_parts: bool = False,
    ) -> dict:
        batch_size = x0.shape[0]
        if batch_size == 0:
            raise ValueError("x0 must contain at least one sample")
        if noise is None:
            noise = self._sample_noise(x0)
        if noise.shape != x0.shape:
            raise ValueError(f"noise shape {noise.shape} must match x0 shape {x0.shape}")
        if c is not None:
            if not torch.is_tensor(c):
                c = torch.tensor(c, device=x0.device)
            c = c.to(device=x0.device)

        force_drop_ids = self._shared_class_dropout(c, batch_size)
        student_kwargs = (
            {"force_drop_ids": force_drop_ids} if force_drop_ids is not None else {}
        )

        use_boundary = (
            self.teacher is not None
            and self.flow_ratio > 0.0
            and float(torch.rand(1).item()) < self.flow_ratio
        )

        result: dict = {"batch_uses_boundary": float(use_boundary)}
        if use_boundary:
            t = torch.rand(batch_size, device=x0.device)
            z_t = self._interpolate(x0, noise, t)
            # Teacher target must use the effective (possibly dropped) labels.
            y_eff = self._effective_labels(c, force_drop_ids)
            with torch.no_grad():
                if self.use_cond and y_eff is not None and self.teacher_cfg_scale != 1.0:
                    teacher_velocity = self.teacher.forward_with_cfg(
                        z_t, t, y_eff, self.teacher_cfg_scale
                    )
                else:
                    teacher_velocity = self.teacher(z_t, t, y_eff)
            # Boundary condition u(z_t, t, t) == v_teacher(z_t, t).
            u_pred = self.student(z_t, t, t, c, **student_kwargs)
            loss = _mse(u_pred, teacher_velocity)
            result.update(
                {
                    "loss": loss,
                    "loss_boundary": loss.detach(),
                    "loss_consistency": torch.zeros_like(loss.detach()),
                }
            )
            if return_parts:
                result["parts"] = {
                    "t": t,
                    "z_t": z_t,
                    "teacher_velocity": teacher_velocity,
                    "u_pred": u_pred,
                }
            return result

        # Interval-additivity consistency without backpropagating the target.
        # The two shorter-interval predictions only build the stop-gradient
        # target, so they are evaluated under no_grad: this is mathematically
        # identical to detaching the composed target but frees two forward
        # graphs (lower activation memory and faster steps).
        r, t = sample_velocity_times(batch_size, device=x0.device, dtype=x0.dtype)
        if self.full_interval_prob > 0.0:
            mask = torch.rand(batch_size, device=x0.device) < self.full_interval_prob
            if bool(mask.any()):
                r = torch.where(mask, torch.zeros_like(r), r)
                t = torch.where(mask, torch.ones_like(t), t)
        lam = torch.rand(batch_size, device=x0.device, dtype=x0.dtype)
        s = (1.0 - lam) * t + lam * r
        z_t = self._interpolate(x0, noise, t)

        with torch.no_grad():
            u_zts = self.student(z_t, s, t, c, **student_kwargs)
            z_s = z_t - _time_view(t - s, z_t) * u_zts
            u_zsr = self.student(z_s, r, s, c, **student_kwargs)
            target = (
                _time_view(1.0 - lam, z_t) * u_zsr + _time_view(lam, z_t) * u_zts
            ).detach()
        u_pred = self.student(z_t, r, t, c, **student_kwargs)
        loss = _mse(u_pred, target)
        result.update(
            {
                "loss": loss,
                "loss_boundary": torch.zeros_like(loss.detach()),
                "loss_consistency": loss.detach(),
            }
        )
        if return_parts:
            result["parts"] = {
                "r": r,
                "s": s,
                "t": t,
                "lam": lam,
                "z_t": z_t,
                "z_s": z_s,
                "u_zts": u_zts,
                "u_zsr": u_zsr,
                "u_pred": u_pred,
                "target": target,
            }
        return result

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def conditioning_probe(self, x0, c, noise=None):
        """label_sensitivity + uncond_gap probes (see the integral objective)."""
        if not self.use_cond or c is None:
            return None
        batch = x0.shape[0]
        if batch < 2:
            return None
        if noise is None:
            noise = torch.randn_like(x0)
        r, t = sample_velocity_times(batch, device=x0.device, dtype=x0.dtype)
        z_t = self._interpolate(x0, noise, t)
        predicted = self.student(z_t, r, t, c)
        shifted = self.student(z_t, r, t, c.roll(1))
        scale = predicted.abs().mean().clamp_min(1e-6)
        result = {
            "label_sensitivity": float(
                ((predicted - shifted).abs().mean() / scale).item()
            )
        }
        try:
            y_embedder = getattr(unwrap_model(self.student), "y_embedder", None)
            null_index = (
                int(y_embedder.num_classes)
                if y_embedder is not None
                else int(self.num_classes or 0)
            )
            null_prediction = self.student(z_t, r, t, torch.full_like(c, null_index))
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

    @torch.no_grad()
    def _predict_velocity(self, z, r, t, c, cfg_scale=None):
        scale = self.cfg_scale if cfg_scale is None else float(cfg_scale)
        if self.use_cond and c is not None and scale != 1.0:
            return self.student.forward_with_cfg(z, r, t, c, scale)
        return self.student(z, r, t, c)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int | None = None,
        class_labels: torch.Tensor | None = None,
        num_steps: int = 1,
        cfg_scale: float | None = None,
        return_all_steps: bool = False,
    ):
        """Generate by integrating the predicted mean velocity from t=0 to t=1."""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")
        if class_labels is not None:
            if not torch.is_tensor(class_labels):
                class_labels = torch.tensor(class_labels, device=self.device)
            class_labels = class_labels.to(device=self.device, dtype=torch.long)
            batch_size = class_labels.shape[0]
            c = class_labels
        else:
            if batch_size is None:
                raise ValueError("batch_size or class_labels is required")
            c = (
                torch.randint(0, self.num_classes, (batch_size,), device=self.device)
                if self.use_cond
                else None
            )
        if batch_size is None or batch_size <= 0:
            raise ValueError("batch_size must be positive")

        z = torch.randn(
            batch_size,
            self.channels,
            self.image_size,
            self.image_size,
            device=self.device,
        )
        trajectory = [z.clone()] if return_all_steps else None
        times = torch.linspace(0.0, 1.0, num_steps + 1, device=self.device)

        for index in range(num_steps):
            r = times[index].expand(batch_size)
            t = times[index + 1].expand(batch_size)
            velocity = self._predict_velocity(z, r, t, c, cfg_scale)
            z = z + _time_view(t - r, z) * velocity
            if return_all_steps:
                trajectory.append(z.clone())

        z = z.clamp(-1.0, 1.0)
        if return_all_steps:
            trajectory[-1] = z
            return z, torch.stack(trajectory)
        return z

    @torch.no_grad()
    def sample_each_class(self, n_per_class, num_steps=1, cfg_scale=None):
        if not self.use_cond:
            raise ValueError("Cannot sample each class when num_classes is None")
        c = torch.arange(self.num_classes, device=self.device).repeat(n_per_class)
        return self.sample(
            class_labels=c,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
        )


# --------------------------------------------------------------------- loading
def create_baseline_student_from_teacher(teacher_dit, class_dropout_prob=0.1, return_report=False):
    """Create a velocity-mode SMDiT initialized from the teacher's DiT weights.

    The teacher and the baseline share the same time convention, so every
    matching tensor (patch embedding, positional embedding, transformer blocks,
    output layer, class table) is copied; only the time embedder differs.
    """
    from dit import SMDiT

    num_register_tokens = 0
    if getattr(teacher_dit, "register_tokens", None) is not None:
        num_register_tokens = teacher_dit.register_tokens.shape[0]

    student = SMDiT(
        input_size=teacher_dit.x_embedder.img_size[0],
        patch_size=teacher_dit.patch_size,
        in_channels=teacher_dit.in_channels,
        dim=teacher_dit.t_embedder.mlp[-1].out_features,
        depth=len(teacher_dit.blocks),
        num_heads=teacher_dit.num_heads,
        num_register_tokens=num_register_tokens,
        class_dropout_prob=class_dropout_prob,
        num_classes=teacher_dit.num_classes,
        learn_sigma=teacher_dit.learn_sigma,
        output_mode="velocity",
    )

    teacher_state = teacher_dit.state_dict()
    student_state = student.state_dict()
    loaded, skipped = [], []
    for name, value in teacher_state.items():
        if name in student_state and value.shape == student_state[name].shape:
            student_state[name].copy_(value)
            loaded.append(name)
        else:
            skipped.append(name)
    student.load_state_dict(student_state)

    report = {"loaded": loaded, "skipped": skipped}
    print(
        f"Baseline teacher init loaded {len(loaded)} tensors and skipped "
        f"{len(skipped)} tensors that are absent or shaped differently."
    )
    if return_report:
        return student, report
    return student
