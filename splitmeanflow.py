"""Split-Integral Flow.

The network predicts an interval integral directly:

    I_theta(z_t, r, t) ~= integral_r^t v(z_tau, tau) d tau

with the internal parameterization

    I_theta(z_t, r, t) = (t - r) g_theta(z_t, r, t).

For this project's path z_tau = (1 - tau) x0 + tau * epsilon, time runs
from noise at tau=1 to data at tau=0 and state updates subtract the integral.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from integral_utils import sample_ordered_times


def _broadcast_time(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return value.to(dtype=reference.dtype, device=reference.device).reshape(
        -1, *([1] * (reference.ndim - 1))
    )


def _mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Keep the optimizer-facing loss in float32 under AMP.
    return F.mse_loss(prediction.float(), target.float())


class SplitIntegralFlow(nn.Module):
    """Train and sample a shared DiT that predicts interval integrals."""

    def __init__(
        self,
        student_net: nn.Module,
        device: str | torch.device = "cuda",
        channels: int = 3,
        image_size: int = 16,
        num_classes: int | None = 10,
        loss_weights: dict | None = None,
        min_time_gap: float = 1e-4,
        cfg_scale: float = 1.0,
        teacher_net: nn.Module | None = None,
        teacher_cfg_scale: float = 1.0,
        use_teacher_boundary: bool = False,
        teacher_boundary_weight: float = 1.0,
        full_interval_prob: float = 0.0,
    ):
        super().__init__()
        self.student = student_net
        self.device = device
        self.channels = channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_cond = num_classes is not None
        self.min_time_gap = float(min_time_gap)
        self.cfg_scale = float(cfg_scale)

        weights = loss_weights or {}
        self.lambda_global = float(weights.get("global", weights.get("lambda_global", 1.0)))
        self.lambda_first = float(weights.get("first", weights.get("lambda_first", 1.0)))
        self.lambda_second = float(weights.get("second", weights.get("lambda_second", 1.0)))
        if min(self.lambda_global, self.lambda_first, self.lambda_second) < 0:
            raise ValueError("loss weights must be non-negative")

        # Optional SplitMeanFlow-style teacher boundary distillation.  The
        # zero-interval limit of the internal mean velocity is the instantaneous
        # velocity g(z_t, t, t) = dz/dtau; the teacher (which uses the opposite
        # time convention, t_teacher = 1 - tau) predicts dx/dt = -(dz/dtau).
        self.use_teacher_boundary = bool(use_teacher_boundary)
        self.teacher_net = teacher_net
        self.teacher_cfg_scale = float(teacher_cfg_scale)
        self.teacher_boundary_weight = float(teacher_boundary_weight)
        if not 0.0 <= full_interval_prob <= 1.0:
            raise ValueError("full_interval_prob must be in [0, 1]")
        # Fraction of training paths that use the full interval [0, 1] instead of
        # an interior Dirichlet interval, so NFE=1 is directly trained (V3 §4.2).
        self.full_interval_prob = float(full_interval_prob)
        if self.use_teacher_boundary:
            if teacher_net is None:
                raise ValueError(
                    "use_teacher_boundary=True requires a teacher network"
                )
            for parameter in self.teacher_net.parameters():
                parameter.requires_grad = False
            self.teacher_net.eval()

    def sample_ordered_times(self, batch_size: int):
        """Sample r < s < t in [0, 1] for the current training device.

        With probability ``full_interval_prob`` the path is anchored to the full
        generation interval: r=0, t=1, s~U(0,1).  The remaining paths use the
        interior Dirichlet sampling with the minimum gap.
        """
        r, s, t = sample_ordered_times(
            batch_size,
            device=self.device,
            dtype=torch.float32,
            min_gap=self.min_time_gap,
        )
        if self.full_interval_prob > 0.0:
            mask = torch.rand(batch_size, device=self.device) < self.full_interval_prob
            if bool(mask.any()):
                r = torch.where(mask, torch.zeros_like(r), r)
                t = torch.where(mask, torch.ones_like(t), t)
                s = s.clone()
                s[mask] = torch.rand(int(mask.sum()), device=self.device).clamp(
                    self.min_time_gap, 1.0 - self.min_time_gap
                )
        return r, s, t

    def compute_losses(
        self,
        x0: torch.Tensor,
        c: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        return_parts: bool = False,
    ) -> dict:
        """Compute L0 + L1 + L2 for one shared network and one linear path."""
        batch_size = x0.shape[0]
        if batch_size == 0:
            raise ValueError("x0 must contain at least one sample")
        if noise is None:
            noise = torch.randn_like(x0)
        if noise.shape != x0.shape:
            raise ValueError(f"noise shape {noise.shape} must match x0 shape {x0.shape}")

        r, s, t = self.sample_ordered_times(batch_size)
        r_view = _broadcast_time(r, x0)
        s_view = _broadcast_time(s, x0)
        t_view = _broadcast_time(t, x0)

        # All three states come from the same endpoint pair (x0, noise).
        z_t = (1.0 - t_view) * x0 + t_view * noise
        z_s = (1.0 - s_view) * x0 + s_view * noise
        z_r = (1.0 - r_view) * x0 + r_view * noise

        # Use one class-dropout mask for all three branches of a training path.
        force_drop_ids = None
        y_embedder = getattr(self.student, "y_embedder", None)
        if (
            c is not None
            and self.student.training
            and y_embedder is not None
            and y_embedder.dropout_prob > 0
        ):
            force_drop_ids = (
                torch.rand(batch_size, device=x0.device) < y_embedder.dropout_prob
            ).long()
        student_kwargs = (
            {"force_drop_ids": force_drop_ids}
            if force_drop_ids is not None
            else {}
        )

        # Branch 0: whole interval [r, t].
        I0 = self.student(z_t, r, t, c, **student_kwargs)
        I0_target = z_t - z_r
        loss_global = _mse(I0, I0_target)

        # Branch 1: first interval [s, t].
        I1 = self.student(z_t, s, t, c, **student_kwargs)
        I1_target = z_t - z_s
        loss_first = _mse(I1, I1_target)

        # Branch 2 starts from the predicted intermediate state. It must not
        # backpropagate through I1 or through the composed stop-gradient target.
        z_s_hat = (z_t - I1).detach()
        I2 = self.student(z_s_hat, r, s, c, **student_kwargs)
        I2_target = (I0 - I1).detach()
        loss_second = _mse(I2, I2_target)

        loss = (
            self.lambda_global * loss_global
            + self.lambda_first * loss_first
            + self.lambda_second * loss_second
        )

        result = {
            "loss": loss,
            "loss_global": loss_global,
            "loss_first": loss_first,
            "loss_second": loss_second,
        }
        boundary_parts = None
        if self.use_teacher_boundary:
            boundary_parts = self._teacher_boundary_loss(
                x0, noise, c, force_drop_ids
            )
            boundary_loss = boundary_parts["loss"]
            result["loss"] = loss + self.teacher_boundary_weight * boundary_loss
            result["loss_boundary"] = boundary_loss.detach()
        if return_parts:
            parts = {
                "r": r,
                "s": s,
                "t": t,
                "z_t": z_t,
                "z_s": z_s,
                "z_r": z_r,
                "z_s_hat": z_s_hat,
                "I0": I0,
                "I1": I1,
                "I2": I2,
                "I0_target": I0_target,
                "I1_target": I1_target,
                "I2_target": I2_target,
            }
            if boundary_parts is not None:
                parts.update(
                    {
                        "boundary_tau": boundary_parts["tau"],
                        "boundary_z": boundary_parts["z"],
                        "boundary_g_pred": boundary_parts["g_pred"],
                        "boundary_teacher_velocity": boundary_parts["teacher_velocity"],
                        "boundary_target": boundary_parts["target"],
                    }
                )
            result["parts"] = parts
        return result

    def _teacher_boundary_loss(self, x0, noise, c, force_drop_ids):
        """Distil the teacher's instantaneous velocity into g at zero interval.

        Our time ``tau`` (noise at 1, data at 0) maps to the teacher time
        ``t_teacher = 1 - tau`` (noise at 0, data at 1).  With that mapping
        ``dz/dtau = -dx/dt_teacher``, so the boundary target for the internal
        mean velocity is the negated teacher velocity.
        """
        if self.teacher_net is None:
            raise ValueError("teacher boundary loss requires a teacher network")
        if not hasattr(self.student, "_forward_mean_velocity"):
            raise ValueError(
                "teacher boundary loss requires an SMDiT-style student exposing "
                "_forward_mean_velocity"
            )
        batch_size = x0.shape[0]
        tau = torch.rand(batch_size, device=x0.device)
        tau_view = _broadcast_time(tau, x0)
        z_tau = (1.0 - tau_view) * x0 + tau_view * noise
        teacher_time = 1.0 - tau

        # The teacher target must use the *effective* labels of the current
        # training path (V3 §4.7): if the student sample was dropped to the null
        # condition, the teacher must be queried with the null condition too.
        y_eff = self._effective_labels(c, force_drop_ids)
        with torch.no_grad():
            if self.use_cond and y_eff is not None and self.teacher_cfg_scale != 1.0:
                teacher_velocity = self.teacher_net.forward_with_cfg(
                    z_tau, teacher_time, y_eff, self.teacher_cfg_scale
                )
            else:
                teacher_velocity = self.teacher_net(z_tau, teacher_time, y_eff)

        g_pred = self.predict_velocity(
            z_tau, tau, tau, c, force_drop_ids=force_drop_ids
        )
        target = -teacher_velocity
        loss = _mse(g_pred, target)
        return {
            "loss": loss,
            "tau": tau,
            "z": z_tau,
            "g_pred": g_pred,
            "teacher_velocity": teacher_velocity,
            "target": target,
        }

    def _effective_labels(self, c, force_drop_ids):
        """Replace dropped labels with the CFG null class index."""
        if c is None or force_drop_ids is None:
            return c
        y_embedder = getattr(self.student, "y_embedder", None)
        null_index = (
            int(y_embedder.num_classes)
            if y_embedder is not None
            else int(self.num_classes or 0)
        )
        return torch.where(
            force_drop_ids == 1, torch.full_like(c, null_index), c
        )

    def forward(self, x0: torch.Tensor, c: torch.Tensor | None = None):
        result = self.compute_losses(x0, c=c)
        metrics = {name: value.detach() for name, value in result.items()}
        return result["loss"], metrics

    def predict_velocity(self, z, r, t, c, force_drop_ids=None):
        """Return the internal mean velocity g_theta (the raw network output)."""
        kwargs = (
            {"force_drop_ids": force_drop_ids}
            if force_drop_ids is not None
            else {}
        )
        return self.student._forward_mean_velocity(z, r, t, c, **kwargs)

    def predict_integral(self, z, r, t, c, cfg_scale=None):
        """Return the external interval integral I_theta = (t - r) g_theta."""
        scale = self.cfg_scale if cfg_scale is None else float(cfg_scale)
        if self.use_cond and c is not None and scale != 1.0:
            return self.student.forward_with_cfg(z, r, t, c, scale)
        return self.student(z, r, t, c)

    @torch.no_grad()
    def conditioning_probe(self, x0, c, noise=None):
        """Cheap probes for a dead conditioning path (V3 §10 Phase 2).

        Returns two relative quantities:
        * ``label_sensitivity``: output change when labels are rolled;
        * ``uncond_gap``: output change when labels are replaced by the CFG null.
        Both are ~0 iff the network ignores the class condition.
        """
        if not self.use_cond or c is None:
            return None
        batch = x0.shape[0]
        if batch < 2:
            return None
        if noise is None:
            noise = torch.randn_like(x0)
        r, s, t = self.sample_ordered_times(batch)
        t_view = _broadcast_time(t, x0)
        z_t = (1.0 - t_view) * x0 + t_view * noise
        predicted = self.student(z_t, r, t, c)
        shifted = self.student(z_t, r, t, c.roll(1))
        scale = predicted.abs().mean().clamp_min(1e-6)
        result = {
            "label_sensitivity": float(
                ((predicted - shifted).abs().mean() / scale).item()
            )
        }
        try:
            y_embedder = getattr(self.student, "y_embedder", None)
            null_index = (
                int(y_embedder.num_classes)
                if y_embedder is not None
                else int(self.num_classes or 0)
            )
            null_labels = torch.full_like(c, null_index)
            null_prediction = self.student(z_t, r, t, null_labels)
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

    _predict_integral = predict_integral

    @torch.no_grad()
    def sample(
        self,
        batch_size: int | None = None,
        class_labels: torch.Tensor | None = None,
        num_steps: int = 1,
        cfg_scale: float | None = None,
        return_all_steps: bool = False,
    ):
        """Generate by repeatedly applying z_r = z_t - I_theta(z_t, r, t)."""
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
        times = torch.linspace(1.0, 0.0, num_steps + 1, device=self.device)

        for index in range(num_steps):
            t = times[index].expand(batch_size)
            r = times[index + 1].expand(batch_size)
            integral = self._predict_integral(z, r, t, c, cfg_scale)
            z = z - integral
            if return_all_steps:
                trajectory.append(z.clone())

        z = z.clamp(-1.0, 1.0)
        if return_all_steps:
            trajectory[-1] = z
            return z, torch.stack(trajectory)
        return z

    @torch.no_grad()
    def sample_onestep(self, batch_size, c=None, cfg_scale=None):
        return self.sample(
            batch_size=batch_size,
            class_labels=c,
            num_steps=1,
            cfg_scale=cfg_scale,
        )

    @torch.no_grad()
    def sample_twostep(self, batch_size, c=None, cfg_scale=None):
        return self.sample(
            batch_size=batch_size,
            class_labels=c,
            num_steps=2,
            cfg_scale=cfg_scale,
        )

    @torch.no_grad()
    def sample_multistep(self, batch_size, c=None, cfg_scale=None, num_steps=4):
        return self.sample(
            batch_size=batch_size,
            class_labels=c,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
        )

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


# Backward-compatible import name for existing training scripts.
SplitMeanFlow = SplitIntegralFlow


def _teacher_parameter_is_semantically_compatible(name):
    """Only initialize parameters whose semantics do not depend on time output."""
    return (
        name == "pos_embed"
        or name == "y_embedder.embedding.weight"
        or name.startswith("x_embedder.")
    )


def create_student_from_teacher(
    teacher_dit,
    return_report=False,
    class_dropout_prob=0.1,
    output_mode="integral",
    grad_checkpoint=False,
):
    """Create an interval-aware SMDiT and copy only safe teacher tensors.

    A matching shape is necessary but not sufficient. Time-conditioned blocks,
    time embeddings, and the velocity output layer are intentionally skipped
    because the student's interval-conditioning and output semantics differ.
    """
    from dit import SMDiT

    if output_mode not in ("integral", "velocity"):
        raise ValueError(f"unsupported output_mode {output_mode!r}")

    num_register_tokens = 0
    if hasattr(teacher_dit, "register_tokens") and teacher_dit.register_tokens is not None:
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
        output_mode=output_mode,
        grad_checkpoint=grad_checkpoint,
    )

    teacher_state = teacher_dit.state_dict()
    student_state = student.state_dict()
    loaded = []
    skipped = []
    for name, value in teacher_state.items():
        if name not in student_state:
            skipped.append(name)
            continue
        if value.shape != student_state[name].shape:
            skipped.append(name)
            continue
        if not _teacher_parameter_is_semantically_compatible(name):
            skipped.append(name)
            continue
        student_state[name].copy_(value)
        loaded.append(name)

    student.load_state_dict(student_state)
    report = {"loaded": loaded, "skipped": skipped}
    print(f"Teacher init loaded {len(loaded)} tensors: {loaded}")
    print(
        f"Teacher init skipped {len(skipped)} tensors whose semantics are "
        "time-conditioned, output-specific, incompatible, or absent in SMDiT."
    )
    if return_report:
        return student, report
    return student
