"""Upstream-compatible SplitMeanFlow / Split-Integral Flow objectives.

This module follows the reference implementation (primepake/splitmeanflow) for
layers 1/2/3/6 and only changes the *necessary* loss:

* teacher time convention: t=0 noise, t=1 data, x_t = sigma_t z + alpha_t x,
  alpha_t=t, sigma_t=1-(1-sigma_min)t; sampling integrates forward z += dt*u.
* student predicts mean velocity u(z_t, r, t); the interval integral is only
  constructed inside the loss: I = (t-r) * u.
* three branches as upstream: boundary (teacher distillation), fixed-interval
  (0.1 prob) and random-interval; immiscible noise is supported.
* loss difference: the consistency branch is computed in integral space
  (L0/L1/L2 with explicit stop-gradients) instead of velocity composition.

Layer 4 (interval reconstruction) is the new part; layers 1/2/3/6 mirror the
reference implementation.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from dit import SMDiT

SIGMA_MIN = 1e-6


class LogitNormalCosineScheduler:
    """Reference scheduler: logit-normal timesteps + cosine interpolation."""

    def __init__(self, loc=0.0, scale=1.0, min_t=1e-8, max_t=1.0 - 1e-8):
        self.loc, self.scale = loc, scale
        self.min_t, self.max_t = min_t, max_t

    def sample_timesteps(self, batch_size, device):
        normal = torch.randn(batch_size, device=device) * self.scale + self.loc
        t = torch.sigmoid(normal)
        return t.clamp(self.min_t, self.max_t)

    def get_cosine_schedule_params(self, t, sigma_min=SIGMA_MIN):
        t_cos = 0.5 * (1.0 - torch.cos(math.pi * t))
        return t_cos, 1.0 - t_cos * (1.0 - sigma_min)


def _view(x, reference):
    return x.reshape(-1, *([1] * (reference.ndim - 1)))


def _mse(pred, target):
    return F.mse_loss(pred.float(), target.float())


def immiscible_noise(x0, k=4):
    """Reference immiscible sampling: candidate closest to the data."""
    batch = x0.shape[0]
    if batch <= 1 or k <= 1:
        return torch.randn_like(x0)
    candidates = torch.randn(batch, k, *x0.shape[1:], device=x0.device, dtype=x0.dtype)
    x_flat = x0.flatten(start_dim=1)
    candidates_flat = candidates.flatten(start_dim=2)
    distances = torch.norm(x_flat.unsqueeze(1) - candidates_flat, dim=2)
    indices = distances.min(dim=1).indices
    rows = torch.arange(batch, device=x0.device)
    return candidates[rows, indices]


class UpstreamSplitFlow(nn.Module):
    """Mean-velocity student trained with upstream sampling.

    ``integral_consistency=False`` reproduces the upstream SplitMeanFlow loss
    (velocity composition).  ``True`` replaces only the consistency loss with
    the interval-integral losses L0 + L1 + L2 (the new method).
    """

    def __init__(
        self,
        student_net: nn.Module,
        teacher_net: nn.Module | None,
        device="cuda",
        channels=3,
        image_size=32,
        num_classes=10,
        flow_ratio=0.5,
        fixed_interval_prob=0.1,
        teacher_cfg_scale=3.0,
        time_sampling="cosine",
        sigma_min=SIGMA_MIN,
        use_immiscible=True,
        logit_normal_loc=0.0,
        logit_normal_scale=1.0,
        timestep_min=1e-8,
        timestep_max=1.0 - 1e-8,
        full_interval_prob=None,  # accepted for config compatibility; unused
        **unused,
    ):
        super().__init__()
        for key in unused:
            raise TypeError(f"unexpected keyword argument {key!r}")
        self.student = student_net
        self.teacher = teacher_net
        self.device = device
        self.channels = channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_cond = num_classes is not None
        self.flow_ratio = float(flow_ratio)
        self.fixed_interval_prob = float(fixed_interval_prob)
        self.teacher_cfg_scale = float(teacher_cfg_scale)
        self.time_sampling = time_sampling
        self.sigma_min = float(sigma_min)
        self.use_immiscible = bool(use_immiscible)
        self.integral_consistency = False  # set by subclasses
        self.scheduler = (
            LogitNormalCosineScheduler(
                loc=logit_normal_loc, scale=logit_normal_scale,
                min_t=timestep_min, max_t=timestep_max,
            )
            if time_sampling == "logit_normal_cosine"
            else None
        )
        if self.teacher is not None:
            for parameter in self.teacher.parameters():
                parameter.requires_grad = False
            self.teacher.eval()

    # ------------------------------------------------------------------ helpers
    def _alpha_sigma(self, t):
        if self.scheduler is not None:
            return self.scheduler.get_cosine_schedule_params(t, self.sigma_min)
        return t, 1.0 - (1.0 - self.sigma_min) * t

    def _interpolate(self, x0, noise, t):
        alpha, sigma = self._alpha_sigma(t)
        return _view(sigma, x0) * noise + _view(alpha, x0) * x0

    def _sample_noise(self, x0):
        return immiscible_noise(x0) if self.use_immiscible else torch.randn_like(x0)

    def _sample_pair(self, batch_size, device):
        """Return ordered r < t; upstream cosine/logit-normal or uniform."""
        if self.scheduler is not None:
            a = self.scheduler.sample_timesteps(batch_size, device)
            b = self.scheduler.sample_timesteps(batch_size, device)
            r, t = torch.minimum(a, b), torch.maximum(a, b)
        elif self.time_sampling == "cosine":
            times = 1.0 - torch.cos(torch.rand(batch_size, 2, device=device) * 0.5 * math.pi)
            r, t = times.min(dim=1)[0], times.max(dim=1)[0]
        else:
            times = torch.rand(batch_size, 2, device=device)
            r, t = times.min(dim=1)[0], times.max(dim=1)[0]
        same = r == t
        t = torch.where(same, torch.clamp(t + 0.01, max=1.0), t)
        return r, t

    # ------------------------------------------------------------------ losses
    def _boundary_loss(self, x0, noise, c):
        if self.teacher is None:
            raise ValueError("boundary loss requires a teacher")
        batch = x0.shape[0]
        if self.scheduler is not None:
            t = self.scheduler.sample_timesteps(batch, x0.device)
        else:
            t = torch.rand(batch, device=x0.device)
        z_t = self._interpolate(x0, noise, t)
        with torch.no_grad():
            if self.use_cond and c is not None:
                target = self.teacher.forward_with_cfg(z_t, t, c, self.teacher_cfg_scale)
            else:
                target = self.teacher(z_t, t, c)
        u_pred = self.student(z_t, t, t, c)
        loss = _mse(u_pred, target)
        return {"loss": loss, "loss_boundary": loss.detach(),
                "loss_consistency": torch.zeros_like(loss.detach())}

    def _interval_losses(self, x0, noise, c, r, t):
        """Interval-integral supervision L0 + L1 + L2 (the only new loss)."""
        lam = torch.rand(x0.shape[0], device=x0.device)
        s = (1.0 - lam) * t + lam * r
        z_t = self._interpolate(x0, noise, t)
        z_s = self._interpolate(x0, noise, s)
        z_r = self._interpolate(x0, noise, r)

        u0 = self.student(z_t, r, t, c)
        i0 = _view(t - r, x0) * u0
        loss_global = _mse(i0, z_t - z_r)

        u1 = self.student(z_t, s, t, c)
        i1 = _view(t - s, x0) * u1
        loss_first = _mse(i1, z_t - z_s)

        z_s_hat = (z_t - i1).detach()
        u2 = self.student(z_s_hat, r, s, c)
        i2 = _view(s - r, x0) * u2
        loss_second = _mse(i2, (i0 - i1).detach())

        loss = loss_global + loss_first + loss_second
        return {"loss": loss, "loss_boundary": torch.zeros_like(loss.detach()),
                "loss_global": loss_global.detach(),
                "loss_first": loss_first.detach(),
                "loss_second": loss_second.detach(),
                "loss_consistency": loss.detach()}

    def _velocity_consistency(self, x0, noise, c, r, t):
        """Reference SplitMeanFlow consistency loss (unchanged for baseline)."""
        lam = torch.rand(x0.shape[0], device=x0.device)
        s = (1.0 - lam) * t + lam * r
        z_t = self._interpolate(x0, noise, t)
        u2 = self.student(z_t, s, t, c)
        z_s = z_t - _view(t - s, x0) * u2
        u1 = self.student(z_s, r, s, c)
        target = (_view(1.0 - lam, x0) * u1 + _view(lam, x0) * u2).detach()
        loss = _mse(self.student(z_t, r, t, c), target)
        return {"loss": loss, "loss_boundary": torch.zeros_like(loss.detach()),
                "loss_consistency": loss.detach(),
                "loss_global": torch.zeros_like(loss.detach()),
                "loss_first": torch.zeros_like(loss.detach()),
                "loss_second": torch.zeros_like(loss.detach())}

    def compute_losses(self, x0, c=None, noise=None, return_parts=False):
        batch = x0.shape[0]
        if noise is None:
            noise = self._sample_noise(x0)
        rand_val = float(torch.rand(1).item())
        if rand_val < self.flow_ratio:
            return self._boundary_loss(x0, noise, c)
        if rand_val < self.flow_ratio + self.fixed_interval_prob:
            # fixed intervals [0,1], [0,0.5], [0.5,1] (reference branch)
            choice = float(torch.rand(1).item())
            if choice < 1.0 / 3.0:
                r, t = torch.zeros(batch, device=x0.device), torch.ones(batch, device=x0.device)
            elif choice < 2.0 / 3.0:
                r, t = torch.zeros(batch, device=x0.device), torch.full((batch,), 0.5, device=x0.device)
            else:
                r, t = torch.full((batch,), 0.5, device=x0.device), torch.ones(batch, device=x0.device)
        else:
            r, t = self._sample_pair(batch, x0.device)
        if self.integral_consistency:
            return self._interval_losses(x0, noise, c, r, t)
        return self._velocity_consistency(x0, noise, c, r, t)

    def forward(self, x0, c=None):
        result = self.compute_losses(x0, c=c)
        metrics = {name: value.detach() for name, value in result.items()}
        return result["loss"], metrics

    # ---------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, batch_size=None, class_labels=None, num_steps=1, cfg_scale=None,
               return_all_steps=False):
        if class_labels is not None:
            class_labels = class_labels.to(device=self.device, dtype=torch.long)
            batch_size = class_labels.shape[0]
            c = class_labels
        else:
            if batch_size is None:
                raise ValueError("batch_size or class_labels required")
            c = (torch.randint(0, self.num_classes, (batch_size,), device=self.device)
                 if self.use_cond else None)
        z = torch.randn(batch_size, self.channels, self.image_size, self.image_size,
                        device=self.device)
        trajectory = [z.clone()] if return_all_steps else None
        times = torch.linspace(0.0, 1.0, num_steps + 1, device=self.device)
        for index in range(num_steps):
            r = times[index].expand(batch_size)
            t = times[index + 1].expand(batch_size)
            u = self.student(z, r, t, c)
            z = z + (t[0] - r[0]) * u
            if return_all_steps:
                trajectory.append(z.clone())
        z = z.clamp(-1.0, 1.0)
        if return_all_steps:
            trajectory[-1] = z
            return z, torch.stack(trajectory)
        return z

    @torch.no_grad()
    def sample_each_class(self, n_per_class, num_steps=1, cfg_scale=None):
        c = torch.arange(self.num_classes, device=self.device).repeat(n_per_class)
        return self.sample(class_labels=c, num_steps=num_steps, cfg_scale=cfg_scale)

    @torch.no_grad()
    def conditioning_probe(self, x0, c, noise=None):
        """label sensitivity diagnostics (no CFG embedding needed)."""
        if not self.use_cond or c is None or x0.shape[0] < 2:
            return None
        noise = torch.randn_like(x0) if noise is None else noise
        t = torch.rand(x0.shape[0], device=x0.device)
        z_t = self._interpolate(x0, noise, t)
        pred = self.student(z_t, t, t, c)
        shifted = self.student(z_t, t, t, c.roll(1))
        scale = pred.abs().mean().clamp_min(1e-6)
        return {"label_sensitivity": float(((pred - shifted).abs().mean() / scale).item())}

    def label_sensitivity(self, x0, c, noise=None):
        probe = self.conditioning_probe(x0, c, noise=noise)
        return None if probe is None else probe["label_sensitivity"]


class UpstreamMeanFlowBaseline(UpstreamSplitFlow):
    """Reference SplitMeanFlow baseline (velocity consistency loss)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.integral_consistency = False


class UpstreamSplitIntegral(UpstreamSplitFlow):
    """Split-Integral Flow: only the consistency loss is changed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.integral_consistency = True
