"""Shared math helpers for Split-Integral Flow.

The project uses z_tau = (1 - tau) * x0 + tau * noise, so tau=1 is noise
and tau=0 is data. Integrals are therefore accumulated from high to low time.
"""

import torch


def _expand_interval(r, t, reference):
    if r.ndim != 1 or t.ndim != 1:
        raise ValueError("r and t must be one-dimensional [batch] tensors")
    if r.shape != t.shape:
        raise ValueError(f"r and t must have the same shape, got {r.shape} and {t.shape}")
    if reference.ndim < 2:
        raise ValueError("reference must include batch and feature dimensions")
    if r.shape[0] != reference.shape[0]:
        raise ValueError(
            f"time batch size {r.shape[0]} does not match tensor batch size {reference.shape[0]}"
        )
    return (t - r).to(dtype=torch.float32, device=reference.device).reshape(
        -1, *([1] * (reference.ndim - 1))
    )


def mean_velocity_to_integral(mean_velocity, r, t):
    """Convert predicted mean velocity g(z, r, t) to the FP32 integral (t-r)g.

    Interval lengths are deliberately kept in FP32 (even under bf16 autocast) so
    that small ``t - r`` values are not rounded to zero (report V3 §5.8).
    """
    return mean_velocity.float() * _expand_interval(r, t, mean_velocity)


def sample_ordered_times(
    batch_size,
    device,
    dtype=torch.float32,
    generator=None,
    min_gap=1e-4,
):
    """Sample r < s < t on [0, 1] with every sub-interval bounded away from zero.

    Four positive Dirichlet gaps are sampled. Reserving ``min_gap`` for each
    gap keeps tiny intervals from collapsing under float32 rounding while still
    covering the full ordered simplex.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not 0.0 <= min_gap < 0.25:
        raise ValueError("min_gap must satisfy 0 <= min_gap < 0.25")

    uniform = torch.rand(
        batch_size, 4, device=device, dtype=dtype, generator=generator
    )
    tiny = torch.finfo(dtype).tiny
    gaps = -torch.log(uniform.clamp_min(tiny))
    gaps = gaps / gaps.sum(dim=1, keepdim=True)
    if min_gap > 0:
        gaps = min_gap + gaps * (1.0 - 4.0 * min_gap)

    cumulative = gaps.cumsum(dim=1)
    return cumulative[:, 0], cumulative[:, 1], cumulative[:, 2]
