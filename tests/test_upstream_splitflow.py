"""Tests for the upstream-protocol Split-Integral implementation."""

import unittest

import torch
from torch import nn

from upstream_splitflow import (
    UpstreamMeanFlowBaseline,
    UpstreamSplitFlow,
    UpstreamSplitIntegral,
    immiscible_noise,
)


class ConstantVelocityStudent(nn.Module):
    def __init__(self, value=0.25):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(value)))
        self.calls = []

    def forward(self, x, r, t=None, y=None, force_drop_ids=None):
        self.calls.append((r.detach().clone(), t.detach().clone()))
        return self.scale * torch.ones_like(x)


class ConstantVelocityTeacher(nn.Module):
    def __init__(self, value=0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(float(value)))

    def forward(self, x, t, y=None):
        return self.bias * torch.ones_like(x)

    def forward_with_cfg(self, x, t, y, cfg_scale, **kwargs):
        return self.bias * torch.ones_like(x)


def make(student, teacher, **kwargs):
    defaults = dict(device="cpu", channels=1, image_size=2, num_classes=None,
                    flow_ratio=0.0, fixed_interval_prob=0.0,
                    teacher_cfg_scale=3.0, time_sampling="uniform",
                    use_immiscible=False)
    defaults.update(kwargs)
    return UpstreamSplitFlow(student_net=student, teacher_net=teacher, **defaults)


class UpstreamIntegralLossTests(unittest.TestCase):
    def test_integral_branch_returns_three_losses_and_sums_to_total(self):
        torch.manual_seed(0)
        student = ConstantVelocityStudent(0.25)
        objective = make(student, None)
        objective.integral_consistency = True
        result = objective.compute_losses(torch.rand(4, 1, 2, 2) * 2 - 1)

        for key in ("loss_global", "loss_first", "loss_second"):
            self.assertIn(key, result)
            self.assertGreaterEqual(float(result[key]), 0.0)
        self.assertAlmostEqual(
            float(result["loss"]),
            float(result["loss_global"] + result["loss_first"] + result["loss_second"]),
            places=5,
        )
        self.assertEqual(len(student.calls), 3)

    def test_baseline_branch_keeps_velocity_consistency_loss(self):
        torch.manual_seed(1)
        baseline = UpstreamMeanFlowBaseline(
            student_net=ConstantVelocityStudent(0.25), teacher_net=None, device="cpu",
            channels=1, image_size=2, num_classes=None, flow_ratio=0.0,
            fixed_interval_prob=0.0, time_sampling="uniform", use_immiscible=False,
        )
        result = baseline.compute_losses(torch.rand(2, 1, 2, 2) * 2 - 1)
        self.assertIn("loss_consistency", result)
        self.assertEqual(float(result["loss_global"]), 0.0)

    def test_boundary_branch_distills_teacher_when_flow_ratio_is_one(self):
        torch.manual_seed(2)
        student, teacher = ConstantVelocityStudent(0.25), ConstantVelocityTeacher(0.5)
        objective = make(student, teacher, flow_ratio=1.0)
        result = objective.compute_losses(torch.rand(2, 1, 2, 2) * 2 - 1)
        self.assertIn("loss_boundary", result)
        self.assertAlmostEqual(float(result["loss"]), (0.25 - 0.5) ** 2, places=5)
        r, t = student.calls[-1]
        self.assertTrue(torch.allclose(r, t))


class UpstreamSamplingTests(unittest.TestCase):
    def test_immiscible_noise_shape(self):
        x0 = torch.randn(3, 1, 2, 2)
        noise = immiscible_noise(x0, k=4)
        self.assertEqual(noise.shape, x0.shape)

    def test_sample_returns_clamped_images_for_1_2_4_steps(self):
        student = ConstantVelocityStudent(0.1)
        objective = make(student, None)
        objective.num_classes = None
        for steps in (1, 2, 4):
            images = objective.sample(batch_size=2, num_steps=steps)
            self.assertEqual(images.shape, (2, 1, 2, 2))
            self.assertLessEqual(float(images.abs().max()), 1.0)

    def test_time_pair_is_ordered(self):
        torch.manual_seed(3)
        objective = make(ConstantVelocityStudent(), None)
        r, t = objective._sample_pair(64, torch.device("cpu"))
        self.assertTrue(bool((r <= t).all()))


if __name__ == "__main__":
    unittest.main()
