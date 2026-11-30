import os
import tempfile
import unittest

import torch
from torch import nn

from config_utils import load_split_integral_config
from dit import SMDiT
from inference import DiTInference
from integral_utils import mean_velocity_to_integral, sample_ordered_times
from splitmeanflow import SplitIntegralFlow


class FakeIntegralModel(nn.Module):
    """Small interval-integral model that records calls and returns a known value."""

    def __init__(self, scale=0.25):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.calls = []

    def forward(self, x, r, t, y=None):
        interval = (t - r).reshape(-1, 1, 1, 1)
        output = self.scale * interval * torch.ones_like(x)
        self.calls.append(
            {
                "x": x.detach().clone(),
                "r": r.detach().clone(),
                "t": t.detach().clone(),
                "output": output.detach().clone(),
            }
        )
        return output


class IntegralUtilsTests(unittest.TestCase):
    def test_mean_velocity_is_scaled_by_exact_interval(self):
        velocity = torch.ones(3, 2, 4, 4)
        r = torch.tensor([0.0, 0.2, 0.5])
        t = torch.tensor([1.0, 0.7, 0.5])

        integral = mean_velocity_to_integral(velocity, r, t)

        expected = torch.tensor([1.0, 0.5, 0.0]).reshape(-1, 1, 1, 1)
        self.assertTrue(torch.allclose(integral, expected.expand_as(velocity)))
        self.assertTrue(torch.equal(integral[2], torch.zeros_like(integral[2])))

    def test_ordered_times_are_strict_and_cover_the_unit_interval(self):
        torch.manual_seed(7)
        r, s, t = sample_ordered_times(4096, device="cpu", dtype=torch.float64)

        self.assertTrue(torch.all(r >= 0))
        self.assertTrue(torch.all(r < s))
        self.assertTrue(torch.all(s < t))
        self.assertTrue(torch.all(t <= 1))
        self.assertEqual(r.dtype, torch.float64)
        self.assertLess(float(r.min()), 0.05)
        self.assertGreater(float(t.max()), 0.95)


class SplitIntegralFlowLossTests(unittest.TestCase):
    def make_trainer(self):
        student = FakeIntegralModel(scale=0.125)
        trainer = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            loss_weights={"global": 2.0, "first": 3.0, "second": 4.0},
        )
        return trainer, student

    def test_three_branches_share_one_network_and_use_same_linear_path(self):
        torch.manual_seed(11)
        trainer, student = self.make_trainer()
        x0 = torch.randn(2, 1, 2, 2)
        eps = torch.randn_like(x0)

        result = trainer.compute_losses(x0, noise=eps, return_parts=True)
        parts = result["parts"]

        self.assertEqual(len(student.calls), 3)
        self.assertIs(trainer.student, student)
        r, s, t = parts["r"], parts["s"], parts["t"]
        view = lambda value: value.reshape(-1, 1, 1, 1)
        expected_zt = (1 - view(t)) * x0 + view(t) * eps
        expected_zs = (1 - view(s)) * x0 + view(s) * eps
        expected_zr = (1 - view(r)) * x0 + view(r) * eps

        self.assertTrue(torch.allclose(parts["z_t"], expected_zt))
        self.assertTrue(torch.allclose(parts["z_s"], expected_zs))
        self.assertTrue(torch.allclose(parts["z_r"], expected_zr))
        self.assertTrue(torch.allclose(parts["I0_target"], parts["z_t"] - parts["z_r"]))
        self.assertTrue(torch.allclose(parts["I1_target"], parts["z_t"] - parts["z_s"]))

    def test_second_branch_uses_detached_predicted_intermediate_and_stop_gradient_target(self):
        torch.manual_seed(13)
        trainer, student = self.make_trainer()
        x0 = torch.randn(3, 1, 2, 2)

        result = trainer.compute_losses(x0, return_parts=True)
        parts = result["parts"]

        expected_zs_hat = (parts["z_t"] - parts["I1"]).detach()
        expected_second_target = (parts["I0"] - parts["I1"]).detach()
        self.assertTrue(torch.allclose(parts["z_s_hat"], expected_zs_hat))
        self.assertFalse(parts["z_s_hat"].requires_grad)
        self.assertFalse(parts["I2_target"].requires_grad)
        self.assertTrue(torch.allclose(parts["I2_target"], expected_second_target))
        self.assertTrue(torch.allclose(student.calls[2]["x"], expected_zs_hat))
        self.assertFalse(torch.allclose(student.calls[2]["x"], parts["z_s"]))

    def test_total_loss_uses_configured_weights(self):
        trainer, _ = self.make_trainer()
        x0 = torch.randn(2, 1, 2, 2)

        result = trainer.compute_losses(x0)
        expected = (
            2.0 * result["loss_global"]
            + 3.0 * result["loss_first"]
            + 4.0 * result["loss_second"]
        )

        self.assertTrue(torch.allclose(result["loss"], expected))
        self.assertIn("loss_global", result)
        self.assertIn("loss_first", result)
        self.assertIn("loss_second", result)

    def test_trainer_has_no_teacher_or_legacy_training_interface(self):
        trainer, _ = self.make_trainer()

        self.assertFalse(hasattr(trainer, "teacher"))
        self.assertFalse(hasattr(trainer, "legacy_options"))


class SMDiTIntegralOutputTests(unittest.TestCase):
    def test_external_sm_dit_output_is_the_interval_integral(self):
        torch.manual_seed(17)
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.0,
            num_classes=None,
            learn_sigma=False,
        )
        with torch.no_grad():
            net.final_layer.linear.weight.normal_(0.0, 0.1)
            net.final_layer.linear.bias.normal_(0.0, 0.1)
        x = torch.randn(2, 1, 4, 4)
        r = torch.tensor([0.1, 0.3])
        t = torch.tensor([0.9, 0.8])

        raw = net._forward_mean_velocity(x, r, t)
        integral = net(x, r, t)
        expected = mean_velocity_to_integral(raw, r, t)

        self.assertFalse(hasattr(net, "forward_raw"))
        self.assertTrue(torch.allclose(integral, expected))
        zero = net(x, r, r)
        self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))

    def test_cfg_is_applied_directly_to_the_interval_integral(self):
        torch.manual_seed(18)
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.1,
            num_classes=2,
            learn_sigma=False,
        )
        net.eval()
        x = torch.randn(2, 1, 4, 4)
        r = torch.tensor([0.1, 0.2])
        t = torch.tensor([0.9, 0.8])
        labels = torch.tensor([0, 1])
        null_labels = torch.full_like(labels, net.y_embedder.num_classes)

        cond = net(x, r, t, labels)
        uncond = net(x, r, t, null_labels)
        expected = uncond + 2.5 * (cond - uncond)
        actual = net.forward_with_cfg(x, r, t, labels, cfg_scale=2.5)

        self.assertTrue(torch.allclose(actual, expected))


class SplitIntegralSamplerTests(unittest.TestCase):
    def test_one_step_sampling_calls_network_once_and_subtracts_integral(self):
        torch.manual_seed(19)
        student = FakeIntegralModel(scale=0.5)
        sampler = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
        )

        output = sampler.sample(batch_size=2, num_steps=1)

        self.assertEqual(len(student.calls), 1)
        call = student.calls[0]
        self.assertTrue(torch.allclose(call["r"], torch.zeros(2)))
        self.assertTrue(torch.allclose(call["t"], torch.ones(2)))
        expected = call["x"] - call["output"]
        self.assertTrue(torch.allclose(output, expected.clamp(-1, 1)))

    def test_multistep_sampling_descends_1_to_0_and_never_multiplies_by_dt(self):
        torch.manual_seed(23)
        student = FakeIntegralModel(scale=0.75)
        sampler = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
        )

        final, trajectory = sampler.sample(
            batch_size=2, num_steps=4, return_all_steps=True
        )

        self.assertEqual(len(student.calls), 4)
        self.assertEqual(trajectory.shape[0], 5)
        times = torch.linspace(1.0, 0.0, 5)
        for index, call in enumerate(student.calls):
            self.assertTrue(torch.allclose(call["t"], times[index].expand(2)))
            self.assertTrue(torch.allclose(call["r"], times[index + 1].expand(2)))

        expected = trajectory[0].clone()
        for call in student.calls:
            expected = expected - call["output"]
        self.assertTrue(torch.allclose(final, expected.clamp(-1, 1)))
        self.assertEqual(len(student.calls), 4)


class TinyEndToEndTests(unittest.TestCase):
    def make_net(self):
        torch.manual_seed(29)
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.0,
            num_classes=None,
            learn_sigma=False,
        )
        with torch.no_grad():
            net.final_layer.linear.weight.normal_(0.0, 0.1)
            net.final_layer.linear.bias.normal_(0.0, 0.1)
        return net

    def test_tiny_real_model_training_step_and_sampling(self):
        net = self.make_net()
        trainer = SplitIntegralFlow(
            student_net=net,
            device="cpu",
            channels=1,
            image_size=4,
            num_classes=None,
        )
        x0 = torch.rand(2, 1, 4, 4) * 2.0 - 1.0

        loss, metrics = trainer(x0)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(net.final_layer.linear.weight.grad)
        self.assertGreater(net.final_layer.linear.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(set(metrics), {"loss", "loss_global", "loss_first", "loss_second"})

        net.eval()
        final_one_step = trainer.sample(batch_size=2, num_steps=1)
        final_two_step, trajectory = trainer.sample(
            batch_size=2, num_steps=2, return_all_steps=True
        )
        self.assertEqual(final_one_step.shape, x0.shape)
        self.assertEqual(final_two_step.shape, x0.shape)
        self.assertEqual(trajectory.shape, (3, 2, 1, 4, 4))

class ConfigTests(unittest.TestCase):
    def test_project_config_exposes_all_three_loss_weights(self):
        config = load_split_integral_config("configs/split_integral_flow.yaml")

        self.assertEqual(set(config["loss_weights"]), {"global", "first", "second"})
        self.assertGreater(config["min_time_gap"], 0)


class InferenceCheckpointTests(unittest.TestCase):
    def test_checkpoint_inference_supports_one_and_multiple_steps(self):
        torch.manual_seed(31)
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.0,
            num_classes=2,
            learn_sigma=False,
        )
        checkpoint = {
            "ema": net.state_dict(),
            "config": {
                "model_type": "split_integral_flow",
                "image_size": 4,
                "image_channels": 1,
                "num_classes": 2,
                "patch_size": 2,
                "model_dim": 16,
                "model_depth": 1,
                "model_num_heads": 2,
                "num_register_tokens": 0,
                "min_time_gap": 1e-4,
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "tiny.pth")
            torch.save(checkpoint, path)

            inference = DiTInference(path, device="cpu")
            one_step = inference.sample(
                num_samples=2,
                class_labels=0,
                cfg_scale=2.0,
                num_steps=1,
                seed=37,
            )
            final, trajectory = inference.sample_trajectory(
                num_samples=2,
                class_labels=1,
                cfg_scale=1.0,
                num_steps=2,
                seed=41,
            )

        self.assertEqual(one_step.shape, (2, 1, 4, 4))
        self.assertEqual(final.shape, (2, 1, 4, 4))
        self.assertEqual(trajectory.shape, (3, 2, 1, 4, 4))
        self.assertGreaterEqual(float(one_step.min()), 0.0)
        self.assertLessEqual(float(one_step.max()), 1.0)

    def test_inference_rejects_checkpoint_without_integral_model_marker(self):
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.0,
            num_classes=2,
            learn_sigma=False,
        )
        checkpoint = {
            "ema": net.state_dict(),
            "config": {
                "image_size": 4,
                "image_channels": 1,
                "num_classes": 2,
                "patch_size": 2,
                "model_dim": 16,
                "model_depth": 1,
                "model_num_heads": 2,
                "num_register_tokens": 0,
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "old_checkpoint.pth")
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                DiTInference(path, device="cpu")


if __name__ == "__main__":
    unittest.main()
