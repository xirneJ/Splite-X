import json
import os
import shutil
import unittest
import uuid
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader

from baseline_splitmeanflow import (
    SplitMeanFlowBaseline,
    create_baseline_student_from_teacher,
    sample_velocity_times,
)
from checkpoint_utils import BASELINE_MODEL_TYPE, INTEGRAL_MODEL_TYPE, TEACHER_MODEL_TYPE
from config_utils import load_experiment_config, load_split_integral_config
from data_utils import build_dataloader
from dit import DiT, SMDiT
from inference import DiTInference
from integral_utils import mean_velocity_to_integral, sample_ordered_times
from splitmeanflow import SplitIntegralFlow, create_student_from_teacher
from teacher import TeacherVelocityObjective, teacher_model_config_from_dit
from train import (
    build_checkpoint_meta,
    enforce_teacher_protocol,
    teacher_protocol_info,
)
from trainer import Trainer, requires_grad, update_ema


def make_scratch_dir() -> str:
    """Create a writable scratch directory inside the workspace.

    ``tempfile.TemporaryDirectory`` is not used because some restricted
    environments deny writes to the system temp directory.
    """
    root = os.path.join(os.getcwd(), ".test-scratch")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f"{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(path, exist_ok=True)
    return path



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

    def test_min_time_gap_is_enforced_for_all_four_gaps(self):
        torch.manual_seed(8)
        min_gap = 0.01
        for dtype in (torch.float32, torch.float64):
            r, s, t = sample_ordered_times(
                4096,
                device="cpu",
                dtype=dtype,
                min_gap=min_gap,
            )
            gaps = torch.stack((r, s - r, t - s, 1.0 - t), dim=1)
            tolerance = 1e-8 if dtype == torch.float32 else 1e-12

            self.assertTrue(torch.all(gaps >= min_gap - tolerance))
            self.assertTrue(torch.all(gaps.sum(dim=1) <= 1.0 + tolerance))
            self.assertTrue(torch.all(r > 0))
            self.assertTrue(torch.all(t < 1))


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


class GradientPropagationTests(unittest.TestCase):
    def make_net(self):
        torch.manual_seed(24)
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

    def test_l2_is_detached_locally_but_updates_shared_parameters(self):
        net = self.make_net()
        trainer = SplitIntegralFlow(
            student_net=net,
            device="cpu",
            channels=1,
            image_size=4,
            num_classes=None,
        )
        x0 = torch.rand(2, 1, 4, 4) * 2.0 - 1.0
        noise = torch.randn_like(x0)
        result = trainer.compute_losses(x0, noise=noise, return_parts=True)
        parts = result["parts"]

        grad_i0, grad_i1 = torch.autograd.grad(
            result["loss_second"],
            (parts["I0"], parts["I1"]),
            retain_graph=True,
            allow_unused=True,
        )
        self.assertIsNone(grad_i0)
        self.assertIsNone(grad_i1)
        self.assertFalse(parts["z_s_hat"].requires_grad)
        self.assertIsNone(parts["I2_target"].grad_fn)

        before_i0 = parts["I0"].detach().clone()
        before_i1 = parts["I1"].detach().clone()
        before_i2 = parts["I2"].detach().clone()
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        optimizer.zero_grad()
        result["loss_second"].backward()

        l2_grads = [p.grad for p in net.parameters() if p.grad is not None]
        self.assertTrue(any(grad.abs().sum().item() > 0 for grad in l2_grads))
        optimizer.step()

        after_i0 = net(parts["z_t"], parts["r"], parts["t"])
        after_i1 = net(parts["z_t"], parts["s"], parts["t"])
        after_i2 = net(parts["z_s_hat"], parts["r"], parts["s"])
        self.assertGreater((after_i0 - before_i0).abs().max().item(), 0.0)
        self.assertGreater((after_i1 - before_i1).abs().max().item(), 0.0)
        self.assertGreater((after_i2 - before_i2).abs().max().item(), 0.0)

        # L2 updates the one shared network only through I2; future calls to
        # every branch therefore observe the same updated parameter set.
        self.assertIs(trainer.student, net)


class CFGTrainingConsistencyTests(unittest.TestCase):
    def test_all_three_branches_share_the_same_class_dropout_mask(self):
        torch.manual_seed(26)
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.5,
            num_classes=2,
            learn_sigma=False,
        )
        net.train()
        trainer = SplitIntegralFlow(
            student_net=net,
            device="cpu",
            channels=1,
            image_size=4,
            num_classes=2,
        )
        labels = torch.tensor([0, 1])
        seen_labels = []
        handle = net.y_embedder.embedding.register_forward_hook(
            lambda module, args, output: seen_labels.append(args[0].detach().clone())
        )
        try:
            trainer.compute_losses(
                torch.rand(2, 1, 4, 4) * 2.0 - 1.0,
                c=labels,
            )
        finally:
            handle.remove()

        self.assertEqual(len(seen_labels), 3)
        self.assertTrue(torch.equal(seen_labels[0], seen_labels[1]))
        self.assertTrue(torch.equal(seen_labels[0], seen_labels[2]))


class TeacherInitializationTests(unittest.TestCase):
    def test_teacher_initialization_uses_explicit_semantic_allowlist(self):
        torch.manual_seed(25)
        teacher = DiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            num_classes=2,
            learn_sigma=False,
            class_dropout_prob=0.1,
        )
        with torch.no_grad():
            for value in teacher.state_dict().values():
                value.fill_(3.0)

        student, report = create_student_from_teacher(teacher, return_report=True)

        expected_loaded = {
            "pos_embed",
            "x_embedder.proj.weight",
            "x_embedder.proj.bias",
            "y_embedder.embedding.weight",
        }
        self.assertEqual(set(report["loaded"]), expected_loaded)
        self.assertIn("blocks.0.attn.qkv.weight", report["skipped"])
        self.assertIn("final_layer.linear.weight", report["skipped"])
        self.assertTrue(torch.allclose(student.x_embedder.proj.weight, torch.full_like(student.x_embedder.proj.weight, 3.0)))
        self.assertFalse(torch.allclose(student.blocks[0].attn.qkv.weight, torch.full_like(student.blocks[0].attn.qkv.weight, 3.0)))


class EmaTests(unittest.TestCase):
    def test_student_ema_updates_every_smdit_parameter(self):
        torch.manual_seed(26)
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
        ema = deepcopy(net)
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.fill_(2.0)
            for parameter in ema.parameters():
                parameter.zero_()

        update_ema(ema, net, decay=0.25)

        net_params = dict(net.named_parameters())
        ema_params = dict(ema.named_parameters())
        self.assertEqual(set(net_params), set(ema_params))
        self.assertIn("t_embedder.interval_embedder.0.weight", ema_params)
        self.assertIn("y_embedder.embedding.weight", ema_params)
        self.assertIn("final_layer.linear.weight", ema_params)
        for name in net_params:
            self.assertTrue(torch.allclose(ema_params[name], net_params[name] * 0.75))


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
        ema_state = {name: value.clone() for name, value in net.state_dict().items()}
        model_state = {name: torch.zeros_like(value) for name, value in ema_state.items()}
        checkpoint = {
            "model": model_state,
            "ema": ema_state,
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
                "class_dropout_prob": 0.1,
                "use_cfg_embedding": True,
                "min_time_gap": 1e-4,
            },
        }
        temp_dir = make_scratch_dir()
        try:
            path = os.path.join(temp_dir, "tiny.pth")
            torch.save(checkpoint, path)

            inference = DiTInference(path, device="cpu")
            loaded_state = inference.model.state_dict()
            self.assertEqual(set(loaded_state), set(ema_state))
            for name in ema_state:
                self.assertTrue(torch.allclose(loaded_state[name], ema_state[name]))
            self.assertIs(inference.sampler.student, inference.model)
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
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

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
        temp_dir = make_scratch_dir()
        try:
            path = os.path.join(temp_dir, "old_checkpoint.pth")
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                DiTInference(path, device="cpu")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class FakeVelocityTeacher(nn.Module):
    """Velocity teacher returning a constant tensor."""

    def __init__(self, value=0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(float(value)))
        self.calls = []

    def forward(self, x, t, y=None):
        self.calls.append({"x": x.detach().clone(), "t": t.detach().clone()})
        return self.bias * torch.ones_like(x)


class FakeRecordingTeacher(FakeVelocityTeacher):
    """Like FakeVelocityTeacher but also records the class labels it was given."""

    def forward(self, x, t, y=None):
        self.calls.append(
            {
                "x": x.detach().clone(),
                "t": t.detach().clone(),
                "y": None if y is None else y.detach().clone(),
            }
        )
        return self.bias * torch.ones_like(x)


class FakeVelocityStudent(nn.Module):
    """Velocity student returning a trainable constant tensor."""

    def __init__(self, value=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(value)))
        self.calls = []

    def forward(self, x, r, t=None, y=None, force_drop_ids=None):
        self.calls.append(
            {
                "x": x.detach().clone(),
                "r": r.detach().clone(),
                "t": t.detach().clone(),
            }
        )
        return self.scale * torch.ones_like(x)


class VelocityOutputModeTests(unittest.TestCase):
    def make_net(self, output_mode="velocity"):
        torch.manual_seed(101)
        return SMDiT(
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
            output_mode=output_mode,
        )

    def test_velocity_mode_returns_the_internal_mean_velocity(self):
        net = self.make_net("velocity")
        x = torch.randn(2, 1, 4, 4)
        r = torch.tensor([0.1, 0.4])
        t = torch.tensor([0.9, 0.8])

        raw = net._forward_mean_velocity(x, r, t)

        self.assertEqual(net.output_mode, "velocity")
        self.assertTrue(torch.allclose(net(x, r, t), raw))

    def test_integral_mode_is_the_velocity_scaled_by_the_interval(self):
        net = self.make_net("integral")
        x = torch.randn(2, 1, 4, 4)
        r = torch.tensor([0.1, 0.4])
        t = torch.tensor([0.9, 0.8])

        raw = net._forward_mean_velocity(x, r, t)
        expected = mean_velocity_to_integral(raw, r, t)

        self.assertTrue(torch.allclose(net(x, r, t), expected))
        self.assertTrue(torch.allclose(net(x, r, r), torch.zeros_like(x)))

    def test_invalid_output_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_net("bogus")


class BaselineObjectiveTests(unittest.TestCase):
    def test_boundary_branch_distills_teacher_velocity(self):
        student = FakeVelocityStudent(value=1.0)
        teacher = FakeVelocityTeacher(value=0.5)
        baseline = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=teacher,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            flow_ratio=1.0,
            teacher_cfg_scale=1.0,
        )
        x0 = torch.rand(2, 1, 2, 2) * 2.0 - 1.0

        result = baseline.compute_losses(x0, return_parts=True)
        loss = result["loss"]
        loss.backward()

        self.assertAlmostEqual(float(result["batch_uses_boundary"]), 1.0)
        self.assertAlmostEqual(float(loss.detach()), 0.25, places=6)
        self.assertIsNotNone(student.scale.grad)
        self.assertIsNone(teacher.bias.grad)
        self.assertTrue(torch.allclose(student.calls[0]["r"], student.calls[0]["t"]))
        self.assertEqual(len(teacher.calls), 1)
        self.assertEqual(teacher.calls[0]["t"].shape, (2,))

    def test_consistency_branch_uses_composed_stop_gradient_target(self):
        student = FakeVelocityStudent(value=1.0)
        baseline = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=None,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            flow_ratio=0.0,
        )
        x0 = torch.rand(2, 1, 2, 2) * 2.0 - 1.0
        torch.manual_seed(202)

        result = baseline.compute_losses(x0, return_parts=True)
        parts = result["parts"]

        r, s, t = parts["r"], parts["s"], parts["t"]
        self.assertTrue(torch.all(r < s))
        self.assertTrue(torch.all(s < t))
        self.assertEqual(len(student.calls), 3)

        expected_z_s = parts["z_t"] - (t - s).reshape(-1, 1, 1, 1) * parts["u_zts"]
        self.assertTrue(torch.allclose(parts["z_s"], expected_z_s))
        expected_target = (
            (1.0 - parts["lam"]).reshape(-1, 1, 1, 1) * parts["u_zsr"]
            + parts["lam"].reshape(-1, 1, 1, 1) * parts["u_zts"]
        )
        self.assertTrue(torch.allclose(parts["target"], expected_target))
        self.assertFalse(parts["target"].requires_grad)

    def test_teacher_is_required_for_the_boundary_loss(self):
        with self.assertRaises(ValueError):
            SplitMeanFlowBaseline(
                student_net=FakeVelocityStudent(),
                teacher_net=None,
                device="cpu",
                channels=1,
                image_size=2,
                num_classes=None,
                flow_ratio=0.5,
            )

    def test_velocity_times_are_strictly_ordered(self):
        torch.manual_seed(203)
        r, t = sample_velocity_times(2048, device="cpu", dtype=torch.float64)
        self.assertTrue(torch.all(r < t))
        self.assertTrue(torch.all(r >= 0))
        self.assertTrue(torch.all(t <= 1))


class BaselineSamplerTests(unittest.TestCase):
    def make_sampler(self, value=1.0):
        student = FakeVelocityStudent(value=value)
        sampler = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=None,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            flow_ratio=0.0,
        )
        return sampler, student

    def test_one_step_integrates_velocity_from_zero_to_one(self):
        torch.manual_seed(204)
        sampler, student = self.make_sampler(value=1.0)

        output = sampler.sample(batch_size=2, num_steps=1)

        self.assertEqual(len(student.calls), 1)
        call = student.calls[0]
        self.assertTrue(torch.allclose(call["r"], torch.zeros(2)))
        self.assertTrue(torch.allclose(call["t"], torch.ones(2)))
        expected = (call["x"] + 1.0).clamp(-1.0, 1.0)
        self.assertTrue(torch.allclose(output, expected))

    def test_multistep_sampling_ascends_to_one_and_scales_by_dt(self):
        torch.manual_seed(205)
        sampler, student = self.make_sampler(value=0.5)

        final, trajectory = sampler.sample(
            batch_size=2, num_steps=4, return_all_steps=True
        )

        self.assertEqual(len(student.calls), 4)
        self.assertEqual(trajectory.shape[0], 5)
        times = torch.linspace(0.0, 1.0, 5)
        for index, call in enumerate(student.calls):
            self.assertTrue(torch.allclose(call["r"], times[index].expand(2)))
            self.assertTrue(torch.allclose(call["t"], times[index + 1].expand(2)))
        expected = trajectory[0].clone()
        for call in student.calls:
            expected = expected + (call["t"] - call["r"]).reshape(-1, 1, 1, 1) * 0.5
        self.assertTrue(torch.allclose(final, expected.clamp(-1.0, 1.0)))


class BaselineTeacherInitTests(unittest.TestCase):
    def test_baseline_student_copies_all_matching_teacher_tensors(self):
        torch.manual_seed(206)
        teacher = DiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            num_classes=2,
            learn_sigma=False,
            class_dropout_prob=0.1,
        )
        with torch.no_grad():
            for value in teacher.state_dict().values():
                value.fill_(3.0)

        student, report = create_baseline_student_from_teacher(
            teacher, class_dropout_prob=0.1, return_report=True
        )

        self.assertEqual(student.output_mode, "velocity")
        self.assertIn("x_embedder.proj.weight", report["loaded"])
        self.assertIn("blocks.0.attn.qkv.weight", report["loaded"])
        self.assertIn("final_layer.linear.weight", report["loaded"])
        self.assertTrue(
            torch.allclose(
                student.blocks[0].attn.qkv.weight,
                torch.full_like(student.blocks[0].attn.qkv.weight, 3.0),
            )
        )


class TeacherObjectiveTests(unittest.TestCase):
    def make_objective(self):
        torch.manual_seed(207)
        net = DiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            num_classes=2,
            learn_sigma=False,
            class_dropout_prob=0.1,
        )
        objective = TeacherVelocityObjective(
            net=net,
            device="cpu",
            cfg_rate=0.0,
            use_immiscible=False,
            num_classes=2,
        )
        return net, objective

    def test_loss_backpropagates_through_the_velocity_net(self):
        net, objective = self.make_objective()
        x0 = torch.rand(2, 1, 4, 4) * 2.0 - 1.0
        labels = torch.tensor([0, 1])

        result = objective.compute_losses(x0, labels)
        self.assertIn("loss", result)
        self.assertIn("loss_positive", result)
        result["loss"].backward()

        grads = [p.grad for p in net.parameters() if p.grad is not None]
        self.assertTrue(any(float(grad.abs().sum()) > 0 for grad in grads))

    def test_teacher_model_config_round_trips_architecture(self):
        net, _ = self.make_objective()
        model_config = teacher_model_config_from_dit(net)
        self.assertEqual(model_config["image_size"], 4)
        self.assertEqual(model_config["patch_size"], 2)
        self.assertEqual(model_config["dim"], 16)
        self.assertEqual(model_config["depth"], 1)
        self.assertFalse(model_config["learn_sigma"])


class ExperimentConfigTests(unittest.TestCase):
    def test_smoke_config_defaults_and_overrides(self):
        config = load_experiment_config("configs/smoke/integral_cpu.yaml")
        self.assertEqual(config["role"], "student")
        self.assertEqual(config["dataset"]["name"], "synthetic")
        self.assertEqual(config["dataset"]["image_size"], 8)
        self.assertEqual(config["train"]["sample_steps"], [1, 2])
        self.assertEqual(config["method"]["name"], "split_integral")
        self.assertEqual(config["paths"]["checkpoint_dir"], "runs/smoke_integral/checkpoints")

        overridden = load_experiment_config(
            "configs/smoke/integral_cpu.yaml",
            {"train.n_steps": 2, "dataset.batch_size": 8},
        )
        self.assertEqual(overridden["train"]["n_steps"], 2)
        self.assertEqual(overridden["dataset"]["batch_size"], 8)

    def test_invalid_architecture_is_rejected(self):
        with self.assertRaises(ValueError):
            load_experiment_config(
                "configs/smoke/integral_cpu.yaml", {"dataset.image_size": 7}
            )
        with self.assertRaises(ValueError):
            load_experiment_config(
                "configs/smoke/integral_cpu.yaml", {"method.name": "meanflow"}
            )
        with self.assertRaises(ValueError):
            load_experiment_config(
                "configs/smoke/integral_cpu.yaml",
                {"method.full_interval_prob": 2.0},
            )

    def test_unified_protocol_configs(self):
        teacher = load_experiment_config("configs/experiments/cifar_teacher.yaml")
        self.assertEqual(teacher["teacher"]["sigma_min"], 0.0)
        self.assertEqual(teacher["teacher"]["lambda_weight"], 0.0)
        self.assertFalse(teacher["teacher"]["use_immiscible"])
        self.assertEqual(teacher["teacher"]["sampling_schedule"], "linear")
        self.assertEqual(teacher["train"]["weight_decay"], 1.0e-4)

        for path in (
            "configs/experiments/cifar_meanflow.yaml",
            "configs/experiments/cifar_integral_teacher.yaml",
            "configs/experiments/mnist_meanflow.yaml",
            "configs/experiments/mnist_integral_teacher.yaml",
        ):
            config = load_experiment_config(path)
            self.assertEqual(config["method"]["full_interval_prob"], 0.2)
            self.assertEqual(config["method"]["teacher_cfg_scale"], 1.0)
            self.assertEqual(config["method"]["sigma_min"], 0.0)
            self.assertEqual(config["train"]["weight_decay"], 1.0e-4)

    def test_all_experiment_configs_load(self):
        for path in (
            "configs/experiments/cifar_teacher.yaml",
            "configs/experiments/cifar_meanflow.yaml",
            "configs/experiments/cifar_integral.yaml",
            "configs/experiments/cifar_integral_teacher.yaml",
            "configs/experiments/mnist_teacher.yaml",
            "configs/experiments/mnist_meanflow.yaml",
            "configs/experiments/mnist_integral.yaml",
            "configs/experiments/mnist_integral_teacher.yaml",
            "configs/smoke/teacher_cpu.yaml",
            "configs/smoke/baseline_cpu.yaml",
            "configs/smoke/integral_cpu.yaml",
            "configs/smoke/integral_teacher_cpu.yaml",
        ):
            config = load_experiment_config(path)
            self.assertIn(config["role"], ("student", "teacher"))
            self.assertGreater(config["train"]["n_steps"], 0)

    def test_teacher_boundary_requires_a_teacher_checkpoint(self):
        with self.assertRaises(ValueError):
            load_experiment_config(
                "configs/smoke/integral_cpu.yaml",
                {"method.use_teacher_boundary": True},
            )


class IntegralTeacherBoundaryTests(unittest.TestCase):
    def make(self):
        torch.manual_seed(300)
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
            output_mode="integral",
        )
        teacher = FakeVelocityTeacher(value=0.5)
        trainer = SplitIntegralFlow(
            student_net=net,
            device="cpu",
            channels=1,
            image_size=4,
            num_classes=None,
            teacher_net=teacher,
            teacher_cfg_scale=1.0,
            use_teacher_boundary=True,
            teacher_boundary_weight=2.0,
        )
        return net, teacher, trainer

    def test_boundary_loss_regresses_negated_teacher_velocity(self):
        net, teacher, trainer = self.make()
        x0 = torch.rand(3, 1, 4, 4) * 2.0 - 1.0
        noise = torch.randn_like(x0)

        trainer.use_teacher_boundary = False
        torch.manual_seed(301)
        base_loss = trainer.compute_losses(x0, noise=noise)["loss"]

        trainer.use_teacher_boundary = True
        torch.manual_seed(301)
        result = trainer.compute_losses(x0, noise=noise, return_parts=True)
        parts = result["parts"]

        self.assertTrue(
            torch.allclose(parts["boundary_target"], -parts["boundary_teacher_velocity"])
        )
        expected_boundary = torch.nn.functional.mse_loss(
            parts["boundary_g_pred"].float(), parts["boundary_target"].float()
        )
        self.assertAlmostEqual(
            float(result["loss_boundary"]), float(expected_boundary), places=6
        )
        self.assertTrue(
            torch.allclose(result["loss"], base_loss + 2.0 * expected_boundary, atol=1e-6)
        )

        result["loss"].backward()
        self.assertIsNotNone(net.final_layer.linear.weight.grad)
        self.assertIsNone(teacher.bias.grad)
        self.assertIn("loss_boundary", result)

    def test_boundary_loss_requires_a_teacher(self):
        torch.manual_seed(302)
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
            output_mode="integral",
        )
        with self.assertRaises(ValueError):
            SplitIntegralFlow(
                student_net=net,
                device="cpu",
                channels=1,
                image_size=4,
                num_classes=None,
                use_teacher_boundary=True,
            )


class GradientCheckpointingTests(unittest.TestCase):
    def make_net(self, grad_checkpoint):
        torch.manual_seed(309)
        net = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=2,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.0,
            num_classes=None,
            learn_sigma=False,
            grad_checkpoint=grad_checkpoint,
        )
        with torch.no_grad():
            net.final_layer.linear.weight.normal_(0.0, 0.1)
            net.final_layer.linear.bias.normal_(0.0, 0.1)
        return net

    def test_checkpointing_preserves_outputs_and_gradients(self):
        net_plain = self.make_net(False)
        net_checkpointed = self.make_net(True)
        net_checkpointed.load_state_dict(net_plain.state_dict())
        x0 = torch.rand(2, 1, 4, 4) * 2.0 - 1.0
        noise = torch.randn_like(x0)

        results = {}
        for tag, net in (("plain", net_plain), ("checkpointed", net_checkpointed)):
            trainer = SplitIntegralFlow(
                student_net=net,
                device="cpu",
                channels=1,
                image_size=4,
                num_classes=None,
            )
            torch.manual_seed(311)
            loss = trainer.compute_losses(x0, noise=noise)["loss"]
            loss.backward()
            results[tag] = {
                "loss": float(loss.detach()),
                "grads": {
                    name: parameter.grad.clone()
                    for name, parameter in net.named_parameters()
                    if parameter.grad is not None
                },
            }

        self.assertAlmostEqual(
            results["plain"]["loss"], results["checkpointed"]["loss"], places=5
        )
        self.assertEqual(
            set(results["plain"]["grads"]), set(results["checkpointed"]["grads"])
        )
        for name, gradient in results["plain"]["grads"].items():
            self.assertTrue(
                torch.allclose(
                    gradient,
                    results["checkpointed"]["grads"][name],
                    atol=1e-5,
                    rtol=1e-4,
                ),
                msg=f"gradient mismatch for {name}",
            )

    def test_checkpointing_only_changes_the_training_path(self):
        net = self.make_net(True)
        x = torch.randn(2, 1, 4, 4)
        r = torch.tensor([0.1, 0.2])
        t = torch.tensor([0.9, 0.8])

        net.eval()
        with torch.no_grad():
            eval_output = net(x, r, t)
        net.train()
        train_output = net(x, r, t)

        self.assertTrue(torch.allclose(eval_output, train_output))


class BaselineStopGradientTests(unittest.TestCase):
    def test_consistency_auxiliary_predictions_have_no_autograd_graph(self):
        student = FakeVelocityStudent(value=1.0)
        baseline = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=None,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            flow_ratio=0.0,
        )
        x0 = torch.rand(2, 1, 2, 2) * 2.0 - 1.0

        result = baseline.compute_losses(x0, return_parts=True)
        parts = result["parts"]

        self.assertFalse(parts["u_zts"].requires_grad)
        self.assertFalse(parts["u_zsr"].requires_grad)
        self.assertFalse(parts["target"].requires_grad)
        self.assertTrue(parts["u_pred"].requires_grad)


class ConditionalFakeIntegralModel(nn.Module):
    """Interval-integral model whose output depends on the class label."""

    def __init__(self, scale=0.25, classes=5):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.embedding = nn.Parameter(torch.randn(classes, 1))

    def forward(self, x, r, t, y=None):
        interval = (t - r).reshape(-1, *([1] * (x.ndim - 1)))
        label = self.embedding[y].reshape(-1, *([1] * (x.ndim - 1)))
        return (self.scale + label) * interval * torch.ones_like(x)


class LabelSensitivityTests(unittest.TestCase):
    def test_conditional_model_has_nonzero_sensitivity(self):
        torch.manual_seed(400)
        student = ConditionalFakeIntegralModel()
        trainer = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=5,
        )
        x0 = torch.rand(4, 1, 2, 2)
        labels = torch.tensor([0, 1, 2, 3])

        sensitivity = trainer.label_sensitivity(x0, labels)

        self.assertIsNotNone(sensitivity)
        self.assertGreater(sensitivity, 0.0)

    def test_label_independent_model_has_zero_sensitivity(self):
        torch.manual_seed(401)
        student = FakeIntegralModel(scale=0.25)
        trainer = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=5,
        )
        x0 = torch.rand(4, 1, 2, 2)
        labels = torch.tensor([0, 1, 2, 3])

        self.assertAlmostEqual(
            trainer.label_sensitivity(x0, labels), 0.0, places=6
        )

    def test_single_sample_or_missing_labels_return_none(self):
        torch.manual_seed(402)
        student = ConditionalFakeIntegralModel()
        trainer = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=5,
        )
        self.assertIsNone(trainer.label_sensitivity(torch.rand(1, 1, 2, 2), torch.tensor([0])))
        self.assertIsNone(trainer.label_sensitivity(torch.rand(2, 1, 2, 2), None))

    def test_baseline_label_sensitivity(self):
        torch.manual_seed(403)
        student = ConditionalFakeVelocityStudent()
        baseline = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=None,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=5,
            flow_ratio=0.0,
        )
        x0 = torch.rand(4, 1, 2, 2)
        labels = torch.tensor([0, 1, 2, 3])

        self.assertGreater(baseline.label_sensitivity(x0, labels), 0.0)


class ConditionalFakeVelocityStudent(nn.Module):
    """Velocity model whose output depends on the class label."""

    def __init__(self, classes=5):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(classes, 1))

    def forward(self, x, r, t=None, y=None, force_drop_ids=None):
        label = self.embedding[y].reshape(-1, *([1] * (x.ndim - 1)))
        return label * torch.ones_like(x)


class UnifiedProtocolTests(unittest.TestCase):
    def test_integral_full_interval_anchor(self):
        torch.manual_seed(500)
        student = FakeIntegralModel(scale=0.25)
        trainer = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            full_interval_prob=1.0,
        )
        r, s, t = trainer.sample_ordered_times(8)
        self.assertTrue(torch.allclose(r, torch.zeros(8)))
        self.assertTrue(torch.allclose(t, torch.ones(8)))
        self.assertTrue(bool(((s > 0) & (s < 1)).all()))

    def test_baseline_full_interval_anchor(self):
        torch.manual_seed(501)
        student = FakeVelocityStudent(value=1.0)
        baseline = SplitMeanFlowBaseline(
            student_net=student,
            teacher_net=None,
            device="cpu",
            channels=1,
            image_size=2,
            num_classes=None,
            flow_ratio=0.0,
            full_interval_prob=1.0,
        )
        x0 = torch.rand(2, 1, 2, 2) * 2.0 - 1.0
        parts = baseline.compute_losses(x0, return_parts=True)["parts"]
        self.assertTrue(torch.allclose(parts["r"], torch.zeros(2)))
        self.assertTrue(torch.allclose(parts["t"], torch.ones(2)))

    def test_interval_scaling_is_float32(self):
        velocity = torch.ones(2, 1, 2, 2, dtype=torch.bfloat16)
        r = torch.tensor([0.1, 0.2])
        t = torch.tensor([0.9, 0.8])

        integral = mean_velocity_to_integral(velocity, r, t)

        self.assertEqual(integral.dtype, torch.float32)
        self.assertTrue(
            torch.allclose(integral[:, 0, 0, 0], torch.tensor([0.8, 0.6]), atol=1e-6)
        )


class TeacherBoundaryLabelTests(unittest.TestCase):
    def test_boundary_target_uses_effective_labels(self):
        torch.manual_seed(502)
        student = SMDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=1.0,
            num_classes=2,
            learn_sigma=False,
            output_mode="integral",
        )
        teacher = FakeRecordingTeacher(value=0.5)
        trainer = SplitIntegralFlow(
            student_net=student,
            device="cpu",
            channels=1,
            image_size=4,
            num_classes=2,
            teacher_net=teacher,
            teacher_cfg_scale=1.0,
            use_teacher_boundary=True,
        )
        labels = torch.tensor([0, 1])

        trainer.compute_losses(torch.rand(2, 1, 4, 4) * 2.0 - 1.0, c=labels)

        teacher_labels = teacher.calls[-1]["y"]
        self.assertIsNotNone(teacher_labels)
        # label dropout probability is 1.0 -> every label must become the null class
        self.assertTrue(torch.equal(teacher_labels, torch.full((2,), 2)))


class ConditioningProbeTests(unittest.TestCase):
    def test_probe_returns_expected_keys(self):
        torch.manual_seed(503)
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
            output_mode="integral",
        )
        trainer = SplitIntegralFlow(
            student_net=net,
            device="cpu",
            channels=1,
            image_size=4,
            num_classes=2,
        )
        probe = trainer.conditioning_probe(
            torch.rand(4, 1, 4, 4) * 2.0 - 1.0, torch.tensor([0, 1, 0, 1])
        )

        self.assertIsNotNone(probe)
        self.assertIn("label_sensitivity", probe)
        self.assertIn("uncond_gap", probe)
        # at initialization the adaLN conditioning path is exactly zero
        self.assertAlmostEqual(probe["label_sensitivity"], 0.0, places=5)


class TeacherProtocolGuardTests(unittest.TestCase):
    def _save(self, scratch, name, teacher_config):
        path = os.path.join(scratch, name)
        torch.save({"experiment_config": {"teacher": teacher_config}}, path)
        return path

    def test_unified_teacher_passes_the_guard(self):
        scratch = make_scratch_dir()
        try:
            path = self._save(
                scratch, "unified.pth", {"sigma_min": 0.0, "lambda_weight": 0.0}
            )
            info = teacher_protocol_info(path)
            self.assertFalse(info["legacy"])
            enforce_teacher_protocol(path)  # must not raise
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def test_legacy_teacher_is_rejected_unless_allowed(self):
        scratch = make_scratch_dir()
        try:
            legacy_sigma = self._save(
                scratch, "legacy_sigma.pth", {"sigma_min": 1e-6, "lambda_weight": 0.0}
            )
            legacy_neg = self._save(
                scratch, "legacy_neg.pth", {"sigma_min": 0.0, "lambda_weight": 0.001}
            )
            for path in (legacy_sigma, legacy_neg):
                self.assertTrue(teacher_protocol_info(path)["legacy"])
                with self.assertRaises(ValueError):
                    enforce_teacher_protocol(path)
                # compatibility experiments may opt in explicitly
                enforce_teacher_protocol(path, allow_legacy=True)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class TrainerSmokeTests(unittest.TestCase):
    def test_two_step_training_writes_metrics_samples_and_checkpoint(self):
        torch.manual_seed(208)
        scratch = make_scratch_dir()
        try:
            config = load_experiment_config(
                "configs/smoke/integral_cpu.yaml",
                {
                    "paths.output_dir": scratch,
                    "paths.checkpoint_dir": os.path.join(scratch, "checkpoints"),
                    "train.n_steps": 2,
                    "train.log_every": 1,
                    "train.sample_every": 1,
                    "train.ckpt_every": 1,
                    "train.n_sample_images": 4,
                },
            )
            net = SMDiT(
                input_size=8,
                patch_size=2,
                in_channels=3,
                dim=16,
                depth=1,
                num_heads=2,
                num_register_tokens=0,
                class_dropout_prob=0.1,
                num_classes=4,
                learn_sigma=False,
                output_mode="integral",
            )
            objective = SplitIntegralFlow(
                student_net=net,
                device="cpu",
                channels=3,
                image_size=8,
                num_classes=4,
            )
            ema_model = deepcopy(net)
            requires_grad(ema_model, False)
            ema_model.eval()
            ema_objective = SplitIntegralFlow(
                student_net=ema_model,
                device="cpu",
                channels=3,
                image_size=8,
                num_classes=4,
            )
            dataloader, _ = build_dataloader(config["dataset"], train=True)
            sample_fns = {
                "model": lambda num_steps, cfg_scale, num_samples: objective.sample(
                    batch_size=num_samples,
                    num_steps=num_steps,
                    cfg_scale=cfg_scale,
                ),
                "ema": lambda num_steps, cfg_scale, num_samples: ema_objective.sample(
                    batch_size=num_samples,
                    num_steps=num_steps,
                    cfg_scale=cfg_scale,
                ),
            }
            trainer = Trainer(
                config=config,
                model=net,
                ema_model=ema_model,
                objective=objective,
                dataloader=dataloader,
                device="cpu",
                sample_fns=sample_fns,
                checkpoint_meta=build_checkpoint_meta(
                    config,
                    INTEGRAL_MODEL_TYPE,
                    {
                        "image_size": 8,
                        "in_channels": 3,
                        "patch_size": 2,
                        "dim": 16,
                        "depth": 1,
                        "num_heads": 2,
                        "num_register_tokens": 0,
                        "num_classes": 4,
                        "learn_sigma": False,
                        "class_dropout_prob": 0.1,
                        "use_cfg_embedding": True,
                    },
                ),
            )
            final_step = trainer.run()
            self.assertEqual(final_step, 2)
            self.assertIsInstance(trainer.optimizer, torch.optim.AdamW)
            self.assertTrue(os.path.isfile(os.path.join(scratch, "metrics.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(scratch, "checkpoints", "final.pth")))
            self.assertTrue(os.path.isfile(os.path.join(scratch, "resolved_config.yaml")))
            sample_files = os.listdir(os.path.join(scratch, "samples"))
            self.assertTrue(sample_files)
            with open(os.path.join(scratch, "metrics.jsonl"), encoding="utf-8") as handle:
                first_record = json.loads(handle.readline())
            self.assertEqual(first_record["step"], 0)
            self.assertIn("loss", first_record)
            self.assertIn("label_sensitivity", first_record)

            # The saved checkpoint must be loadable by the inference path.
            inference = DiTInference(
                os.path.join(scratch, "checkpoints", "final.pth"), device="cpu"
            )
            images = inference.sample(num_samples=2, class_labels=0, cfg_scale=1.0, num_steps=1, seed=7)
            self.assertEqual(images.shape, (2, 3, 8, 8))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class BaselineInferenceTests(unittest.TestCase):
    def test_baseline_checkpoint_uses_velocity_sampler(self):
        torch.manual_seed(209)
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
            output_mode="velocity",
        )
        state = {name: value.clone() for name, value in net.state_dict().items()}
        checkpoint = {
            "model": state,
            "ema": state,
            "config": {
                "model_type": BASELINE_MODEL_TYPE,
                "image_size": 4,
                "image_channels": 1,
                "num_classes": 2,
                "patch_size": 2,
                "model_dim": 16,
                "model_depth": 1,
                "model_num_heads": 2,
                "num_register_tokens": 0,
                "class_dropout_prob": 0.0,
                "use_cfg_embedding": True,
            },
        }
        scratch = make_scratch_dir()
        try:
            path = os.path.join(scratch, "baseline.pth")
            torch.save(checkpoint, path)
            inference = DiTInference(path, device="cpu")
            self.assertEqual(inference.model.output_mode, "velocity")
            self.assertEqual(inference.model_type, BASELINE_MODEL_TYPE)
            images = inference.sample(
                num_samples=2, class_labels=0, cfg_scale=1.0, num_steps=2, seed=5
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        self.assertEqual(images.shape, (2, 1, 4, 4))
        self.assertGreaterEqual(float(images.min()), 0.0)
        self.assertLessEqual(float(images.max()), 1.0)


class CheckpointMetadataTests(unittest.TestCase):
    def test_model_type_constants_are_distinct(self):
        self.assertEqual(INTEGRAL_MODEL_TYPE, "split_integral_flow")
        self.assertEqual(BASELINE_MODEL_TYPE, "split_meanflow")
        self.assertEqual(TEACHER_MODEL_TYPE, "teacher_flow")


class ProjectPathTests(unittest.TestCase):
    def test_relative_paths_resolve_under_the_project_root(self):
        from paths_utils import PROJECT_ROOT, resolve_project_path

        self.assertEqual(
            resolve_project_path("data"), (PROJECT_ROOT / "data").resolve()
        )
        self.assertEqual(
            resolve_project_path("runs/experiment"),
            (PROJECT_ROOT / "runs" / "experiment").resolve(),
        )
        absolute = str((PROJECT_ROOT / "absolute_probe").resolve())
        self.assertEqual(str(resolve_project_path(absolute)), absolute)

    def test_project_caches_are_redirected_inside_the_project(self):
        from paths_utils import CACHE_ROOT, PROJECT_ROOT, ensure_project_caches

        saved = {key: os.environ.pop(key, None) for key in ("TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME")}
        try:
            cache_root = ensure_project_caches()
            self.assertTrue(str(cache_root).startswith(str(PROJECT_ROOT)))
            self.assertEqual(cache_root, CACHE_ROOT)
            self.assertTrue(os.environ["TORCH_HOME"].startswith(str(CACHE_ROOT)))
            self.assertTrue(os.environ["HF_HOME"].startswith(str(CACHE_ROOT)))
            self.assertTrue(os.environ["XDG_CACHE_HOME"].startswith(str(CACHE_ROOT)))
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_trainer_anchors_relative_directories_to_the_project_root(self):
        torch.manual_seed(210)
        config = load_experiment_config("configs/smoke/integral_cpu.yaml")
        net = SMDiT(
            input_size=8,
            patch_size=2,
            in_channels=3,
            dim=16,
            depth=1,
            num_heads=2,
            num_register_tokens=0,
            class_dropout_prob=0.0,
            num_classes=None,
            learn_sigma=False,
            output_mode="integral",
        )
        objective = SplitIntegralFlow(
            student_net=net,
            device="cpu",
            channels=3,
            image_size=8,
            num_classes=None,
        )
        ema_model = deepcopy(net)
        requires_grad(ema_model, False)
        dataloader, _ = build_dataloader(config["dataset"], train=True)
        trainer = Trainer(
            config=config,
            model=net,
            ema_model=ema_model,
            objective=objective,
            dataloader=dataloader,
            device="cpu",
        )
        from paths_utils import resolve_project_path

        self.assertTrue(trainer.output_dir.is_absolute())
        self.assertTrue(trainer.checkpoint_dir.is_absolute())
        self.assertEqual(
            trainer.output_dir, resolve_project_path(config["paths"]["output_dir"])
        )
        self.assertEqual(
            trainer.checkpoint_dir,
            resolve_project_path(config["paths"]["checkpoint_dir"]),
        )


if __name__ == "__main__":
    unittest.main()
