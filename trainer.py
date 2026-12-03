"""Shared training engine: AMP loop, EMA, logging, checkpointing, DDP sync.

The engine is method-agnostic.  It is driven by an *objective* object that
implements ``compute_losses(x0, c=None, return_parts=False)`` and returns a
dict containing at least the key ``"loss"``; every other scalar entry in that
dict is logged as a metric.  ``objective.compute_losses`` is called under the
autocast context, so gradients flow through the same three-branch structure as
the reference objective.

Distributed training is supported without wrapping the model in
``DistributedDataParallel``: the three-branch objective returns a scalar loss
and the engine all-reduces parameter gradients after ``backward``.  This keeps
the objective code identical between single-GPU and ``torchrun`` runs.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_
from torchvision.utils import make_grid, save_image

from nn_utils import model_state_dict, unwrap_model
from paths_utils import resolve_project_path

# --------------------------------------------------------------------------- #
# Basic helpers.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def update_ema(ema_model, model, decay: float = 0.9999) -> None:
    """Step the EMA model towards the current model."""
    ema_parameters = dict(ema_model.named_parameters())
    for name, parameter in model.named_parameters():
        if name in ema_parameters:
            ema_parameters[name].mul_(decay).add_(parameter.data, alpha=1.0 - decay)


def requires_grad(model, flag: bool = True) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = flag


def seed_everything(seed: int, rank: int = 0, deterministic: bool = False) -> None:
    seed = int(seed) + int(rank)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def git_commit_hash() -> str | None:
    """Best-effort current commit, read without spawning a subprocess."""
    root = Path(__file__).resolve().parent
    try:
        head = (root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            return (root / ".git" / head[5:]).read_text(encoding="utf-8").strip()
        return head
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# Distributed helpers.
# --------------------------------------------------------------------------- #
def distributed_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def setup_distributed():
    """Initialise torch.distributed when launched by ``torchrun``.

    Returns ``(device, rank, world_size, is_main)``.
    """
    world_size = distributed_world_size()
    if world_size <= 1:
        local_rank = 0
        rank = 0
        device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
        return device, rank, world_size, True

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        device = torch.device("cuda", local_rank)
    else:
        backend = "gloo"
        device = torch.device("cpu")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return device, rank, world_size, rank == 0


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def all_reduce_mean(value: float) -> float:
    if distributed_world_size() <= 1 or not dist.is_available() or not dist.is_initialized():
        return value
    tensor = torch.tensor([float(value)], device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item()) / distributed_world_size()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# --------------------------------------------------------------------------- #
# Logging.
# --------------------------------------------------------------------------- #
class MetricLogger:
    """Append-only JSONL metrics plus optional TensorBoard / Comet writers."""

    def __init__(self, output_dir: Path, train_config: dict, is_main: bool):
        self.is_main = is_main
        self.jsonl_handle = None
        self.tensorboard = None
        self.comet = None
        if not is_main:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_handle = (output_dir / "metrics.jsonl").open("a", encoding="utf-8")

        if train_config.get("tensorboard"):
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tensorboard = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
            except Exception as error:  # pragma: no cover - optional dependency
                print(f"[warn] tensorboard disabled: {error}")

        comet_project = train_config.get("comet_project")
        if comet_project:
            try:
                from comet_ml import Experiment

                self.comet = Experiment(project_name=comet_project)
                self.comet.log_other("git_commit", git_commit_hash())
            except Exception as error:  # pragma: no cover - optional dependency
                print(f"[warn] comet disabled: {error}")

    def log(self, metrics: dict, step: int) -> None:
        if not self.is_main:
            return
        payload = {"step": int(step), **metrics}
        if self.jsonl_handle is not None:
            self.jsonl_handle.write(json.dumps(payload) + "\n")
            self.jsonl_handle.flush()
        if self.tensorboard is not None:
            for key, value in metrics.items():
                self.tensorboard.add_scalar(key, value, step)
        if self.comet is not None:
            for key, value in metrics.items():
                self.comet.log_metric(key, value, step=step)

    def log_image(self, path, tag: str, step: int) -> None:
        if not self.is_main:
            return
        if self.comet is not None:
            self.comet.log_image(str(path), name=tag, step=step)
        if self.tensorboard is not None:
            try:
                from torchvision.io import read_image

                image = read_image(str(path)).float() / 255.0
                self.tensorboard.add_image(tag, image, step)
            except Exception:
                pass

    def close(self) -> None:
        if self.jsonl_handle is not None:
            self.jsonl_handle.close()
        if self.tensorboard is not None:
            self.tensorboard.close()
        if self.comet is not None:
            self.comet.end()


def _make_grad_scaler(enabled: bool):
    """GradScaler across torch versions (``torch.amp`` in newer releases)."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


# --------------------------------------------------------------------------- #
# Trainer.
# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(
        self,
        config: dict,
        model,
        ema_model,
        objective,
        dataloader,
        device,
        rank: int = 0,
        world_size: int = 1,
        is_main: bool = True,
        sample_fns: dict | None = None,
        checkpoint_meta: dict | None = None,
    ):
        self.config = config
        self.model = model
        self.ema_model = ema_model
        self.objective = objective
        self.dataloader = dataloader
        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self.is_main = is_main
        self.sample_fns = sample_fns or {}
        self.checkpoint_meta = checkpoint_meta or {}

        train_config = config["train"]
        self.train_config = train_config
        self.n_steps = int(train_config["n_steps"])
        # Outputs are always anchored to the project root, never to os.getcwd().
        self.output_dir = resolve_project_path(config["paths"]["output_dir"])
        self.checkpoint_dir = resolve_project_path(config["paths"]["checkpoint_dir"])
        self.num_classes = config["dataset"].get("num_classes")

        amp_name = train_config.get("amp_dtype", "bf16")
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp_name)
        self.autocast_enabled = bool(
            self.amp_dtype is not None and self.device.type == "cuda"
        )
        self.scaler = _make_grad_scaler(
            enabled=bool(
                self.autocast_enabled and self.amp_dtype == torch.float16
            )
        )

        self.optimizer = self._build_optimizer()
        self.logger = None
        self.step = 0
        self.max_grad_norm = float(train_config.get("grad_clip", 1.0))
        self.seed = int(config.get("seed", 0))

    # ------------------------------------------------------------------ setup
    def _build_optimizer(self):
        parameters = [p for p in unwrap_model(self.model).parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("model has no trainable parameters")
        # AdamW: decoupled weight decay, as required by the unified protocol
        # (report V3 §5.6); used identically for teacher / baseline / integral.
        return torch.optim.AdamW(
            parameters,
            lr=float(self.train_config["lr"]),
            weight_decay=float(self.train_config["weight_decay"]),
        )

    def _ensure_output_dirs(self) -> None:
        if not self.is_main:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        from config_utils import config_to_yaml

        (self.output_dir / "resolved_config.yaml").write_text(
            config_to_yaml(self.config), encoding="utf-8"
        )

    # ------------------------------------------------------------ checkpoints
    def _make_state(self, step: int) -> dict:
        state = {
            "model": model_state_dict(self.model),
            "ema": model_state_dict(self.ema_model),
            "optimizer": self.optimizer.state_dict(),
            "step": int(step),
            "seed": self.seed,
            "git_commit": git_commit_hash(),
        }
        state.update(self.checkpoint_meta)
        return state

    def save_checkpoint(self, step: int, filename: str | None = None) -> Path | None:
        if not self.is_main:
            return None
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        name = filename or f"step_{step:07d}.pth"
        path = self.checkpoint_dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self._make_state(step), temporary)
        os.replace(temporary, path)
        self._prune_checkpoints()
        return path

    def _prune_checkpoints(self) -> None:
        keep = int(self.train_config.get("keep_last_ckpts", 3))
        if keep <= 0:
            return
        checkpoints = sorted(self.checkpoint_dir.glob("step_*.pth"))
        while len(checkpoints) > keep:
            obsolete = checkpoints.pop(0)
            try:
                obsolete.unlink()
            except OSError:
                pass

    def _resolve_resume_path(self, resume) -> Path | None:
        if resume in (None, False, ""):
            return None
        if resume is True or str(resume).lower() == "latest":
            checkpoints = sorted(self.checkpoint_dir.glob("step_*.pth"))
            if not checkpoints:
                raise FileNotFoundError(
                    f"no step_*.pth checkpoints found in {self.checkpoint_dir}"
                )
            return checkpoints[-1]
        path = Path(str(resume))
        if not path.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {path}")
        return path

    def load_checkpoint(self, path: Path) -> int:
        state = torch.load(path, map_location="cpu", weights_only=False)
        unwrap_model(self.model).load_state_dict(state["model"])
        unwrap_model(self.ema_model).load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in self.optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(self.device)
        start_step = int(state.get("step", 0)) + 1
        if self.is_main:
            print(f"Resumed from {path} at step {start_step}")
        return start_step

    # --------------------------------------------------------------- training
    def _forward(self, x0, c):
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.autocast_enabled,
        ):
            outputs = self.objective.compute_losses(x0, c)
            loss = outputs["loss"]
        return loss, outputs

    def _backward_and_step(self, loss) -> float:
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        if self.world_size > 1:
            for parameter in unwrap_model(self.model).parameters():
                if parameter.grad is not None:
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                    parameter.grad.div_(self.world_size)

        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        grad_norm = clip_grad_norm_(
            unwrap_model(self.model).parameters(), max_norm=self.max_grad_norm
        )
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        update_ema(
            unwrap_model(self.ema_model),
            unwrap_model(self.model),
            decay=float(self.train_config["ema_decay"]),
        )
        return float(grad_norm.detach().float().cpu())

    @staticmethod
    def _scalar_metrics(outputs: dict) -> dict:
        metrics = {}
        for key, value in outputs.items():
            if key == "parts":
                continue
            if torch.is_tensor(value):
                metrics[key] = float(value.detach().float().cpu().item())
            elif isinstance(value, (int, float)):
                metrics[key] = float(value)
        return metrics

    def _make_grid(self, images: torch.Tensor) -> torch.Tensor:
        images = images.detach().float().cpu()
        columns = int(math.ceil(math.sqrt(images.shape[0])))
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
        return make_grid(images, nrow=columns, normalize=True, value_range=(-1.0, 1.0))

    def _log_samples(self, step: int) -> None:
        if not self.is_main or not self.sample_fns:
            return
        sample_dir = self.output_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        for tag, sample_fn in self.sample_fns.items():
            for num_steps in self.train_config["sample_steps"]:
                try:
                    images = sample_fn(
                        num_steps=int(num_steps),
                        cfg_scale=float(self.train_config.get("sample_cfg_scale", 1.0)),
                        num_samples=int(self.train_config.get("n_sample_images", 64)),
                    )
                except Exception as error:  # keep training alive if sampling fails
                    print(f"[warn] sampling ({tag}, {num_steps} steps) failed: {error}")
                    continue
                path = sample_dir / f"step{step:07d}_{tag}_{num_steps}step.png"
                save_image(self._make_grid(images), path)
                self.logger.log_image(path, f"samples/{tag}_{num_steps}step", step)

    def run(self, resume=None) -> int:
        self._ensure_output_dirs()
        barrier()
        self.logger = MetricLogger(self.output_dir, self.train_config, self.is_main)

        start_step = 0
        resume_path = self._resolve_resume_path(resume)
        if resume_path is not None:
            start_step = self.load_checkpoint(resume_path)

        if self.is_main:
            total_parameters = sum(p.numel() for p in unwrap_model(self.model).parameters())
            print(f"Training {self.config.get('name')} on {self.device} | world_size={self.world_size}")
            print(f"Trainable parameters: {total_parameters:,} | steps {start_step} -> {self.n_steps}")

        data_iterator = self._infinite_data()
        last_time = time.time()
        for step in range(start_step, self.n_steps):
            try:
                x0, c = next(data_iterator)
            except StopIteration:
                break
            x0 = x0.to(self.device, non_blocking=True)
            if c is not None:
                c = c.to(self.device, non_blocking=True)
            elif self.num_classes is not None:
                c = torch.randint(
                    0, self.num_classes, (x0.shape[0],), device=self.device
                )

            loss, outputs = self._forward(x0, c)
            grad_norm = self._backward_and_step(loss)

            self.step = step
            if self.train_config.get("log_every") and step % int(self.train_config["log_every"]) == 0:
                metrics = self._scalar_metrics(outputs)
                metrics["loss"] = metrics.get("loss", float(loss.detach().float().cpu()))
                metrics["grad_norm"] = grad_norm
                metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
                if self.train_config.get("log_label_sensitivity", True) and c is not None:
                    probe = None
                    try:
                        if hasattr(self.objective, "conditioning_probe"):
                            probe = self.objective.conditioning_probe(x0, c)
                        elif hasattr(self.objective, "label_sensitivity"):
                            value = self.objective.label_sensitivity(x0, c)
                            if value is not None:
                                probe = {"label_sensitivity": value}
                    except Exception:  # the probe must never break training
                        probe = None
                    if probe:
                        for key, value in probe.items():
                            if value is not None:
                                metrics[key] = float(value)
                if self.train_config.get("log_parameter_norms", True):
                    try:
                        named = dict(unwrap_model(self.model).named_parameters())
                        y_embedding = named.get("y_embedder.embedding.weight")
                        if y_embedding is not None:
                            metrics["y_emb_std"] = float(
                                y_embedding.detach().float().std()
                            )
                            metrics["y_emb_norm"] = float(
                                y_embedding.detach().float().norm()
                            )
                        adaln = [
                            parameter.detach().float().norm()
                            for name, parameter in named.items()
                            if "adaLN_modulation" in name
                        ]
                        if adaln:
                            metrics["adaln_norm"] = float(torch.stack(adaln).mean())
                    except Exception:  # never break training on a diagnostic
                        pass
                now = time.time()
                metrics["seconds"] = now - last_time
                last_time = now
                self.logger.log(metrics, step)
                if self.is_main:
                    summary = " ".join(
                        f"{key}={value:.4f}"
                        for key, value in metrics.items()
                        if key in ("loss", "grad_norm")
                    )
                    print(f"step {step}: {summary}")

            if self.train_config.get("sample_every") and step % int(self.train_config["sample_every"]) == 0:
                self._log_samples(step)

            if self.train_config.get("ckpt_every") and step % int(self.train_config["ckpt_every"]) == 0:
                self.save_checkpoint(step)
                barrier()

        self.step = self.n_steps
        if self.train_config.get("save_final", True):
            self.save_checkpoint(self.step, filename="final.pth")
        barrier()
        self.logger.close()
        return self.step

    def _infinite_data(self):
        while True:
            for batch in self.dataloader:
                if isinstance(batch, (list, tuple)):
                    if len(batch) == 2:
                        yield batch[0], batch[1]
                    else:
                        yield batch[0], None
                else:
                    yield batch, None
