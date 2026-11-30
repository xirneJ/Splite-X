import argparse
import os
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.optim as optim
import torchvision
from comet_ml import Experiment
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from config_utils import DEFAULT_CONFIG_PATH, load_split_integral_config
from dit import DiT, SMDiT
from splitmeanflow import SplitIntegralFlow, create_student_from_teacher


# Clean EMA functions (same as teacher)
@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """Step the EMA model towards the current model."""
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """Set requires_grad flag for all parameters in a model."""
    for p in model.parameters():
        p.requires_grad = flag


def parse_args():
    parser = argparse.ArgumentParser(description="Train Split-Integral Flow")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the Split-Integral Flow loss/config YAML",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_split_integral_config(args.config)
    loss_weights = config["loss_weights"]
    min_time_gap = config["min_time_gap"]

    # Training configuration
    n_steps = 100000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 128
    ema_decay = 0.9999

    image_size = 16
    image_channels = 3
    num_classes = 10
    
    # Paths
    teacher_checkpoint_path = "/mnt/nvme/checkpoint/dit_direct/model_direct_final.pth"
    checkpoint_root_path = '/mnt/nvme/checkpoint/splitmeanflow/'
    os.makedirs(checkpoint_root_path, exist_ok=True)
    os.makedirs('/mnt/nvme/images_student', exist_ok=True)
    
    # Initialize Comet ML experiment
    experiment = Experiment(
        project_name="splitmeanflow-student",
    )
    
    # Log hyperparameters
    experiment.log_parameters({
        "n_steps": n_steps,
        "batch_size": batch_size,
        "learning_rate": 1e-4,
        "model": "Split-Integral-Flow-DiT",
        "teacher_checkpoint_for_init_only": teacher_checkpoint_path,
        "loss_weights": loss_weights,
        "min_time_gap": min_time_gap,
        "ema_decay": ema_decay,
        "image_size": image_size,
        "optimizer": "Adam",
        "mixed_precision": "bfloat16",
    })
    
    # Dataset (same as teacher)
    dataset = torchvision.datasets.CIFAR10(
        root="/mnt/nvme/",
        train=True,
        download=True,
        transform=T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]),
    )
    
    def cycle(iterable):
        while True:
            for i in iterable:
                yield i
    
    train_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=8
    )
    train_dataloader = cycle(train_dataloader)
    
    # Teacher initialization is optional and never participates in the loss.
    if os.path.exists(teacher_checkpoint_path):
        print("Loading teacher checkpoint for compatible weight initialization...")
        teacher_dit = DiT(
            input_size=image_size,
            patch_size=2,
            in_channels=image_channels,
            dim=384,
            depth=12,
            num_heads=6,
            num_classes=num_classes,
            learn_sigma=False,
            class_dropout_prob=0.1,
        ).to(device)
        checkpoint = torch.load(teacher_checkpoint_path, map_location=device)
        teacher_state = checkpoint['ema'] if 'ema' in checkpoint else checkpoint['model']
        teacher_dit.load_state_dict(teacher_state)
        student_net = create_student_from_teacher(teacher_dit).to(device)
    else:
        print("Teacher checkpoint not found; training SMDiT from scratch.")
        student_net = SMDiT(
            input_size=image_size,
            patch_size=2,
            in_channels=image_channels,
            dim=384,
            depth=12,
            num_heads=6,
            num_register_tokens=0,
            class_dropout_prob=0.1,
            num_classes=num_classes,
            learn_sigma=False,
        ).to(device)
    
    # Create student EMA model (same as teacher)
    print("Creating student EMA model...")
    student_ema = deepcopy(student_net).to(device)
    requires_grad(student_ema, False)
    student_ema.eval()
    update_ema(student_ema, student_net, decay=0)  # Full copy
    
    # The same SplitIntegralFlow objective trains every branch through one model.
    splitmeanflow = SplitIntegralFlow(
        student_net=student_net,
        device=device,
        channels=image_channels,
        image_size=image_size,
        num_classes=num_classes,
        loss_weights=loss_weights,
        min_time_gap=min_time_gap,
    )

    # EMA is an EMA of the student, not an EMA teacher.
    splitmeanflow_ema = SplitIntegralFlow(
        student_net=student_ema,
        device=device,
        channels=image_channels,
        image_size=image_size,
        num_classes=num_classes,
        loss_weights=loss_weights,
        min_time_gap=min_time_gap,
    )
    
    # Optimizer (same as teacher)
    optimizer = optim.Adam(student_net.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler()
    
    def sample_and_log_images():
        """Sample images from both regular and EMA models"""
        for num_steps in [1, 2]:
            print(f"Sampling {num_steps}-step images at step {step}...")
            
            # Sample from regular model
            student_net.eval()
            with torch.no_grad():
                samples = splitmeanflow.sample_each_class(
                    n_per_class=10,
                    num_steps=num_steps,
                    cfg_scale=None  # No CFG at inference
                )
                
                log_img = make_grid((samples + 1.0) * 0.5, nrow=10)
                img_save_path = f"/mnt/nvme/images_student/step{step}_{num_steps}step.png"
                save_image(log_img, img_save_path)
                
                experiment.log_image(
                    img_save_path,
                    name=f"{num_steps}step_generation",
                    step=step
                )
            student_net.train()
            
            # Sample from EMA model
            print(f"Sampling {num_steps}-step images from EMA model...")
            with torch.no_grad():
                samples_ema = splitmeanflow_ema.sample_each_class(
                    n_per_class=10,
                    num_steps=num_steps,
                    cfg_scale=None
                )
                
                log_img_ema = make_grid((samples_ema + 1.0) * 0.5, nrow=10)
                img_save_path_ema = f"/mnt/nvme/images_student/step{step}_{num_steps}step_ema.png"
                save_image(log_img_ema, img_save_path_ema)
                
                experiment.log_image(
                    img_save_path_ema,
                    name=f"{num_steps}step_generation_ema",
                    step=step
                )
    
    # Training loop
    losses = []
    global_losses = []
    first_losses = []
    second_losses = []

    with tqdm(range(n_steps), dynamic_ncols=True) as pbar:
        pbar.set_description("Training Split-Integral Flow")
        for step in pbar:
            data = next(train_dataloader)
            optimizer.zero_grad()

            # Images are normalized to [-1, 1] to match the linear path.
            x0 = data[0].to(device)
            y = data[1].to(device)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss, metrics = splitmeanflow(x0, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                student_net.parameters(), max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()

            update_ema(student_ema, student_net, decay=ema_decay)

            total_value = metrics["loss"].item()
            global_value = metrics["loss_global"].item()
            first_value = metrics["loss_first"].item()
            second_value = metrics["loss_second"].item()
            losses.append(total_value)
            global_losses.append(global_value)
            first_losses.append(first_value)
            second_losses.append(second_value)

            pbar.set_postfix(
                {
                    "loss": total_value,
                    "L0": global_value,
                    "L1": first_value,
                    "L2": second_value,
                    "grad": grad_norm.item(),
                }
            )
            experiment.log_metric("loss", total_value, step=step)
            experiment.log_metric("loss_global", global_value, step=step)
            experiment.log_metric("loss_first", first_value, step=step)
            experiment.log_metric("loss_second", second_value, step=step)
            experiment.log_metric("grad_norm", grad_norm.item(), step=step)

            if step % 100 == 0:
                avg_loss = sum(losses[-100:]) / min(100, len(losses))
                experiment.log_metric("avg_loss_100", avg_loss, step=step)

            if step % 2000 == 0 or step == n_steps - 1:
                averages = {
                    "loss": sum(losses) / len(losses) if losses else 0.0,
                    "loss_global": sum(global_losses) / len(global_losses) if global_losses else 0.0,
                    "loss_first": sum(first_losses) / len(first_losses) if first_losses else 0.0,
                    "loss_second": sum(second_losses) / len(second_losses) if second_losses else 0.0,
                }
                print(f"\nStep: {step+1}/{n_steps}")
                for name, value in averages.items():
                    print(f"{name}: {value:.6f}")

                losses.clear()
                global_losses.clear()
                first_losses.clear()
                second_losses.clear()

                sample_and_log_images()
            
            if step % 5000 == 0 or step == n_steps - 1:
                # Save checkpoint
                checkpoint_path = os.path.join(checkpoint_root_path, f"step_{step}.pth")
                state_dict = {
                    "model": student_net.state_dict(),
                    "ema": student_ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "config": {
                        "model_type": "split_integral_flow",
                        "image_size": image_size,
                        "image_channels": image_channels,
                        "num_classes": num_classes,
                        "patch_size": 2,
                        "model_dim": 384,
                        "model_depth": 12,
                        "model_num_heads": 6,
                        "num_register_tokens": 0,
                        "class_dropout_prob": 0.1,
                        "use_cfg_embedding": True,
                        "ema_decay": ema_decay,
                        "loss_weights": loss_weights,
                        "min_time_gap": min_time_gap,
                    }
                }
                torch.save(state_dict, checkpoint_path)
                
                experiment.log_model(
                    name=f"checkpoint_step_{step}",
                    file_or_folder=checkpoint_path
                )
    
    # Final save
    checkpoint_path = os.path.join(checkpoint_root_path, "student_final.pth")
    state_dict = {
        "model": student_net.state_dict(),
        "ema": student_ema.state_dict(),
        "config": {
            "model_type": "split_integral_flow",
            "image_size": image_size,
            "image_channels": image_channels,
            "num_classes": num_classes,
            "patch_size": 2,
            "model_dim": 384,
            "model_depth": 12,
            "model_num_heads": 6,
            "num_register_tokens": 0,
            "class_dropout_prob": 0.1,
            "use_cfg_embedding": True,
            "ema_decay": ema_decay,
            "loss_weights": loss_weights,
            "min_time_gap": min_time_gap,
        }
    }
    torch.save(state_dict, checkpoint_path)
    
    experiment.log_model(
        name="final_model",
        file_or_folder=checkpoint_path
    )
    
    experiment.end()


if __name__ == "__main__":
    main()