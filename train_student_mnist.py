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


def save_grayscale_grid(samples, filename, nrow=10):
    """Convert grayscale to RGB for better visualization"""
    samples_rgb = samples.repeat(1, 3, 1, 1)
    grid = make_grid(samples_rgb, nrow=nrow, normalize=True, value_range=(-1, 1))
    save_image(grid, filename)
@torch.no_grad()
def run_diagnostics(splitflow, step, experiment):
    """Check the three integral losses and the zero-length invariant."""
    device = splitflow.device
    batch_size = 16
    x0 = torch.rand(
        batch_size,
        splitflow.channels,
        splitflow.image_size,
        splitflow.image_size,
        device=device,
    ) * 2.0 - 1.0
    y = torch.randint(0, splitflow.num_classes, (batch_size,), device=device)
    result = splitflow.compute_losses(x0, c=y, return_parts=True)
    parts = result["parts"]
    zero_integral = splitflow.student(parts["z_t"], parts["t"], parts["t"], y)

    metrics = {
        "diagnostic_loss_global": result["loss_global"].item(),
        "diagnostic_loss_first": result["loss_first"].item(),
        "diagnostic_loss_second": result["loss_second"].item(),
        "diagnostic_integral_magnitude": parts["I0"].abs().mean().item(),
        "diagnostic_zero_interval_abs": zero_integral.abs().max().item(),
    }
    for name, value in metrics.items():
        experiment.log_metric(name, value, step=step)

    print(f"\n=== Diagnostics at step {step} ===")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    print("=" * 30)

def parse_args():
    parser = argparse.ArgumentParser(description="Train Split-Integral Flow on MNIST")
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
    n_steps = 500000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 256
    ema_decay = 0.9999

    image_size = 28
    image_channels = 1
    num_classes = 10
    lr = 1e-4
    
   
    teacher_checkpoint_path = "./mnist_teacher_step_99999_2.pth"
    checkpoint_root_path = '/mnt/nvme/checkpoint/splitmeanflow_mnist/'
    os.makedirs(checkpoint_root_path, exist_ok=True)
    os.makedirs('/mnt/nvme/images_student_mnist', exist_ok=True)

    resume_from_checkpoint = False
    resume_checkpoint_path = "step_145000.pth"
    
    experiment = Experiment(
        project_name="splitmeanflow-student-mnist",
    )
    
    # Log hyperparameters
    experiment.log_parameters({
        "dataset": "MNIST",
        "n_steps": n_steps,
        "batch_size": batch_size,
        "learning_rate": lr,
        "model": "Split-Integral-Flow-DiT-MNIST",
        "teacher_checkpoint_for_init_only": teacher_checkpoint_path,
        "loss_weights": loss_weights,
        "min_time_gap": min_time_gap,
        "ema_decay": ema_decay,
        "image_size": image_size,
        "image_channels": image_channels,
        "num_classes": num_classes,
        "optimizer": "Adam",
        "mixed_precision": "bfloat16",
        "weight_decay": 0.0001,
    })
    
    # Dataset - MNIST with normalization to [-1, 1]
    transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),  # [0, 1]
        T.Normalize((0.5,), (0.5,)),  # Convert to [-1, 1] for single channel
    ])
    
    dataset = torchvision.datasets.MNIST(
        root="/mnt/nvme/",
        train=True,
        download=True,
        transform=transform,
    )
    
    def cycle(iterable):
        while True:
            for i in iterable:
                yield i
    
    train_dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        drop_last=True, 
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )
    train_dataloader = cycle(train_dataloader)
    
    # Teacher initialization is optional and never participates in the loss.
    if os.path.exists(teacher_checkpoint_path):
        print("Loading teacher checkpoint for compatible weight initialization...")
        teacher_dit = DiT(
            input_size=image_size,
            patch_size=4,
            in_channels=image_channels,
            dim=256,
            depth=8,
            num_heads=4,
            num_classes=num_classes,
            learn_sigma=False,
            class_dropout_prob=0.1,
        ).to(device)
        checkpoint = torch.load(teacher_checkpoint_path, map_location=device)
        teacher_dit.load_state_dict(checkpoint['model'])
        student_net = create_student_from_teacher(teacher_dit).to(device)
    else:
        print("Teacher checkpoint not found; training SMDiT from scratch.")
        student_net = SMDiT(
            input_size=image_size,
            patch_size=4,
            in_channels=image_channels,
            dim=256,
            depth=8,
            num_heads=4,
            num_register_tokens=0,
            class_dropout_prob=0.1,
            num_classes=num_classes,
            learn_sigma=False,
        ).to(device)
    
    # Create student EMA model
    print("Creating student EMA model...")
    student_ema = deepcopy(student_net).to(device)
    requires_grad(student_ema, False)
    student_ema.eval()
    update_ema(student_ema, student_net, decay=0)  # Full copy
    
    # All three branches share student_net. EMA is student-only, not a teacher.
    splitmeanflow = SplitIntegralFlow(
        student_net=student_net,
        device=device,
        channels=image_channels,
        image_size=image_size,
        num_classes=num_classes,
        loss_weights=loss_weights,
        min_time_gap=min_time_gap,
    )

    splitmeanflow_ema = SplitIntegralFlow(
        student_net=student_ema,
        device=device,
        channels=image_channels,
        image_size=image_size,
        num_classes=num_classes,
        loss_weights=loss_weights,
        min_time_gap=min_time_gap,
    )
    
    # Optimizer with lower weight decay for MNIST
    optimizer = optim.Adam(student_net.parameters(), lr=lr, weight_decay=0.0001)
    scaler = torch.cuda.amp.GradScaler()

    # Resume from checkpoint if requested
    start_step = 0
    if resume_from_checkpoint:
        # Find the latest checkpoint if no specific path provided
        if resume_checkpoint_path is None:
            checkpoint_files = [f for f in os.listdir(checkpoint_root_path) if f.startswith('step_') and f.endswith('.pth')]
            if checkpoint_files:
                # Sort by step number
                checkpoint_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
                resume_checkpoint_path = os.path.join(checkpoint_root_path, checkpoint_files[-1])
                print(f"Found latest checkpoint: {resume_checkpoint_path}")
        
        # Load checkpoint if it exists
        if resume_checkpoint_path and os.path.exists(resume_checkpoint_path):
            print(f"Resuming from checkpoint: {resume_checkpoint_path}")
            try:
                resume_checkpoint = torch.load(resume_checkpoint_path, map_location=device)
                
                # Validate checkpoint
                required_keys = ['model', 'ema', 'optimizer', 'step']
                missing_keys = [k for k in required_keys if k not in resume_checkpoint]
                if missing_keys:
                    print(f"Warning: Checkpoint missing keys: {missing_keys}")
                    print("Starting from scratch instead")
                else:
                    # Load model states
                    student_net.load_state_dict(resume_checkpoint['model'])
                    student_ema.load_state_dict(resume_checkpoint['ema'])
                    optimizer.load_state_dict(resume_checkpoint['optimizer'])
                    
                    # Get the starting step
                    start_step = resume_checkpoint['step'] + 1
                    
                    # Move optimizer state to device
                    for state in optimizer.state.values():
                        for k, v in state.items():
                            if torch.is_tensor(v):
                                state[k] = v.to(device)
                    
                    print(f"Successfully resumed from step {start_step}")
                    
                    # Log checkpoint info
                    if 'config' in resume_checkpoint:
                        print("Checkpoint config:")
                        for k, v in resume_checkpoint['config'].items():
                            print(f"  - {k}: {v}")
                    
                    # Log to experiment
                    experiment.log_metric("resumed_from_step", start_step, step=start_step)
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting from scratch")
                start_step = 0
        else:
            print("No checkpoint found to resume from, starting from scratch")

    
    def sample_and_log_images():
        """Sample images from both regular and EMA models"""
        for num_steps in [1, 2, 4]:  # Test different step counts
            print(f"Sampling {num_steps}-step images at step {step}...")
            
            # Sample from regular model
            student_net.eval()
            with torch.no_grad():
                samples = splitmeanflow.sample_each_class(
                    n_per_class=10,
                    num_steps=num_steps,
                    cfg_scale=None  # No CFG at inference for student
                )
                
                # Save with grayscale handling
                img_save_path = f"/mnt/nvme/images_student_mnist/step{step}_{num_steps}step.png"
                save_grayscale_grid(samples, img_save_path)
                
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
                
                img_save_path_ema = f"/mnt/nvme/images_student_mnist/step{step}_{num_steps}step_ema.png"
                save_grayscale_grid(samples_ema, img_save_path_ema)
                
                experiment.log_image(
                    img_save_path_ema,
                    name=f"{num_steps}step_generation_ema",
                    step=step
                )
        
        # Also generate specific digits with 1-step
        print("Generating specific digits with 1-step...")
        with torch.no_grad():
            # Generate 50 samples of digit '8'
            digit_8_labels = torch.full((50,), 8, device=device)
            digit_8_samples = splitmeanflow_ema.sample(
                class_labels=digit_8_labels,
                num_steps=1,
                cfg_scale=None
            )
            
            img_save_path_digit = f"/mnt/nvme/images_student_mnist/step{step}_digit8_1step.png"
            save_grayscale_grid(digit_8_samples, img_save_path_digit, nrow=10)
            
            experiment.log_image(
                img_save_path_digit,
                name="digit_8_1step",
                step=step
            )
    
    # Training loop
    losses = []
    global_losses = []
    first_losses = []
    second_losses = []
    gradient_clip = 1.0

    with tqdm(range(start_step, n_steps), initial=start_step, total=n_steps, dynamic_ncols=True) as pbar:

        pbar.set_description("Training Split-Integral Flow MNIST")
        for step in pbar:
            data = next(train_dataloader)
            optimizer.zero_grad()

            # MNIST dataloader already yields [-1, 1].
            x0 = data[0].to(device)
            y = data[1].to(device)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss, metrics = splitmeanflow(x0, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                student_net.parameters(), max_norm=gradient_clip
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

            if step % 5000 == 0:
                run_diagnostics(splitmeanflow, step, experiment)

            if step % 100 == 0:
                avg_loss = sum(losses[-100:]) / min(100, len(losses))
                experiment.log_metric("avg_loss_100", avg_loss, step=step)

            if step % 1000 == 0 or step == n_steps - 1:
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
            
            if step % 2500 == 0 or step == n_steps - 1:  # More frequent checkpoints
                # Save checkpoint
                checkpoint_path = os.path.join(checkpoint_root_path, f"step_{step}.pth")
                state_dict = {
                    "model": student_net.state_dict(),
                    "ema": student_ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "config": {
                        "dataset": "MNIST",
                        "model_type": "split_integral_flow",
                        "image_size": image_size,
                        "image_channels": image_channels,
                        "num_classes": num_classes,
                        "patch_size": 4,
                        "model_dim": 256,
                        "model_depth": 8,
                        "model_num_heads": 4,
                        "num_register_tokens": 0,
                        "class_dropout_prob": 0.1,
                        "use_cfg_embedding": True,
                        "ema_decay": ema_decay,
                        "loss_weights": loss_weights,
                        "min_time_gap": min_time_gap,
                        "gradient_clip": gradient_clip,
                    }
                }
                torch.save(state_dict, checkpoint_path)
                
                experiment.log_model(
                    name=f"checkpoint_step_{step}",
                    file_or_folder=checkpoint_path
                )
    
    # Final save
    checkpoint_path = os.path.join(checkpoint_root_path, "student_mnist_final.pth")
    state_dict = {
        "model": student_net.state_dict(),
        "ema": student_ema.state_dict(),
        "config": {
            "dataset": "MNIST",
            "model_type": "split_integral_flow",
            "image_size": image_size,
            "image_channels": image_channels,
            "num_classes": num_classes,
            "patch_size": 4,
            "model_dim": 256,
            "model_depth": 8,
            "model_num_heads": 4,
            "num_register_tokens": 0,
            "class_dropout_prob": 0.1,
            "use_cfg_embedding": True,
            "ema_decay": ema_decay,
            "loss_weights": loss_weights,
            "min_time_gap": min_time_gap,
            "gradient_clip": gradient_clip,
        }
    }
    torch.save(state_dict, checkpoint_path)
    
    experiment.log_model(
        name="final_model",
        file_or_folder=checkpoint_path
    )
    
    experiment.end()
    print("Training completed!")
    
    # Print summary
    total_params = sum(p.numel() for p in student_net.parameters())
    print("\nModel Summary:")
    print(f"Student parameters: {total_params:,}")


if __name__ == "__main__":
    main()