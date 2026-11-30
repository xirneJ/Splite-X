# Split-Integral Flow

This repository is based on the unofficial SplitMeanFlow implementation and has
been converted to **Split-Integral Flow** for the project's time convention:

```text
z_tau = (1 - tau) x0 + tau * epsilon
```

Here `tau=1` is noise and `tau=0` is data. Generation therefore runs from
large time to small time and updates states by subtraction.

> Important: the imported SplitMeanFlow teacher code uses the opposite
> convention (`alpha=t` for data, `t=0` for noise). The teacher checkpoint, when
> available, is used only for an explicit semantic allowlist: image patch
> embedding, fixed positional embedding, and class embedding. Time-conditioned
> blocks and the velocity output layer are skipped because their semantics differ
> from the interval-integral student. The teacher is never used in the training
> objective. If the path does not exist, the SMDiT student is trained from scratch.

## Objective

The shared SMDiT predicts an interval integral directly:

```text
I_theta(z_t, r, t) ~= integral_r^t v(z_tau, tau) d tau
I_theta(z_t, r, t) = (t - r) g_theta(z_t, r, t)
```

For one linear path `(x0, epsilon)` and sampled `r < s < t`:

```text
z_t = (1 - t)x0 + t epsilon
z_s = (1 - s)x0 + s epsilon
z_r = (1 - r)x0 + r epsilon

I0 = model(z_t, r, t)
I1 = model(z_t, s, t)
z_s_hat = (z_t - I1).detach()
I2 = model(z_s_hat, r, s)

L0 = MSE(I0, z_t - z_r)
L1 = MSE(I1, z_t - z_s)
L2 = MSE(I2, (I0 - I1).detach())
loss = lambda0 * L0 + lambda1 * L1 + lambda2 * L2
```

All three branches call the same network instance. `I0` and `I1` are detached
only inside the second-branch target, and the predicted intermediate state is
detached before the second model call.

## Sampling

One step:

```text
z_1 ~ N(0, I)
I = model(z_1, 0, 1)
x_gen = z_1 - I
```

Multiple steps use a descending schedule `1=t0 > t1 > ... > tN=0`:

```text
I_i = model(z_ti, t_{i+1}, t_i)
z_{t_{i+1}} = z_ti - I_i
```

The sampler never multiplies the network output by `dt`, because the output is
already the interval integral. CFG is supported through SMDiT and is applied to
the integral prediction. SMDiT reserves an unconditional class token and uses a
0.1 label-dropout rate during training so the CFG null branch is learned. The
three training branches share one class-dropout mask per path, so `I0`, `I1`,
and `I2` always use the same conditional/unconditional label assignment.

## Configuration

Loss weights and the minimum numerical time gap are configured in
`configs/split_integral_flow.yaml`:

```yaml
loss_weights:
  global: 1.0
  first: 1.0
  second: 1.0
min_time_gap: 1.0e-4
```

Pass another file with `--config`.

## Training

Set up the environment:

```bash
conda env create -f environment.yml
conda activate splitmeanflow
```

MNIST:

```bash
python train_student_mnist.py --config configs/split_integral_flow.yaml
```

CIFAR-10:

```bash
python train_student.py --config configs/split_integral_flow.yaml
```

The scripts remain single-process AMP training loops, matching the original
repository. The per-sample MSE is averaged over batch and image dimensions. If
these scripts are later wrapped in DDP, keep the standard per-rank mean or scale
the loss consistently with the gradient-accumulation strategy.

Each run logs:

```text
loss
loss_global
loss_first
loss_second
grad_norm
```

Checkpoints include `model_type: split_integral_flow` and the SMDiT architecture
needed by inference. The inference loader requires this explicit marker and
rejects old mean-velocity checkpoints instead of silently mixing interfaces.

## Generation

One-step generation:

```bash
python inference.py \
  --checkpoint /path/to/student_mnist_final.pth \
  --device cuda \
  --cfg_scale 1.0 \
  --num_steps 1 \
  --num_samples 64 \
  --action sample
```

Four-step generation:

```bash
python inference.py \
  --checkpoint /path/to/student_mnist_final.pth \
  --device cuda \
  --cfg_scale 1.0 \
  --num_steps 4 \
  --num_samples 64 \
  --action sample
```

Trajectory generation:

```bash
python inference.py \
  --checkpoint /path/to/student_mnist_final.pth \
  --device cuda \
  --num_steps 4 \
  --action trajectory
```

The original implementation is a pixel-space DiT and does not contain a VAE.
No VAE stage was added or removed.

## Tests

The lightweight tests use a tiny SMDiT and do not train a full model:

```bash
python -m unittest tests.test_split_integral_flow -v
```

They verify the shared network, same-path state construction, both detach sites,
the composed second-branch target, interval scaling, zero-length output,
one-step sampling, descending multi-step sampling, and a tiny backward pass.

## Main Files

- `splitmeanflow.py`: Split-Integral Flow loss and sampler.
- `integral_utils.py`: interval scaling and ordered-time sampling.
- `dit.py`: SMDiT external integral output; teacher DiT is unchanged.
- `configs/split_integral_flow.yaml`: three loss weights and time-gap config.
- `train_student.py`: CIFAR-10 training and per-loss logging.
- `train_student_mnist.py`: MNIST training and diagnostics.
- `inference.py`: one-step/multi-step generation, CFG, grids, and trajectories.
- `fid_evaluation.py`: updated for the integral sampler.

## License

The original repository is MIT licensed. See `LICENSE`. The original
SplitMeanFlow paper and implementation are acknowledged below.
