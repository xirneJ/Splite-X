# Split-Integral Flow

This repository is based on the unofficial SplitMeanFlow implementation and has
been converted to **Split-Integral Flow** for the project's time convention:

```text
z_tau = (1 - tau) x0 + tau * epsilon
```

Here `tau=1` is noise and `tau=0` is data. Generation therefore runs from
large time to small time and updates states by subtraction.

The repository now contains **both** the new method and the original
SplitMeanFlow baseline so they can be trained and evaluated under identical
conditions:

| method | network output | zero-interval boundary | teacher in loss |
| --- | --- | --- | --- |
| `split_integral` (new) | interval integral `I = (t - r) g` | exact: `I(z_t, t, t) = 0` | no |
| `split_meanflow` (baseline) | mean velocity `u = g` | distilled from a velocity teacher | yes |

> Important: the imported SplitMeanFlow/teacher code uses the opposite time
> convention (`alpha=t` for data, `t=0` for noise). The SplitMeanFlow baseline
> keeps that convention end-to-end (teacher, baseline student, sampler). The
> integral method uses the convention above. A teacher checkpoint is used only
> by the baseline for its boundary loss; the Split-Integral Flow objective never
> uses the teacher, and if `method.init_from_teacher` is set the teacher only
> warm-starts the semantically safe tensors (patch embedding, positional
> embedding, class table).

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
detached before the second model call. Loss weights and the minimum numerical
time gap live in the experiment config (`method.loss_weights`,
`method.min_time_gap`); `configs/split_integral_flow.yaml` keeps the standalone
objective interface used by the unit tests.

## SplitMeanFlow baseline

`baseline_splitmeanflow.py` reimplements the upstream objective with the same
network class and data pipeline:

```text
boundary:    u(z_t, t, t) ~= v_teacher(z_t, t)              (teacher distillation)
consistency: u(z_t, r, t) ~= sg[(1 - lambda) u(z_s, r, s) + lambda u(z_t, s, t)]
             z_s = z_t - (t - s) u(z_t, s, t)
```

`flow_ratio` selects the branch per training step. The baseline needs a trained
velocity teacher (`role=teacher`), while the integral method does not.

The integral student can optionally use the *same* teacher boundary
distillation (`method.use_teacher_boundary: true` with `method.teacher_checkpoint`,
see `configs/experiments/*_integral_teacher.yaml`). At the zero interval the
internal mean velocity is the instantaneous velocity, so the teacher velocity
(negated and time-flipped into this repository's convention) supervises
`g(z_t, t, t)`; the integral losses then propagate that signal to other
intervals. This is the controlled comparison that isolates the output
parameterization from the teacher.

## Sampling

One step (integral method):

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
already the interval integral. CFG is applied to the integral prediction.
SMDiT reserves an unconditional class token and uses a 0.1 label-dropout rate
during training so the CFG null branch is learned. The three training branches
share one class-dropout mask per path.

The baseline sampler uses the opposite direction (`t: 0 -> 1`) and integrates
the predicted mean velocity with a `(t - r)` factor.

## Experiment configurations

Full experiment configs live in `configs/experiments/`:

```text
cifar_teacher.yaml    cifar_meanflow.yaml    cifar_integral.yaml
mnist_teacher.yaml    mnist_meanflow.yaml    mnist_integral.yaml
```

`configs/smoke/*.yaml` are CPU-only end-to-end smoke tests on synthetic data
(no dataset download). Every config exposes `role`, `dataset`, `model`,
`method`, `train` and `paths`; see `EXPERIMENT.md` for the full runbook.

## Data and paths

All inputs and outputs are anchored to the **project root**, regardless of the
working directory a command is launched from:

```text
data/                    # downloaded datasets (dataset.root)
runs/<name>/             # config, metrics.jsonl, samples/, checkpoints/
fid_stats/              # cached real-dataset Inception statistics
.cache/                 # torch hub / Hugging Face / XDG caches (Inception weights)
```

Relative paths in configs and CLI options are resolved against the repository
root; absolute paths are used as-is. All of these directories are git-ignored,
so a `git pull` never touches the data.

## Environment

```bash
conda env create -f environment.yml
conda activate splitmeanflow
```

Optional experiment tracking is disabled by default. Set
`train.tensorboard: true` for TensorBoard, or `train.comet_project` to a project
name to enable Comet ML (the package is optional and not required to train).

## Training

Single GPU:

```bash
# 1. velocity teacher (needed only by the SplitMeanFlow baseline)
python train.py --config configs/experiments/mnist_teacher.yaml

# 2. SplitMeanFlow baseline
python train.py --config configs/experiments/mnist_meanflow.yaml

# 3. Split-Integral Flow
python train.py --config configs/experiments/mnist_integral.yaml
```

Multiple GPUs (the per-GPU batch size comes from the config; gradients are
all-reduced and only rank 0 writes checkpoints):

```bash
torchrun --nproc_per_node=2 train.py --config configs/experiments/cifar_integral.yaml
```

Resume and override examples:

```bash
python train.py --config configs/experiments/cifar_integral.yaml --resume latest
python train.py --config configs/experiments/cifar_integral.yaml \
  --set train.n_steps=50000 --set method.loss_weights.first=0.0
```

Each run writes to `runs/<name>/`:

```text
resolved_config.yaml        # fully merged config of the run
metrics.jsonl               # one JSON record per log step
samples/stepXXXXXXX_model_1step.png
samples/stepXXXXXXX_ema_4step.png
checkpoints/step_XXXXXXX.pth
checkpoints/final.pth
```

The scripts remain single-process AMP training loops (bf16 by default, no
`GradScaler` needed for bf16). If these scripts are wrapped in DDP, keep the
standard per-rank mean or scale the loss consistently with the
gradient-accumulation strategy.

## Evaluation

```bash
python evaluate.py \
  --checkpoint runs/mnist_integral/checkpoints/final.pth \
  --num-samples 10000 --steps 1 2 4 8 --cfg-scales 1.0 2.0
```

Results are written next to the checkpoint (`eval_fid.json`). The real-dataset
Inception statistics are cached under `--stats-dir`; generated features are not
cached. For a quick generation-only check use `--no-fid`.

## Generation

```bash
python inference.py \
  --checkpoint runs/mnist_integral/checkpoints/final.pth \
  --device cuda --cfg_scale 1.0 --num_steps 1 --num_samples 64 --action sample
```

The checkpoint's `model_type` marker selects the integral or the baseline
sampler; old checkpoints without the marker are rejected instead of silently
using the wrong interface. The original implementation is a pixel-space DiT and
does not contain a VAE.

`model.grad_checkpoint: true` (enabled in the CIFAR student configs) recomputes
block activations in the backward pass: it keeps the same math/gradients but
trades roughly 30% compute for a large activation-memory saving, which matters
on shared GPUs.

## Tests

The lightweight tests use tiny SMDiTs, fake teachers and synthetic data; no
dataset download and no GPU are required:

```bash
python -m unittest tests.test_split_integral_flow -v
```

They verify the shared network, same-path state construction, both detach sites,
the composed second-branch target, interval scaling, zero-length output,
one-step and multi-step sampling for both samplers, teacher-initialization
allowlists, the CFG class-dropout mask, config loading/overrides, and a two-step
CPU training loop that writes metrics, samples and a loadable checkpoint.

## Reproducing the experiment

See [EXPERIMENT.md](EXPERIMENT.md) for the staged plan: CPU smoke test, MNIST
sanity run, CIFAR-10 main comparison (teacher -> baseline vs integral), FID
sweep, optional ablations, and what to report back.

A detailed Chinese experiment report (time conventions, model structure, every
training objective and detach site, parameter update rules, data pipeline,
results, failure-mode diagnosis and fixes) is available in
[REPORT.md](REPORT.md). The implementation status of the V3 unified design
(unified path, `sigma_min=0` teacher, full-interval anchors, AdamW, conditioning
probes, cond-accuracy evaluation) is tracked in
[V3_CONFORMANCE.md](V3_CONFORMANCE.md).

## Main Files

- `train.py`: unified entry point (`role=teacher|student`, `--config`).
- `trainer.py`: AMP/EMA training engine, JSONL metrics, sampling grids,
  checkpointing/resume, optional distributed gradient all-reduce.
- `splitmeanflow.py`: Split-Integral Flow loss and sampler.
- `baseline_splitmeanflow.py`: SplitMeanFlow baseline loss and sampler.
- `teacher.py`: velocity teacher objective and teacher checkpoint loading.
- `integral_utils.py`: interval scaling (FP32) and ordered-time sampling.
- `classifier_eval.py`: conditional-accuracy evaluation of generated samples.
- `dit.py`: DiT teacher and SMDiT student (integral or velocity output).
- `config_utils.py`: objective config and full experiment config loading.
- `data_utils.py`: dataset/dataloader builders (CIFAR-10, MNIST, synthetic).
- `evaluate.py`: multi-step / multi-CFG FID evaluation.
- `inference.py`: one-step/multi-step generation for both methods.
- `configs/experiments/`: experiment configs; `configs/smoke/`: CPU smoke tests.

## License

The original repository is MIT licensed. See `LICENSE`. The original
SplitMeanFlow paper and implementation are acknowledged below.
