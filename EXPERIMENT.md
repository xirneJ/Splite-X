# 实验运行手册（Split-Integral Flow vs SplitMeanFlow 基线）

本文是「在服务器上把对照实验跑完」的操作手册：先冒烟，再 MNIST 验证，
最后 CIFAR-10 主实验 + FID 评估。代码侧已完成的改动见最后「已完成的代码改动」。

## 0. 实验要回答的问题

**假设**：把网络输出从「平均速度 u」换成「区间积分 I = (t−r)·u」后，零区间
边界 `I(z,t,t)=0` 自动成立、不需要教师蒸馏，同时 1/2/4 步生成质量不下降或更好。

**对照（除方法外完全相同：数据、网络结构、参数量、步数、batch、优化器、EMA）**：

| 组 | 配置 | 网络输出 | 需要 teacher | loss |
| --- | --- | --- | --- | --- |
| A 速度基线 | `cifar_meanflow.yaml` | 平均速度 u | 是 | 教师蒸馏 + 区间一致性 |
| B 积分（无 teacher） | `cifar_integral.yaml` | 区间积分 I | 否 | 三支积分 MSE |
| C 积分 + teacher | `cifar_integral_teacher.yaml` | 区间积分 I | 是 | 三支积分 MSE + 教师边界 |
| T 教师 | `cifar_teacher.yaml` | 瞬时速度 v | — | rectified flow（标准速度回归） |

**关键对照是 A vs C**：两者用同一个 teacher、同一份数据和预算，只有学生输出
参数化（速度 vs 区间积分）不同，用来回答「积分参数化本身是否更好」。
B vs A 则是「去掉 teacher 的完整方法对比」。MNIST 预实验显示：没有 teacher 时
积分法只能学到条件均值场（1 步分类准确率 ~0.3），因此正式对照以 A vs C 为准，
B 作为「无 teacher 代价」的补充证据。

**主指标**：FID（1 步为主，2/4/8 步为辅）× CFG scale；MNIST 上额外看
条件分类准确率（`mnist_digit_eval.py`）。次要指标：训练 loss 曲线、
1 步样本人工检查、参数量/训练耗时。

> 单卡已实测通过：CPU 冒烟、MNIST/CIFAR 配置加载、单进程训练、断点续训、
> checkpoint→采样→FID 全链路。多卡 `torchrun` 的梯度 all-reduce 为常规实现，
> 但本机无多卡环境未实测，多卡时先跑 20 步确认无报错再开正式训练。

## 1. 服务器准备

```bash
git pull                      # 拉取 main 最新代码（本次提交后）
conda env create -f environment.yml
conda activate splitmeanflow
# 若 environment.yml 里没有 comet-ml 不影响训练；TensorBoard 可选
```

注意：

- **所有数据/产物都固定在项目根目录下**，与你在哪个目录执行命令无关：
  - 数据集 → `data/`（`dataset.root`，首次运行自动下载 CIFAR-10/MNIST）
  - run 产物 → `runs/<name>/`（配置、`metrics.jsonl`、`samples/`、`checkpoints/`）
  - FID 真实数据统计 → `fid_stats/`
  - Inception/torch hub 等模型缓存 → `.cache/`（不会写到 `~/.cache`）
  - 相对路径按仓库根目录解析；以上目录都在 `.gitignore` 里，`git pull` 不会覆盖数据。
- GPU 显存不够时先降 `dataset.batch_size`（如 128→64），不要降模型深度，
  否则 A/B 对照不公平；两组必须用同一 batch。
- `train.amp_dtype` 默认 `bf16`（A100/4090/5090/3090 都支持；T4/2080 等不支持
  bf16 的卡改成 `fp16`）。

## 2. Tier 0：CPU 冒烟（10 分钟，无需下载数据）

验证代码/配置/checkpoint/评估链路：

```bash
python train.py --config configs/smoke/teacher_cpu.yaml      # 生成 runs/smoke_teacher
python train.py --config configs/smoke/integral_cpu.yaml     # 新方法
python train.py --config configs/smoke/baseline_cpu.yaml     # 基线（读取上一个 teacher）
python evaluate.py \
  --checkpoint runs/smoke_teacher/checkpoints/final.pth \
               runs/smoke_integral/checkpoints/final.pth \
               runs/smoke_baseline/checkpoints/final.pth \
  --no-fid --steps 1 2 --cfg-scales 1.0 --num-samples 8 --output runs/smoke_eval.json
```

**通过标准**：三个训练都打印 `Training finished at step N`；`runs/smoke_*/`
下有 `metrics.jsonl`、`samples/*.png`、`checkpoints/final.pth`；
evaluate 打印 `generated (8, 3, 8, 8)` 并写出 json。

## 3. Tier 1：MNIST sanity（约 2–4 GPU 小时，单卡）

目的：用便宜的数据确认「新方法真的能学出 1 步生成」，再决定是否烧 CIFAR。

```bash
python train.py --config configs/experiments/mnist_teacher.yaml
python train.py --config configs/experiments/mnist_meanflow.yaml        # A，依赖 teacher
python train.py --config configs/experiments/mnist_integral.yaml        # B，无 teacher
python train.py --config configs/experiments/mnist_integral_teacher.yaml # C，积分+teacher
# 可选：无 teacher 的速度一致性（隔离参数化 vs teacher 效应）
python train.py --config configs/experiments/mnist_meanflow.yaml \
  --set name=mnist_velocity_noteacher \
  --set paths.output_dir=runs/mnist_velocity_noteacher \
  --set method.flow_ratio=0.0
```

训练中每 2500 步会写 `runs/<name>/samples/`，先人工看 `*_ema_1step.png`
是否出现可辨认数字。

评估（MNIST 的 FID 只用于**相对比较**；条件准确率更有区分度）：

```bash
python evaluate.py \
  --checkpoint runs/mnist_meanflow/checkpoints/final.pth \
               runs/mnist_integral/checkpoints/final.pth \
               runs/mnist_integral_teacher/checkpoints/final.pth \
  --num-samples 10000 --steps 1 2 4 --cfg-scales 1.0 2.0
python mnist_digit_eval.py --checkpoints runs/mnist_meanflow/checkpoints/final.pth \
  runs/mnist_integral/checkpoints/final.pth \
  runs/mnist_integral_teacher/checkpoints/final.pth --steps 1 4 --cfg-scales 1.0 2.0
```

**决策门**：

- 若 B（无 teacher）1 步分类准确率明显低于 A：这是预期的「无 teacher 代价」，
  以 A vs C 作为参数化对照；若 C 追平/超过 A，说明积分参数化有效。
- 若 C 也明显低于 A：先排查实现，不要直接上 CIFAR。

## 4. Tier 2：CIFAR-10 主实验（约 12–20 GPU 小时，单卡 24GB 量级）

> **V3 统一协议（推荐）**：配置名不变，输出目录统一改为 `runs/unified_*`
> （统一路径教师 $\sigma_{\min}=0$、普通 MSE、边界 CFG=1、完整区间锚点
> $p_f=0.2$、AdamW）。详细符合性检查与命令见
> [V3_CONFORMANCE.md](V3_CONFORMANCE.md)。以下 `runs/cifar_*` 为旧路径历史结果。

顺序很重要（基线依赖 teacher checkpoint）：

```bash
# 1) 教师：200k 步（原仓库是 400k；teacher 只需足够好，可后续 --resume 续训）
python train.py --config configs/experiments/cifar_teacher.yaml

# 2) 速度基线 A：100k 步
python train.py --config configs/experiments/cifar_meanflow.yaml

# 3) 积分（无 teacher）B：100k 步
python train.py --config configs/experiments/cifar_integral.yaml

# 4) 积分 + teacher C：100k 步（关键对照，与 A 同 teacher）
python train.py --config configs/experiments/cifar_integral_teacher.yaml
```

预估（单卡 24GB，实际以日志里的 `seconds` 字段为准）：
teacher ≈ 2–4 h；A/B 每步 3 次前向/反向 ≈ 6–10 h；C 多一次 teacher 前向 ≈ 8–13 h。
如果时间紧，把四组的 `train.n_steps` 同步降到 50000（`--set train.n_steps=50000`），
保持 A/B/C 一致即可（可先只跑 A 和 C）。

评估（每条命令会写 `<checkpoint 同目录>/eval_fid.json`）：

```bash
python evaluate.py \
  --checkpoint runs/cifar_teacher/checkpoints/final.pth \
               runs/cifar_meanflow/checkpoints/final.pth \
               runs/cifar_integral/checkpoints/final.pth \
               runs/cifar_integral_teacher/checkpoints/final.pth \
  --num-samples 10000 --steps 1 2 4 8 --cfg-scales 1.0 2.0 3.0
```

正式数字建议 `--num-samples 50000`（更慢，但与论文可比）。

**决策门**：看 `eval_fid.json` 里 C（`cifar_integral_teacher`）的 `1step_cfg*`
是否不差于 A（`cifar_meanflow`）；同时对比 B（无 teacher）作为「teacher 必要性」
的证据。若 C 明显更差，先保留全部产物发回，再决定调参 / 换消融。

C 组在 A/B 之上多一次 teacher 前向（no_grad），单步耗时约为 B 的 1.3 倍。

## 5. 可选消融（预算允许时）

全部用 `--set` 覆盖，不改配置文件：

```bash
# 只保留全局区间损失（L1=L2=0）
python train.py --config configs/experiments/cifar_integral.yaml \
  --set name=cifar_integral_l0 --set paths.output_dir=runs/cifar_integral_l0 \
  --set method.loss_weights.first=0.0 --set method.loss_weights.second=0.0

# 缩短最小时间间隔
python train.py --config configs/experiments/cifar_integral.yaml \
  --set name=cifar_integral_gap1e3 --set paths.output_dir=runs/cifar_integral_gap1e3 \
  --set method.min_time_gap=1.0e-3

# 用 teacher warm start（只拷语义安全的张量）做对照
python train.py --config configs/experiments/cifar_integral.yaml \
  --set name=cifar_integral_ws --set paths.output_dir=runs/cifar_integral_ws \
  --set method.init_from_teacher=true \
  --set method.teacher_checkpoint=runs/cifar_teacher/checkpoints/final.pth
```

注意：`--set name=... paths.output_dir=...` 时也要同步改
`paths.checkpoint_dir`（或依赖默认的 `runs/<name>/checkpoints`——默认会跟随
`output_dir`，不需要手动设置）。

## 6. 断点续训与多卡

```bash
# 续训（自动取 checkpoints/ 里最新的 step_*.pth）
python train.py --config configs/experiments/cifar_integral.yaml --resume latest

# 指定 checkpoint
python train.py --config ... --resume runs/cifar_integral/checkpoints/step_0050000.pth

# 多卡（每卡 batch=config 里的值；总 batch = 世界大小 × 该值）
torchrun --nproc_per_node=2 train.py --config configs/experiments/cifar_integral.yaml
```

多卡注意：只有 rank 0 写 checkpoint/日志；`metrics.jsonl` 里是 rank 0 的
本地 loss（数值上等价于全局平均的近似）。多卡时 A/B 两组要同卡数、同
per-GPU batch。

## 7. 结果怎么回传给我

每个实验至少回传：

1. `runs/<name>/resolved_config.yaml`
2. `runs/<name>/metrics.jsonl`（或最后 200 行）
3. `runs/<name>/eval_fid.json`
4. `runs/<name>/samples/` 里最后一批 `*_1step.png`、`*_4step.png`
5. 训练耗时（`metrics.jsonl` 的 `seconds` 字段之和）/ GPU 型号
6. 若训练崩溃：完整 traceback + 出错前的配置

拿到这些我就可以判断「继续加预算 / 调参 / 换消融 / 收数据写结论」。

## 8. 已知限制

- 本仓库在主分支上的验证是 **CPU 单进程 + 单卡逻辑**；`torchrun` 多卡路径
  未在多卡机器上实测（代码走「backward 后 all-reduce 梯度」的常规做法）。
- 本地（Windows + 无 CUDA）只验证到 CPU 张量；bf16/fp16 autocast 分支在
  服务器 GPU 上才会真正启用，首次运行时看 20 步 loss 是否正常即可。
- `evaluate.py` 的 FID 用 pytorch-fid 的 InceptionV3 权重（首次运行会下载）；
  MNIST 的 FID 是 28→299 放大后的相对数值，不要和 CIFAR 的绝对值混用。
- 旧的 `train_student*.py` / `train_teacher*.py` / `fid_evaluation.py` 已删除，
  统一改用 `train.py` / `evaluate.py`（旧脚本依赖 comet 且路径写死，无法直接运行）。
- 共享 GPU 显存紧张时，CIFAR 学生配置默认开启 `model.grad_checkpoint: true`
  （A/C 同步开启，对照公平；用约 30% 计算换大幅激活显存下降）。若机器空闲可关掉提速。
- **从零初始化的学生必须用小 weight decay（1e-4）**：adaLN 是零初始化，训练初期
  类别/时间嵌入的梯度极弱，0.01 的 L2 衰减会把 class embedding 压到 0，模型退化成
  无条件模型（CFG 完全失效、FID 不随步数变化）。上游能用 0.01 是因为它的学生从
  teacher 全量初始化。训练日志里的 `label_sensitivity`（相对标签敏感度）就是
  用来监控这件事的：正常应从 ~0 快速升到 >0.1；若长期 ≈0，条件路径已死。
- MNIST 预实验结果：无 teacher 的速度一致性训练会**死锁在零输出不动点**
  （loss≡0、生成全灰图）；积分参数化因为 L0/L1 是直接数据目标不会死锁，
  但无 teacher 时质量不足；加 teacher 边界蒸馏后 1 步持平、2/4 步更好。

## 已完成的代码改动（本次提交）

- 新增 `trainer.py`：bf16/fp16 AMP、EMA、梯度裁剪、JSONL 指标、采样图、
  断点续训、可选 TensorBoard/Comet、可选多卡梯度 all-reduce。
- 新增 `train.py`：单一入口，`role=teacher|student`，`--config/--set/--resume`，
  CIFAR-10 / MNIST / synthetic 三种数据源。
- 新增 `baseline_splitmeanflow.py`：SplitMeanFlow 基线（速度输出 + 教师蒸馏 +
  区间一致性），与新方法共用同一 SMDiT 和数据管线。
- 新增 `teacher.py`：教师速度目标（immiscible 噪声 + 负样本对比 + CFG dropout）
  和教师 checkpoint 读写。
- 新增 `evaluate.py`：多步 × 多 CFG 的 FID 扫描，结果写 JSON。
- `inference.py` 支持两种方法的 checkpoint（按 `model_type` 分派）。
- `dit.py` 的 SMDiT 增加 `output_mode="integral"|"velocity"`；教师 CFG 修掉
  标量时间与打印问题。
- 新增 `configs/experiments/`（6 个正式配置）和 `configs/smoke/`（3 个 CPU 冒烟配置）。
- 单测从 19 个扩到 37 个，全部通过。
