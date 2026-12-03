# V3 统一协议符合性检查

> 参考文档：用户提供的《Split-Integral Flow：最终实验设计报告 V3.0》
> 代码版本：`main` 分支（本次提交）
> 结论：**报告数学推导全部正确**；主方案 Phase 0–4 所需的数学与代码要素已全部实现，
> 旧实验结果已标记为历史。下表逐条给出「报告要求 → 代码/配置 → 验证」，
> 并在 §4 列出与报告的少量偏差（均已按最合理方式落地，可再调整）。

---

## 1. 数学核对结论

报告中的核心推导与代码/实现一致，逐项核对如下：

| 报告公式 | 结论 |
| --- | --- |
| $x_t=(1-t)\epsilon+tx_0$ ⇒ $v^*=x_0-\epsilon$ | 正确；$\sigma_{\min}=0$ 时 `teacher.py` 的 `sigma=1-(1-\sigma_{min})t` 退化为 $1-t$，目标为 $x_0-\epsilon$ |
| $z_\tau=(1-\tau)x_0+\tau\epsilon$ 且 $t=1-\tau$ ⇒ $z_\tau=x_{1-\tau}$ | 正确；因此边界目标不再有 $O(\sigma_{\min})$ 近似误差 |
| $g^*=\epsilon-x_0=-v^*$ | 正确；代码中边界 target 为 `-teacher_velocity`，教师时间取 $1-\tau$ |
| $I^*(z_t,r,t)=(t-r)(\epsilon-x_0)=z_t-z_r$ | 正确；L0/L1 的直接数据目标按此实现 |
| 积分可加性 $I(r,t)=I(s,t)+I(r,s)$ | 正确；L2 的 detach 目标 $(I_0-I_1)$ 与输入 $\hat z_s$ 均 stop-grad |
| CFG 在积分上执行等价于在平均速度上执行 | 正确；$I_{cfg}=(t-r)[g_u+s(g_c-g_u)]$ |
| 生成 $z_r=z_t-I_\theta$，不二次乘 $\Delta t$ | 正确；采样器直接相减，时间网格 `linspace(1,0,N+1)` |
| $\sigma_{\min}\neq0$ 时的差异 $\sigma_{\min}\epsilon$ | 正确；因此主实验重新训练 $\sigma_{\min}=0$ 的教师，旧教师不复用 |

**报告中没有发现数学错误。** 唯一需要注意的是：报告 §4.2 的完整区间锚点只对积分学生定义，
对 MeanFlow 基线的对应采样未明确（见 §4 偏差 1）。

---

## 2. 报告要求 → 实现映射

| 报告条目 | 实现位置 | 状态 |
| --- | --- | --- |
| 统一路径、$\sigma_{\min}=0$ | 配置 `teacher.sigma_min: 0.0`；`teacher.py` | ✅ 新配置 |
| 教师主损失为普通速度 MSE（去掉负样本项/immiscible） | `teacher.lambda_weight: 0.0`、`use_immiscible: false`；`teacher.py` | ✅ 新配置 |
| 教师边界目标 $g_b^*=-v_\phi(z_\tau,1-\tau,y_{eff})$ | `SplitIntegralFlow._teacher_boundary_loss` | ✅ |
| 边界只用内部平均速度 $g_\theta$，不用积分输出 | `SplitIntegralFlow.predict_velocity()` + `_forward_mean_velocity` | ✅ |
| 三支积分损失 $L_0,L_1,L_2$ 与两个 stop-gradient | `SplitIntegralFlow.compute_losses` | ✅ 原有，单测覆盖 |
| 完整区间锚点 $p_f=0.2$：$r=0,t=1,s\sim U(0,1)$ | `sample_ordered_times`（混合采样）；`method.full_interval_prob` | ✅ 新增，单测 `UnifiedProtocolTests` |
| 三支共享同一 $y_{eff}$ | `compute_losses` 中一份 `force_drop_ids` | ✅ |
| 教师边界使用同一 $y_{eff}$ | `_effective_labels`；`TeacherBoundaryLabelTests` | ✅ 新增 |
| 教师边界 CFG=1 | 配置 `teacher_cfg_scale: 1.0`；代码仅当 $\neq1$ 时走 CFG | ✅ 新配置 |
| 学生 label dropout 0.1 / 教师 0.2 | 配置 `class_dropout_prob` / `teacher.cfg_rate` | ✅ |
| AdamW（解耦 weight decay）$\eta=10^{-4}$, wd $=10^{-4}$ | `trainer._build_optimizer` 改为 `torch.optim.AdamW`；配置 wd=1e-4 | ✅ 本次修改 |
| 梯度裁剪 1.0 | `trainer._backward_and_step` | ✅ |
| EMA $\beta=0.9999$，optimizer step 后更新 | `trainer.update_ema` | ✅ |
| FP32：时间、区间长度、积分缩放、MSE | `integral_utils.mean_velocity_to_integral` 用 FP32；`_mse` 转 float32 | ✅ 本次修改（积分缩放） |
| 生成：$z_1\sim N(0,I)$、$z_r=z_t-I$、clamp、终点 $z_0=x_0$ | `SplitIntegralFlow.sample` | ✅ |
| CFG on integral | `SMDiT.forward_with_cfg` | ✅ |
| 条件监控：类别敏感度、cond/uncond 差异、嵌入范数、adaLN 范数 | `conditioning_probe` + `trainer` 每 log 记录 `label_sensitivity`、`uncond_gap`、`y_emb_std/norm`、`adaln_norm` | ✅ 本次修改 |
| 3000-step 学生 probe | 运行手册 §5（本文件）；`probe_check.py` 多指标体检 | ✅ 命令 + 脚本 |
| 教师 checkpoint 协议校验（防止误用旧教师） | `train.teacher_protocol_info` / `enforce_teacher_protocol`；启动打印实际路径 | ✅ 新增 |
| cond_acc 评估 | `classifier_eval.py`（MNIST/CIFAR 通用） | ✅ 新增 |
| online vs EMA 分开评估 | `evaluate.py --weights {ema,model,both}` | ✅ 本次修改 |
| 分项 loss 记录 | `metrics.jsonl`：`loss_global/first/second/boundary` | ✅ |
| 旧结果标记为历史 | 移动到 `runs/_archive/<name>_legacy_<date>/`（不删除） | ✅ 流程 |
| 多 seed、Phase 5 计算预算对齐、完整消融矩阵 | — | ⏳ 主结果出来后进行 |

---

## 3. 本次代码改动摘要

1. **AdamW**：训练器优化器由 `Adam` 改为 `AdamW`，教师/基线/积分三组使用同一语义。
2. **FP32 区间缩放**：`mean_velocity_to_integral` 与区间长度使用 FP32，避免 bf16 下小
   区间被舍入为 0。
3. **完整区间锚点**：`method.full_interval_prob`（主实验 0.2），积分学生与 MeanFlow
   基线都支持（见偏差 1）。
4. **边界标签一致性**：`_effective_labels` 把 dropout 后的标签同步给教师调用，
   学生与教师边界样本的标签语义严格一致。
5. **条件监控**：`conditioning_probe` 返回 `label_sensitivity` 与 `uncond_gap`；
   训练日志另记录 `y_emb_std`、`y_emb_norm`、`adaln_norm`。
6. **`evaluate.py --weights`**：支持 EMA / online / 两者。
7. **新增 `classifier_eval.py`**：条件准确率（MNIST/CIFAR）。
8. **教师协议守卫**：`teacher_protocol_info` / `enforce_teacher_protocol` 读取教师
   checkpoint 的 `experiment_config.teacher`，拒绝 `sigma_min != 0` 或
   `lambda_weight != 0` 的旧教师；启动时打印实际加载的教师路径。
   （`method.allow_legacy_teacher: true` 可为兼容性实验显式放行。）
9. **`probe_check.py`**：probe 多指标体检（label_sensitivity、uncond_gap、
   y_emb_std/norm、adaln_norm、各支 loss、grad_norm、NaN），阈值仅作启发式，
   要求综合判断。
10. **配置升级**：`configs/experiments/{mnist,cifar}_*` 全部改为 V3 统一协议
    （$\sigma_{\min}=0$、普通 MSE 教师、CFG=1 边界、$p_f=0.2$、AdamW wd=1e-4），
    输出目录统一为 `runs/unified_*`。
11. **测试**：新增统一协议、完整区间锚点、FP32 缩放、边界标签一致性、条件探针、
    AdamW 类型、教师协议守卫、配置协议断言；共 **58 个测试全部通过**。

---

## 4. 与报告的偏差 / 需要你确认的点

1. **MeanFlow 基线的完整区间锚点（新增，报告未明确）**：报告 §4.2 只对积分学生的
   $r,s,t$ 采样定义锚点；为了让 A/C 的采样分布尽量一致，我也给基线的一致性分支加了
   同概率的 $r=0,t=1$ 锚点（`method.full_interval_prob: 0.2`）。若你希望严格按报告
   （只给积分法），把 `*_meanflow.yaml` 里该字段改成 `0.0` 即可。
2. **教师评估采样网格用 linear**：报告 §7.2 定义的学生网格是等距；为了让 teacher 参考
   FID 与实际 NFE 定义可比，教师配置 `sampling_schedule: linear`（原上游用 cosine）。
3. **各分支梯度范数**：报告 §4.8 要求记录各分支梯度范数以判断是否被边界项主导。当前
   训练日志记录各分支 **loss** 与总 `grad_norm`；逐分支梯度范数需要额外反向，暂未
   内建到训练循环（建议在 probe 阶段用独立脚本/一次性计算）。若需要，我可以补
   `train.log_branch_grad_norms` 开关（probe 时开启）。
4. **多 seed / Phase 5 / 消融矩阵**：第一轮先以单 seed 完成主对照（A vs C）与 probe；
   这些按报告第十、十二部分的顺序在拿到主结果后补。单 seed 结果只作初步证据。
5. **B（无 teacher）**：仅作辅助诊断，排在 A/C 之后，不参与主比较。
6. **旧 checkpoint / 旧实验目录**：旧教师（$\sigma_{\min}=10^{-6}$ + immiscible + 负样本项）
   不符合统一路径，主实验重新训练统一教师。**旧实验目录不删除**，统一移动到
   `runs/_archive/<name>_legacy_<date>/` 归档，保留日志、配置与 checkpoint 供历史查询
   （见 §5 第 0 步）。
7. **probe 通过标准是多指标综合判断**，不是单一阈值：`probe_check.py` 的数值阈值
   （如 `label_sensitivity < 1e-3`）只是启发式提示；最终需要看趋势组合、各支 loss、
   `uncond_gap`、嵌入范数、adaLN 范数和 NaN 情况一起判断。

---

## 5. 服务器运行顺序（V3 协议）

### Phase 0：更新代码 + 归档旧实验（不删除）

```bash
cd ~/qiangchen/Splite-X
git pull origin main

# 环境变量：显存碎片 + 项目内临时目录
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=$(pwd)/.tmp && mkdir -p .tmp

# 旧协议实验目录统一归档（保留日志/配置/checkpoint，不删除）
mkdir -p runs/_archive
for d in cifar_teacher cifar_meanflow cifar_integral_teacher cifar_integral \
         mnist_teacher mnist_meanflow mnist_integral_teacher mnist_integral \
         mnist_velocity_noteacher; do
  [ -d "runs/$d" ] && mv "runs/$d" "runs/_archive/${d}_legacy_$(date +%Y%m%d)"
done
ls runs/_archive
```

协议自检（10 秒，确认新代码 + 新配置生效）：

```bash
python -c "
from config_utils import load_experiment_config
for p in ['cifar_teacher', 'cifar_meanflow', 'cifar_integral_teacher']:
    c = load_experiment_config(f'configs/experiments/{p}.yaml')
    print(p, '| sigma_min/target:', c.get('teacher', {}).get('sigma_min'), '|',
          'wd:', c['train']['weight_decay'], '|',
          'teacher_cfg:', c['method'].get('teacher_cfg_scale'), '|',
          'p_f:', c['method'].get('full_interval_prob'))
"
```

### Phase 1：统一教师（MNIST 约 0.5h，CIFAR 约 4–6h）

```bash
python -u train.py --config configs/experiments/mnist_teacher.yaml
python -u train.py --config configs/experiments/cifar_teacher.yaml
# 产物：runs/unified_mnist_teacher/、runs/unified_cifar_teacher/
```

训练完成后**必须确认**教师是新协议（否则 probe 会加载错 checkpoint）：

```bash
ls -lh runs/unified_mnist_teacher/checkpoints/final.pth \
       runs/unified_cifar_teacher/checkpoints/final.pth
python -c "
from train import teacher_protocol_info
from paths_utils import resolve_project_path
for p in ['runs/unified_mnist_teacher/checkpoints/final.pth',
          'runs/unified_cifar_teacher/checkpoints/final.pth']:
    print(p, teacher_protocol_info(resolve_project_path(p)))
"
# 期望：legacy=False（sigma_min=0.0, lambda_weight=0.0）
```

学生训练启动时也会打印
`Loaded teacher from .../unified_cifar_teacher/checkpoints/final.pth (V3 unified protocol: True)`，
日志里可以用 `grep 'Loaded teacher'` 核对。

### Phase 2：3000-step 学生 probe（各约 5–10 分钟）

```bash
for cfg in cifar_meanflow cifar_integral_teacher; do
  python -u train.py --config configs/experiments/${cfg}.yaml \
    --set name=probe_${cfg} --set paths.output_dir=runs/probe_${cfg} \
    --set train.n_steps=3000 --set train.sample_every=100000 \
    --set train.ckpt_every=100000 --set train.save_final=false
done

# 多指标体检（不要只看单一阈值）
python probe_check.py runs/probe_cifar_meanflow/metrics.jsonl \
                      runs/probe_cifar_integral_teacher/metrics.jsonl
```

**通过标准（综合判断，不是单一阈值）**：

1. `label_sensitivity` 与 `uncond_gap` 从 ~0 持续上升（趋势向上，而非长期贴 0）；
2. `y_emb_std` / `y_emb_norm` 没有塌缩（不应比初始值小一个数量级）；
3. `adaln_norm` 从零初始化正常增长（明显 > 初始值）；
4. `loss_global/first/second/boundary` 均下降，无 NaN/Inf，`grad_norm` 无失控；
5. 训练日志确认加载的是 `runs/unified_*_teacher` 的新教师。

任一项异常 → 停止长跑，把两条 `metrics.jsonl` 和 `probe_check.py` 输出发回排查
（参考 REPORT.md §7.3 的条件塌缩诊断）。

### Phase 3：MNIST A/C（各约 1–1.5h）

```bash
python -u train.py --config configs/experiments/mnist_meanflow.yaml
python -u train.py --config configs/experiments/mnist_integral_teacher.yaml
```

### Phase 4：CIFAR-10 A/C 主实验（各约 8–13h，共享 GPU 会更慢）

```bash
python -u train.py --config configs/experiments/cifar_meanflow.yaml
python -u train.py --config configs/experiments/cifar_integral_teacher.yaml
```

### 评估（FID + 条件准确率 + online/EMA）

```bash
python -u evaluate.py \
  --checkpoint runs/unified_cifar_meanflow/checkpoints/final.pth \
               runs/unified_cifar_integral_teacher/checkpoints/final.pth \
  --num-samples 10000 --steps 1 2 4 8 --cfg-scales 1.0 2.0 3.0 \
  --weights both --batch-size 64

python classifier_eval.py \
  --checkpoint runs/unified_cifar_meanflow/checkpoints/final.pth \
               runs/unified_cifar_integral_teacher/checkpoints/final.pth \
  --steps 1 2 4 --cfg-scales 1.0 2.0 --n-per-class 200 --weights both
```

### 报告要求的结果记录

1. `resolved_config.yaml`（每 run）、`metrics.jsonl`、`eval_fid.json`、`cond_acc` 表；
2. 每 run 的 GPU 时间 / `seconds` 累计 / 峰值显存（`nvidia-smi`）/ 参数量；
3. probe 的 `label_sensitivity`、`uncond_gap`、`y_emb_std`、`adaln_norm` 曲线；
4. 单 seed 主结果标注为「初步」；确认阶段补 ≥3 seeds（报告 §11.4）。
