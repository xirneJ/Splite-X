# Split-Integral Flow 实验报告

> 版本：2026-12-03 · 代码：`main` 分支 · 相关提交：`9d5451f`（条件塌缩修复）、`23a2f9e`（显存优化）、`4e95bab`（积分法教师边界）、`5791b19`（实验基础设施）
>
> 本报告记录当前模型的完整设计与训练细节：时间约定、网络结构、训练目标、
> 每个变量的构造与更新方式、数据管线、实验配置、已有结果、失败模式诊断与修正。
> 运行命令见附录 B 与 `EXPERIMENT.md`。

---

## 1. 问题定义与总体思路

目标：训练一个**少量步数（1/2/4 步）即可生成图像**的生成模型，研究把网络输出从
「平均速度 $u$」换成「区间积分 $I$」是否更好。

两种参数化共用同一网络类 `SMDiT`、同一数据管线、同一优化器与预算：

| 方法 | 网络输出 | 零区间边界 | 训练目标 |
| --- | --- | --- | --- |
| `split_meanflow`（基线 A） | 平均速度 $u_\theta$ | $u(z,t,t)=v_{\text{teacher}}(z,t)$（教师蒸馏） | 教师边界 + 区间一致性 |
| `split_integral`（本文 C） | 区间积分 $I_\theta=(t-r)\,g_\theta$ | $I(z,t,t)=0$ 自动成立；可选教师边界监督 $g$ | 三支积分回归 +（可选）教师边界 |
| `teacher`（T） | 瞬时速度 $v_\phi$ | — | rectified flow 速度回归 |
| `split_integral` 无教师（B） | 同 C | $I(z,t,t)=0$ | 仅三支积分回归 |

核心观察：

1. 速度一致性目标存在**零输出不动点**：一致性 target 由模型自身预测构成，
   DiT 输出层零初始化时 $u\equiv 0$ 是精确解，无外部信号不可逃离（实验见 §7）。
2. 积分参数化有**直接数据目标** $I\to z_t-z_r$，不存在零输出不动点；
   且零区间边界由构造自动满足，因此**不需要教师来定义边界**。
3. 但无教师时仅靠一致性只能学到条件均值场，质量不足；加入教师边界后
   1 步质量与基线持平、多步一致性更好（MNIST 结果见 §7）。

---

## 2. 时间约定与基本量

### 2.1 积分法/学生（本文主约定）

线性插值路径（$\tau=1$ 是噪声，$\tau=0$ 是数据）：

$$
z_\tau=(1-\tau)x_0+\tau\varepsilon,\qquad \varepsilon\sim\mathcal N(0,I),\quad x_0\in[-1,1]^{C\times H\times W}
$$

沿路径的速度与区间积分：

$$
v(z_\tau)=\frac{dz_\tau}{d\tau}=\varepsilon-x_0,\qquad
I(z_t,r,t)=\int_r^t v(z_\tau)\,d\tau=(t-r)(\varepsilon-x_0)=z_t-z_r
$$

网络用**平均速度参数化**并外乘区间长度：

$$
I_\theta(z_t,r,t)=(t-r)\,g_\theta(z_t,r,t),\qquad g_\theta=\text{SMDiT 的原始输出}
$$

生成方向：$\tau$ 从 1 递减到 0，状态更新用**减法**：

$$
z_r=z_t-I_\theta(z_t,r,t)
$$

### 2.2 教师/基线（上游约定，时间相反）

教师与 SplitMeanFlow 基线沿用上游 SplitMeanFlow 的约定（$t=0$ 噪声、$t=1$ 数据）：

$$
x_t=\sigma_t\varepsilon+\alpha_t x_0,\quad
\alpha_t=t,\quad \sigma_t=1-(1-\sigma_{\min})t
$$

瞬时速度目标：

$$
\frac{dx_t}{dt}=x_0-(1-\sigma_{\min})\varepsilon \;\approx\; x_0-\varepsilon
$$

两个约定通过时间翻转 $\tau=1-t$ 对应：$dz/d\tau=-dx/dt$，因此积分法中
零区间的内部平均速度 $g(z,\tau,\tau)$ 的教师目标为**教师速度取负**、
并在教师时间 $1-\tau$ 处查询（详见 §4.2，差异为 $O(\sigma_{\min})$ 可忽略）。

---

## 3. 网络结构：SMDiT（及教师 DiT）

### 3.1 共享骨架

- **PatchEmbed**：卷积核/步长 $=p$，输入 $C\times H\times W$ → $N=(H/p)(W/p)$ 个 token，维度 $d$；
- **位置编码**：固定的 2D sin-cos 位置编码（不可训练）；
- **区间时间嵌入** `IntervalTimestepEmbedder`：分别用同一正弦频率 MLP 嵌入 $r$ 与 $t$，
  拼接后经 `Linear(2d→d) + SiLU + Linear(d→d)` 得 $c_t$；
- **类别嵌入**：`Embedding(num_classes + 1, d)`，第 `num_classes` 行为 CFG null token；
  训练时以 0.1 概率把标签替换为 null；条件向量

$$
c=c_t+c_y
$$

- **DiT Block × L**（pre-norm、adaLN 调制）：

$$
\begin{aligned}
(\gamma_1,\beta_1,\alpha_1,\gamma_2,\beta_2,\alpha_2)&=\text{chunk}_6\big(\text{SiLU}(c)W_b+b_b\big)\\
x'&=x+\alpha_1\odot \text{Attn}\big((1+\gamma_1)\odot\mathrm{RMSNorm}(x)+\beta_1\big)\\
x''&=x'+\alpha_2\odot \text{MLP}\big((1+\gamma_2)\odot\mathrm{RMSNorm}(x')+\beta_2\big)
\end{aligned}
$$

  注意力为 timm `Attention`（qkv bias、qk RMSNorm、多头）；MLP 为 GELU(tanh)、比例 4。
- **FinalLayer**：`RMSNorm → adaLN(shift,scale) → Linear(d→p²·C_out)`，再 unpatchify 成图像。

### 3.2 关键初始化（与条件塌缩问题直接相关）

- `x_embedder`：xavier；`pos_embed`：固定 sin-cos；
- **adaLN 输出层与 `final_layer.linear` 零初始化**（DiT 惯例）→ 训练第 0 步时
  条件向量 $c$ 到输出的雅可比为 0，条件路径需要「冷启动」；
- 类别嵌入 $\sim\mathcal N(0,0.02^2)$；
- 因此**从零初始化的学生不能使用大 weight decay**（见 §7.3）。

### 3.3 规模

| 设置 | 任务 | $p$ | $d$ | $L$ | heads | 参数量 |
| --- | --- | --- | --- | --- | --- | --- |
| 学生 `SMDiT` | MNIST 28×28 | 4 | 256 | 8 | 4 | 9.95M |
| 学生 `SMDiT` | CIFAR-10 32×32 | 2 | 384 | 12 | 6 | 32.57M |
| 教师 `DiT` | MNIST / CIFAR | 同学生 | 同学生 | 同学生 | 同学生 | 9.75M / 32.57M |

学生两种输出模式的参数结构完全相同，仅最终外乘 $\Delta t=(t-r)$ 与否：
`output_mode="integral"` 返回 $I=(t-r)g$；`output_mode="velocity"` 返回 $g$。

---

## 4. 训练目标与每个变量的构造/更新

### 4.1 Split-Integral Flow（本文方法，C/B 组）

对每个 batch 采样有序时间 $r<s<t$（§5.2），构造同一条路径上的三个状态：

$$
z_t=(1-t)x_0+t\varepsilon,\quad
z_s=(1-s)x_0+s\varepsilon,\quad
z_r=(1-r)x_0+r\varepsilon
$$

三支预测与目标：

$$
\begin{aligned}
I_0&=\text{sg?}\ \ \text{不},\ I_0=f_\theta(z_t,r,t), &\quad L_0&=\mathrm{MSE}(I_0,\;z_t-z_r)\\
I_1&=f_\theta(z_t,s,t), &\quad L_1&=\mathrm{MSE}(I_1,\;z_t-z_s)\\
\hat z_s&=(z_t-I_1).\text{detach()}, &\quad &\\
I_2&=f_\theta(\hat z_s,r,s), &\quad L_2&=\mathrm{MSE}\big(I_2,\;(I_0-I_1).\text{detach()}\big)
\end{aligned}
$$

总损失：

$$
\mathcal L=\lambda_0L_0+\lambda_1L_1+\lambda_2L_2,\qquad \lambda_0=\lambda_1=\lambda_2=1
$$

**每个变量的含义与更新来源**：

| 变量 | 构造方式 | 谁的梯度经过它 |
| --- | --- | --- |
| $z_t,z_s,z_r$ | 数据与噪声的插值（无梯度） | 仅作为网络输入 |
| $I_0$ | $f_\theta(z_t,r,t)$ | 仅 $L_0$ 回传 |
| $I_1$ | $f_\theta(z_t,s,t)$ | 仅 $L_1$ 回传 |
| $\hat z_s$ | $(z_t-I_1)$ 后 detach | **不回传**（切断 $L_2$ 到 $I_1$ 的路） |
| $I_2$ | $f_\theta(\hat z_s,r,s)$ | 仅 $L_2$ 回传 |
| $L_2$ 的 target | $(I_0-I_1)$ 后 detach | **不回传**（stop-gradient） |

所以一次训练步里，网络被调用 3 次，梯度分别来自 $L_0,L_1,L_2$，三个分支共享同一套参数。

### 4.2 积分法的教师边界（C 组，可选）

在零区间处内部平均速度等于瞬时速度：

$$
g_\theta(z,\tau,\tau)=\lim_{r\to\tau}\frac{I(z,r,\tau)}{\tau-r}=\frac{dz}{d\tau}=\varepsilon-x_0
$$

教师在其自身时间 $t=1-\tau$ 处给出速度 $v_{\text{teacher}}(z,\tau)=dx/dt=x_0-\varepsilon$，故

$$
\boxed{g^\star(z,\tau)=-\,v_{\text{teacher}}\big(z,\,t_{\text{teacher}}=1-\tau\big)}
$$

边界损失与总损失：

$$
L_b=\mathrm{MSE}\Big(g_\theta(z_\tau,\tau,\tau,y),\;-v_{\text{teacher}}(z_\tau,1-\tau,y)\Big),\qquad
\mathcal L_{\text{总}}=\mathcal L+w\,L_b,\quad w=1.0
$$

其中 $z_\tau=(1-\tau)x_0+\tau\varepsilon$；教师可选用 CFG（$\text{cfg}=3.0$）得到其
$(x,y)$ 目标。教师参数**冻结**（`requires_grad=False`、`eval()`），只在前向中产生 target。

### 4.3 SplitMeanFlow 基线（A 组）

每步按概率 `flow_ratio=0.5` 二选一：

**边界分支**：$t\sim U(0,1)$，

$$
z_t=\sigma_t\varepsilon+\alpha_t x_0,\qquad
v^\star=v_{\text{teacher}}(z_t,t,y)\ (\text{可用 CFG}),\qquad
L_b=\mathrm{MSE}\big(u_\theta(z_t,t,t),\,v^\star\big)
$$

**一致性分支**：$r<t$ 均匀有序，$\lambda\sim U(0,1)$，$s=(1-\lambda)t+\lambda r$，

$$
\begin{aligned}
u_2&=u_\theta(z_t,s,t)\quad(\text{stop-grad}),&
z_s&=z_t-(t-s)\,u_2,\\
u_1&=u_\theta(z_s,r,s)\quad(\text{stop-grad}),&
\tau_{\text{target}}&=(1-\lambda)u_1+\lambda u_2\ \text{detach},\\
u_{\text{pred}}&=u_\theta(z_t,r,t),&
L_c&=\mathrm{MSE}(u_{\text{pred}},\tau_{\text{target}})
\end{aligned}
$$

该 target 恰为 $[r,t]$ 上的平均速度：
$\frac{(s-r)u_1+(t-s)u_2}{t-r}=(1-\lambda)u_1+\lambda u_2$。
本步损失 $L=L_b$ 或 $L=L_c$。

### 4.4 教师目标（T 组）

$$
x_t=\sigma_t\varepsilon+\alpha_t x_0,\qquad u^\star=x_0-(1-\sigma_{\min})\varepsilon
$$

- **immiscible 噪声**：每个样本从 $k=4$ 个噪声候选中选与 $x_0$ 距离最近者（上游实现是 min，注释写 farthest）；
- **负样本对比**：$u^-$ 为 batch 内随机置换的 $u^\star$（避免自配对）；
- **标签丢弃**：以 `cfg_rate=0.2` 把标签替换为 null；
- 损失：

$$
L=\mathrm{MSE}\big(v_\phi(x_t,t,y),u^\star\big)-\lambda_{\text{neg}}\mathrm{MSE}\big(v_\phi(x_t,t,y),u^-\big),\quad \lambda_{\text{neg}}=0.001
$$

### 4.5 CFG（训练与推理）

- 训练：类别标签以 dropout 概率 $p$（学生 0.1、教师 0.2）替换为 null token $N$；
  积分法的三支使用**同一份 dropout mask**（每步采样一次），保证 $I_0,I_1,I_2$
  的条件/无条件状态一致。
- 推理：网络输出（速度或积分）上做引导

$$
\hat o=\;o_{\text{uncond}}+s\,\big(o_{\text{cond}}-o_{\text{uncond}}\big)
$$

  实现为对 batch 复制两份、前半用真实标签、后半用 $N$，一次前向得到两个分支。

---

## 5. 数据管线与时间采样

### 5.1 数据

| 数据集 | 尺寸 | 通道 | 预处理 | 增广 |
| --- | --- | --- | --- | --- |
| CIFAR-10 | 32×32 | 3 | `ToTensor` → `Normalize((0.5,), (0.5,))` ⇒ $[-1,1]$ | 训练时随机水平翻转 |
| MNIST | 28×28 | 1 | 同上 | 无 |
| synthetic（冒烟） | 8×8 | 3 | 随机张量 $[-1,1]$ | 无 |

- 数据根目录固定解析到**项目根目录**下 `data/`（见 `paths_utils.py`），与启动目录无关；
- `DataLoader`：shuffle、`drop_last=True`、无限循环（epoch 边界不可见），
  标签为 `long` 张量；样本 $(x_0,y)$ 直接作为训练输入。

### 5.2 积分法的时间采样（有序四段）

采样四个正间隙 $g_1..g_4$ 并归一化（等价 Dirichlet(1,1,1,1)）：

$$
g_i=-\log U_i,\quad U_i\sim U(0,1),\qquad \tilde g_i=\frac{g_i}{\sum_j g_j}
$$

为满足数值最小间隔 $m=\texttt{min\_gap}=10^{-4}$ 且总和为 1：

$$
g_i'=m+(1-4m)\,\tilde g_i,\qquad \sum_i g_i'=1
$$

$$
r=g_1',\qquad s=g_1'+g_2',\qquad t=g_1'+g_2'+g_3'
$$

于是 $0<r<s<t<1$ 且每段 $\ge m$。三支损失的目标分别覆盖 $[r,t],[s,t],[r,s]$。

### 5.3 基线的时间采样

$r,t$ 取两个均匀随机数的 min/max（等价有序单纯形均匀），$\lambda\sim U(0,1)$，
$s=(1-\lambda)t+\lambda r$；边界分支单独采样 $t\sim U(0,1)$。

### 5.4 生成（采样器）

**积分法**：$z_1\sim\mathcal N(0,I)$，时间表 $1=t_0>\dots>t_N=0$（`linspace(1,0,N+1)`）：

$$
I_i=f_\theta(z_{t_i},t_{i+1},t_i),\qquad z_{t_{i+1}}=z_{t_i}-I_i
$$

**基线**：$z_0\sim\mathcal N(0,I)$，时间表 $0=t_0<\dots<t_N=1$：

$$
u_i=u_\theta(z_{t_i},t_i,t_{i+1}),\qquad z_{t_{i+1}}=z_{t_i}+(t_{i+1}-t_i)u_i
$$

注意积分法**不乘 $dt$**（网络输出已是区间积分）；基线**乘 $\Delta t$**（输出是平均速度）。
最后统一 `clamp(-1,1)`，评估时再映射到 $[0,1]$。

---

## 6. 参数更新方式（一步训练的精确流程）

### 6.1 前向与损失

1. 取 batch $x_0$、标签 $y$；采样噪声（每步新采样）；
2. 采样时间（§5.2/5.3），构造 $z_t,z_s,z_r$ 或 $z_t$；
3. 采样一次标签 dropout mask，供所有学生分支共用；
4. 按 §4.1–4.3 构造损失；教师（若使用）在 `no_grad` + `eval` 下产生 target。

### 6.2 反向与参数更新

学生（或教师自身）参数 $\theta$ 的梯度：

$$
\nabla_\theta\mathcal L=\sum_{\text{branches}}\nabla_\theta L_{\text{branch}}(\theta;\ \text{inputs})
$$

其中被 detach 的量（$\hat z_s$、$L_2$ 的 target、$u_1/u_2$ 构成的 target）**不贡献梯度**。

更新规则（Adam + 权重衰减 + 梯度裁剪）：

$$
\begin{aligned}
g_t&=\nabla_\theta\mathcal L+\lambda_{\text{wd}}\theta_t\\
\hat g_t&=g_t/\max\!\big(1,\ \|\nabla_\theta\mathcal L\|_2/\texttt{clip}\big),\qquad \texttt{clip}=1.0\\
m_t&=\beta_1m_{t-1}+(1-\beta_1)\hat g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)\hat g_t^2\\
\theta_{t+1}&=\theta_t-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\end{aligned}
$$

默认 $\eta=10^{-4}$、$(\beta_1,\beta_2)=(0.9,0.999)$、$\epsilon=10^{-8}$、
CIFAR/MNIST 学生 $\lambda_{\text{wd}}=10^{-4}$、教师 $\lambda_{\text{wd}}=10^{-4}$。

精度：前向/反向在 `bf16` autocast 下进行，损失与优化器状态为 fp32；
bf16 不需要 `GradScaler`（若用 fp16 则启用）。

多卡（可选）：backward 后对每个参数的梯度做
`all_reduce(SUM) / world_size`，再做裁剪与更新，保证单卡/多卡语义一致。

### 6.3 EMA（评测权重）

学生与教师都维护一份 EMA 影子权重，每次优化器 step 后更新：

$$
\bar\theta_{t+1}=\beta\,\bar\theta_t+(1-\beta)\theta_{t+1},\qquad \beta=0.9999
$$

初始化 $\bar\theta=\theta_0$。**评估与生成默认使用 EMA 权重**；
checkpoint 同时保存 `model`（原始）与 `ema`（影子）以及优化器状态。

### 6.4 学习率与训练步数

当前配置使用**常数学习率**（无 warmup/衰减）：

| 角色 | 步数 | batch | lr | wd |
| --- | --- | --- | --- | --- |
| 教师 T | 200k（CIFAR）/ 50k（MNIST） | 64 / 256 | $10^{-4}$ | $10^{-4}$ |
| 学生 A/C/B | 100k（CIFAR）/ 50k（MNIST） | 64 / 256 | $10^{-4}$ | $10^{-4}$ |

### 6.5 Checkpoint 内容

`runs/<name>/checkpoints/final.pth` 与 `step_XXXXXXX.pth` 保存：

```text
model, ema, optimizer, step, seed, git_commit,
model_type（split_integral_flow / split_meanflow / teacher_flow）,
model_config（网络超参）, config（旧格式扁平配置）,
experiment_config（完整实验配置：dataset/model/method/train/paths）
```

---

## 7. 实验结果与诊断

### 7.1 MNIST（各 50k 步，10k 样本，`--seed 42`）

| 模型 | 1步 FID (cfg1/2) | 2步 | 4步 | 1步 cond_acc (cfg1/2) | 4步 cond_acc |
| --- | --- | --- | --- | --- | --- |
| T teacher | 22.95 / 23.45 | 20.88 / 20.21 | 19.96 / 19.95 | 0.857 / 0.982 | 0.994 / 1.000 |
| A meanflow | **17.86 / 16.21** | 18.91 / 19.31 | 19.33 / 19.85 | 0.965 / 0.971 | 0.983 / 1.000 |
| C integral+teacher | 20.39 / 18.23 | 18.94 / **17.46** | **17.96 / 16.35** | 0.953 / **0.997** | 0.980 / 1.000 |
| B integral 无 teacher | 23.02 / 23.64 | 22.59 / 22.87 | 22.69 / 22.89 | 0.306 / 0.300 | 0.241 / 0.293 |
| B′ velocity 无 teacher | 24.07（恒定） | 24.07 | 24.07 | **0.100** | 0.100 |

`cond_acc` = 用 MNIST 小分类器（真实准确率 0.985）判断生成图是否被认成请求类别的比例。

**结论**：

1. **B′ 死锁**：`runs/mnist_velocity_noteacher` 的 1000/1000 条记录 `loss=0.0、grad_norm=0.0`，
   生成图全为中灰（`mean_px=0.500`），FID 恒为 24.07。证明速度一致性存在零输出不动点。
2. **B 能训练但质量不足**：积分法有直接数据目标，不会死锁；无教师时 cond_acc 仅 0.30。
3. **C 成立**：加教师边界后 1 步 cond_acc 与 A 持平（cfg2 下 0.997 略优），
   2/4 步 FID 随步数单调下降（20.4→18.9→18.0），4 步优于 A（19.9）与 teacher（20.0）。

### 7.2 CIFAR-10 第一轮（失败，已归档）

| 模型 | 1步 (cfg1/2/3) | 2步 | 4步 | 8步 |
| --- | --- | --- | --- | --- |
| T teacher | 15.94 / 17.97 / 19.03 | 11.25 / 11.91 / 12.84 | 8.80 / 8.87 / 9.85 | **8.02 / 7.76 / 8.50** |
| A meanflow | 16.8353 / 16.8354 / 16.8354 | 16.77 | 16.80 | 16.81 |
| C integral+teacher | 15.4453 / 15.4457 / 15.4478 | 15.47 | 15.76 | 15.99 |
| B integral 无 teacher | 16.71 / 16.71 / 16.71 | 16.78 | 16.90 | 16.97 |

教师正常（随步数/CFG 明显改善），但三个学生的 FID **几乎不随 CFG 与步数变化**
（A 在 cfg1/2/3 下只差 $10^{-4}$），说明它们退化成了无条件模型。

### 7.3 失败根因（已定位并修复）

诊断证据（`runs/cifar_*/checkpoints/final.pth`）：

| 模型 | `y_embedder` 权重 std | 行间距离 | `adaLN` 权重 norm |
| --- | --- | --- | --- |
| teacher（正常） | 0.0198 | 0.49 | 1.20 / 0.63 |
| A meanflow | **2×10⁻⁶** | 4×10⁻⁵ | **0.0017 / 0.0008** |
| C integral+teacher | **2×10⁻⁴** | 0.0033 | 0.57 / 0.37 |

生成侧 `label_sensitivity`（同 batch 下把标签循环移位后输出的相对变化）：
A 仅 0.014–0.026，C **精确为 0.0000**（条件与无条件输出完全相同）。

**机理**：学生从零初始化，adaLN 输出层零初始化 ⇒ 第 0 步条件路径梯度恰为 0；
冷启动期类别梯度很弱，而 CIFAR 学生沿用了上游的 `weight_decay=0.01`
（上游能用是因为其学生从 teacher **全量初始化**，adaLN 已训好）。
L2 衰减在冷启动期压过弱梯度，把类别嵌入（A 还有整个 adaLN 路径）压到 0，
模型退化为无条件生成器。

**修复**（commit `9d5451f`）：

1. CIFAR 学生 `weight_decay` 从 $0.01$ 改为 $10^{-4}$（与 MNIST 学生/教师一致）；
2. 训练日志新增 `label_sensitivity` 指标（每 `log_every` 步计算一次，
   一次额外前向，开销可忽略），用于在几千步内发现条件塌缩；
3. 后续长跑前先做 3000 步探针，确认 `label_sensitivity` 从 ~0 升至 0.05–0.3。

### 7.4 其他工程问题与处理

| 问题 | 现象 | 处理 |
| --- | --- | --- |
| 共享 GPU 显存不足 | CIFAR 学生 batch64 峰值 ~9.8GB，与其他人任务叠加 OOM | 新增 `model.grad_checkpoint`（反向重算激活，数学/梯度不变，单测逐参数比对）；A/C 同步开启 |
| 训练日志块缓冲 | `nohup` 后 `tail` 看起来卡住 | 用 `python -u` 或 `PYTHONUNBUFFERED=1`；以 `metrics.jsonl` 为准 |
| 磁盘/tmp 满 | `torch.save` 报 iostream error、`tempfile` 无可用目录 | 清理中间 checkpoint（只留 `final.pth`）、归档旧结果、`TMPDIR` 指向项目内 `.tmp` |
| 图表/样本名冲突等 | — | 评估输出按 run 目录区分 |

---

## 8. 当前状态与下一步

1. 代码：`main` 已包含全部修复（条件塌缩、显存优化、教师边界、路径锚定、监控指标），
   单测 50 个全部通过；服务器上执行 `git pull` 到 `9d5451f`。
2. 已归档 CIFAR 第一轮失败结果与 `eval_fid.json`（`runs/_archive/`）。
3. 正在/待执行：
   - 3000 步探针验证 A/C 的条件路径能正常冷启动；
   - 正式重跑 A（速度+teacher）与 C（积分+teacher），CIFAR 100k 步、batch 64、
     `grad_checkpoint=true`、`weight_decay=1e-4`；B（无 teacher）作为补充证据最后跑；
   - 重跑后评估：`evaluate.py --steps 1 2 4 8 --cfg-scales 1.0 2.0 3.0`。
4. 预期判据：C 的 1 步 FID 不差于 A、且 2/4/8 步随步数下降更好 ⇒ 主结论成立。

---

## 附录 A：关键变量速查

| 符号 | 含义 | 更新/构造 |
| --- | --- | --- |
| $x_0$ | 真实图像（$[-1,1]$） | 数据 batch |
| $\varepsilon$ | 高斯噪声 | 每步重新采样 |
| $r<s<t$ | 有序时间 | Dirichlet 四段间隙 + 最小间隔（§5.2） |
| $I_0,I_1,I_2$ | 三个区间的积分预测 | 同一网络三次前向 |
| $\hat z_s$ | 预测的中间状态 | $(z_t-I_1)$ 后 detach |
| $L_0,L_1,L_2$ | 三支 MSE | 权重均为 1 |
| $g_\theta$ | 内部平均速度 | 网络原始输出 |
| $v_{\text{teacher}}$ | 教师瞬时速度 | 冻结教师前向（可 CFG） |
| $L_b$ | 教师边界损失 | $g_\theta(z,\tau,\tau)$ 对 $-v_{\text{teacher}}$ |
| $\bar\theta$ | EMA 影子权重 | $\beta=0.9999$，每步更新 |
| $s$（CFG） | 引导强度 | 评估时扫描 1.0/2.0/3.0 |

## 附录 B：复现命令

```bash
# 环境 / 数据（数据固定在项目根 data/ 下；国内镜像见 EXPERIMENT.md）
conda env create -f environment.yml && conda activate splitmeanflow

# CPU 冒烟（无需下载数据）
python train.py --config configs/smoke/teacher_cpu.yaml
python train.py --config configs/smoke/integral_cpu.yaml
python train.py --config configs/smoke/baseline_cpu.yaml

# MNIST（T → A → C → B）
python train.py --config configs/experiments/mnist_teacher.yaml
python train.py --config configs/experiments/mnist_meanflow.yaml
python train.py --config configs/experiments/mnist_integral_teacher.yaml
python train.py --config configs/experiments/mnist_integral.yaml

# CIFAR-10（T → A → C；batch 64 + grad_checkpoint）
python train.py --config configs/experiments/cifar_teacher.yaml --set dataset.batch_size=64
python train.py --config configs/experiments/cifar_meanflow.yaml --set dataset.batch_size=64
python train.py --config configs/experiments/cifar_integral_teacher.yaml --set dataset.batch_size=64

# 断点续训
python train.py --config <config> --resume latest

# 评估（多步 × 多 CFG 的 FID）
python evaluate.py --checkpoint <ckpt1> <ckpt2> ... \
  --num-samples 10000 --steps 1 2 4 8 --cfg-scales 1.0 2.0 3.0

# 类别条件诊断（训练日志里的 label_sensitivity 之外，可离线复算）
python - <<'PY'
# 见 EXPERIMENT.md / diag_cifar.py：EMA vs model、CFG 是否改变图像、类间差异
PY
```

## 附录 C：代码文件索引

| 文件 | 作用 |
| --- | --- |
| `splitmeanflow.py` | 积分法目标/采样器、教师边界、teacher-init 白名单 |
| `baseline_splitmeanflow.py` | SplitMeanFlow 基线（教师蒸馏 + 区间一致性） |
| `teacher.py` | 教师速度目标、教师 checkpoint 读写 |
| `dit.py` | DiT（教师）与 SMDiT（学生，integral/velocity 输出、grad checkpoint） |
| `trainer.py` | 训练引擎：AMP、EMA、梯度裁剪、单卡/多卡、日志、采样图、checkpoint |
| `train.py` | 统一入口（role=teacher/student，`--config/--set/--resume`） |
| `evaluate.py` | 多步 × 多 CFG FID 评估 |
| `inference.py` | 按 `model_type` 分派的推理 |
| `data_utils.py` / `config_utils.py` / `paths_utils.py` | 数据、配置、路径锚定 |
| `tests/test_split_integral_flow.py` | 50 个单元/冒烟测试 |
| `configs/experiments/`、`configs/smoke/` | 实验配置、CPU 冒烟配置 |
