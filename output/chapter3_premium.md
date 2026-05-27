# 第 3 章 · 优化理论与数值计算

> **一句话**：训模型 = 在损失曲面上下山。这一章教你 **用什么方式下山最快、最稳、最不容易翻车**。

---

## 学习目标

- **L1** 区分**损失函数 / 经验风险 / 真实风险**，并说出它们的数学关系；
- **L2** 推导 SGD、Momentum、Adam、AdamW 的更新规则，并解释 Adam 为什么是 LLM 训练默认；
- **L3** 判断一个问题凸/非凸，并理解为什么"鞍点 > 局部最优"在高维中是更大威胁；
- **L4** 解释"平坦极小值假说"以及它对 batch size 选择的实践含义；
- **L5** 列出大模型训练 5 大数值不稳定来源 + 工程对策。

## 本章导读

§3 是 §5-§9 所有训练章节的"工具箱"。本章 5 节：
- §3.1 损失 / 风险 / 正则化（理论框架）
- §3.2 SGD → Adam → AdamW（一阶优化器的演进）
- §3.3 凸优化与对偶（数学最优雅的部分）
- §3.4 非凸、鞍点、平坦极小值（深度学习真实场景）
- §3.5 数值稳定 + 混合精度（大模型训练命脉）

## 前置知识 Checklist

- [ ] §2.3 微积分 + 梯度；
- [ ] §2.4 概率与期望；
- [ ] §5 神经网络（理解反向传播算出来后用这一章的方法更新参数）。

---

## 3.1 损失函数、风险最小化与正则化

### 主线故事

#### 三个关键术语

> **▎定义 3.1.1 — Loss / Empirical Risk / True Risk**
>
> - **损失函数 ℓ(ŷ, y)**：单样本的"错得多远"
> - **经验风险 R(θ)** = $\frac{1}{N}\sum_{i=1}^N \ell(f_\theta(x_i), y_i)$：在训练集上的平均损失
> - **真实风险 R(θ)** = $\mathbb{E}_{(x,y) \sim p_{\text{data}}}[\ell(f_\theta(x), y)]$：在真实分布上的期望
>
> 我们能优化的是 R，但我们关心的是 R。**二者差距 = 泛化误差**。

#### ERM 与正则化

**ERM (Empirical Risk Minimization)** 是机器学习的根本范式：
$$\theta^* = \arg\min_\theta R(\theta)$$

但纯 ERM 容易过拟合。加正则化项：
$$\theta^* = \arg\min_\theta R(\theta) + \lambda \Omega(\theta)$$

| 正则化 | $\Omega(\theta)$ | 效果 |
|---|---|---|
| L2 (Ridge / Weight Decay) | $\|\theta\|_2^2$ | 让所有参数都小 |
| L1 (Lasso) | $\|\theta\|_1$ | 让大部分参数变 0 (稀疏) |
| Elastic Net | L1 + L2 混合 | 稀疏 + 平滑 |
| Dropout (§5.5) | 随机置 0 神经元 | 隐式集成 |

> **▎直觉 — L1 vs L2 几何**
>
> L1 约束的"球" 是菱形（顶点在轴上），优化解容易落在轴上 → 部分参数严格为 0。L2 的球是圆形，解可以在任意方向 → 参数都小但不为 0。

### 本节要点
- ERM 是"用经验风险代替真实风险"的近似；
- 正则化是补偿"训练集 ≠ 真实分布"的工具；
- L1 给稀疏解，L2 给平滑解，AdamW 在 LLM 中等价于 L2。

---

## 3.2 梯度下降、自适应优化器与学习率

![Fig 3.1](figures/png/fig_3_1_optimizers.png)

**Fig 3.1 ｜** GD 直线下降 / SGD 抖动逃离鞍点 / Adam 自适应步长。

### 主线故事

#### 三大主流优化器

| 优化器 | 更新规则 | 何时用 |
|---|---|---|
| **GD** | $\theta \leftarrow \theta - \eta \nabla L$ | 小数据集 |
| **SGD** | 用 mini-batch 估算 $\nabla L$ | CV (ResNet 训练) |
| **SGD + Momentum** | 加速度项 $v_t = \beta v_{t-1} + \nabla L$ | CV |
| **Adam** | 自适应每参数学习率 | NLP / LLM 主流 |
| **AdamW** | Adam + 解耦 weight decay | LLM 训练默认 |

> **▎定理 3.2.1 — Adam 更新规则**
>
> $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
> $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
> $$\hat{m}_t = m_t / (1 - \beta_1^t), \quad \hat{v}_t = v_t / (1 - \beta_2^t)$$
> $$\theta \leftarrow \theta - \frac{\eta \cdot \hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
>
> 典型超参：$\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$
>
> 解释：**m 是一阶矩 (动量)**，**v 是二阶矩 (梯度方差)**。除以 √v 让每个参数有自适应学习率——梯度大的方向降速，梯度小的方向加速。

#### 学习率 Schedule

![Fig 3.3](figures/png/fig_3_3_lr_schedule.png)

**Fig 3.3 ｜** 学习率 schedule 演进。当代 LLM 标配：Warmup + Cosine。

> **▎例题 3.2.1 — Llama-3 70B 的 lr schedule**
>
> - Peak lr = $3 \times 10^{-4}$
> - Warmup steps = 2000 (linear ramp)
> - Cosine decay over 1M steps to $3 \times 10^{-5}$
> - AdamW 配 $\beta_2 = 0.95$ (比默认 0.999 小，更稳)
> - Weight decay = 0.1
> - Gradient clipping = 1.0

> **▎误区警告 — "Adam 用默认就行"**
>
> 错。LLM 训练经验：
> - $\beta_2 = 0.95$ 比默认 0.999 更稳（更新对二阶矩变化更敏感）
> - Weight decay = 0.1 比默认 0.01 更强 (大模型容易过拟合训练数据 mode)
> - Adam 的 ε 要从 $10^{-8}$ 调到 $10^{-6}$ 避免 FP16 下溢

### 本节要点
- SGD + Momentum 仍是 CV 首选；Adam(W) 是 LLM 默认；
- 学习率 schedule (Warmup + Cosine) 对大模型训练稳定性至关重要；
- Adam 超参不能用 PyTorch 默认，要按 LLM 经验调。

---

## 3.3 凸优化、拉格朗日方法与约束优化

### 主线故事

> **▎定义 3.3.1 — 凸函数**
>
> 函数 f 是凸的，iff $\forall x, y, \lambda \in [0, 1]$：
> $$f(\lambda x + (1-\lambda) y) \leq \lambda f(x) + (1-\lambda) f(y)$$
>
> 几何上：函数图像下方的区域是凸集。

> **▎定理 3.3.1 — 凸优化的核心好处**
>
> 凸函数的**任何局部最优都是全局最优**。这是凸优化在 1990-2010 主导 ML 的根本原因——SVM、Lasso、Logistic Regression 都是凸问题，有完美的数学保证。

#### KKT 条件 + 拉格朗日对偶

约束优化 $\min f(x)$ s.t. $g_i(x) \leq 0, h_j(x) = 0$ 的最优性条件：

**KKT (Karush-Kuhn-Tucker) 条件**：
1. **Stationarity**: $\nabla f + \sum \lambda_i \nabla g_i + \sum \mu_j \nabla h_j = 0$
2. **Primal feasibility**: $g_i(x) \leq 0$
3. **Dual feasibility**: $\lambda_i \geq 0$
4. **Complementary slackness**: $\lambda_i g_i(x) = 0$

#### 凸优化在 LLM 时代的角色

虽然深度学习是非凸，但凸优化仍核心：
- **SVM**：核方法做特征空间分类
- **Lasso**：可解释稀疏回归
- **RM 训练**：Bradley-Terry loss 是凸的
- **DPO 的推导**：基于 RLHF 的最优 Policy 闭式解

> **▎Deep Dive — 凸优化在 RLHF 推导中的应用**
>
> RLHF 的最优 Policy 满足 $\pi^*(y|x) \propto \pi_{ref}(y|x) \exp(r(x,y)/\beta)$
>
> 这是带 KL 约束的凸优化问题的闭式解（拉格朗日对偶）。**DPO 正是利用这个推导跳过显式 RM 训练**。详见 §8.4。

### 本节要点
- 凸问题局部最优 = 全局最优；
- KKT + 拉格朗日 = 约束优化的标准工具；
- RLHF / DPO 推导依赖凸优化数学。

---

## 3.4 非凸优化、鞍点与平坦极小值

![Fig 3.2](figures/png/fig_3_2_convex_saddle.png)

**Fig 3.2 ｜** 凸 / 非凸 / 鞍点对比。深度学习是 (b) 和 (c)。

### 主线故事

#### 鞍点 > 局部最优

> **▎Deep Dive — Dauphin 2014 的关键发现**
>
> 高维空间（如 LLM 的 10⁹ 维参数空间）：
> - 局部最优需要 **所有方向都凸** → 概率 $(1/2)^d \to 0$ 当 d 大
> - 鞍点只需要 **至少一个方向凹** → 概率 $1 - (1/2)^d \to 1$
>
> **结论**：高维深度学习几乎不会卡在局部最优，但**到处都是鞍点**。SGD 的随机噪声是逃离鞍点的关键。

#### 平坦极小值假说

![Fig 3.4](figures/png/fig_3_4_flat_sharp.png)

**Fig 3.4 ｜** Flat vs Sharp minima 的泛化差异。

> **▎定义 3.4.1 — Flat / Sharp Minima**
>
> Hessian 特征值小 → 损失曲面平坦 → test 时即使数据分布略偏 (ε)，loss 也不显著上升。
>
> Hessian 特征值大 → 尖锐 → test 时小偏就崩。

> **▎直觉 — 为什么小 batch SGD 偏好 flat minima？**
>
> 小 batch → 梯度噪声大 → 优化器抖动 → 难停在尖锐窄谷里（一抖就出去），容易稳在宽阔平坦盆地。
>
> 这就是为什么大 batch 训练（如 8192）虽然快，但**最终泛化常常差于小 batch**。LARS / LAMB 等优化器试图缓解这个问题。

> **▎误区警告 — "平坦极小值假说"不是定理**
>
> Dinh et al. 2017 证明：通过参数重缩放可以让任何 flat minimum 变 sharp。所以 "flat = 好泛化" 在数学上不严格——但在实践中仍是经验性强相关。

### 本节要点
- 高维深度学习卡的是鞍点，不是局部最优；
- SGD 噪声 + Hessian 平坦性是泛化的关键；
- 大 batch 训练泛化变差有"平坦极小值"解释。

---

## 3.5 数值稳定性、混合精度与大规模训练

![Fig 3.5](figures/png/fig_3_5_mixed_precision.png)

**Fig 3.5 ｜** 混合精度训练：FP32 master + FP16/BF16 算力 + Loss Scaling。

### 主线故事

#### 5 大数值不稳定来源 + 对策

| 问题 | 原因 | 对策 |
|---|---|---|
| **梯度爆炸** | 长序列 / 深网络 | Gradient Clipping (norm ≤ 1) |
| **梯度消失** | 激活饱和 | ReLU / GELU + 残差 |
| **Softmax 溢出** | exp(z) 当 z 大 | log-sum-exp trick |
| **FP16 下溢** | 小梯度 → 0 | Loss Scaling (×1024) |
| **NaN 训练崩** | 累积误差 | 跳过 NaN 步 + 降 lr 重启 |

#### Log-Sum-Exp Trick

> **▎公式 3.5.1 — LSE Trick**
>
> 直接算 $\log\sum_i e^{z_i}$ 在大 z 时溢出。改写：
> $$\log\sum_i e^{z_i} = c + \log\sum_i e^{z_i - c}, \quad c = \max_i z_i$$
>
> 把所有 z~i~ 减去最大值，让 exp 的指数 ≤ 0 → 不溢出。**这是 softmax 数值稳定实现的标准做法**。

#### 混合精度训练

> **▎定义 3.5.1 — Mixed Precision Training**
>
> - **FP32 master weights**: 保留 full precision 的权重
> - **FP16/BF16 forward/backward**: 用半精度算 GEMM (Tensor Core 加速 2-3×)
> - **Loss Scaling**: loss × 1024 → backward → grad ÷ 1024 (防 FP16 下溢)
> - **FP32 optimizer state**: AdamW 的 m, v 用 FP32

| 精度 | 范围 | 优点 | 缺点 |
|---|---|---|---|
| **FP32** | ±10³⁸ | 稳 | 内存大 |
| **FP16** | ±65504 | 快 + 省 | 范围小，易溢出 |
| **BF16** | ±10³⁸ | 范围同 FP32，精度低 | 不需 loss scaling |
| **FP8** | ±240 | 极快 | 需要 per-tensor scaling |

> **▎Deep Dive — BF16 vs FP16**
>
> BF16 = 1 符号 + 8 指数 + 7 尾数；FP16 = 1 + 5 + 10。**BF16 范围更大但精度低，FP16 反之**。
>
> 大模型训练用 BF16 几乎成事实标准（NVIDIA A100/H100, Google TPU），因为它不需要 loss scaling，且数值范围与 FP32 兼容。FP16 仍在推理/老硬件用。

#### Activation Checkpointing

显存换算力：训练时不存所有激活，只存部分；反向时重算。**显存降 4-8×，速度损失 20-30%**。是大模型训练的标配。

### 本节要点
- 5 大数值不稳定来源都有标准对策；
- log-sum-exp trick 是 softmax 实现的基本功；
- 混合精度 = FP32 master + BF16 算 + (FP16 需 loss scaling)；
- Activation Checkpointing 是大模型显存救命稻草。

---

## 本章小结

1. **ERM + 正则化** 是机器学习的根本范式；
2. **SGD + Momentum** 是 CV 王者，**AdamW** 是 LLM 默认；
3. **学习率 schedule** (Warmup + Cosine) 对大模型训练稳定性至关重要；
4. **凸优化** 不再主导，但在 SVM / Lasso / DPO 推导中仍核心；
5. **鞍点 > 局部最优** 在高维深度学习中是真实威胁；
6. **平坦极小值假说** 解释了 SGD 泛化优势；
7. **混合精度 + Loss Scaling + Gradient Clipping** 是大模型训练命脉。

---

## 关键术语

| 中文 | English |
|---|---|
| 损失函数 / 经验风险 / 真实风险 | Loss / Empirical Risk / True Risk |
| 正则化 | Regularization (L1/L2/Elastic) |
| SGD / Momentum / Adam / AdamW | (同名) |
| 学习率 schedule | LR Schedule (Warmup / Cosine / Step) |
| 凸优化 | Convex Optimization |
| KKT 条件 | KKT Conditions |
| 拉格朗日对偶 | Lagrangian Duality |
| 鞍点 | Saddle Point |
| 平坦 / 尖锐极小值 | Flat / Sharp Minima |
| Hessian | Hessian Matrix |
| Gradient Clipping | 梯度裁剪 |
| Log-Sum-Exp | LSE Trick |
| 混合精度 | Mixed Precision (FP16 / BF16) |
| Loss Scaling | 损失缩放 |
| Activation Checkpointing | 激活检查点 |

---

## 延伸阅读

- Boyd & Vandenberghe. *Convex Optimization* (open PDF) —— 凸优化圣经
- Goh. *Why Momentum Really Works* (Distill 2017) —— 动量可视化
- Dauphin et al. (2014). *Identifying and attacking the saddle point problem in high-dimensional non-convex optimization*
- Keskar et al. (2017). *On Large-Batch Training for Deep Learning* —— 平坦极小值原始
- Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization* (AdamW)
- Micikevicius et al. (2018). *Mixed Precision Training*
- Chen et al. (2016). *Training Deep Nets with Sublinear Memory Cost* (Activation Checkpointing)

---

> **下一章预告 (§4 经典 ML)**：现在你有了优化工具箱，下一章用它打开经典 ML 的世界 —— SVM、决策树、随机森林、贝叶斯，这些方法在表格数据上至今主流。
