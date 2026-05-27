# 第 5 章 · 神经网络基础

> **一句话**：这一章把"神经网络"从黑盒打开 —— 你会看到它只是一堆"加权和 + 非线性激活"堆叠起来的简单结构，**真正难的是怎么让它训得起来、训得稳、训完后还能看懂**。

---

## 学习目标

读完本章你应当能：

- **L1** 推导多层感知机 (MLP) 的前向传播 + 反向传播，并用 NumPy 手写实现；
- **L2** 比较 Sigmoid / Tanh / ReLU / GELU / SiLU 五种激活函数的梯度行为，并解释 ReLU 为什么在 2012 年后胜出；
- **L3** 解释 Xavier vs He 初始化的方差公式，理解"初始化不对深层网络训不起来"；
- **L4** 比较 BatchNorm / LayerNorm / GroupNorm / RMSNorm 的归一化轴，解释 Transformer 为什么用 LN 不用 BN；
- **L5** 用 Dropout / Weight Decay / Early Stopping 三件套调试一个过拟合的网络；
- **L6** 用 Grad-CAM、Integrated Gradients、SHAP 三种工具对模型行为做诊断。

## 本章导读

§5 是 §6 经典架构、§7 Transformer、§8 大模型训练所有内容的"细胞"。本章不教任何新架构，专心讲**让神经网络真正能 work 的所有组件**——激活、归一化、初始化、正则化、可解释性。**主线 0-基础友好**，研究生级细节都下沉到 ▎Deep Dive。

## 前置知识 Checklist

- [ ] §2.1 张量与矩阵乘法；
- [ ] §2.3 微积分 + 链式法则（反向传播必需）；
- [ ] §3 优化（理解 SGD 与 Adam）；
- [ ] §4 监督学习 + 交叉熵损失。

---

## 5.1 MLP：从单个神经元到多层堆叠

![Fig 5.1](figures/png/fig_5_1_mlp.png)

**Fig 5.1 ｜** 神经元 → 层 → MLP 的层级构造。这是所有深度学习的起点。

### 主线故事

> **▎定义 5.1.1 — 人工神经元 (Artificial Neuron)**
>
> $$y = \sigma\!\left(\sum_{i=1}^{n} w_i x_i + b\right) = \sigma(\mathbf{w}^T \mathbf{x} + b)$$
>
> 三个组件：**权重 w**（学到的"重要性"）、**偏置 b**（基线偏移）、**激活函数 σ**（非线性）。

#### 一层：多个神经元并行

把 m 个神经元并排，每个都接受同样的输入 x，但有自己的权重和偏置：

$$\mathbf{h} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b}), \quad \mathbf{W} \in \mathbb{R}^{m \times n}, \mathbf{b} \in \mathbb{R}^m$$

#### MLP：多层堆叠

$$\mathbf{h}^{(1)} = \sigma(\mathbf{W}^{(1)} \mathbf{x} + \mathbf{b}^{(1)})$$
$$\mathbf{h}^{(2)} = \sigma(\mathbf{W}^{(2)} \mathbf{h}^{(1)} + \mathbf{b}^{(2)})$$
$$\vdots$$
$$\mathbf{y} = \sigma(\mathbf{W}^{(L)} \mathbf{h}^{(L-1)} + \mathbf{b}^{(L)})$$

> **▎直觉 — 为什么需要"非线性激活"？**
>
> 如果没有 σ，多层 MLP 就是 $\mathbf{y} = \mathbf{W}^{(L)} \cdots \mathbf{W}^{(1)} \mathbf{x}$ —— 一堆矩阵相乘还是一个矩阵，**等价于单层线性变换**，没有任何"深度"价值。
>
> **σ 的非线性是深度学习的灵魂**。

> **▎定理 5.1.1 — 通用近似定理 (Universal Approximation, Cybenko 1989)**
>
> 一个**单隐层** MLP（neurons 足够多）可以以任意精度近似任何**紧集上的连续函数**。
>
> **但实际上**：单隐层需要指数级 neurons，深层网络用多项式 neurons 就够。**深度 > 宽度**是经验真理。

#### 反向传播：链式法则的工程实现

> **▎例题 5.1.1 — 手算 2 层 MLP 的梯度**
>
> 设 $\mathbf{h} = \sigma(W_1 \mathbf{x}), \hat{y} = W_2 \mathbf{h}, L = \frac{1}{2}(\hat{y} - y)^2$
>
> 反向传播（从输出端往回走）：
> 1. $\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$
> 2. $\frac{\partial L}{\partial W_2} = \frac{\partial L}{\partial \hat{y}} \cdot \mathbf{h}^T$
> 3. $\frac{\partial L}{\partial \mathbf{h}} = W_2^T \frac{\partial L}{\partial \hat{y}}$
> 4. $\frac{\partial L}{\partial \mathbf{z}_1} = \frac{\partial L}{\partial \mathbf{h}} \odot \sigma'(\mathbf{z}_1)$ （$\mathbf{z}_1 = W_1 \mathbf{x}$）
> 5. $\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial \mathbf{z}_1} \cdot \mathbf{x}^T$
>
> **这就是反向传播**。PyTorch `loss.backward()` 内部就在做这件事，**只是层数是 100+**。

> **▎Deep Dive — Autograd 实现**
>
> PyTorch / JAX 用 **reverse-mode autodiff**：前向时记录计算图（每个 tensor 和它的祖先），反向时从输出沿图遍历，把每个节点的 local Jacobian 累乘起来。
>
> 内存代价：O(网络深度 × 每层激活大小)。这是为什么大模型训练**激活内存 > 参数内存**。Activation Checkpointing 是用计算换内存的标准做法。

### 本节要点
- MLP = 线性变换 + 非线性激活 的堆叠；
- 非线性 σ 是深度学习的灵魂；
- 通用近似定理保证"足够宽"能近似任何函数，但深度比宽度更高效；
- 反向传播 = 链式法则的工程实现，autograd 帮你自动算梯度。

---

## 5.2 激活函数：让网络"非线性"

![Fig 5.2](figures/png/fig_5_2_activations.png)

**Fig 5.2 ｜** 5 种主流激活函数及其梯度。Sigmoid → ReLU → GELU 是深度学习能"训得深"的关键演进。

### 主线故事

激活函数 σ 看似不起眼，**它的选择决定了网络能否训到 100+ 层**。

#### 激活函数演化简史

| 激活 | 公式 | 提出 | 问题 |
|---|---|---|---|
| **Sigmoid** | $\frac{1}{1+e^{-z}}$ | 1980s | 饱和 → 梯度消失 |
| **Tanh** | $\tanh(z)$ | 1990s | 仍饱和，但零中心 |
| **ReLU** | $\max(0, z)$ | 2011 | 死亡神经元 (z<0 时梯度=0) |
| **Leaky ReLU** | $\max(\alpha z, z)$ | 2013 | 缓解死亡 |
| **GELU** | $z \Phi(z)$ | 2016 | 平滑 ReLU，Transformer 默认 |
| **SiLU / Swish** | $z \cdot \sigma(z)$ | 2017 | 比 GELU 略好，Llama / Qwen 用 |
| **SwiGLU** | SiLU + gated MLP | 2020 | 当代 LLM FFN 标准 |

> **▎直觉 — 为什么 ReLU 取代了 Sigmoid？**
>
> 看 Fig 5.2(b)：Sigmoid 的梯度最大只有 0.25，且在 |z|>4 处饱和到几乎 0。深度网络反向传播时梯度要连乘 L 层 —— 0.25^20 ≈ 10⁻¹² → 梯度消失。
>
> ReLU 的梯度在 z>0 处是 1，**连乘不会衰减**。这就是 2012 年 AlexNet 用 ReLU 实现深度学习突破的关键技术之一。

#### 死亡 ReLU 与缓解

> **▎误区警告 — "ReLU 是万能的"**
>
> ReLU 在 z<0 时梯度恒为 0 → 神经元一旦被推到 z<0 区域就**永久死亡**（不再更新）。在过大学习率下，大量神经元可能死亡。
>
> 对策：
> - **Leaky ReLU**：$\max(0.01z, z)$
> - **PReLU**：α 可学习
> - **GELU / SiLU**：平滑，z<0 处仍有梯度

#### Transformer 时代的选择

当代 LLM (Llama / Qwen / DeepSeek) 几乎都用 **SwiGLU** 作为 FFN 激活：

$$\text{FFN}(\mathbf{x}) = (W_3 \cdot (\text{SiLU}(W_1 \mathbf{x}) \odot (W_2 \mathbf{x})))$$

3 个矩阵 + element-wise gate，比标准 FFN 略多参数但效果显著更好。

### 本节要点
- 激活函数的选择决定"训得深"的可能性；
- Sigmoid → ReLU 是历史性突破（梯度消失 → 不消失）；
- GELU / SiLU 是当代 LLM 主流，SwiGLU 是 FFN 标配；
- 死亡 ReLU 在大学习率下是真实问题，需要注意。

---

## 5.3 初始化：决定能否训得起来

![Fig 5.3](figures/png/fig_5_3_init.png)

**Fig 5.3 ｜** 4 种初始化对 20 层 MLP 前向激活方差的影响。Xavier/He 是"刚好"的初始化。

### 主线故事

> **▎误区警告 — "随便初始化就行"**
>
> 完全错。如果初始权重太小，每层激活都变小 → 20 层后接近 0（梯度也接近 0）→ 训不动。
> 如果初始权重太大，激活会爆炸 → NaN。
> **Xavier (2010) / He (2015) 初始化** 推导出了"恰好能让方差保持不变"的公式。

#### Xavier (Glorot) 初始化

适合 tanh、sigmoid 等对称激活：

$$\text{Var}(W_{ij}) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$

#### He (Kaiming) 初始化

适合 ReLU 类单侧激活：

$$\text{Var}(W_{ij}) = \frac{2}{n_{\text{in}}}$$

> **▎Deep Dive — 为什么 He 的方差是 Xavier 的 2 倍？**
>
> ReLU 把 z<0 部分压成 0，"杀掉一半激活"。要保持输出方差等于输入方差，**剩下的 z>0 部分的权重方差必须翻倍补偿**。这就是 He 公式分子是 2 而不是 1 的原因。

#### 实际工程

PyTorch 默认初始化：
```python
nn.Linear(d_in, d_out)        # 默认 Kaiming uniform
nn.Linear.weight.data.normal_(0, std)  # 自定义
```

> **▎例题 5.3.1 — 算一个 Transformer Linear 层的初始化**
>
> Llama-3 d~model~ = 4096，FFN intermediate = 14336。
>
> FFN 第一层 $W_1 \in \mathbb{R}^{14336 \times 4096}$ 用 He init：
> $\text{std} = \sqrt{2 / 4096} \approx 0.022$

### 本节要点
- 初始化决定深层网络能否启动训练；
- Xavier 适合 tanh/sigmoid，He 适合 ReLU 类；
- 残差连接（§5.4）+ 归一化对初始化敏感度大大降低，但**仍需正确初始化**。

---

## 5.4 归一化：让深度训得稳

![Fig 5.4](figures/png/fig_5_4_norm.png)

**Fig 5.4 ｜** BN / LN / GroupNorm / RMSNorm 的归一化轴对比。Transformer 用 LN 不用 BN 是有原因的。

### 主线故事

> **▎定义 5.4.1 — 一般归一化形式**
>
> $$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \quad y = \gamma \hat{x} + \beta$$
>
> 四种归一化的差别只在 **μ 和 σ 在哪个轴上算**。

| 归一化 | 算 μ/σ 的维度 | 适合场景 |
|---|---|---|
| **BatchNorm** | 同 channel 跨 batch 跨 spatial | 卷积视觉，大 batch |
| **LayerNorm** | 单 sample 内全部 features | Transformer (变长序列) |
| **GroupNorm** | 单 sample 内同组 channels | 视觉 + 小 batch |
| **RMSNorm** | 同 LN 但只除 √mean(x²)（不减均值） | 当代 LLM 主流 |

> **▎直觉 — 为什么 Transformer 不用 BN？**
>
> BN 依赖 batch 内统计 μ, σ：
> - 推理时只有 1 个 sample → 必须用训练时的 running mean/var → 训练/推理分布漂移
> - NLP 序列**长度可变** → batch 内不同位置统计差异巨大
> - 小 batch 时 (batch=4) μ/σ 不稳定
>
> LN 只在单 sample 内算，**完全规避以上问题**。

#### RMSNorm 的简化

LLM 时代发现 LN 的"减均值"步骤其实可省，只保留缩放：

$$\text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}}$$

省去一次减法 → 略快、效果几乎相同。Llama 系列以来成为 LLM 标配。

> **▎Deep Dive — Pre-Norm vs Post-Norm**
>
> Transformer 原始 (Vaswani 2017) 用 **Post-Norm**：`out = LN(x + F(x))`
> 当代 LLM 几乎都用 **Pre-Norm**：`out = x + F(LN(x))`
>
> Pre-Norm 训练更稳（梯度不依赖深度），但表达力略弱。结合 Layer Scale (LayerNorm + 缩放系数) 是折衷方案。

### 本节要点
- 归一化的核心：把输入压成均值 0、方差 1，再用 γ, β 学回去；
- BN 适合视觉，LN 适合序列（Transformer）；
- RMSNorm 是当代 LLM 简化版；
- Pre-Norm vs Post-Norm 是稳定性 vs 表达力的权衡。

---

## 5.5 正则化：抑制过拟合

![Fig 5.5](figures/png/fig_5_5_dropout.png)

**Fig 5.5 ｜** Dropout 训练时随机丢神经元，推理时全开。

### 主线故事

#### 三件套：Dropout + Weight Decay + Early Stopping

> **▎定义 5.5.1 — Dropout (Srivastava 2014)**
>
> 训练时每个神经元以概率 p（典型 0.1-0.5）被随机置 0；推理时不丢但输出乘 (1-p) 保持期望。
>
> 直觉：强迫模型不依赖单个特征 → 学冗余表征 → 提升泛化。

#### Weight Decay = L2 正则

$$L_{\text{total}} = L_{\text{task}} + \lambda \|\mathbf{W}\|_2^2$$

更新规则：
$$\mathbf{W} \leftarrow \mathbf{W} - \eta(\nabla L + 2\lambda \mathbf{W}) = (1 - 2\eta\lambda)\mathbf{W} - \eta\nabla L$$

每步把 W 乘 $(1 - 2\eta\lambda) < 1$ → 强制 W 不要太大。

> **▎Deep Dive — AdamW vs Adam + L2**
>
> 标准 Adam 配 L2 正则会"互相干扰"——Adam 的自适应学习率会把 L2 项也缩放，效果不准。**AdamW** (Loshchilov 2019) 把 weight decay 从 loss 解耦出来，直接乘到 W 上：
>
> ```
> W ← W - η * Adam_update(grad)  - η * λ * W
> ```
>
> 当代 LLM 训练默认用 AdamW，weight decay 典型 0.01-0.1。

#### Early Stopping

监控验证集 loss，连续 N epoch 不下降就停。**最简单的正则化方法**，免费。

#### 其他常用正则化

- **Data Augmentation**：mixup / cutout / random crop (视觉)，回译 / EDA (文本)
- **Label Smoothing**：硬标签 [0, 0, 1, 0] → 软标签 [0.01, 0.01, 0.97, 0.01]
- **Stochastic Depth**：训练时随机跳过整个层（适合 ResNet）

### 本节要点
- Dropout：训丢推全开，行为不对称；
- Weight Decay = L2，AdamW 优于 Adam + L2；
- Early Stopping 是免费的正则化；
- 数据增强 + Label Smoothing 是经典工业技巧。

---

## 5.6 可解释性：打开"黑盒"

![Fig 5.6](figures/png/fig_5_6_interp.png)

**Fig 5.6 ｜** 三类主流可解释性工具：Grad-CAM (CNN 热力图) / Integrated Gradients (像素归因) / SHAP (特征 Shapley)。

### 主线故事

模型 95% 准确不代表它 "正确"——它可能学到了**数据中的偏差**（如 X 光机的型号水印 vs 实际病变）。可解释性是把模型推到生产前的必备工具。

#### 三种工具的定位

| 工具 | 输出 | 适合 |
|---|---|---|
| **Grad-CAM** | CNN 最后 conv 层的热力图 | 视觉，定位决策区域 |
| **Integrated Gradients** | 每个输入维度的贡献分 | 通用，公理化（满足 sensitivity, completeness） |
| **SHAP** | 每个特征的 Shapley 值 | 表格 / 表格化的特征，金融/医疗 |
| **LIME** | 局部线性近似 | 任何模型 (model-agnostic) |
| **Attention Visualization** | 注意力权重 | Transformer，但**不等于因果归因** |

> **▎例题 5.6.1 — 医疗 AI 的"水印学习"事件**
>
> 2019 年研究发现一个肺炎 X 光分类器准确率 90%，但 Grad-CAM 显示它"看的是"X 光机的型号水印（不同医院的水印分布与发病率相关）。**真实测试集** 上模型完全崩溃。
>
> **教训**：高准确率 ≠ 学到正确特征。**Grad-CAM 是必查项目**。

#### 当代前沿：Mechanistic Interpretability

> **▎Deep Dive — SAE (Sparse Autoencoder) 揭示 LLM 内部**
>
> Anthropic 2024 用 Sparse Autoencoder 从 Claude 3 Sonnet 提取出**百万级可解释 features**：
> - "Golden Gate Bridge" feature → 激活时模型疯狂提到金门大桥
> - "Bug in code" feature → 提示用户检查代码
> - "Sycophantic praise" feature → 过度恭维
> - 甚至 "deception" feature → 模型在欺骗时被激活
>
> **causal intervention**：人工设置某 feature 强激活，模型行为可控变化。这是**通往 LLM 真正可解释性的路径**。

> **▎误区警告 — "Attention 不等于解释"**
>
> 很多论文把 Transformer 的 attention 权重当成"模型在关注什么"。Jain & Wallace (2019) 证明：**对同一个预测，attention 权重不唯一**（可以构造不同的 attention 分布给出相同预测）。
>
> 用 attention 做可解释要谨慎。Integrated Gradients 或 SAE 更可信。

### 本节要点
- 高准确率 ≠ 学到正确特征，可解释性是质检必备；
- Grad-CAM (视觉)、IG (通用)、SHAP (表格) 是三大工具；
- Mechanistic Interpretability + SAE 是当代前沿；
- Attention 权重 ≠ 因果归因。

---

## 本章小结

- **MLP = 线性 + 非线性 的堆叠**，反向传播 = 链式法则的工程实现；
- **激活函数演进 (Sigmoid → ReLU → GELU/SiLU/SwiGLU)** 决定了能训多深；
- **初始化 (Xavier/He)** 决定能否启动训练；
- **归一化 (BN/LN/RMSNorm)** 决定训练能否稳定；
- **正则化三件套 (Dropout/WeightDecay/EarlyStop)** 抑制过拟合；
- **可解释性** 是从研究到生产的必备质检环节。

---

## 关键术语

| 中文 | English |
|---|---|
| 感知机 / MLP | Perceptron / Multi-Layer Perceptron |
| 通用近似定理 | Universal Approximation Theorem |
| 激活函数 | Activation Function |
| ReLU / GELU / SiLU / SwiGLU | (同名) |
| 反向传播 | Backpropagation |
| 自动微分 | Autograd |
| 激活检查点 | Activation Checkpointing |
| Xavier / He 初始化 | Xavier / Kaiming Init |
| BatchNorm / LayerNorm / RMSNorm | (同名) |
| Pre-Norm / Post-Norm | (同名) |
| Dropout | Dropout |
| Weight Decay / L2 正则 | Weight Decay |
| AdamW | AdamW |
| Early Stopping | Early Stopping |
| Grad-CAM / IG / SHAP / LIME | (同名) |
| Mechanistic Interpretability | 机制可解释性 |
| SAE | Sparse Autoencoder |

---

## 延伸阅读

- Goodfellow et al. *Deep Learning* §6-§7 章
- He et al. (2015). *Delving Deep into Rectifiers* (He 初始化原始)
- Ba et al. (2016). *Layer Normalization*
- Srivastava et al. (2014). *Dropout*
- Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization* (AdamW)
- Sundararajan et al. (2017). *Integrated Gradients*
- Templeton et al. (2024). *Scaling Monosemanticity* (Anthropic SAE)
- Distill.pub *Feature Visualization* 系列

---

> **下一章预告 (§6 经典深度架构)**：你已经会"组件"了，下一章把组件拼成完整架构 —— CNN / RNN / LSTM / GNN / 对比学习。
