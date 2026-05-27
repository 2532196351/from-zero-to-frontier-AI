# 第 12 章 · 生成模型理论：VAE、GAN、Flow 与 Diffusion

> **一句话**：生成模型的目标是**从分布 p(x) 中采样**。VAE / GAN / Flow / Diffusion 是四种实现方式——它们的差别不是"哪个对哪个错"，而是"质量、速度、似然、可控性这四个指标各自怎么取舍"。

---

## 学习目标

读完本章你应当能：

- **L1** 用一张表区分四类生成模型的架构、损失、采样速度、似然计算能力；
- **L2** 推导 VAE 的 ELBO 并解释 reparameterization trick 为什么必须；
- **L3** 推导 GAN 的 minimax 目标，并解释 mode collapse 为什么发生；
- **L4** 解释 Normalizing Flow 为什么需要可逆架构，以及"change of variables"公式的代价；
- **L5** 在 SDE / ODE / Flow Matching 三种视角下统一理解 Diffusion 模型；
- **L6** 评估"为什么 Stable Diffusion / Sora / Suno 都基于 Diffusion 而非 GAN"。

## 本章导读

如果你只用一句话总结生成模型领域 2014-2024 这 10 年的演化，那就是：

> **GAN（2014）打开生成大门 → VAE（2014）给概率框架 → Flow（2015）追求精确似然 → Diffusion（2020）以质量碾压一切 → Flow Matching（2023）统一视角**。

本章按这条历史脉络展开，但**不是按"先 GAN 后 Diffusion"教**——而是按"难度/抽象层级"教：
- §12.1 先建立四大家族的统一对比；
- §12.2 VAE（最直观的概率模型）；
- §12.3 GAN（最早出圈的方法，理解 minimax）；
- §12.4 Flow（精确似然的代价）；
- §12.5 Diffusion + Flow Matching（当代 SOTA）；
- §12.6 蒸馏加速（让 Diffusion 实用化）。

每节都用"**直觉 → 数学 → 工程权衡**"三段走。**严格证明都下沉到 ▎Deep Dive**。

## 前置知识 Checklist

- [ ] §2.4 概率分布、KL 散度（贯穿全章）；
- [ ] §2.3 链式法则（VAE reparam、Flow 雅可比都用到）；
- [ ] §5 神经网络基础；
- [ ] §6.5 自监督学习（对比学习视角有帮助）；
- [ ] 微分方程基础（SDE/ODE 视角需要，可跳过）。

---

## 12.1 四大家族总览：不是替代，是权衡

![Fig 12.1](figures/png/fig_12_1_four_families.png)

**Fig 12.1 ｜** 四类生成模型在架构、目标、质量、速度、似然能力上的对比。

### 主线故事

> **▎定义 12.1.1 — 生成模型 (Generative Model)**
>
> 一个生成模型 $p_\theta(x)$ 学习数据分布 $p_{\text{data}}(x)$。"生成"指能从 $p_\theta$ 中**采样**新的样本 $x_{\text{new}}$，使得它"看起来像"真实数据。

#### 四种模型的核心区别

| | VAE | GAN | Flow | Diffusion |
|---|---|---|---|---|
| **学的是** | 编码 + 重建 + 正则 | G 骗过 D | 可逆映射 | 去噪过程 |
| **训练目标** | ELBO (下界) | minimax | 精确 log-likelihood | ε prediction MSE |
| **采样速度** | 1 步 | 1 步 | 慢 (逐层) | 慢 → 蒸馏可达 1 步 |
| **似然计算** | 下界 (近似) | **无** | **精确** | 下界 (近似) |
| **样本质量** | 糊 | 锐但 mode collapse | 中 | **顶级** |
| **训练稳定性** | 稳 | 不稳 | 稳 | 稳 |

> **▎直觉 — 把它们想象成不同的"画师风格"**
>
> - **VAE**：用模糊水彩画——能保证覆盖所有题材，但每张都不够锐利；
> - **GAN**：用油画刀——能画出极其锐利的细节，但容易反复画同一个主题（mode collapse）；
> - **Flow**：用精确的几何画板——每一笔都可数学推导，但要在每一笔都满足可逆约束，下笔很慢；
> - **Diffusion**：用反复修订的素描——先在画纸上洒满噪点，再一遍一遍擦掉，最后得到清晰图像。质量碾压前面三种。

#### 历史脉络

> **▎历史 12.1.1 — 10 年生成模型简史**
>
> - **2014.6** Goodfellow et al. 发表 *GAN* —— 开启对抗训练时代
> - **2014.12** Kingma & Welling 发表 *VAE* —— 给生成模型提供严格概率框架
> - **2015** Dinh et al. 发表 *NICE* —— Normalizing Flow 起步
> - **2018** Karras et al. *StyleGAN* —— GAN 质量巅峰
> - **2020.6** Ho et al. *DDPM* —— Diffusion 复兴
> - **2022** *Stable Diffusion* 开源 —— Diffusion 在产业爆发
> - **2023** Lipman et al. *Flow Matching* —— 统一 Diffusion 与 Flow
> - **2024** *Sora* 用 DiT + Flow Matching 做视频生成

#### 选型指南

| 你的需求 | 推荐 |
|---|---|
| 异常检测（需要精确似然） | Flow |
| 实时游戏/AR（< 30ms） | GAN 或蒸馏 Diffusion |
| 高质量图/视频/音乐 | **Diffusion + Flow Matching** |
| 数据压缩 + 表征学习 | VAE |
| 数据隐私 (DP-SGD) | VAE 或 GAN |
| 科学发现（分子/蛋白） | Diffusion (RFdiffusion) 或 Flow |

### 本节要点
- 四种生成模型不是替代关系，是**指标权衡**；
- Diffusion 在样本质量上 2024 年仍是 SOTA；
- 选型时先问：需要精确似然吗？需要 < 30ms 延迟吗？
- Flow Matching 让 Diffusion 和 Flow 在数学上统一。

---

## 12.2 VAE：用变分推断学潜空间

![Fig 12.2](figures/png/fig_12_2_vae.png)

**Fig 12.2 ｜** VAE 架构：x → encoder → z → decoder → x。ELBO = 重建项 - KL 正则。

### 主线故事

VAE 的核心思想很优雅：**世界是高维的（图像），但生成它的"潜在因素"通常是低维的（光照、姿态、风格）**。VAE 学一个 encoder 把 x 压成低维 z，再学一个 decoder 从 z 重建 x。

#### 形式化目标：ELBO

直接最大化 $\log p_\theta(x) = \log \int p_\theta(x, z) dz$ 是难的（积分难算）。变分推断的策略：**最大化 $\log p(x)$ 的下界**。

> **▎定理 12.2.1 — ELBO (Evidence Lower BOund)**
>
> $$\log p_\theta(x) \geq \mathbb{E}_{z \sim q_\phi(z|x)}[\log p_\theta(x|z)] - D_{KL}(q_\phi(z|x) \| p(z))$$
>
> 两项的物理意义：
> - **第一项**（重建项）：encoder 编码后能解回原 x 的概率
> - **第二项**（KL 正则）：迫使 q(z|x) 接近先验 p(z) = N(0, I)

> **▎直觉 — ELBO 在干什么**
>
> 想象你在做"图片压缩"实验：
> - 重建项说："压缩-解压后图片要尽量还原"（codec 应该 lossless）；
> - KL 项说："压缩后的码（z）必须服从标准正态分布"（这样你可以从 N(0, I) 采样新码 → 生成新图）。
>
> 这两个目标是**对抗**的：太追求重建 → z 失去结构；太追求 KL → 重建糊。β-VAE 用 β 系数控制权衡。

#### Reparameterization Trick

VAE 实现的关键技巧：从 $q_\phi(z|x) = N(\mu, \sigma^2)$ 采样会**阻断梯度**，因为采样不可导。解决：

> **▎公式 12.2.2 — Reparameterization Trick**
>
> 不直接采样 $z \sim N(\mu_\phi, \sigma_\phi^2)$，而是：
>
> 1. 从 $\epsilon \sim N(0, I)$ 采样（无参数）
> 2. 设 $z = \mu_\phi + \sigma_\phi \odot \epsilon$（梯度可通过 $\mu_\phi, \sigma_\phi$ 流回 encoder）

> **▎例题 12.2.1 — 手算 reparam trick 一步**
>
> Encoder 输出 $\mu = 0.5, \sigma = 0.3$。从 $\epsilon \sim N(0, 1)$ 采到 $\epsilon = 1.2$。
>
> 则 $z = 0.5 + 0.3 \times 1.2 = 0.86$。
>
> Decoder 用 $z = 0.86$ 重建 $\hat{x}$，损失 L 对 $\mu, \sigma$ 的偏导：
> $\frac{\partial L}{\partial \mu} = \frac{\partial L}{\partial z}$, $\frac{\partial L}{\partial \sigma} = \frac{\partial L}{\partial z} \cdot 1.2$
>
> 梯度顺利反传到 encoder。**这是 VAE 能用 SGD 训练的核心**。

#### VAE 在 LLM 时代的角色

VAE 单独看可能不再"性感"，但它的思想在两个地方仍然核心：
- **Stable Diffusion 的 VAE**：把图像压到 latent 空间，然后在 latent 上做 Diffusion（节省 8× 算力）
- **RL 中的 Variational Methods**：把 ELBO 用作 policy entropy 正则

> **▎Deep Dive — Posterior Collapse**
>
> VAE 训练时常见问题：KL 项把 $q(z|x)$ 压成与 $p(z)$ 几乎一样 → decoder **忽略 z**，从噪声直接生成"平均图像"。叫 **posterior collapse**。
>
> 对策：
> 1. KL warmup：训练初期 KL 权重设小，后期增大
> 2. β-VAE 的 β < 1 配置
> 3. 用强结构 decoder（如 PixelCNN），强制使用 z

> **▎误区警告 — "VAE 生成图像糊是因为 MSE 损失"**
>
> 部分对。但深层原因是 **ELBO 对应 mode-covering** 的 KL（KL(q‖p)），它倾向"覆盖所有 mode 但糊一点"。即使你换成 perceptual loss，VAE 风格仍然偏 covering。GAN 是 mode-seeking（KL(p‖q) 方向），所以"锐但漏"。

### 本节要点
- VAE 用 ELBO 训练 encoder + decoder；
- Reparam trick 让 SGD 能反向传播过随机采样；
- 重建项 vs KL 正则的权衡决定样本质量；
- 在 Stable Diffusion 时代，VAE 作为 latent 压缩器仍核心。

---

## 12.3 GAN：从对抗博弈学生成

![Fig 12.3](figures/png/fig_12_3_gan.png)

**Fig 12.3 ｜** GAN 三件事：(a) G 和 D 双玩家 minimax；(b) 训练 loss 震荡；(c) Mode collapse 只覆盖部分模态。

### 主线故事

2014 年 Ian Goodfellow 在酒吧聊天时想到 GAN：**让两个网络互相博弈，一个造假，一个鉴定**。这个 idea 后来定义了整个生成模型领域 6 年。

#### 形式化：双玩家 minimax

> **▎定义 12.3.1 — GAN 的 minimax 目标**
>
> $$\min_G \max_D \; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$
>
> - **Discriminator D**：试图最大化 V（把 real 和 fake 区分开）
> - **Generator G**：试图最小化 V（骗过 D，让它把 fake 当 real）

#### Nash 均衡

> **▎定理 12.3.1 — GAN 的最优解**
>
> 当 G 学到 $p_g = p_{\text{data}}$ 时，最优 D 是 $D^*(x) = \frac{1}{2}$（无法区分），此时 $V(D^*, G^*) = -\log 4 \approx -1.39$。
>
> 这就是 Nash 均衡。**问题是**：实际训练几乎从来达不到这个理想点。

#### 为什么 GAN 难训练

> **▎直觉 — GAN 训练的恶性循环**
>
> 想象一个伪钞贩子（G）和警察（D）：
> 1. 警察一开始没经验 → 容易区分（D loss 低）→ G 学不到东西
> 2. G 试着模仿 → 警察学得更快
> 3. 警察学到"识破 G 当前所有伪钞"→ G 收不到有用梯度
> 4. G 必须**找到警察盲区**（mode collapse） → 反复生成同样的图骗过警察
> 5. 警察学到了 → 又轮到 G 找新盲区
>
> 整个过程像两只猫追自己尾巴，**永远转**。

#### Mode Collapse 的本质

> **▎定义 12.3.2 — Mode Collapse**
>
> Generator 学会只覆盖数据分布的少数 mode，忽略其他。Fig 12.3(c) 显示真实数据有 8 个 mode，GAN 样本只覆盖 2 个。
>
> 原因：minimax 的纳什均衡不唯一，G 容易卡在"覆盖部分 mode 也能骗过 D"的局部最优。

#### GAN 的现代变体

| 变体 | 改进点 |
|---|---|
| **DCGAN** (2015) | 标准化卷积架构 |
| **WGAN** (2017) | 用 Wasserstein 距离替代 JS，缓解梯度消失 |
| **Progressive GAN** (2017) | 从低分辨率逐步增长到 1024×1024 |
| **StyleGAN / -2 / -3** (2018-21) | AdaIN 注入风格，质量巅峰 |
| **Big-GAN** (2018) | 大 batch + 类条件生成 |
| **VQ-GAN** (2021) | 离散 codebook，是后续 latent diffusion 的前身 |

> **▎Deep Dive — WGAN 的数学突破**
>
> 标准 GAN 用 KL/JS 散度，当 p~g~ 和 $p_{\text{data}}$ 不重叠时，散度饱和（梯度消失）。
>
> WGAN (Arjovsky 2017) 改用 **Wasserstein-1 距离** (Earth Mover's Distance)：
>
> $$W_1(p, q) = \sup_{\|f\|_L \leq 1} \mathbb{E}_p[f(x)] - \mathbb{E}_q[f(x)]$$
>
> 即使两分布不重叠，W~1~ 仍能给出有意义的梯度。代价是 D（更名 critic）必须满足 1-Lipschitz 约束（用 weight clipping 或 gradient penalty 强制）。

> **▎误区警告 — GAN 死了吗？**
>
> 2020 后 Diffusion 在质量上碾压 GAN，但 GAN **没死**：
> - 实时应用（< 30ms）：GAN 仍是首选
> - StyleGAN3 在人脸合成的精细度仍胜 Diffusion
> - GAN 思想活在 **adversarial loss** 里（如 Stable Diffusion 的 latent 训练用 LPIPS + adversarial）

### 本节要点
- GAN = D 与 G 的双玩家 minimax；
- Nash 均衡理论上存在，实际难达；
- Mode collapse + 训练不稳定是核心痛点；
- WGAN 用 Wasserstein 距离缓解；GAN 没死，活在 real-time 应用与 adversarial loss 中。

---

## 12.4 Normalizing Flow：精确似然的代价

![Fig 12.4](figures/png/fig_12_4_flow.png)

**Fig 12.4 ｜** Flow 是一串可逆变换的复合：z (简单) ↔ x (复杂)。通过 change of variables 公式得到精确 log-likelihood。

### 主线故事

VAE 给的是似然下界，GAN 完全不给似然。**如果你需要精确 $\log p(x)$**（异常检测、贝叶斯推断、信息论分析），就需要 **Normalizing Flow**。

#### 核心：可逆变换 + 雅可比

> **▎定理 12.4.1 — Change of Variables 公式**
>
> 设 $f: \mathcal{Z} \to \mathcal{X}$ 是可逆变换，$z \sim p_Z(z)$。则 $x = f(z)$ 的密度：
>
> $$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det \frac{\partial f^{-1}}{\partial x}\right|$$
>
> 多层 flow 时取 log 加起来。

> **▎直觉 — 雅可比行列式衡量"体积变化"**
>
> 把 z 空间想象成橡皮泥，f 把它揉成 x 空间。如果 f 在某点把橡皮泥拉伸 2 倍 → 该点密度减半（同样质量分布到更大体积）→ 雅可比行列式 = 2。
>
> 公式补这一项 |det J|，让概率守恒。

#### 设计可逆架构的难题

要让 flow 实用，每个 f~k~ 必须满足：
1. **可逆**：能从 x 算回 z
2. **雅可比可计算**：det J 不能用 $O(n^3)$ 算法（高维不可行）

常用技巧：
- **Coupling layers** (RealNVP, Glow)：把维度切两半，一半不变、另一半被另一半参数化。雅可比是三角矩阵，det 直接对角线乘积
- **Autoregressive flows** (MAF, IAF)：用自回归结构，雅可比天然三角
- **Continuous flows** (FFJORD)：用 ODE 定义连续 flow，雅可比变成 trace

> **▎例题 12.4.1 — Affine Coupling 设计**
>
> 把 $z = (z_a, z_b)$ 切两半。设
> - $x_a = z_a$（不变）
> - $x_b = z_b \odot \exp(s(z_a)) + t(z_a)$（被 z~a~ 缩放 + 平移）
>
> 其中 s, t 是任意神经网络。
>
> **可逆性**：
> $z_a = x_a$
> $z_b = (x_b - t(x_a)) \odot \exp(-s(x_a))$
>
> **雅可比**：
> $\det J = \exp(\sum_i s_i(z_a))$（对角线乘积）
>
> 简洁、可微、O(n) 计算。多层叠加得到强表达力。

#### Flow vs Diffusion 的关系

2023 年发现：**Diffusion 模型就是无限层的 continuous flow**（这是 Flow Matching 论文的关键洞察）。所以 Flow 不是过时技术，而是 Diffusion 的"显式参数化"版本。

> **▎Deep Dive — Flow 在科学计算中**
>
> 物理/化学中需要精确似然的场景，Flow 仍然是首选：
> - **分子动力学**：玻尔兹曼分布采样 (Noé et al. 2019)
> - **格点 QCD**：(Albergo et al. 2019)
> - **天体物理**：(Cranmer 2020 SBI)
>
> 这些场景下 "我的样本的概率密度是多少" 是核心问题，Diffusion 的近似似然不够。

> **▎误区警告 — Flow 慢，是因为可逆约束**
>
> Flow 每一层都要保证可逆 + 雅可比可算 → 表达力受限 → 需要堆**很多层** → 慢。这是 Flow 没像 Diffusion 那样在图像生成上爆发的根本原因。

### 本节要点
- Flow 通过 change of variables 给出**精确**似然；
- 可逆架构（coupling, autoregressive）是设计难点；
- Diffusion 是无限层 Continuous Flow 的特例；
- Flow 在分子动力学、天体物理等需要精确似然的领域不可替代。

---

## 12.5 Diffusion：当代生成模型的 SOTA

![Fig 12.5](figures/png/fig_12_5_diffusion.png)

**Fig 12.5 ｜** Diffusion 模型的三种数学视角：SDE / ODE / Flow Matching。

### 主线故事

2020 年 DDPM (Denoising Diffusion Probabilistic Models, Ho et al.) 让 Diffusion 真正起飞。核心思想反直觉地简单：

> **正向过程**：往图像里逐步加噪，加到 T=1000 步后变成纯高斯噪声
> **反向过程**：训练一个神经网络学"从噪声里一步步去噪"
> **采样时**：从纯噪声开始，反向走 1000 步 → 生成图像

#### 三个等价视角

**视角 1: SDE (Stochastic Differential Equation)** —— Song & Ermon 2021

正向 SDE：
$$dx = f(x, t)\,dt + g(t)\,dW_t$$

反向 SDE（用于采样）：
$$dx = [f(x,t) - g(t)^2 \nabla_x \log p_t(x)]\,dt + g(t)\,d\bar{W}_t$$

**score**: $\nabla_x \log p_t(x)$ 是关键——它指向"最可能是真实数据的方向"。神经网络拟合的就是这个 score。

**视角 2: ODE (Probability Flow ODE)** —— 同论文

去掉随机项，只用确定性 ODE：
$$dx = \left[f(x,t) - \tfrac{1}{2}g(t)^2 \nabla_x \log p_t(x)\right]\,dt$$

优势：可用高阶 ODE 求解器（DDIM, DPM-Solver），50 步达到 1000 步 SDE 的质量。

**视角 3: Flow Matching** —— Lipman 2023

直接学一个**速度场** $v_\theta(x, t)$，目标是匹配 noise → data 的"理想速度场":
$$L_{FM} = \mathbb{E}_{t, x_t}\|v_\theta(x_t, t) - u_t(x_t)\|^2$$

不需要 score 概念，数学更直观，工程更简单。**Sora 和 Stable Diffusion 3 都用 Flow Matching**。

> **▎直觉 — 三视角是一回事**
>
> 想象你站在山顶想下山：
> - **SDE 视角**：每步沿"梯度 + 随机噪声"走 → 像醉酒下山
> - **ODE 视角**：每步只沿梯度走 → 像清醒下山
> - **Flow Matching 视角**：直接画从山顶到山脚的"理想路径"，让网络拟合每点的速度 → 像跟着 GPS 走
>
> 三个视角在数学上等价，但工程实现各有便利。

#### Diffusion 的简化训练目标

虽然推导复杂，**实际训练目标极其简单**：

> **▎公式 12.5.1 — DDPM 训练损失**
>
> $$L_{simple} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$
>
> 其中 $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon$（加噪后的 x）。
>
> **网络输出**：在时刻 t 的 x~t~ 中加进去的那个 ε。**就是普通的 MSE 回归**。

> **▎例题 12.5.1 — Diffusion 训练的 5 行代码**
>
> ```python
> for x0 in dataloader:
>     t = randint(0, T)                      # 随机时间步
>     eps = randn_like(x0)                   # 随机噪声
>     xt = sqrt(a_bar[t])*x0 + sqrt(1-a_bar[t])*eps  # 加噪后
>     loss = mse_loss(model(xt, t), eps)     # 让模型预测 eps
>     loss.backward(); optimizer.step()
> ```
>
> 训练就这 5 行。**令人难以置信地简单**。复杂度全在反向采样阶段。

#### 采样阶段：1000 步太慢

DDPM 原始采样要 1000 次 forward pass = 30 秒/张图（A100）。这是 Diffusion 一开始没有产业化的核心原因。

解决方案的演进（见 §12.6）：
- DDIM (2020)：50 步达到 DDPM 1000 步的质量
- DPM-Solver (2022)：20 步
- Progressive Distillation (2022)：8 步
- Consistency Model (2023)：4 步
- LCM / SDXL Turbo (2023)：**1 步**

> **▎Deep Dive — Latent Diffusion 的工程突破**
>
> Stable Diffusion (Rombach 2022) 的关键 trick：**不直接在 pixel 上做 Diffusion，而是先用 VAE encoder 压到 8× 小的 latent 上做 Diffusion**。
>
> - 训练算力 / 推理算力都减 64×
> - 生成 512×512 图像 → 实际只在 64×64 latent 上 diffuse
> - 最后 decoder 上采样到 512×512
>
> 这就是 **Latent Diffusion**。所有商用 text-to-image 都基于这架构。

### 本节要点
- Diffusion = 正向加噪 + 反向去噪；
- 训练就是 MSE 预测噪声，简单到 5 行代码；
- 三种数学视角（SDE / ODE / Flow Matching）等价；
- Stable Diffusion 的 Latent Diffusion 是产业化关键。

---

## 12.6 蒸馏与加速：从离线到实时

![Fig 12.6](figures/png/fig_12_6_distillation.png)

**Fig 12.6 ｜** Diffusion 蒸馏路线：1000 步 → 50 步 → 8 步 → 4 步 → 1 步。速度 ×1000。

### 主线故事

Diffusion 的"采样慢"曾是它的最大短板。蒸馏 + 求解器加速这两年解决了大半。

#### 加速三种路线

**路线 1: 更好的 ODE 求解器**

把 Diffusion 看成 ODE，用高阶求解器（Runge-Kutta 4 阶等）。代表 DPM-Solver。**不改模型，只改采样**。

| 求解器 | 步数 | FID |
|---|---|---|
| Euler (DDIM) | 50 | 2.8 |
| DPM-Solver-2 | 20 | 2.9 |
| DPM-Solver++ | 10 | 3.1 |

**路线 2: Progressive Distillation** (Salimans 2022)

让"学生"模型学"教师"模型 2 步走 1 步的轨迹。迭代蒸馏：1000 → 500 → 250 → ... → 1 步。

> **▎例题 12.6.1 — 蒸馏一步走两步**
>
> 教师网络从 x~t~ → x~t-1~ → x~t-2~（两步），学生网络要直接从 x~t~ → x~t-2~（一步）：
>
> $L_{distill} = \|\text{student}(x_t, t) - \text{teacher}_{2-step}(x_t, t)\|^2$
>
> 蒸完后学生本身可以做新一轮的"教师"，再蒸出更快的学生。**Log~2~(1000) ≈ 10 轮蒸馏 → 1 步**。

**路线 3: Consistency Model** (Song 2023)

直接训练一个**一步映射** $f_\theta(x_t, t) \to x_0$，要求"任意时间步的 x~t~ 映射到同一个 x~0~"（consistency）。一步出图。

| 方法 | 训练步数 | 推理步数 |
|---|---|---|
| Consistency Distillation | 标准 | 1-4 |
| LCM (Latent Consistency Model) | 中等 | 1-2 |
| SDXL Turbo | 中等 + adversarial | **1 步** |

#### 质量与速度的 Pareto 前沿

> **▎误区警告 — "蒸馏后质量就不行了"**
>
> 早期蒸馏确实有 5-10% 质量下降，但 2024 年的 LCM-LoRA、Turbo 等已经把差距缩到 <2%。**实时性能 + 仅小幅质量损失** 让这些方法成为产品首选。

#### 未来方向

- **One-step Flow Matching**：训练时就直接学单步
- **Speculative Decoding for Diffusion**：类比 LLM 的预测采样
- **Architecture innovation**：DiT (Diffusion Transformer) → Sora
- **3D / 视频 / 4D Diffusion**：把 Diffusion 推广到时空

> **▎Deep Dive — 为什么 Sora 用 Flow Matching 不用 DDPM？**
>
> Sora (OpenAI 2024) 的技术报告关键点：
> 1. **Diffusion Transformer (DiT)** —— 把 U-Net 换成 Transformer
> 2. **Flow Matching** —— 用速度场目标而非噪声目标
> 3. **Patch-based spatiotemporal tokenization** —— 视频切成时空 patch，类比 ViT
>
> Flow Matching 的优势：(a) 训练 loss 更稳定；(b) 直接学到连续轨迹，少步采样更优雅；(c) 数学更通用，能处理变长输入。

### 本节要点
- 求解器加速、Progressive Distillation、Consistency Model 三条路；
- LCM / Turbo 让 Diffusion 单步生成实用化；
- Sora、Stable Diffusion 3 用 Flow Matching 替代 DDPM 目标；
- 质量-速度 Pareto 前沿被持续推进。

---

## 本章小结

读完本章你应该带走的 7 件事：

1. **四类生成模型不是替代关系，是指标权衡**：VAE 糊但稳；GAN 锐但崩；Flow 准但慢；Diffusion 质量王者；
2. **VAE 用 ELBO 学潜空间**，reparam trick 让 SGD 可行，在 Stable Diffusion 中仍核心；
3. **GAN 用 minimax 博弈**，Nash 均衡难达，mode collapse 是顽疾，没死活在 real-time 应用；
4. **Flow 用 change of variables 给精确似然**，可逆架构是设计难点，科学计算不可替代；
5. **Diffusion = 加噪 + 去噪**，训练 5 行代码，SDE/ODE/Flow Matching 三视角等价；
6. **Latent Diffusion 让 Diffusion 产业化**，64× 算力节省；
7. **蒸馏 + 求解器加速让 Diffusion 单步采样**，Pareto 前沿被持续推进。

---

## 关键术语

| 中文 | English | 章节 |
|---|---|---|
| 生成模型 | Generative Model | §12.1 |
| 隐变量模型 | Latent Variable Model | §12.2 |
| 变分自编码器 | Variational Autoencoder (VAE) | §12.2 |
| ELBO | Evidence Lower BOund | §12.2 |
| 重参数化 | Reparameterization Trick | §12.2 |
| Posterior Collapse | 后验崩塌 | §12.2 |
| β-VAE | Beta-VAE | §12.2 |
| 对抗生成网络 | Generative Adversarial Network (GAN) | §12.3 |
| Generator / Discriminator | G / D | §12.3 |
| Minimax | Minimax | §12.3 |
| Nash 均衡 | Nash Equilibrium | §12.3 |
| Mode Collapse | 模式崩塌 | §12.3 |
| WGAN | Wasserstein GAN | §12.3 |
| StyleGAN | StyleGAN | §12.3 |
| Normalizing Flow | 标准化流 | §12.4 |
| Change of Variables | 变量替换公式 | §12.4 |
| Coupling Layer | 耦合层 | §12.4 |
| RealNVP / Glow | RealNVP / Glow | §12.4 |
| Continuous Flow | 连续流 (FFJORD) | §12.4 |
| Diffusion | 扩散模型 | §12.5 |
| DDPM / DDIM | DDPM / DDIM | §12.5 |
| Score | $\nabla_x \log p(x)$ | §12.5 |
| Score-Based Model | 基于得分的模型 | §12.5 |
| SDE / ODE 视角 | SDE / ODE View | §12.5 |
| Flow Matching | 流匹配 | §12.5 |
| Latent Diffusion | 隐空间扩散 | §12.5 |
| DiT | Diffusion Transformer | §12.5, §12.6 |
| Progressive Distillation | 渐进蒸馏 | §12.6 |
| Consistency Model | 一致性模型 | §12.6 |
| LCM | Latent Consistency Model | §12.6 |
| SDXL Turbo | SDXL Turbo | §12.6 |

---

## 延伸阅读

### 必读
- Kingma & Welling (2014). *Auto-Encoding Variational Bayes*. ICLR. —— VAE 原始
- Goodfellow et al. (2014). *Generative Adversarial Nets*. NeurIPS. —— GAN 原始
- Ho et al. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS. —— DDPM
- Song et al. (2021). *Score-Based Generative Modeling through SDEs*. ICLR.

### 当代经典
- Rombach et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models* (Stable Diffusion). CVPR.
- Lipman et al. (2023). *Flow Matching for Generative Modeling*. ICLR.
- Song et al. (2023). *Consistency Models*. ICML.
- Peebles & Xie (2023). *Scalable Diffusion Models with Transformers* (DiT). ICCV.

### 应用与系统
- OpenAI Sora Technical Report (2024) —— 视频生成
- Stable Diffusion 3 Technical Report (2024)
- Sauer et al. (2023). *Adversarial Diffusion Distillation* (SDXL Turbo)

### 深度教材
- Murphy, *Probabilistic Machine Learning Vol 2* (2023) §20-21 章
- Yang Song's blog: *Generative Modeling by Estimating Gradients of the Data Distribution* —— 最佳 Diffusion 数学导论

---

> **下一章预告 (§13 强化学习与具身智能)**：你已经学完了大部分"模型学什么"的章节。下一章是**"模型在交互中学什么"**——MDP、Q-Learning、Policy Gradient、世界模型、Sim-to-Real。这是 AlphaGo、机器人、RLHF 的共同数学基础。
