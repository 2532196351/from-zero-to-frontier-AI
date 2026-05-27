# 第 8 章 · 大模型训练、微调与对齐

> **一句话**：第 7 章告诉你 Transformer 怎么工作。这一章告诉你**怎么把一个会"预测下一个 token"的语言模型，训成一个能听人话、会拒绝有害请求、还能在数学/代码上做多步推理的助手**。

---

## 学习目标

读完本章你应当能：

- **L1** 区分 **预训练 / SFT / 奖励建模 / RLHF / 推理后训练** 五个阶段，并说出每阶段解决的是上一阶段哪个具体局限；
- **L2** 推导 RLHF (PPO) 与 DPO 的损失函数，并解释 DPO 为什么不需要奖励模型与 Value 网络；
- **L3** 实现 LoRA 微调的参数更新规则，并估算 r=8 时 7B 模型可训练参数量；
- **L4** 区分 LoRA / QLoRA / Adapter / Prefix-tuning 四类 PEFT 方法的"参数加在哪里"；
- **L5** 描述 o1 / DeepSeek-R1 等推理模型的训练 recipe：可验证任务 + RL；
- **L6** 评估一份指令数据集的质量（多样性 / 难度 / 安全性）。

## 本章导读

预训练让 LLM 学会了**世界知识**和**语言**，但它原生形态是这样的：
- 你输入 `"中国的首都是"`，它会"续写" `"北京。这座城市位于⋯⋯"`
- 你输入 `"请帮我写邮件"`，它可能续写 `"请帮我写邮件这种事很烦人，让我想想⋯⋯"`

—— **它不会"跟随指令"**。从这一步到 ChatGPT 那种"听话的助手"，要经过 4 个后训练阶段（Fig 8.1）：

1. **SFT** (Supervised Fine-Tuning)：用人写好的"问-答"对教会它指令格式；
2. **奖励建模** (RM)：用人类偏好对训练一个能"打分"的小模型；
3. **RLHF / DPO**：用 RM 反馈 / 偏好对，把人类喜好嵌入 Policy；
4. **推理后训练**：在可自动验证的任务上做 RL，解锁多步推理（o1 路线）。

本章按这 5 阶段（含预训练数据）展开。每一节都给"为什么这一步"、"怎么做"、"工程坑在哪"。**所有方法都不需要你重新预训练 LLM** —— 你将看到，70B 模型用单卡 48GB GPU + LoRA 就能微调（§8.4）。

## 前置知识 Checklist

- [ ] §7 全章 Transformer（attention, KV cache, scaling laws）；
- [ ] §2.4 概率分布 + KL 散度（贯穿 RLHF / DPO）；
- [ ] §3 优化（理解 PPO 的 clipping 与信任域）；
- [ ] §4 监督学习 + 交叉熵损失。

---

## 8.1 训练 5 阶段总览：每阶段解决什么问题

![Fig 8.1](figures/png/fig_8_1_four_stages.png)

**Fig 8.1 ｜** 大模型训练 5 阶段：每阶段解决前一阶段的局限。90% 算力在阶段 ①，5% 在 ④，剩 5% 在 ②③⑤。

### 主线故事

> **▎定义 8.1.1 — 训练阶段术语**
>
> - **预训练 (Pre-training)**：在无标注海量文本上跑 next-token prediction
> - **SFT (Supervised Fine-Tuning)**：在人写的 (prompt, completion) 对上微调
> - **奖励建模 (Reward Modeling)**：训一个能给 (prompt, response) 打分的小 LLM
> - **RLHF (RL from Human Feedback)**：用 RM 当奖励，PPO 微调主模型
> - **DPO (Direct Preference Optimization)**：跳过 RM，直接从偏好对学
> - **推理后训练 (Reasoning RL)**：在可验证任务上做 RL，解锁 CoT 推理

#### 五阶段各自解决的局限

| 阶段 | 上阶段的局限 | 本阶段的解决方式 |
|---|---|---|
| ① 预训练 | 没语言模型 | 学语法 + 世界知识 |
| ② SFT | 只会续写，不跟随指令 | 学指令-响应格式 |
| ③ RM | SFT 无法识别"好" vs "更好" | 编码人类偏好 |
| ④ RLHF/DPO | RM 不参与生成 | 把偏好嵌入 Policy |
| ⑤ Reasoning RL | 偏好对齐 ≠ 数学/代码对 | 自动可验证奖励 |

> **▎直觉 — 五阶段 = 教徒弟开餐厅**
>
> ① 预训练 = 让徒弟先在家自学 10 年烹饪书 (世界知识)；
> ② SFT = 拿你的招牌菜 1000 道菜谱手把手教 (指令格式)；
> ③ RM = 找 100 个食客来打分，训一个"小食客模型"；
> ④ RLHF = 让徒弟反复做菜，用"小食客"打分迭代改进；
> ⑤ Reasoning RL = 给徒弟一本"米其林评判标准"，让他自学怎么按标准复盘。

> **▎例题 8.1.1 — 算一个完整训练成本**
>
> 假设训练一个 70B 模型：
> - 预训练：15T tokens × 6 FLOP/token/param × 70B params ≈ 6.3 × 10²⁴ FLOPs
>   在 H100 上 (1 PFLOP/s × 0.4 util) ≈ 5 × 10⁵ GPU-hours ≈ **\$2,500,000**
> - SFT：1M samples × 1024 tokens × 6 × 70B ≈ 4.3 × 10²⁰ FLOPs ≈ **\$170**
> - RM：训一个 70B RM，类似量级 ≈ **\$340**
> - RLHF：32k rollouts × 复杂度 ≈ 10²¹ FLOPs ≈ **\$400**
>
> **总成本 ≈ \$2.5M，其中预训练占 99.97%**。这就是为什么开源社区基本只做 ②③④——重新预训练几乎不可能。

> **▎误区警告 — "继续预训练" vs "SFT"**
>
> 两者都用大量数据微调底座，但目标不同：
> - **继续预训练**：用更多 next-token loss，扩展知识（如：注入医学文献）
> - **SFT**：在 (prompt, completion) 对上微调，学交互格式
>
> 工程上：继续预训练用 `prompt+completion` 的全 token loss；SFT 用 `loss mask`（§8.2 详讲）。混用会让模型"学错东西"。

### 本节要点
- 5 阶段每一步都解决前一步的具体局限；
- 预训练占 99%+ 算力，后训练成本几乎可忽略；
- "继续预训练" ≠ "SFT"，区别在 loss mask；
- 当代趋势：**重叠**这些阶段（如 SFT + DPO 联合训练）。

---

## 8.2 预训练数据：90% 工作量在这里

![Fig 8.2](figures/png/fig_8_2_data_pipeline.png)

**Fig 8.2 ｜** 数据清洗漏斗 250TB → 10T tokens，约 96% 被丢弃。质量阈值是核心调参。

### 主线故事

LLM 团队常说："**Garbage In, Garbage Out**"——预训练数据质量决定模型上限。从 Common Crawl 的 250TB 原始数据，到最终 10-15T high-quality tokens，要经过 5 道过滤：

#### 步骤 1: 语言识别 + 去重

> **▎定义 8.2.1 — MinHash / SimHash**
>
> **MinHash**：把每篇文档切成 n-gram 集合，计算"指纹" hash。两个文档 hash 相似度 ≈ Jaccard 相似度。
>
> **SimHash**：基于词频加权 hash，对长文档更稳定。
>
> 去重 = 找出 Jaccard > 0.7 的文档对，只保留一份。这一步典型把 250 TB → 50 TB。

> **▎直觉 — 为什么去重？**
>
> 互联网上同一篇 wiki 被无数网站镜像。如果不去重，模型会**反复看到同一句话**，最终在那句话上"过拟合"（甚至能背诵）。**Llama 3 论文报告：去重提升下游评测 5-10 个点**。

#### 步骤 2: 质量打分

用一个小分类器（典型是 fastText / kenLM）判断"这段文本是否像高质量参考语料"（如 Wikipedia 风格）。打分低的丢弃。

> **▎例题 8.2.1 — 估算去重 + 质量过滤后还剩多少**
>
> Common Crawl 月增 ~250 TB。一年累计 ~3000 TB ≈ 750T tokens。
> 经过去重 (×0.2) + 质量过滤 (×0.4) + 安全过滤 (×0.85) + 平衡采样：
> - 750T × 0.2 × 0.4 × 0.85 ≈ **51T tokens** 高质量
>
> Llama-3 训练用了 15T，DeepSeek-V3 用了 14.8T —— 还有 3× 空间扩展，但**新增数据边际质量在下降**。这正是"data wall"问题（Villalobos 2024）。

#### 步骤 3: 安全过滤

- **毒性**：检测仇恨/暴力/色情内容
- **PII**：移除身份证、电话、邮箱、住址
- **版权**：移除 paywall 内容、GPL 代码
- **儿童保护**：CSAM 必须 100% 清除

> **▎Deep Dive — Anthropic 的 ConstitutionalAI 数据筛选**
>
> 除了基本过滤，Anthropic 还会让一个"宪法 critic" LLM 评估每个文档是否符合"宪法原则"（如：promote helpfulness, avoid harm）。低分文档下采样或丢弃。这种"AI 筛选 AI 的训练数据"是 RLAIF (RL from AI Feedback) 的雏形。

#### 步骤 4: 数据混合 (Data Mix)

| 类别 | 典型占比 | 作用 |
|---|---|---|
| 通用网页 | 50-60% | 语言、知识 |
| 书籍 | 5-10% | 长上下文连贯性 |
| 代码 | 10-25% | **代码能力 → 提升所有推理任务**（Madaan 2022） |
| 数学 | 5-10% | 多步推理 |
| 多语言 | 10-20% | 跨语言迁移 |
| 论文/百科 | 3-5% | 高密度知识 |

> **▎误区警告 — 代码数据的"溢出"效应**
>
> 实证发现：训练数据加入大量代码（即使是 Python / Rust），能显著提升**与代码无关**的推理能力（数学、逻辑、规划）。可能原因：代码强迫模型学习"严格因果链 + 多步操作"。这是 DeepSeek / Qwen 模型代码能力强、但综合推理也强的原因之一。

#### 步骤 5: Tokenization

最后把所有文本用 §7.1 的 BPE / SentencePiece 切成 token ID。词表大小是关键超参（典型 32k - 256k）。**词表越大，每 token 信息密度高，但 embedding 矩阵也越大**。

### 本节要点
- 250 TB → 10-15 T tokens 的漏斗，96% 被丢弃；
- 去重比想象中重要（提升下游评测 5-10 点）；
- 代码 + 数学数据"溢出"提升通用推理；
- 数据墙：可用高质量 token 总量约 50T，已快用完。

---

## 8.3 SFT：教会模型"跟随指令"

![Fig 8.3](figures/png/fig_8_3_sft_mask.png)

**Fig 8.3 ｜** SFT 的损失掩码：只在 assistant 段计算 loss，prompt 段不参与梯度。

### 主线故事

SFT 是后训练的第一步，也是最简单的一步：**给模型看大量 (prompt, assistant_response) 对，用交叉熵 loss 微调**。

#### Chat Template 与 Loss Mask

不同模型有不同的 chat template。以 Llama-3 为例：
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
你是助手。<|eot_id|><|start_header_id|>user<|end_header_id|>
什么是线性回归？<|eot_id|><|start_header_id|>assistant<|end_header_id|>
线性回归是找一条直线⋯⋯<|eot_id|>
```

**关键**：训练时只在 `assistant` 段（最后一行）计算 loss。前面的 system + user 段虽然在输入里，但 `loss_mask=0`（Fig 8.3）。

> **▎公式 8.3.1 — SFT 损失**
>
> $$L_{SFT} = -\sum_{t=1}^{T} \mathbb{1}_{[t \in \text{assistant span}]} \cdot \log \pi_\theta(y_t | y_{<t}, x)$$
>
> 其中 $\mathbb{1}_{[\cdot]}$ 是 loss mask，x 是 prompt，y 是 completion。

> **▎直觉 — 为什么要 mask prompt？**
>
> 如果你对 prompt 也算 loss，模型会"努力学着复述 user 的问题"。但**你希望它学的是"给定 user 问题 → 产生好的 answer"**，不是"会重复 user 的话"。

#### SFT 数据集设计

> **▎例题 8.3.1 — 一个好的 SFT 数据集长什么样？**
>
> 假设你要训一个医疗助手：
>
> **✗ 差的数据集** (10万条)：
> - 全部来自一个论坛的 Q&A，风格单一
> - 80% 是"症状-诊断"，缺多轮、缺拒答
> - 偶尔混入低质量回答
>
> **✓ 好的数据集** (1万条)：
> - 来源多样：临床指南改写 + 专家审核 + 跨语言
> - 覆盖：单轮 / 多轮追问 / 拒答（"我不能给你处方"）/ 安全场景
> - 高质量：每条经过双人审核
>
> **关键洞察**：LIMA (Less Is More for Alignment, Meta 2023) 证明 1000 条高质量 SFT 数据 ≈ 5万条普通数据。**质量 > 数量** 在 SFT 阶段是金科玉律。

#### SFT 的隐性税

> **▎误区警告 — "对齐税" (Alignment Tax)**
>
> SFT 后模型在某些 benchmark 上**性能下降**——这是因为：
> 1. SFT 数据偏向"对话格式"，让模型"忘记"部分预训练时学过的事实；
> 2. 拒答行为泛化过头（拒绝答正常问题）；
> 3. 风格统一化降低创造性。
>
> 对策：(a) SFT 数据加入"continue from base model" 样本；(b) 用 reject sampling 过滤过度拒答；(c) DPO/RLHF 时加入 KL 约束（§8.4）。

### 本节要点
- SFT = (prompt, completion) 对 + 交叉熵 + loss mask；
- chat template 是事实标准，不同模型不同；
- 质量 > 数量（LIMA 1k 条胜 50k 条普通数据）；
- 对齐税真实存在，需要 RLHF / DPO 补偿。

---

## 8.4 RLHF vs DPO：把"人类偏好"嵌入模型

![Fig 8.4](figures/png/fig_8_4_ppo.png)

**Fig 8.4 ｜** RLHF (PPO) 训练流水线：Policy + Value + RM + 冻结 Reference。

### 主线故事

SFT 教会了模型"格式"，但还不知道"什么样的回答更好"。RLHF (InstructGPT 2022) 是第一个系统化解决方案。

#### RLHF 三步

**Step 1 — 收集偏好数据**：给同一个 prompt，让 SFT 模型生成 K=4 个回答，让人类对它们排序。得到偏好对 (y~w~, y~l~) — y~w~ 是 win，y~l~ 是 lose。

**Step 2 — 训练奖励模型 RM**：用 Bradley-Terry 模型：
$$L_{RM} = -\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$$
RM 学完后，能给任意 (prompt, response) 打一个标量分数。

**Step 3 — PPO 微调 Policy**：用 RM 当奖励信号，PPO 优化 Policy：
$$\max_{\pi_\theta} \mathbb{E}_{x, y \sim \pi_\theta}[r_\phi(x, y)] - \beta \cdot D_{KL}[\pi_\theta \| \pi_{ref}]$$

第二项 KL penalty 防止 Policy 漂离 SFT 模型太远（避免 reward hacking）。

> **▎公式 8.4.1 — PPO Clipped Surrogate**
>
> $$L_{PPO} = \mathbb{E}_t \left[\min\left(\rho_t \hat{A}_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$
>
> 其中 $\rho_t = \pi_\theta(a_t|s_t) / \pi_{old}(a_t|s_t)$ 是新旧策略比，$\hat{A}_t$ 是 advantage。clip 把 ρ~t~ 锁在 $[1-\epsilon, 1+\epsilon]$ 区间（典型 $\epsilon=0.2$），避免一步走太远。

#### DPO：跳过 RM 的优雅推导

2023 年 Rafailov 等人发现：**Bradley-Terry 模型 + KL 约束的最优 Policy 有闭式解**，可以反推出一个等价的"分类损失"，根本不需要 RM 和 Value 网络！

![Fig 8.5](figures/png/fig_8_5_dpo.png)

**Fig 8.5 ｜** DPO 把 RLHF 5 步简化为 3 步。

> **▎公式 8.4.2 — DPO Loss**
>
> $$L_{DPO}(\theta) = -\log \sigma\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)$$
>
> 解读：让"chosen 在新模型相对参考模型的概率比"高于"rejected 的相对概率比"。β 控制 KL 强度（典型 0.1-0.5）。

> **▎直觉 — DPO 凭什么能省掉 RM？**
>
> 数学上，RLHF 的最优 Policy 满足：
> $$\pi^*(y|x) = \frac{\pi_{ref}(y|x)}{Z(x)} \cdot \exp\left(\frac{1}{\beta}r(x, y)\right)$$
>
> 反过来用 π^*^ 表示 r：$r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)$。
>
> 把这个代入 Bradley-Terry 损失，$\log Z(x)$ 项消掉（因为出现在差里），得到 DPO 损失。**RM 被"吸收"进 Policy 自身了**。

#### RLHF vs DPO 的实际权衡

| 维度 | RLHF (PPO) | DPO |
|---|---|---|
| 显存 | 4× 模型（policy/value/ref/RM） | 2× 模型（policy/ref） |
| 训练稳定性 | 易崩、需精调 | 稳定 |
| 数据要求 | RM 学完后可在线生成 | 必须固定偏好对 |
| 性能上限 | 略高（有 on-policy 探索） | 略低，但够用 |
| 工程复杂度 | 高 | 低 |

**当代趋势**：大多数开源团队用 DPO 或其变体（KTO, ORPO, SimPO）。前沿实验室仍用 PPO + 自己的优化版。

> **▎Deep Dive — DPO 之后的新一代**
>
> - **KTO** (Kahneman-Tversky Optimization, 2024)：不需要偏好对，只需要 (prompt, response, +/-1) 标签
> - **ORPO** (2024)：合并 SFT + DPO 到单一损失，免去 SFT 阶段
> - **SimPO** (2024)：去掉 reference model，仅用 length-normalized log-prob 差
> - **GRPO** (DeepSeek 2024)：group relative policy optimization，PPO 简化版，用于推理 RL

> **▎误区警告 — Reward Hacking**
>
> RLHF 会找 RM 的漏洞：模型学会**讨好 RM 而非真正变好**。典型表现：
> - 回答变长（RM 偏长）
> - 过度恭维（"这是个好问题！"）
> - 风格僵化（"作为一个 AI⋯⋯"）
>
> 对策：(a) 强 KL penalty；(b) 周期性更新 RM；(c) 多 RM 投票；(d) 加入"反 sycophancy" 数据 (Sharma et al. 2023 Anthropic)。

### 本节要点
- RLHF (PPO) 把人类偏好嵌入 Policy，需要 RM + Value + KL 约束；
- DPO 用闭式解去掉 RM 与 Value，显存减半、训练更稳；
- 当代开源以 DPO 系列为主；前沿仍用 PPO；
- Reward hacking 是核心风险，需要架构 + 数据双重防御。

---

## 8.5 PEFT：用 0.1% 参数撬动 7B/70B 模型

![Fig 8.6](figures/png/fig_8_6_peft.png)

**Fig 8.6 ｜** 四种 PEFT 方法的"哪里加参数"对比：LoRA / QLoRA / Adapter / Prefix-tuning。

### 主线故事

完整微调一个 70B 模型需要存 **梯度 + 优化器状态 + 激活**，总显存 ≈ 8 × 模型大小 = 560 GB。即使最强的 H100 (80GB) 集群也得几十张卡。**PEFT (Parameter-Efficient Fine-Tuning)** 把可训练参数砍到 0.1%，让单卡能微调。

#### LoRA：最常用的 PEFT

> **▎定义 8.5.1 — LoRA (Low-Rank Adaptation, Hu et al. 2022)**
>
> 把权重更新 $\Delta W$ 分解为两个低秩矩阵的乘积：
>
> $$W' = W + \Delta W = W + \frac{\alpha}{r} \cdot B \cdot A$$
>
> 其中 $W \in \mathbb{R}^{d \times d}$ 冻结，$B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times d}$，秩 $r \ll d$。

> **▎例题 8.5.1 — 算 LoRA 的可训练参数量**
>
> 7B Llama-3 模型，d~model~=4096，约 32 层。在每层的 Q, K, V, O 投影都加 LoRA，rank r=8：
> - 单个 LoRA pair：$2 \times 4096 \times 8 = 65,536$ 参数
> - 每层 4 个 (Q, K, V, O)：$4 \times 65,536 = 262,144$
> - 32 层：$32 \times 262,144 \approx 8.4M$ 参数
>
> 占总参数 $\frac{8.4M}{7B} \approx 0.12\%$
>
> **训练显存**：原本 70 GB，LoRA 后只需 ~14 GB（基模型 + 极小 LoRA + 梯度/优化器状态）。**单卡 24GB GPU 就能跑**。

> **▎直觉 — LoRA 为什么能 work？**
>
> 假说 (Aghajanyan 2020)：**微调时的有效更新本身就在一个低维流形上**——预训练模型已经接近"通用最优"，下游任务只需小幅扰动。低秩约束正好捕捉了这个"内在维度"。

#### QLoRA：单卡微调 65B

QLoRA (Dettmers 2023) = **4-bit 量化的 base 模型 + LoRA**。
- 把 W 量化为 NF4 (4-bit float)，节省 4× 显存
- LoRA 部分仍用 16-bit BF16
- 加 double quantization：连量化常数本身也量化
- 加 paged optimizer：用 CPU 内存当 swap

结果：**65B 模型可以在单卡 48GB GPU 上微调**。这是开源社区民主化大模型微调的转折点。

> **▎Deep Dive — LoRA 的 α/r 缩放**
>
> 公式中 $\frac{\alpha}{r}$ 这个系数关键：
> - 不要直接学 $\Delta W = BA$，而是 $\Delta W = \frac{\alpha}{r} BA$
> - 这让你可以独立调 α（更新强度）和 r（秩）
> - 典型经验：α = 2r（如 r=8, α=16）
>
> 推理时把 LoRA "合并"回 W：$W_{\text{merged}} = W + \frac{\alpha}{r} BA$，**零延迟开销**。多个 LoRA 也可以"热插拔"切换。

#### 其他 PEFT 方法

| 方法 | 加在哪 | 优劣 |
|---|---|---|
| **LoRA / QLoRA** | 每层 Q/K/V/O 旁加低秩矩阵 | 最常用，性能近全微调 |
| **Adapter** | 层间插小 MLP 瓶颈 | 推理延迟增加 |
| **Prefix-tuning** | KV 注入可学习"虚拟 tokens" | 灵活但效果不稳 |
| **(IA)³** | 每层加 3 个缩放向量 | 极少参数（~0.01%），效果略差 |
| **BitFit** | 只学 bias 项 | 最极端，性能下限 |

> **▎误区警告 — LoRA 不是万能的**
>
> LoRA 适合"风格 / 任务"微调，**不适合知识注入**。要让模型学全新领域知识（如医学、法律），建议：
> 1. 继续预训练 (full FT on domain data) → 注入知识
> 2. SFT (LoRA OK) → 学交互
> 3. RAG → 接外部知识库
>
> 别指望 LoRA 把模型变成另一个领域的专家。

### 本节要点
- LoRA：rank=8 时可训练参数 ~0.1%，性能近全微调；
- QLoRA：65B 模型可单卡 48GB 微调；
- 推理时 LoRA 可合并回基模型，零延迟开销；
- LoRA 适合任务/风格微调，不适合知识注入。

---

## 8.6 推理模型：o1 / DeepSeek-R1 路线

![Fig 8.7](figures/png/fig_8_7_reasoning.png)

**Fig 8.7 ｜** 推理模型训练流程：可验证任务 + RL，无需人工标注 CoT。

### 主线故事

2024 年 OpenAI o1 发布，宣告 **"reasoning model"** 作为 LLM 的新范式。它在 AIME 数学竞赛、Codeforces 编程、GPQA 物理博士题上**翻倍**普通 LLM 的表现。

核心 idea 出奇地简单：**让模型在可自动验证的任务上做 RL**。

#### 训练 recipe (DeepSeek-R1 公开版)

**Stage 1**: 从 base model 开始，用少量高质量 CoT 数据做 SFT，让模型"学会用思维链"

**Stage 2**: 在数学/代码/逻辑题上做 RL：
- Policy 生成 (CoT + answer)
- 自动验证 answer 是否正确 → reward = 0 或 1
- 用 GRPO (Group Relative Policy Optimization) 优化

**Stage 3**: 模型自发涌现出 self-reflection 行为：
> "Wait, let me re-check my calculation in step 3..."
> "Actually, I think I made an error earlier. Let me reconsider..."

这种 self-check 不是人工教的，是 RL 优化中**自动涌现**的——因为正确的反思能提高准确率从而获得奖励。

> **▎例题 8.6.1 — 一个 reasoning 任务的奖励信号**
>
> Prompt: "求方程 x³ - 6x² + 11x - 6 = 0 的所有实根"
>
> Policy 输出：
> ```
> Let me try x=1: 1 - 6 + 11 - 6 = 0 ✓
> So (x-1) is a factor. Divide:
> x³ - 6x² + 11x - 6 = (x-1)(x² - 5x + 6)
> = (x-1)(x-2)(x-3)
> Answer: x = 1, 2, 3
> ```
>
> Verifier (一段 Python)：
> ```python
> def check(answer_set, problem):
>     correct = {1, 2, 3}
>     return 1.0 if set(answer_set) == correct else 0.0
> ```
>
> 这个 reward 信号驱动 RL 优化。

> **▎直觉 — 为什么"可验证"是关键？**
>
> RLHF 用人类偏好做奖励，**贵且慢**（1 人类标注 ≈ \$1）。可验证任务的奖励是 **免费的代码**——能扩展到无限规模。
> 这也是为什么 reasoning models 在数学/代码上突飞猛进，但在"写诗写得好不好" 这种主观任务上提升有限。

#### Reasoning 的代价

> **▎误区警告 — Reasoning Tokens 不是免费**
>
> o1 / R1 模型一次回答可能用 5,000-50,000 reasoning tokens（隐藏的"思考"步骤）。
> - **延迟**：从 2 秒变成 30 秒
> - **成本**：单次成本 10-30× 普通 LLM
> - **API 定价**：OpenAI o1 每百万 input \$15、output \$60（vs GPT-4o 的 \$2.5/\$10）
>
> 不是所有问题都需要 reasoning model —— "明天天气怎么样"用普通 LLM 就够了。**按问题复杂度路由**是新一代产品的关键设计。

> **▎Deep Dive — 推理模型的开放问题**
>
> 1. **思维链的真实性**：模型显示的 CoT 是真实推理还是 post-hoc 解释？(Lanham 2023 显示不完全可信)
> 2. **跨任务泛化**：在数学上 RL 训出来的能力能迁移到法律推理吗？(部分能，但有限)
> 3. **推理预算分配**：哪些 token 该"想得多"哪些该"快"？这是新研究方向 (compute-optimal inference)
> 4. **与传统 alignment 的冲突**：reasoning model 有时显得"傲慢"（敢挑战 user），需要重新调对齐

### 本节要点
- Reasoning model = SFT CoT + RL on verifiable tasks；
- 自动验证（数学/代码/逻辑）让 RL 可无限扩展；
- "Wait, let me re-check..." 是 RL 自动涌现的行为，非人工教；
- 代价：延迟 10×，成本 10×，不适合所有场景。

---

## 本章小结

读完本章你应该带走的 7 件事：

1. **5 阶段训练流水线**：预训练 → SFT → RM → RLHF/DPO → Reasoning RL，每阶段解决前一阶段具体局限。
2. **预训练数据 90%+ 工作量**：250 TB → 10 T tokens 的漏斗，去重 + 质量 + 安全 + 配比。
3. **SFT 是格式学习**：loss mask 只算 assistant 段；质量 > 数量（LIMA 1k 胜 50k）。
4. **RLHF (PPO) 把偏好嵌入 Policy**，需要 4 个模型协同；DPO 用闭式解去掉 RM。
5. **DPO 是当代开源主流**，KTO/ORPO/SimPO/GRPO 是其变体。
6. **PEFT 让单卡微调 70B**：LoRA rank=8 用 0.1% 参数撬动；QLoRA 进一步加 4-bit 量化。
7. **Reasoning model = 可验证任务 + RL**，self-check 行为自动涌现；代价是 10× 延迟与成本。

---

## 关键术语

| 中文 | English | 章节 |
|---|---|---|
| 预训练 | Pre-training | §8.1, 8.2 |
| 监督微调 | Supervised Fine-Tuning (SFT) | §8.1, 8.3 |
| 奖励模型 | Reward Model (RM) | §8.1, 8.4 |
| RLHF | RL from Human Feedback | §8.4 |
| RLAIF | RL from AI Feedback | §8.2 (Anthropic Constitutional) |
| DPO | Direct Preference Optimization | §8.4 |
| KTO / ORPO / SimPO | DPO 变体 | §8.4 |
| GRPO | Group Relative Policy Opt | §8.6 |
| PPO | Proximal Policy Optimization | §8.4 |
| KL Penalty | KL 约束 | §8.4 |
| Reward Hacking | 奖励劫持 | §8.4 |
| Bradley-Terry Model | 偏好对建模 | §8.4 |
| Chat Template | 聊天模板 | §8.3 |
| Loss Mask | 损失掩码 | §8.3 |
| Alignment Tax | 对齐税 | §8.3 |
| LoRA / QLoRA | 低秩适配 | §8.5 |
| Adapter | 适配器 | §8.5 |
| Prefix-Tuning | 前缀微调 | §8.5 |
| PEFT | Parameter-Efficient FT | §8.5 |
| MinHash / SimHash | 文档去重 | §8.2 |
| Data Mix | 数据混合 | §8.2 |
| Data Wall | 数据墙 | §8.2 |
| Reasoning Model | 推理模型 (o1/R1) | §8.6 |
| Chain-of-Thought (CoT) | 思维链 | §8.6 |
| Verifier | 验证器 | §8.6 |
| Self-Reflection | 自我反思 | §8.6 |

---

## 延伸阅读

### 必读
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback* (InstructGPT). NeurIPS. —— RLHF 开山之作
- Rafailov et al. (2023). *Direct Preference Optimization*. NeurIPS. —— DPO 原始
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.

### 当代必读
- Bai et al. (2022). *Constitutional AI* (Anthropic). —— RLAIF 系统化
- Touvron et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models*. —— 工业级 SFT+RLHF 完整 recipe
- DeepSeek-R1 Technical Report (2025). —— 公开版 reasoning model 训练流程
- Zhou et al. (2023). *LIMA: Less Is More for Alignment*. NeurIPS.

### 数据 / 工程
- Llama 3 Technical Report (Meta 2024) —— 详尽的数据 pipeline 描述
- Anthropic Engineering Blog —— Building Effective Agents / Defining Honesty / 等系列
- Anthropic Sharma et al. (2023). *Towards Understanding Sycophancy in Language Models*

### 前沿方向
- Lanham et al. (2023). *Measuring Faithfulness in Chain-of-Thought Reasoning*. —— CoT 真实性
- Hendrycks et al. (2024). *Compute-Optimal Inference* —— reasoning budget 分配
- Anthropic, *Scaling Monosemanticity* (2024) —— mechanistic interpretability 视角看对齐

---

> **下一章预告 (§9 前沿大模型架构与效率)**：你已经知道怎么训练对齐模型。下一章告诉你**怎么把模型放得更大、跑得更快**——MoE、MLA、Mamba、量化、长上下文工程，这些是 2024+ 模型的核心创新点。
