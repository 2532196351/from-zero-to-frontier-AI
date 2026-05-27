# 第 2-16 章脚手架包

> 本文件为 Chapter 2-16 提供统一的教学脚手架：学习目标、本章导读、前置知识、本章小结、关键术语、推荐插图清单、练习题模板、延伸阅读。这些脚手架将与原始正文一起被装配到 AI_v2.docx。
> 原始正文做轻量化润色（术语统一 / 长句拆分 / 段落对齐），重写程度低于 Chapter 1 Premium。

---

# 第 2 章 · 数学基础：线性代数、微积分、概率统计与信息论

## 学习目标
- **L1** 用张量记号写出神经网络的前向传播；
- **L2** 推导单变量与多变量的链式法则，理解反向传播为什么"是链式法则的工程实现"；
- **L3** 计算最大似然估计 (MLE) 与最大后验估计 (MAP)，并说明它们与正则化的对应关系；
- **L4** 计算两个分布的 KL 散度与交叉熵，并解释交叉熵为什么是分类问题的天然损失；
- **L5** 在小例子上手算 SVD 与特征分解，理解低秩近似的"压缩"含义。

## 本章导读
数学是 AI 的"汉字"——不掌握它，后续所有公式都看不懂。本章用 5 节覆盖 AI 所需的最小数学子集：线性代数（描述模型）、矩阵分解（理解模型结构）、微积分（训练模型）、概率统计（量化不确定性）、信息论（设计损失）。**不追求严格证明，追求"看到公式知道它在干什么"**。已有数学背景的读者可以做章末练习自测，10 题以上正确则跳过。

## 前置知识
- [ ] 高中代数与三角；
- [ ] 函数与极限的基础概念；
- [ ] 基本的概率（投硬币、骰子）。
- 无需学过大学数学；本章会从零讲起。

## 推荐插图（建议在后续深做时补充）
- **Fig 2.1** 张量的 3 种视角：数据立方体 / 函数 / 多线性映射；
- **Fig 2.2** SVD 几何直觉：旋转-拉伸-旋转的分解动画截帧；
- **Fig 2.3** 梯度场可视化 + 梯度下降轨迹；
- **Fig 2.4** 常见概率分布 + 其参数对密度形状的影响；
- **Fig 2.5** 信息论符号关系图：H(X) / H(Y|X) / I(X;Y) / D_KL；
- **Fig 2.6** 交叉熵损失曲面 (2 类) + softmax 梯度方向。

## 本章小结
- 张量是 AI 的"数据原语"；维度顺序约定 (N, C, H, W) vs (N, H, W, C) 决定卷积实现；
- 链式法则是反向传播的全部数学；理解它，PyTorch autograd 就不再神秘；
- 概率不只是"频率"，更是"对未知的可量化描述"；贝叶斯视角让模型选择有理论基础；
- 信息论给出"距离"的概念：KL 衡量两个分布有多不同，是 VAE / GAN / RLHF 的统一语言；
- 数值稳定性是大模型训练的隐形杀手：log-sum-exp、混合精度、梯度缩放是必修招式。

## 关键术语
张量 (Tensor) · 矩阵分解 (Matrix Decomposition) · SVD · 特征值/特征向量 · 梯度 (Gradient) · 雅可比 (Jacobian) · 海森 (Hessian) · 链式法则 (Chain Rule) · 极大似然 (MLE) · 最大后验 (MAP) · 共轭先验 (Conjugate Prior) · 期望 (Expectation) · 方差 (Variance) · 熵 (Entropy) · 交叉熵 (Cross-Entropy) · KL 散度 (KL Divergence) · 互信息 (Mutual Information) · 中心极限定理 (CLT)


## 延伸阅读
- Strang, *Introduction to Linear Algebra* (5th ed.) —— 线代圣经
- 3Blue1Brown YouTube 《线代的本质》—— 几何直觉无可替代
- Bishop, *Pattern Recognition and Machine Learning* §1-2 章 —— 概率视角入门
- Cover & Thomas, *Elements of Information Theory* §1-3 章

---

# 第 3 章 · 优化理论与数值计算

## 学习目标
- **L1** 区分损失函数 / 经验风险 / 真实风险，写出三者的数学关系；
- **L2** 推导 SGD、Momentum、Adam 的更新规则，并解释各自的几何含义；
- **L3** 判断一个优化问题是否凸的，并用 KKT 条件求解带约束优化；
- **L4** 解释 "平坦极小值 (flat minima)" 与泛化的经验性联系；
- **L5** 列出大模型训练 5 个最常见的数值不稳定来源 + 工程对策。

## 本章导读
模型的训练 = 在损失曲面上下山。这一章教你用什么方式下山最快、最稳。1990 年代之前研究者把所有精力放在凸优化的精确解，2010 年代后深度学习把战场搬到非凸优化的"经验工艺"。本章覆盖两者，重点放在**为什么 SGD 能在非凸场景下也能工作**，以及**大规模训练有哪些非显然的工程坑**。

## 前置知识
- [ ] §2.3 微积分与梯度；
- [ ] §2.4 概率统计；
- [ ] 听说过"梯度下降"四个字。

## 推荐插图
- **Fig 3.1** 损失曲面 3D + GD/SGD/Adam 三种下降轨迹叠加；
- **Fig 3.2** 凸 vs 非凸损失对比 + 鞍点示意；
- **Fig 3.3** 学习率 schedule 对收敛的影响（warmup / cosine / step）；
- **Fig 3.4** 平坦极小值 vs 尖锐极小值的泛化差异示意；
- **Fig 3.5** 混合精度训练的数据流（FP32 master + FP16 forward）。

## 本章小结
- 优化目标 = 最小化期望风险，但只能最小化经验风险；二者差距叫 **泛化误差**；
- SGD 的"噪声"在非凸场景反而是好事，能逃离鞍点；
- Adam 类自适应优化器在 NLP 主流；纯 SGD + momentum 在 CV 仍然有竞争力；
- 凸优化在 SVM、Lasso、RLHF 奖励模型中仍然是核心工具；
- 数值稳定性需要：log-sum-exp、梯度裁剪、混合精度、激活检查点的组合使用。

## 关键术语
损失函数 (Loss) · 经验风险 (Empirical Risk) · 正则化 (Regularization) · SGD · Momentum · Adam · AdamW · 学习率 (Learning Rate) · 学习率 schedule (Warmup / Cosine) · 凸优化 (Convex) · KKT 条件 · 拉格朗日对偶 · 鞍点 (Saddle Point) · 平坦极小值 (Flat Minima) · 混合精度 (Mixed Precision) · 梯度裁剪 (Gradient Clipping) · 激活检查点 (Activation Checkpointing)


## 延伸阅读
- Boyd & Vandenberghe, *Convex Optimization* —— 凸优化标杆
- Goh, "Why Momentum Really Works" (Distill 2017) —— 动量的可视化解释
- Zhang et al. "Understanding deep learning requires rethinking generalization" (ICLR 2017)

---

# 第 4 章 · 经典机器学习

## 学习目标
- **L1** 区分监督 / 无监督 / 半监督 / 自监督 / 强化学习五种范式；
- **L2** 推导逻辑回归 / SVM / 决策树的损失与梯度；
- **L3** 解释 Bagging vs Boosting 的偏差-方差差异，并能选用 XGBoost / LightGBM；
- **L4** 用贝叶斯网络表达一个真实场景中的条件独立结构；
- **L5** 设计交叉验证流程，避开数据泄漏的 4 种常见形式。

## 本章导读
经典 ML 不是过时知识，而是后续所有概念的"母版"：偏差-方差权衡、过拟合、正则化、模型选择——都先在这里学透。**90% 的工业 ML 系统至今仍主要使用 XGBoost、LightGBM、随机森林**，深度学习并未替代它们。本章是后续 §5 神经网络的台阶。

## 前置知识
- [ ] §2 数学基础全章；
- [ ] §3 优化（至少 §3.1-3.2）；
- [ ] Python + scikit-learn 基础（可在阅读本章时同步学）。

## 推荐插图
- **Fig 4.1** 五种学习范式对比表 + 数据形式示意；
- **Fig 4.2** SVM 几何：最大间隔 + 支持向量；
- **Fig 4.3** 决策树 + 随机森林 + 梯度提升的层级关系；
- **Fig 4.4** 贝叶斯网络示例（医疗诊断）；
- **Fig 4.5** k 折交叉验证 + 时间序列交叉验证对比；
- **Fig 4.6** 偏差-方差权衡的经典 U 形图。

## 本章小结
- 监督 / 无监督 / 半监督 / 自监督 / 强化学习覆盖了几乎所有 AI 任务形态；
- SVM、决策树、随机森林、梯度提升至今是工业表格数据 SOTA；
- 集成学习（Bagging / Boosting / Stacking）几乎总能进一步提升性能，代价是可解释性下降；
- 贝叶斯方法在小数据、强先验、需要不确定性量化的场景仍不可替代；
- 模型选择 = 交叉验证 + 信息准则 (AIC/BIC) + 业务约束。

## 关键术语
监督学习 (Supervised) · 无监督学习 (Unsupervised) · 自监督学习 (Self-supervised) · 强化学习 (RL) · 逻辑回归 · SVM · 核方法 · 决策树 · 随机森林 · Gradient Boosting (XGBoost / LightGBM) · K-Means · DBSCAN · PCA · t-SNE / UMAP · 贝叶斯网络 · 马尔可夫随机场 · 交叉验证 · 偏差-方差权衡 · VC 维 · PAC 学习

## 延伸阅读
- Bishop, *PRML* —— 仍是最系统的经典 ML 教科书
- Hastie, Tibshirani, Friedman, *ESL* —— 统计视角，公开 PDF
- scikit-learn 官方文档 —— 工程实战必读

---

# 第 5 章 · 神经网络基础

## 学习目标
- **L1** 推导多层感知机的前向传播 + 反向传播，并手写 NumPy 实现；
- **L2** 比较 ReLU / GELU / SwiGLU 等激活函数的梯度行为；
- **L3** 解释 BatchNorm / LayerNorm / RMSNorm 的差异以及为什么 Transformer 用 LN 不用 BN；
- **L4** 用 Dropout / Weight Decay / Early Stopping 三件套调试一个过拟合的网络；
- **L5** 用 Grad-CAM、特征可视化、损失曲线对模型行为做"机制级"诊断。

## 本章导读
神经网络是接下来所有深度模型的"细胞"。本章不停留在玩具例子，而是把每个组件（线性层、激活、归一化、Dropout）的**为什么这样设计**讲清楚——这样 §6-§9 介绍各种新架构时你才能识别"哪里是真创新，哪里只是组件重组"。

## 前置知识
- [ ] §2 数学基础全章；
- [ ] §3 优化全章；
- [ ] §4 监督学习基础。

## 推荐插图
- **Fig 5.1** 单个神经元 → 层 → MLP 的层级构造；
- **Fig 5.2** 5 种主流激活函数曲线 + 梯度曲线对比；
- **Fig 5.3** Xavier / He 初始化对前向激活方差的影响实验；
- **Fig 5.4** BN vs LN vs GroupNorm vs RMSNorm 的归一化轴示意；
- **Fig 5.5** Dropout 在训练 / 推理两阶段的行为差异；
- **Fig 5.6** 可解释性工具图集：Grad-CAM / Integrated Gradients / SHAP。

## 本章小结
- MLP + ReLU + Adam + BatchNorm 是 2015 年后所有深度模型的"基础四件套"；
- 反向传播 = 链式法则的工程实现；理解它，autograd 就不再是黑盒；
- 初始化与归一化决定深层网络能否训得起来；
- 正则化的本质是给优化施加"先验偏好"，让模型不要太自信；
- 可解释性应作为开发过程而不是事后补丁。

## 关键术语
感知机 (Perceptron) · MLP · 通用近似定理 (UAT) · ReLU / GELU / SwiGLU · BatchNorm / LayerNorm / RMSNorm · 反向传播 (Backprop) · 自动微分 (Autograd) · 初始化 (Xavier / He) · Dropout · Weight Decay · Early Stopping · Grad-CAM · Integrated Gradients · SHAP

## 延伸阅读
- Goodfellow et al., *Deep Learning* §6-§7 章
- He et al. "Delving Deep into Rectifiers" (ICCV 2015) —— He 初始化原始论文
- Distill.pub Feature Visualization 系列

---

# 第 6 章 · 深度学习经典架构

## 学习目标
- **L1** 推导 2D 卷积的滑窗运算 + 参数数量 + FLOP 数量；
- **L2** 写出 LSTM 三个门的方程并解释为什么它能缓解梯度消失；
- **L3** 比较 GNN 中 GCN / GraphSAGE / GAT 三种消息传递方式；
- **L4** 解释 SimCLR / MoCo / BYOL 等对比学习方法的核心损失；
- **L5** 在表格数据 / 图像 / 序列 / 图结构 上分别选择合适架构并说明理由。

## 本章导读
本章是"经典深度架构博物馆"——CNN、RNN、LSTM、GRU、Seq2Seq、GNN、自监督。**这些架构在 Transformer 一统天下后没有过时，反而成为 Transformer 之外的关键补充**：CNN 在视觉边缘部署仍占主流，GNN 在分子/社交网络无可替代，自监督思想是当代基础模型的预训练范式。

## 前置知识
- [ ] §5 神经网络基础全章；
- [ ] §2.1 向量与张量。

## 推荐插图
- **Fig 6.1** CNN 卷积运算 + 感受野递增示意；
- **Fig 6.2** LSTM 三门结构图 + 信息流；
- **Fig 6.3** 注意力机制的史前架构对比（attention as alignment）；
- **Fig 6.4** GNN 消息传递三种 variant 对比；
- **Fig 6.5** 对比学习的正负样本组织方式（SimCLR / MoCo / CLIP）。

## 本章小结
- CNN 把"平移不变性 + 局部性"做成归纳偏置，成为视觉的默认架构；
- LSTM 通过门控解决长程依赖问题，但其顺序性使其难以并行；
- 注意力机制是 Transformer 的前身，最初用于机器翻译的对齐；
- GNN 把"邻居信息聚合"做成消息传递，是结构化数据的标准方法；
- 自监督学习的本质：让数据本身定义"标签"，从而无限放大可用数据规模。

## 关键术语
CNN · 卷积核 · 池化 (Pooling) · 感受野 · ResNet · 残差连接 · RNN · LSTM · GRU · Seq2Seq · 注意力 (Attention) · GNN · GCN · GraphSAGE · GAT · 对比学习 (Contrastive Learning) · SimCLR · MoCo · BYOL · CLIP

## 延伸阅读
- Karpathy "The Unreasonable Effectiveness of RNNs" (2015 blog) —— 当代经典科普
- He et al. "Deep Residual Learning" (CVPR 2016) —— ResNet 必读
- Hamilton, *Graph Representation Learning* (open PDF)

---

# 第 7 章 · Transformer 与大语言模型基础

## 学习目标
- **L1** 推导 scaled dot-product attention 的所有矩阵形状变换；
- **L2** 实现一个最小可工作的 Transformer encoder block (PyTorch ≤ 50 行)；
- **L3** 比较 RoPE / ALiBi / NoPE 三种位置编码方案；
- **L4** 解释 Scaling Laws (Kaplan / Chinchilla) 对训练数据-参数比的指导；
- **L5** 识别"涌现能力"评测中的指标 artifact (Schaeffer 2023)。

## 本章导读
**这是当代 AI 的发动机舱**。本章覆盖 Transformer 架构、上下文表示、位置编码、Scaling Laws、涌现能力。把这一章吃透，你就能读懂任何一份 LLM 论文或模型 release 文档。**注意力 ≠ Transformer**：注意力是组件，Transformer 是组件的组合方式。

## 前置知识
- [ ] §5 全章；
- [ ] §6.3 注意力机制前史；
- [ ] §2.5 信息论（KL/CE）。

## 推荐插图
- **Fig 7.1** Tokenization 流程：BPE / WordPiece / Unigram 比较；
- **Fig 7.2** Scaled Dot-Product Attention 的矩阵流水线（最关键图）；
- **Fig 7.3** Multi-Head Attention 拆分 + 拼回机制；
- **Fig 7.4** 完整 Transformer encoder + decoder 架构图（Vaswani 2017 复刻）；
- **Fig 7.5** RoPE / ALiBi / NoPE 三种位置编码的位置-相似度衰减曲线；
- **Fig 7.6** Scaling Laws 双对数图：Kaplan vs Chinchilla 的最优配比；
- **Fig 7.7** "涌现能力"在连续 vs 不连续度量下的差异（Schaeffer 2023 复刻）。

## 本章小结
- Transformer 的核心创新是"用注意力完全替代循环和卷积"；
- 位置编码是 attention 之外让模型感知序列顺序的唯一手段；
- Scaling Laws 把 LLM 从"经验工艺"推向"工程预测"；
- 涌现能力大部分可以用"评测度量的非线性"解释，并非真正的相变；
- 上下文长度 = 注意力计算量平方放大；§9 讲优化技术。

## 关键术语
Tokenization · BPE · WordPiece · Embedding · Self-Attention · Multi-Head Attention · Encoder / Decoder · Position Encoding (RoPE / ALiBi) · Pre-norm vs Post-norm · Scaling Laws (Kaplan, Chinchilla) · 涌现能力 · ICL · CoT · Few-shot

## 延伸阅读
- Vaswani et al. "Attention is All You Need" (NeurIPS 2017) —— 原始论文，必读
- Jay Alammar "The Illustrated Transformer" —— 最佳科普
- Schaeffer et al. "Are Emergent Abilities a Mirage?" (NeurIPS 2023 Outstanding)
- Hoffmann et al. "Training Compute-Optimal LLMs" (Chinchilla)

---

# 第 8 章 · 大模型训练、微调与对齐

## 学习目标
- **L1** 区分预训练 / 继续训练 / 指令微调 / 偏好对齐四个阶段；
- **L2** 推导 RLHF (PPO) 与 DPO 的损失，并解释为什么 DPO 不需要奖励模型；
- **L3** 实现 LoRA 微调的参数更新（QLoRA 的量化扩展）；
- **L4** 设计一个"reasoning model" (o1 / DeepSeek-R1 风格) 的训练 pipeline；
- **L5** 评估一份指令数据集的质量（多样性 / 难度 / 安全性）。

## 本章导读
这一章告诉你"模型怎么从'预测下一个 token'变成'能听懂人话的助手'"。整个链条：**预训练 → 指令微调 (SFT) → 偏好对齐 (RLHF / DPO) → 推理后训练 (RL)**。每一步都决定了最终模型的不同维度。Anthropic 的 Constitutional AI、OpenAI 的 RLHF、Meta 的 DPO 都在这一章。

## 前置知识
- [ ] §7 全章；
- [ ] §4 强化学习基础（仅 MDP 概念，§13 详讲）；
- [ ] §3.2 自适应优化器。

## 推荐插图
- **Fig 8.1** 大模型训练 4 阶段总览（pretrain → SFT → RM → RLHF）；
- **Fig 8.2** 数据清洗 pipeline：去重 → 质量打分 → 安全过滤；
- **Fig 8.3** SFT 数据格式与 prompt-completion 损失掩码；
- **Fig 8.4** RLHF 中的 PPO 三模型对话：policy / value / reward；
- **Fig 8.5** DPO 损失推导与 RLHF 等价性可视化；
- **Fig 8.6** LoRA / QLoRA / Adapter / Prefix-tuning 参数位置对比；
- **Fig 8.7** o1 类推理模型训练流程：CoT 生成 → 奖励信号 → RL 优化。

## 本章小结
- 预训练学世界知识；指令微调学交互形式；对齐学价值观；
- RLHF 是开创者；DPO 用闭式解去掉了 RL 训练的不稳定；
- LoRA 是当前最常用的 PEFT 方法，10MB 参数能撬动 70B 模型；
- 推理模型 (reasoning model) 的本质是"把 CoT 内化为模型行为"；
- 数据质量 > 数据数量在所有微调阶段都成立。

## 关键术语
预训练 (Pre-training) · 指令微调 (SFT) · RLHF · PPO · DPO · KTO · ORPO · 奖励模型 (Reward Model) · LoRA · QLoRA · Adapter · Prefix-tuning · Constitutional AI · 思维链 (CoT) · 推理模型 (Reasoning Model) · 过程奖励 (PRM)

## 延伸阅读
- Ouyang et al. "Training language models to follow instructions with human feedback" (InstructGPT, NeurIPS 2022)
- Bai et al. "Constitutional AI" (Anthropic 2022)
- Rafailov et al. "Direct Preference Optimization" (NeurIPS 2023)
- Hu et al. "LoRA: Low-Rank Adaptation" (ICLR 2022)

---

# 第 9 章 · 前沿大模型架构与效率技术

## 学习目标
- **L1** 解释 MoE 中 top-k 路由 + load balancing loss 的作用；
- **L2** 推导 MLA (Multi-head Latent Attention) 的 KV 压缩原理；
- **L3** 比较 Mamba / RWKV / xLSTM 三种线性时间序列模型；
- **L4** 在 INT8 / INT4 / BitNet b1.58 三种精度下估算模型内存与速度；
- **L5** 设计一个 1M token 上下文长度的工程方案（FlashAttention + 分块 + 缓存复用）。

## 本章导读
当模型规模触及万亿参数、上下文触及百万 token 时，"naive Transformer" 无法可扩展。本章覆盖打破这些瓶颈的前沿技术：MoE 稀疏激活、MLA KV 压缩、Mamba 线性递归、低比特量化、长上下文工程。**这一章 80% 的内容是 2023 年后的工作**——是本书最容易过时的一章。

## 前置知识
- [ ] §7 全章；
- [ ] §3.5 数值稳定性 + 混合精度；
- [ ] §8.4 LoRA。

## 推荐插图
- **Fig 9.1** MoE 路由架构：gate → top-k → expert；
- **Fig 9.2** MLA: KV 矩阵的低秩投影 + 解耦旋转；
- **Fig 9.3** Mamba 选择性 SSM 结构 + scan 算法；
- **Fig 9.4** BitNet b1.58 三值权重 + 推理 FLOP 节省；
- **Fig 9.5** 长上下文工程图谱：Sparse Attn / Sliding / Linear / RAG / Chunking；
- **Fig 9.6** FlashAttention 内存层级 + tiling 示意。

## 本章小结
- MoE 让"参数 vs 计算"解耦：相同推理预算下容量提升 10×；
- MLA 把 KV cache 内存削减 90%+，是 DeepSeek-V2/V3 的核心；
- 状态空间模型 (Mamba) 为线性时间序列建模提供 Transformer 之外的可行路线；
- 低比特训练 + 推理已经达到 INT2 / 1.58-bit，AI 芯片的设计需要同步演进；
- 长上下文不是单一技术，是 attention 变体 + 缓存 + 检索的组合工程。

## 关键术语
MoE · Top-k Routing · Auxiliary Loss · MLA · KV Cache · Mamba · S4 / S6 · RWKV · xLSTM · Quantization · GPTQ / AWQ · BitNet · FlashAttention · PagedAttention · Sliding Window Attention · Ring Attention

## 延伸阅读
- Shazeer et al. "Outrageously Large Neural Networks" (ICLR 2017) —— MoE 原始
- Gu & Dao "Mamba" (2023)
- Dao et al. "FlashAttention" (NeurIPS 2022)
- DeepSeek-V3 Technical Report (2024)

---

# 第 10 章 · RAG、知识增强与智能体系统

## 学习目标
- **L1** 推导 BM25 + dense retrieval 的混合得分；
- **L2** 设计一个 chunked + reranked 的 RAG pipeline；
- **L3** 用 ReAct / Plan-and-Solve / Reflexion 三种范式构建智能体；
- **L4** 评测一个智能体的 GAIA / SWE-Bench / WebArena 分数；
- **L5** 在企业内部部署一套 RAG + Agent 系统并设计权限/审计。

## 本章导读
LLM 的两大根本局限是 **静态知识** 和 **被动响应**。RAG (Retrieval-Augmented Generation) 解决第一点：让模型在生成前先检索外部知识。智能体 (Agent) 解决第二点：让模型主动调用工具、规划任务。本章是从研究模型到工业产品的关键过渡。

## 前置知识
- [ ] §7-§8 LLM 基础；
- [ ] 向量数据库 / 倒排索引基础（可临时学）。

## 推荐插图
- **Fig 10.1** RAG 标准架构：query → embed → retrieve → rerank → augment → generate；
- **Fig 10.2** 向量数据库选型矩阵 (Faiss / Milvus / Qdrant / Weaviate)；
- **Fig 10.3** RAG 评测维度：检索召回 / 引用准确率 / 幻觉率 / 端到端答题；
- **Fig 10.4** ReAct vs Plan-and-Solve vs Reflexion 三种 agent 范式对比；
- **Fig 10.5** 多智能体协作拓扑：Hub-spoke / Peer / Hierarchical；
- **Fig 10.6** 企业 RAG 部署架构（数据接入 + 权限 + 审计 + 监控）。

## 本章小结
- RAG 是 LLM 静态知识局限的事实标准对策；
- 检索质量 > 生成质量是 RAG 系统的第一性原则；
- 智能体设计模式应优先简单（ReAct）后复杂（Reflexion / Multi-agent）；
- 企业部署的 90% 难点不在模型，在数据接入 + 权限 + 评测体系；
- 多智能体协作易陷入"集体幻觉"，需要仲裁层。

## 关键术语
RAG · Dense Retrieval · BM25 · Reranker · Hybrid Search · Vector Database · Chunking · ReAct · Plan-and-Solve · Reflexion · Tool Calling · Function Calling · Multi-agent Collaboration · GAIA · SWE-Bench · MCP (Model Context Protocol)

## 延伸阅读
- Lewis et al. "Retrieval-Augmented Generation" (NeurIPS 2020)
- Yao et al. "ReAct" (ICLR 2023)
- Anthropic Engineering "Building Effective Agents" (2024)
- Wang et al. "A Survey on Large Language Model Based Autonomous Agents" (2023)

---

# 第 11 章 · 多模态模型与生成式媒体

## 学习目标
- **L1** 推导 CLIP 对比损失，并解释零样本分类原理；
- **L2** 比较 BLIP-2 / LLaVA / Qwen-VL 三种 VLM 架构的视觉接入方式；
- **L3** 实现一个最小可工作的扩散模型（DDPM, 100 行 PyTorch）；
- **L4** 解释 Stable Diffusion vs Sora vs Suno 三种生成模型的核心架构差异；
- **L5** 评测多模态模型的视觉-语言对齐度（POPE / MME / MMBench）。

## 本章导读
"AI 不只是文本"。本章覆盖视觉-语言模型 (VLM)、文生图、文生视频、文生音乐、文生 3D。生成模型本质上是"高维分布采样器"——理解扩散模型的数学是入场券。**多模态正在与 LLM 融合而非平行发展**：当代趋势是把所有模态都编码为 LLM 可理解的"外语 token"。

## 前置知识
- [ ] §6.5 自监督 / 对比学习；
- [ ] §7-§8 LLM 基础；
- [ ] §12 生成模型理论（同时学）。

## 推荐插图
- **Fig 11.1** CLIP 对比学习架构 + 零样本分类机制；
- **Fig 11.2** VLM 三代演进：图文双塔 → Q-Former → 直接视觉 token；
- **Fig 11.3** Diffusion 正向 + 反向过程动画截帧；
- **Fig 11.4** Stable Diffusion 三大模块：VAE / U-Net / Text Encoder；
- **Fig 11.5** Sora 时空 patch + DiT 架构；
- **Fig 11.6** 多模态评测维度图谱。

## 本章小结
- CLIP 用对比学习把图文映射到统一空间，奠定多模态基座；
- 扩散模型主导生成式媒体（图/视频/音）；
- VLM 正在与 LLM 收敛为统一架构（视觉编码器 + LLM 主干）；
- 评测多模态需考虑：对齐度、幻觉、安全、版权；
- 多模态训练数据的版权问题正在重塑产业格局。

## 关键术语
VLM · CLIP · BLIP / BLIP-2 · LLaVA · Q-Former · DDPM · DDIM · Stable Diffusion · DiT · Sora · LoRA for Diffusion · ControlNet · Flow Matching · NeRF · Gaussian Splatting

## 延伸阅读
- Radford et al. "CLIP" (ICML 2021)
- Ho et al. "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
- Peebles & Xie "Scalable Diffusion Models with Transformers" (DiT, ICCV 2023)

---

# 第 12 章 · 生成模型理论：VAE、GAN、Flow 与 Diffusion

## 学习目标
- **L1** 推导 VAE 的 ELBO，并解释 reparameterization trick；
- **L2** 推导 GAN 的 minimax 目标，并分析为什么训练不稳定；
- **L3** 解释 normalizing flow 的可逆性约束及其代价；
- **L4** 在 SDE / ODE 视角下推导 score-based / flow matching；
- **L5** 比较四类生成模型的样本质量 / 训练稳定性 / 似然计算 / 速度。

## 本章导读
生成模型的目标是从分布 p(x) 采样。四大流派 VAE / GAN / Flow / Diffusion 各有不同的近似与权衡。本章用统一的概率视角串起它们，**目的是让你看到任何新生成模型时能立即定位它在这张地图上的位置**。

## 前置知识
- [ ] §2 概率统计 + 信息论；
- [ ] §5-§6 神经网络与架构；
- [ ] 微分方程基础（高斯过程程度即可）。

## 推荐插图
- **Fig 12.1** 四类生成模型概览：架构 / 目标 / 样本质量 / 速度对比；
- **Fig 12.2** VAE encoder-decoder 结构 + ELBO 分解；
- **Fig 12.3** GAN 训练动力学：minimax 收敛轨迹 vs 模式崩塌；
- **Fig 12.4** Normalizing Flow 的可逆变换链；
- **Fig 12.5** Diffusion SDE / ODE / Flow Matching 三种数学视角对照；
- **Fig 12.6** Diffusion 蒸馏：1000 步 → 4 步 → 1 步。

## 本章小结
- VAE：易训练，样本糊；ELBO 是优化的关键；
- GAN：样本锐利，难训练；模式崩塌是顽疾；
- Flow：精确似然，可逆约束限制表达力；
- Diffusion：当前最优样本质量，速度可通过蒸馏改善；
- Flow Matching 是 Diffusion 的更新视角，统一 SDE/ODE。

## 关键术语
VAE · ELBO · Reparameterization Trick · GAN · 判别器 / 生成器 · Mode Collapse · WGAN · Normalizing Flow · NICE / RealNVP · DDPM · DDIM · Score-Based · Flow Matching · Consistency Model · Distillation

## 延伸阅读
- Kingma & Welling, "Auto-Encoding Variational Bayes" (2014)
- Goodfellow et al., "Generative Adversarial Nets" (NeurIPS 2014)
- Song & Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution"
- Lipman et al., "Flow Matching for Generative Modeling" (ICLR 2023)

---

# 第 13 章 · 强化学习、决策智能与具身 AI

## 学习目标
- **L1** 推导 Bellman 方程，并区分 V / Q / Advantage 三种价值；
- **L2** 实现 Q-Learning 与 REINFORCE 算法；
- **L3** 解释 PPO 的 clipping / GAE / 信任域作用；
- **L4** 区分 model-free vs model-based RL，并描述 Dyna / Dreamer 架构；
- **L5** 评估 sim-to-real 迁移的主要挑战 (Reality Gap / Domain Randomization)。

## 本章导读
强化学习 (RL) 是"从交互中学习"的范式。它与监督学习的本质区别：没有标签，只有标量奖励。RL 在游戏 (AlphaGo)、机器人、对齐 (RLHF) 中都扮演核心角色。具身智能 (Embodied AI) 把 RL 推到与物理世界交互的最高难度。

## 前置知识
- [ ] §4 经典 ML（仅监督部分）；
- [ ] §5-§6 神经网络；
- [ ] §8.3 RLHF（PPO 概念已在那一章接触）。

## 推荐插图
- **Fig 13.1** MDP 五元组 + 价值函数关系图；
- **Fig 13.2** Q-Learning vs SARSA 区别；
- **Fig 13.3** Policy Gradient vs Actor-Critic 框架；
- **Fig 13.4** PPO 的 clipping 损失曲线；
- **Fig 13.5** 世界模型 (World Model) 架构：Dreamer / MuZero；
- **Fig 13.6** Sim-to-Real 迁移策略：随机化 / 微调 / 系统识别。

## 本章小结
- RL 的核心数学是 Bellman 方程与价值迭代；
- Policy Gradient 与 Q-Learning 是两大算法家族；
- 离线 RL 让我们不必交互就能学习，对医疗 / 金融至关重要；
- 世界模型让 agent 在内部"想象"中规划，大幅提升样本效率；
- 具身 AI 的核心瓶颈是 sim-to-real，不是算法本身。

## 关键术语
MDP · Reward · Value Function (V/Q/A) · Bellman · Q-Learning · SARSA · DQN · Policy Gradient · REINFORCE · Actor-Critic · PPO · GAE · Offline RL · Model-Based RL · World Model · Dreamer · MuZero · Sim-to-Real · Domain Randomization

## 延伸阅读
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) —— RL 圣经
- Schulman et al. "Proximal Policy Optimization" (2017)
- Hafner et al. "DreamerV3" (2023)

---

# 第 14 章 · AI 系统工程、部署与 MLOps

## 学习目标
- **L1** 设计可复现的实验管理 (W&B / MLflow)；
- **L2** 配置数据并行 / 张量并行 / 流水线并行的混合训练；
- **L3** 部署一个 vLLM / TGI / SGLang 推理服务并测量吞吐和延迟；
- **L4** 实现一个完整的模型压缩流水线：剪枝 → 蒸馏 → 量化；
- **L5** 设计模型漂移监控与自动回滚机制。

## 本章导读
"模型只是 AI 系统的 5% 工程"。本章覆盖训练-部署-运营全链路。这一章对 Kobe 这样的 MLSys / AI-chip 方向尤为关键：你将设计的不只是芯片或算法，而是整个系统的协同。

## 前置知识
- [ ] §7-§9 大模型基础；
- [ ] Docker / Kubernetes 基础（可在线学）；
- [ ] §3.5 混合精度。

## 推荐插图
- **Fig 14.1** ML 实验管理工作流：超参 → 训练 → 日志 → 模型仓库；
- **Fig 14.2** 4 种并行策略叠加示意 (DP / TP / PP / EP)；
- **Fig 14.3** vLLM PagedAttention 内存管理；
- **Fig 14.4** 模型压缩管线：教师-学生蒸馏 + 量化 + 剪枝；
- **Fig 14.5** 模型监控仪表：延迟 P99 / 漂移 PSI / 业务 KPI / 用户反馈；
- **Fig 14.6** A/B + Canary + Shadow 三种部署策略对比。

## 本章小结
- 实验可复现 = 代码 + 数据 + 环境 + 随机种子全部锁定；
- 大模型训练 = 4D 并行的组合艺术，没有一种适合所有规模；
- 推理优化的瓶颈通常是 KV cache 内存，而非 FLOP；
- 模型压缩的工程价值常被低估，是边缘部署的核心；
- 监控漂移比训练新模型更早一步发现问题。

## 关键术语
MLOps · LLMOps · 数据并行 (DP) · 张量并行 (TP) · 流水线并行 (PP) · 专家并行 (EP) · DeepSpeed · FSDP · vLLM · TGI · SGLang · PagedAttention · Speculative Decoding · 蒸馏 (Distillation) · 量化 (Quantization) · 剪枝 (Pruning) · A/B Test · Canary / Shadow / Blue-Green Deployment · 漂移监控 (Drift Monitoring)

## 延伸阅读
- Huyen, *Designing Machine Learning Systems* (O'Reilly 2022)
- DeepSpeed 官方文档 + ZeRO 三阶段论文
- Kwon et al. "Efficient Memory Management for LLM Serving with PagedAttention" (vLLM, SOSP 2023)

---

# 第 15 章 · 评测、安全、对齐与治理

## 学习目标
- **L1** 设计一个覆盖鲁棒性 / 公平性 / 校准的综合评测套件；
- **L2** 区分隐私攻击的三种主要类型 (membership inference / model extraction / data extraction)；
- **L3** 解释 mechanistic interpretability 的 dictionary learning / SAE 思路；
- **L4** 在生成中实施事实性检测 + 引用追踪；
- **L5** 分析 EU AI Act 与中国《生成式 AI 服务管理办法》对你产品的合规要求。

## 本章导读
当 AI 进入医疗、金融、司法这些高风险领域，**"准确率高"远远不够**。本章覆盖评测体系、攻击防御、可解释性、治理监管。这一章对 NEXUS 项目尤其关键——医疗 AI 的合规要求是产业的最高标准之一。

## 前置知识
- [ ] §7-§10 LLM 基础；
- [ ] §6.5 表示学习。

## 推荐插图
- **Fig 15.1** 评测维度地图：准确 / 鲁棒 / 公平 / 校准 / 安全 / 可解释；
- **Fig 15.2** 对抗攻击谱：FGSM → PGD → C&W → 物理攻击；
- **Fig 15.3** 幻觉检测三种方法：自一致性 / 检索校验 / 不确定性估计；
- **Fig 15.4** SAE 字典学习提取可解释特征 (Templeton 2024)；
- **Fig 15.5** 监管合规矩阵：欧盟 vs 美国 vs 中国 vs 英国。

## 本章小结
- 评测必须是多维度的，单一指标可被博弈；
- 隐私 / 安全 / 鲁棒 / 公平是工程时必须**同时**考虑的；
- Mechanistic Interpretability 提供了打开黑盒的工具；
- 治理不是技术问题的对立面，而是技术设计的约束；
- 医疗 / 金融 / 司法 AI 必须有可审计、可回溯的决策路径。

## 关键术语
评测 (Evaluation) · 基准 (Benchmark) · MMLU · MT-Bench · 校准 (Calibration) · 对抗样本 · FGSM · PGD · 公平性 (Fairness) · 差分隐私 (DP) · 成员推断 · 模型提取 · Mechanistic Interpretability · SAE (Sparse Autoencoder) · Constitutional AI · Red Teaming · EU AI Act · NIST AI RMF

## 延伸阅读
- Templeton et al. "Scaling Monosemanticity" (Anthropic 2024)
- Perez et al. "Discovering Language Model Behaviors with Model-Written Evaluations" (2022)
- *AI Index Report* (Stanford HAI, 年度更新)
- EU AI Act 全文中文摘要

---

# 第 16 章 · 应用与未来：搜索、办公、医疗、金融、AI4Science

## 学习目标
- **L1** 分析 AI 重构搜索 / 推荐 / 广告系统的关键技术节点；
- **L2** 描述 AI 在医疗影像 / 药物发现 / 临床决策三个领域的渗透模式；
- **L3** 评估 AI for Science 在材料、生物、天文、气候四个学科的方法学突破；
- **L4** 列出未来 10 年 AI 研究的 5-7 个开放问题 + 学习路线；
- **L5** 制定自己的 5 年 AI 研究 / 工程职业规划。

## 本章导读
本章是全书的"应用全景图 + 未来展望"。AI 不只是技术，更是**生产关系的重塑工具**。本章帮你建立"哪些行业先被 AI 颠覆 / 哪些行业最后被颠覆"的产业地图，以及你个人应该把职业押注在哪条赛道上。

## 前置知识
- [ ] §1-§15 全部章节（本章是综合应用）。

## 推荐插图
- **Fig 16.1** 各行业 AI 渗透度时间线（2015-2030）；
- **Fig 16.2** 搜索-RAG-Agent 三代信息获取范式更替；
- **Fig 16.3** 医疗 AI 的"读 - 测 - 诊 - 治 - 监"五环；
- **Fig 16.4** AI for Science 闭环：假设生成 → 仿真 → 实验 → 数据 → 假设；
- **Fig 16.5** 未来 10 年开放问题地图：效率 / 可靠 / 可解释 / 世界模型 / 具身 / 对齐 / 持续学习。

## 本章小结
- 搜索 / 推荐 / 广告正经历 AI 重构的第二次浪潮；
- 高风险行业 (医疗 / 金融 / 法律) 的 AI 渗透节奏由监管而非技术决定；
- AI for Science 可能是未来 10 年最大的科学杠杆；
- 开放问题：效率、可靠性、可解释性、世界模型、具身智能、持续学习、对齐治理；
- 终极路线：扎实数学 → 全栈知识 → 至少一个领域专深 + 持续阅读前沿。

## 关键术语
搜索重构 · RAG-First Search · 推荐系统 · CTR Prediction · 医疗 AI · 药物发现 · 蛋白质折叠 (AlphaFold) · AI for Science · 自动化科研 · 持续学习 · 灾难性遗忘 · 世界模型 · AGI · ASI · AI 安全 · 算力主权

## 延伸阅读
- Sutton "The Bitter Lesson" (2019)
- Anthropic "Machines of Loving Grace" (Amodei 2024)
- Stanford HAI *AI Index Report* (年度)
- *Why Greatness Cannot Be Planned* (Stanley & Lehman) —— 关于开放式探索的元方法

---


# 全书统一的延伸阅读"四级火箭"

每章延伸阅读建议按这个分层组织：

1. **必读教科书章节** —— 圣经级文本对应章节
2. **核心论文 1-2 篇** —— 该领域的里程碑
3. **当代实践博客 / 工程文档** —— Anthropic / OpenAI / DeepMind / 顶级工业实验室
4. **可选进阶 1-2 项** —— 综述论文 / 代码仓库 / 视频课程
