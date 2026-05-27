# 第 15 章 · 评测、安全、对齐与治理

> **一句话**：当 AI 进入医疗、金融、司法这些高风险领域，**"准确率 95%"远远不够**——你还要回答：错的那 5% 怎么发生？谁负责？怎么追责？怎么防止它被恶意攻击？这章是答案。

---

## 学习目标

- **L1** 设计一个覆盖鲁棒性 / 公平性 / 校准的综合评测套件；
- **L2** 区分隐私攻击的三种主要类型 (membership inference / model extraction / data extraction)；
- **L3** 解释 mechanistic interpretability 的 SAE / dictionary learning 思路；
- **L4** 在生成中实施事实性检测 + 引用追踪；
- **L5** 分析 EU AI Act / NIST AI RMF / 中国生成式 AI 服务管理办法的合规要求。

## 本章导读

§15 对 NEXUS 医疗 AI 项目尤其关键——医疗 AI 的合规要求是产业最高标准。5 节：

- §15.1 评测体系 (准确以外的 7 维)
- §15.2 鲁棒性 + 公平 + 隐私攻击
- §15.3 幻觉与事实性
- §15.4 可解释性 (SAE)
- §15.5 全球治理与合规

## 前置知识 Checklist

- [ ] §7-§10 LLM 基础；
- [ ] §6.5 表征学习。

---

## 15.1 评测体系：8 维度地图

![Fig 15.1](figures/png/fig_15_1_eval_map.png)

**Fig 15.1 ｜** 评测 8 维度雷达图：准确以外，还要看 7 维。

### 主线故事

> **▎误区警告 — 单一指标必被 game**
>
> Goodhart's Law: "When a measure becomes a target, it ceases to be a good measure."
>
> ImageNet 准确率 99%+ 的模型在真实世界对**晃动 / 噪声 / 雾霾**完全崩溃。MMLU 87% 的模型可能**根本不会算两位数加法**。

#### 8 维度评测

| 维度 | benchmark / 测法 |
|---|---|
| **准确性** | MMLU, GPQA, GSM8K, HumanEval |
| **鲁棒性** | 对抗样本 / OOD / 长尾测试 |
| **公平性** | bias / 性别族裔 / 跨语言公平 |
| **校准度** | Brier score / ECE / temperature scaling |
| **可解释** | Grad-CAM / SHAP / SAE features |
| **隐私** | DP-SGD 保证 / membership inference 抗性 |
| **安全** | 拒答测试 / 红队 / jailbreak 抗性 |
| **事实性** | TruthfulQA, FACTOOL, citation precision |

> **▎直觉 — 评测套件 vs 单指标**
>
> 想象招飞行员：不能只看"考试分数"，还要看反应 / 协作 / 心理 / 体能 / 紧急决策。**AI 评测同理 —— 一个数代替不了一个矩阵**。

#### 当代评测的 4 大陷阱

> **▎Deep Dive — 评测的 4 个坑**
>
> 1. **数据泄漏**: MMLU / HumanEval 早已大量泄漏到训练集 → 高分不可信
> 2. **题面简单化**: benchmark 题目人工设计，真实任务复杂得多
> 3. **静态评测过时**: 评测题集固定 → 模型学会"刷分"
> 4. **人类偏好 ≠ 正确**: Chatbot Arena 偏好"听起来对"

#### 解决方向：动态评测

- **私有 holdout sets**: 不公开，定期更新
- **自动生成新题**: LLM 出题 + 人工抽检
- **过程评测**: 不只看答案，看 CoT 过程
- **多评测员**: LLM-as-judge + 人类 + 规则

### 本节要点
- 8 维度评测套件 > 单一 benchmark；
- Goodhart's Law 让单指标必被 game；
- 数据泄漏 + 静态题集是当代评测两大顽疾；
- 动态评测 + 多维交叉验证是出路。

---

## 15.2 对抗攻击、公平性与隐私

![Fig 15.2](figures/png/fig_15_2_adversarial.png)

**Fig 15.2 ｜** 对抗样本：人眼不可见的微扰让 panda → gibbon。

### 主线故事

#### 对抗攻击谱

| 攻击 | 强度 | 防御难度 |
|---|---|---|
| FGSM (2014) 单步梯度 | 弱 | 易防 (adversarial training) |
| PGD (2017) 迭代 | 中 | 中 |
| C&W (2017) 优化最小扰动 | 强 | 难 |
| Universal Perturbation | 强 | 难 |
| 物理攻击 (贴纸/眼镜) | 强 + 实战 | 极难 |
| LLM Jailbreak | 强 + 文本域 | 极难 (Sharma et al. 2023) |

#### 公平性

> **▎定义 15.2.1 — 三种公平定义 (相互冲突！)**
>
> - **Demographic Parity**: P(Y=1 | A=0) = P(Y=1 | A=1)
> - **Equalized Odds**: P(Y=1 | Y=1, A=0) = P(Y=1 | Y=1, A=1)
> - **Calibration**: P(Y=1 | Y=p, A=0) = P(Y=1 | Y=p, A=1)
>
> **Chouldechova 2017**: 这 3 个定义**数学上不可能同时满足**（除非完美预测）。必须根据业务选一个。

> **▎例题 15.2.1 — COMPAS 案例**
>
> 美国累犯预测系统 COMPAS 被指控对黑人不公：
> - ProPublica: 黑人误判为高风险率更高 → 违反 Equalized Odds
> - COMPAS: 校准度跨种族一致 → 满足 Calibration
>
> **谁对？两者都对**——它们要求不同的公平定义。**这是 ML 公平性的根本困境**。

#### 三类隐私攻击

> **▎定义 15.2.2 — Membership Inference / Model Extraction / Data Extraction**
>
> - **Membership Inference**: 给定 (x, y)，判断 (x, y) 是否在训练集
> - **Model Extraction**: 通过 API query 复制模型权重 / 行为
> - **Data Extraction**: 从模型抽取训练样本 (LLM 背诵敏感数据)

#### 差分隐私 (DP)

> **▎定义 15.2.3 — ε-Differential Privacy (Dwork 2006)**
>
> 一个机制 M 是 ε-DP 的，iff 对任意相邻数据集 D, D' 和任意输出集 S：
> $$P[M(D) \in S] \leq e^\epsilon \cdot P[M(D') \in S]$$
>
> ε 越小越严格。**DP-SGD** (Abadi 2016) 在梯度上加噪声 + clip 实现 ε-DP 训练。

> **▎误区警告 — LLM "记住"训练数据是真实威胁**
>
> Carlini et al. 2021: GPT-2 能背诵训练集中只出现一次的随机字符串。
> Anthropic 2024 研究：大模型记忆率随规模增长。
>
> 对策：去重训练数据 + DP-SGD + Output filter。但**完美的"记忆抑制"还是开放问题**。

### 本节要点
- 对抗攻击在自动驾驶 / 人脸 / LLM 都是真实威胁；
- 3 种公平定义不可同时满足，必须按业务选；
- LLM 隐私攻击有 3 类，DP-SGD 是数学严格对策；
- 完美的对抗鲁棒 + 完美的隐私保护至今未达成。

---

## 15.3 幻觉与事实性

![Fig 15.3](figures/png/fig_15_3_hallucination.png)

**Fig 15.3 ｜** 幻觉检测三种主流方法：自一致性 / 检索校验 / 不确定性。

### 主线故事

#### 幻觉的数学下限

> **▎Deep Dive — Kalai & Vempala 2023 定理**
>
> 对任意 LLM，**hallucination rate 在长尾事实上有严格下限**：
> $$P(\text{hallucination}) \geq P(\text{single-occurrence facts in training})$$
>
> 直观：模型只见过一次的事实，无法准确区分"真有"vs"猜的"。**预训练阶段无法解决长尾幻觉**，必须靠 RAG 或后训练。

#### 三种检测方法

| 方法 | 思路 | 适用 |
|---|---|---|
| **Self-Consistency** | sample K 次取众数 | 数学 / 逻辑 |
| **Retrieval Verification** | 用 RAG 校验生成内容 | 事实问答 |
| **Uncertainty Estimation** | logit / entropy / verbal | 通用 |

#### Citation-Augmented Generation

让 LLM 生成时**强制带 citation**：

```
LLM 输出: "巴黎是法国首都 [1]。"
[1] 来源: Wikipedia, retrieved 2026-05

```

后台验证 citation 与生成内容是否一致 → 不一致 = 幻觉。

> **▎例题 15.3.1 — Anthropic Claude 的引用机制**
>
> Claude 在 RAG 场景下输出 `<cite index="3">...</cite>` 标签，前端高亮可点击。**人类用户能 1 秒核验**，是当代 LLM 防幻觉的工业最佳实践。

### 本节要点
- Kalai-Vempala 证明：长尾幻觉有数学下限；
- 三种检测：自一致 / 检索校验 / 不确定性；
- Citation 强制是当代防幻觉工业标准；
- 医疗 / 法律 / 金融 等场景必须 RAG + Citation。

---

## 15.4 可解释性：从 Grad-CAM 到 SAE

![Fig 15.4](figures/png/fig_15_4_sae.png)

**Fig 15.4 ｜** SAE: 从 LLM 多义神经元提取单义可解释 features。

### 主线故事

#### 三层可解释性

| 层级 | 工具 | 输出 |
|---|---|---|
| **黑盒** | SHAP / LIME / Permutation | "哪些输入特征重要" |
| **白盒** | Grad-CAM / IG / Attention | "模型看哪里" |
| **机制 (Mechanistic)** | Circuit / SAE / Probing | "模型怎么算的" |

#### Mechanistic Interpretability 革命

> **▎定义 15.4.1 — Sparse Autoencoder (SAE)**
>
> 把 LLM 隐层激活 $h \in \mathbb{R}^d$ 通过一个稀疏自编码器：
> $$z = \text{ReLU}(W_e h + b_e), \quad \hat{h} = W_d z + b_d$$
>
> Loss = recon + λ·‖z‖₁。学到的 z 是稀疏的**可解释 features**。

#### Templeton 2024 的发现

Anthropic 在 Claude 3 Sonnet 上提取出数千万 features，包括：
- "Golden Gate Bridge"
- "Code bug"
- "Sycophantic praise"
- "Person feeling sad"
- "Deception"

**因果干预**：人工激活某 feature → 模型行为改变。**这开启了真正"控制 LLM 行为"的可能性**。

> **▎Deep Dive — SAE 的意义**
>
> 传统可解释性问"模型做对了什么"。SAE 第一次让我们看到**模型内部的"概念存储位置"**——这是从"行为可解释"到"机制可解释"的飞跃。
>
> 对 AI 安全：可以**主动监测**"deception"等危险 features 是否激活，构建机制级 safety filter。

### 本节要点
- 可解释性三层：黑盒 / 白盒 / 机制；
- SAE 是 mechanistic interpretability 的当代工具；
- Templeton 2024 提取 Claude 数千万可解释 features；
- 机制可解释 + 因果干预 = 未来 AI safety 的关键。

---

## 15.5 全球治理：EU AI Act / NIST / 中国办法

![Fig 15.5](figures/png/fig_15_5_governance.png)

**Fig 15.5 ｜** 全球 AI 监管：四国路径分化。

### 主线故事

#### 四大监管框架

| 区域 | 主要框架 | 路径 |
|---|---|---|
| **EU** | EU AI Act (2024) | Risk-based, 最严 |
| **US** | NIST AI RMF + 加州 SB-1047 + Exec Order | 行业自律 + 部分立法 |
| **CN** | 生成式 AI 服务管理办法 (2023) | 许可证 + 内容审查 |
| **UK** | Pro-innovation framework | 部门监管 |

#### EU AI Act 的风险分级

> **▎定义 15.5.1 — EU AI Act 四级风险**
>
> 1. **不可接受风险** (禁止): 社会评分 / 实时人脸识别 (有例外)
> 2. **高风险**: 医疗 / 招聘 / 司法 / 关键基础设施 → 严格合规
> 3. **有限风险**: ChatGPT 类 → 透明度义务
> 4. **最小风险**: 垃圾邮件过滤等 → 无要求

#### 高风险 AI 的合规清单

1. 风险管理体系
2. 训练数据治理（无偏 / 代表性）
3. 技术文档 + Model Card
4. 自动化日志
5. 透明度（告知用户在用 AI）
6. 人类监督
7. 准确性 + 鲁棒性 + 网络安全
8. CE 认证 + 合格评估

> **▎例题 15.5.1 — NEXUS 医疗 AI 的合规路径**
>
> 假设 NEXUS 用于辅助诊断 → **高风险 AI**:
> - 必须做风险评估文档
> - 训练数据需多中心、多人口学
> - 必须有 human-in-the-loop
> - 每次诊断输出必须可追溯
> - CE Marking + 临床证据 (如同医疗器械)
>
> **预计合规工作量 = 算法开发工作量的 50-100%**。

#### 中国"生成式 AI 服务管理办法"

> **▎Deep Dive — 中国监管要点 (2023.8 生效)**
>
> 1. **算法备案**: 提供生成式服务必须先备案
> 2. **训练数据合法性**: 不得侵权 / 不得含违法信息
> 3. **内容标识**: 生成内容必须可识别 (深度合成规定)
> 4. **真人验证**: 提供者承担生成内容责任
> 5. **价值观引导**: 内容须符合社会主义核心价值观

#### 合规成本

> **▎误区警告 — "我先做出来再合规"**
>
> 经典灾难配方。合规不是"事后补丁"，是**架构设计阶段就要考虑**：
> - 数据采集协议
> - 审计日志格式
> - 用户告知 UX
> - 申诉机制 API
>
> 改造已上线系统的合规成本是从头设计的 5-10×。

### 本节要点
- EU AI Act 是当代最严，risk-based；
- 中国办法侧重许可证 + 内容审查；
- 高风险 AI (医疗/司法/招聘) 合规工作量 ≈ 算法工作量 50-100%；
- 跨境产品必须同时合规 4 套规则。

---

## 本章小结

1. **评测必须 8 维度**，单指标必被 game；
2. **对抗攻击 + 公平 + 隐私** 是 ML 安全三大支柱；
3. **幻觉有数学下限** (Kalai-Vempala)，必须 RAG + Citation；
4. **SAE Mechanistic Interpretability** 是当代 AI safety 最前沿；
5. **EU AI Act + 中国办法 + NIST RMF** 是全球合规三大框架；
6. **高风险 AI 合规** 工作量 = 算法工作量 50-100%。

---

## 关键术语

| 中文 | English |
|---|---|
| 评测维度 (8 维) | Evaluation Dimensions |
| Goodhart's Law | 古德哈特定律 |
| 对抗攻击 (FGSM/PGD/C&W) | Adversarial Attacks |
| 公平性 (3 种定义) | Fairness (DP / EO / Calibration) |
| 差分隐私 (DP-SGD) | Differential Privacy |
| Membership Inference | 成员推断攻击 |
| Model Extraction | 模型提取攻击 |
| Data Extraction | 数据提取攻击 |
| 幻觉 (Kalai-Vempala) | Hallucination |
| Self-Consistency | 自一致性 |
| Retrieval Verification | 检索校验 |
| Citation-Augmented | 引用增强 |
| Mechanistic Interpretability | 机制可解释 |
| Sparse Autoencoder (SAE) | 稀疏自编码 |
| Circuit | 计算回路 |
| EU AI Act | 欧盟 AI 法案 |
| NIST AI RMF | NIST AI 风险管理框架 |
| Risk-Based Regulation | 风险分级监管 |
| Algorithm Filing | 算法备案 |

---

## 延伸阅读

- Templeton et al. (2024). *Scaling Monosemanticity* (Anthropic)
- Kalai & Vempala (2023). *Calibrated Language Models Must Hallucinate*
- Carlini et al. (2021). *Extracting Training Data from Large Language Models*
- Sharma et al. (2023). *Towards Understanding Sycophancy in Language Models* (Anthropic)
- *EU AI Act* full text (2024)
- *NIST AI Risk Management Framework* (2023)
- 中国《生成式人工智能服务管理暂行办法》(2023)
- *AI Index Report* (Stanford HAI, 年度)

---

> **下一章预告 (§16 应用与未来)**：你已经掌握了 AI 全栈技术。最后一章是**地图全景** —— 各行业怎么被 AI 重塑、未来 10 年的 7 大开放问题、你自己的研究方向规划。
