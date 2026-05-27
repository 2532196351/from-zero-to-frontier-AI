# 第 14 章 · AI 系统工程、部署与 MLOps

> **一句话**：训出 92% 准确率的模型 = AI 系统 5% 的工作。**剩下 95% 是让它在生产中跑得起、跑得稳、跑得便宜、并能持续改进**——这是 MLOps 的全部主题。

---

## 学习目标

- **L1** 设计可复现的实验管理 (W&B / MLflow)；
- **L2** 配置数据并行 / 张量并行 / 流水线并行的混合训练；
- **L3** 部署一个 vLLM / TGI / SGLang 推理服务并测吞吐和延迟；
- **L4** 实现完整模型压缩流水线：蒸馏 → 剪枝 → 量化；
- **L5** 设计模型漂移监控与自动回滚机制；
- **L6** 区分 A/B / Canary / Shadow / Blue-Green 四种部署策略。

## 本章导读

§14 对 Kobe (MLSys / AI-chip 方向) 尤其关键——你将设计的不只是芯片或算法，而是整个系统的协同。6 节：

- §14.1 实验管理与可复现性
- §14.2 分布式训练 (4D 并行)
- §14.3 推理服务 (vLLM, KV cache)
- §14.4 模型压缩 (蒸馏/剪枝/量化)
- §14.5 监控、漂移、反馈
- §14.6 部署策略 (A/B / Canary / Shadow)

## 前置知识 Checklist

- [ ] §7-§9 大模型基础；
- [ ] §3.5 混合精度；
- [ ] Docker / K8s 基础（可在线学）。

---

## 14.1 实验管理与可复现性

![Fig 14.1](figures/png/fig_14_1_exp_mgmt.png)

**Fig 14.1 ｜** ML 实验管理工作流。

### 主线故事

> **▎误区警告 — "我电脑上能跑就行"**
>
> 学生项目 vs 工业 ML 的最大区别。工业级要求：**任何一次实验都能被同事在 1 周后完全复现** (code + data + env + seed)。

#### 6 个工程组件

| 组件 | 工具 |
|---|---|
| 代码 + 配置版本 | Git + Hydra/OmegaConf |
| 超参网格 | W&B Sweep / Optuna / Ray Tune |
| 训练 jobs | Slurm / K8s + Docker |
| 日志 + Metrics | W&B / MLflow / TensorBoard |
| Artifact 仓库 | W&B Artifacts / MLflow Registry |
| 可复现性 | 随机种子 + 环境锁定 (uv / poetry) |

> **▎例题 14.1.1 — 一个最小可复现实验骨架**
>
> ```yaml
> # config.yaml (Hydra)
> seed: 42
> data:
>   path: s3://my-bucket/dataset-v3
>   hash: sha256-...
> model:
>   arch: transformer
>   d_model: 4096
> train:
>   lr: 3e-4
>   batch: 32
> env:
>   python: 3.11.6
>   pytorch: 2.1.0
>   cuda: 12.1
> git_commit: abc123def
> ```
>
> 把这份 config + git commit + data hash 一起记录，**任何同事拿到都能 1:1 重训**。

#### Logging 黄金法则

> **▎Deep Dive — 训练过程必须记的 7 件事**
>
> 1. **Loss / Metrics** 曲线（每 N 步）
> 2. **梯度范数** （检测梯度爆炸/消失）
> 3. **激活分布** （检测 ReLU 死亡 / softmax 饱和）
> 4. **学习率 / weight decay** 实际值
> 5. **GPU 利用率 / 显存** （工程性能）
> 6. **样本截屏** （生成模型必备）
> 7. **Validation metric** + **early stopping** 触发点

### 本节要点
- 可复现 = code + data + env + seed 全锁定；
- 工具栈：Hydra + W&B + Docker + Git 是当代标配；
- Logging 不只是 loss，要包括梯度 / 激活 / 资源。

---

## 14.2 分布式训练：4D 并行

![Fig 14.2](figures/png/fig_14_2_parallel.png)

**Fig 14.2 ｜** 4D 并行：DP / TP / PP / EP。大模型训练的"坐标系"。

### 主线故事

#### 4 种并行轴

| 轴 | 切什么 | 适合 |
|---|---|---|
| **DP (Data Parallel)** | 数据 → 不同 GPU | 单卡装得下模型，加大 batch |
| **TP (Tensor Parallel)** | 一层的权重矩阵切片 | 单层太大 (Megatron-LM) |
| **PP (Pipeline Parallel)** | 按层切到不同 GPU | 模型很深 (GPipe / 1F1B) |
| **EP (Expert Parallel)** | MoE expert 分到不同 GPU | MoE 模型 |

#### ZeRO: DeepSpeed 的内存优化

> **▎定义 14.2.1 — ZeRO Stages (Rajbhandari 2020)**
>
> - **ZeRO-1**: 优化器状态在 DP 之间切分
> - **ZeRO-2**: + 梯度切分
> - **ZeRO-3**: + 参数切分 (完全 sharded)
>
> ZeRO-3 = "DP 的形式 + TP 的内存效率"。Llama 训练默认。

#### FSDP: PyTorch 原生

PyTorch 的 **FullyShardedDataParallel** 是 ZeRO-3 的官方实现。**当代标准**。

> **▎例题 14.2.1 — Llama-3 405B 训练并行配置**
>
> Meta 报告：
> - **DP=128 (跨 node)**
> - **TP=8 (单 node 8 张 H100)**
> - **PP=4 (4-stage pipeline)**
> - **CP=8 (context parallel for 128k seq)**
> - 总 GPU = 16,384 张 H100
>
> 每个轴的选择基于：模型尺寸 / batch 大小 / 上下文长度 / 通信带宽 / 网络拓扑。

> **▎误区警告 — 并行不是免费的**
>
> 每个并行轴都加 **通信成本**：
> - DP: AllReduce gradients (大 cluster 带宽瓶颈)
> - TP: AllReduce activations (高频，必须用 NVLink)
> - PP: pipeline bubbles (10-20% 计算浪费)
>
> 实际中 **DP × TP × PP × EP** 的具体配置要根据硬件拓扑精调。

### 本节要点
- 4D 并行是大模型训练的"坐标系"；
- ZeRO/FSDP 提供"DP 形式 + TP 内存效率"；
- 实际配置要按硬件拓扑精调，没有万能解。

---

## 14.3 推理服务：vLLM 与 KV cache 优化

![Fig 14.3](figures/png/fig_14_3_vllm.png)

**Fig 14.3 ｜** PagedAttention：把虚拟内存思想搬到 LLM KV cache。

### 主线故事

#### 推理瓶颈不是算力，是显存

LLM 推理时**算力浪费严重**：
- Prefill 阶段 (处理 prompt) 算力高
- Decode 阶段 (生成 token) 算力低 → **GPU 90% 时间在等 KV cache 读写**

#### vLLM 的核心创新：PagedAttention

> **▎定义 14.3.1 — PagedAttention (Kwon 2023)**
>
> 借鉴 OS 虚拟内存：把 KV cache 切成 16-token 的 **block**，按需分配，不连续。
>
> 优势：
> 1. **零浪费**: 不预留 max_len（朴素方案显存利用 < 30%，PagedAttention > 90%）
> 2. **Prefix Sharing**: 多个请求共享 system prompt 的 KV cache
> 3. **Continuous Batching**: 同时处理不同长度的请求

#### 吞吐对比

| 方案 | 吞吐 (tok/s) | 显存利用 |
|---|---|---|
| Naive (HF) | 100 | <30% |
| TGI | 800 | 60% |
| **vLLM** | **2400** | **>90%** |
| SGLang | 3000+ | >90% |

#### Speculative Decoding

> **▎算法 14.3.1 — Speculative Decoding (Leviathan 2023)**
>
> 用一个**小的 draft model** 一次预测 K 个 tokens，**目标大模型一次验证**。
> - draft 对 → 接受 → 一次出 K tokens
> - draft 错 → 大模型从错的位置继续
>
> 加速 2-3× 而不损失质量。Anthropic / OpenAI 都用。

> **▎Deep Dive — 推理服务全栈优化**
>
> 1. **算子层**: FlashAttention, FlashDecoding
> 2. **内存层**: PagedAttention, KV quantization
> 3. **批处理层**: Continuous Batching, Dynamic Batching
> 4. **调度层**: Speculative Decoding, Multi-LoRA
> 5. **集群层**: 多机推理 (Ring Attention), Disaggregated Serving

### 本节要点
- 推理瓶颈是 KV cache 显存而非算力；
- vLLM PagedAttention 让显存利用率 >90%；
- Speculative Decoding 加速 2-3×；
- 推理优化是 5 层全栈协同。

---

## 14.4 模型压缩：蒸馏 + 剪枝 + 量化

![Fig 14.4](figures/png/fig_14_4_compress.png)

**Fig 14.4 ｜** 模型压缩管线：280× 内存压缩。

### 主线故事

#### 三种压缩技术

| 技术 | 压缩什么 |
|---|---|
| **Distillation** | 大模型 → 小模型 (架构小) |
| **Pruning** | 删冗余权重 (参数少) |
| **Quantization** | 降低精度 (位宽小) |

#### Knowledge Distillation

> **▎定义 14.4.1 — Hinton Distillation (2015)**
>
> 学生 S 模仿教师 T 的 soft output:
> $$L = \alpha \cdot L_{CE}(y, S(x)) + (1-\alpha) \cdot T^2 \cdot \text{KL}(\text{softmax}(z_T / T), \text{softmax}(z_S / T))$$
>
> T 是温度 (典型 2-4)，softmax 输出的 "soft labels" 包含 dark knowledge (类别间相对关系)，比 hard label 信息更丰富。

#### Pruning

| 类型 | 思路 |
|---|---|
| **Unstructured** | 把小权重置 0 (sparse matrix) |
| **Structured (channel/head)** | 删整个 channel/head (硬件友好) |
| **Lottery Ticket** | 找"中奖票"——小子网络也能匹敌大模型 |

#### Quantization

详见 §9.4 BitNet。当代标准：
- 训练: BF16 / FP16
- 推理: INT8 (GPTQ/AWQ) / INT4 / 极致 BitNet

#### 组合压缩

> **▎例题 14.4.1 — Llama-3-70B → 手机部署**
>
> 1. **Distillation**: 70B → 8B student (用 MiniLLM 类方法)
> 2. **Pruning**: 8B → 50% sparsity 4B effective
> 3. **Quantization**: BF16 → INT4 (GPTQ)
> 4. 最终: ~2 GB，可塞进 iPhone 16 Pro
>
> 性能损失 < 5%，推理速度 20× 提升。

### 本节要点
- 蒸馏 + 剪枝 + 量化 三件套，组合用最有效；
- Hinton soft labels 是 distillation 核心；
- 当代手机端 LLM 几乎都用 1-2 GB INT4 模型；
- 压缩是边缘部署 + 成本控制的命脉。

---

## 14.5 监控、漂移与反馈

![Fig 14.5](figures/png/fig_14_5_monitor.png)

**Fig 14.5 ｜** 6 维监控仪表盘：延迟 / 漂移 / KPI / 错误 / 成本 / 反馈。

### 主线故事

#### 6 类必监控指标

| 类别 | 指标 |
|---|---|
| **延迟** | P50 / P95 / P99 |
| **质量** | accuracy / hallucination rate / 用户反馈 |
| **资源** | GPU 利用率 / 显存 / 网络 |
| **业务 KPI** | CTR / 转化率 / 用户留存 |
| **漂移** | PSI / KL / KS test |
| **成本** | 单次请求成本 / 月度账单 |

#### Data Drift Detection: PSI

> **▎公式 14.5.1 — Population Stability Index**
>
> $$\text{PSI} = \sum_i (\text{actual}_i - \text{expected}_i) \cdot \ln\frac{\text{actual}_i}{\text{expected}_i}$$
>
> 经验阈值：
> - PSI < 0.1: 稳定
> - 0.1 < PSI < 0.2: 警告
> - PSI > 0.2: 显著漂移 → 触发再训练

#### 概念漂移 vs 数据漂移

| | 数据漂移 (Data Drift) | 概念漂移 (Concept Drift) |
|---|---|---|
| 定义 | P(X) 变了 | P(Y\|X) 变了 |
| 例 | 用户输入变多元 | 同样输入但用户期望变了 |
| 检测 | PSI 等 | 需要新标签 + 性能监控 |

#### 自动化反馈闭环

> **▎Deep Dive — Production AI 的反馈链路**
>
> 1. **数据采集**: 用户输入 + 模型输出 + 用户反馈
> 2. **质量评估**: LLM-as-judge / 规则 / 抽样人工标
> 3. **触发再训练**: PSI > 阈值 / 业务 KPI 下降
> 4. **新模型验证**: shadow → canary → 全量
> 5. **持续监控**: 回到 1

> **▎误区警告 — 监控不是事后**
>
> "上线后再加监控" = 灾难配方。**必须在模型部署前就 instrument**——所有日志、metrics、reference dataset 都准备好。

### 本节要点
- 6 类指标必监控：延迟 / 质量 / 资源 / KPI / 漂移 / 成本；
- PSI 是数据漂移的工业标准；
- 数据漂移 vs 概念漂移 检测方法不同；
- 自动化反馈闭环是当代 ML 系统标配。

---

## 14.6 部署策略

![Fig 14.6](figures/png/fig_14_6_deploy.png)

**Fig 14.6 ｜** 4 种部署策略：A/B / Canary / Shadow / Blue-Green。

### 主线故事

#### 四种部署策略对比

| 策略 | 流量分配 | 风险 | 信息收集 |
|---|---|---|---|
| **A/B Test** | 50/50 | 中 | 强 (统计显著) |
| **Canary** | 95/5 | 低 | 中 (实测但流量小) |
| **Shadow** | 100/100% (新只观察) | 极低 | 中 (但无用户反馈) |
| **Blue-Green** | 100/0 → 0/100 | 高 (一键切换) | 弱 |

#### 选型决策

> **▎直觉 — 怎么选？**
>
> - **新模型 + 高风险** (医疗 / 金融): Shadow → Canary → A/B
> - **小迭代** (微调更新): A/B 50/50
> - **架构重写** (后端服务): Blue-Green
> - **MLLM 升级** (从 GPT-4 → GPT-5): Canary 1% → 5% → 25% → 100%

#### 自动化回滚

> **▎例题 14.6.1 — 一个简单回滚规则**
>
> ```python
> def health_check(metrics):
>     return (
>         metrics.p99_latency < 500ms and
>         metrics.error_rate < 0.01 and
>         metrics.psi < 0.2 and
>         metrics.user_satisfaction > 0.85
>     )
>
> if not health_check(canary_metrics):
>     rollback_to_previous_version()
>     alert_oncall()
> ```
>
> 任何一项失败 → 自动回滚 + 告警。**生产 AI 系统的 SRE 必修**。

### 本节要点
- 四种部署策略适合不同风险场景；
- 高风险 LLM 升级建议：Shadow → Canary → A/B → 全量；
- 自动化回滚 + 告警是生产 AI SRE 必修；
- 部署不是"上线就结束"，是持续监控 + 迭代。

---

## 本章小结

1. **可复现实验** = code + data + env + seed 全锁定；
2. **4D 并行** (DP × TP × PP × EP) 是大模型训练坐标系；
3. **vLLM PagedAttention** 让推理显存利用 >90%；
4. **蒸馏 + 剪枝 + 量化** 组合让 70B 进手机；
5. **6 类监控** + PSI 漂移检测是 production 必备；
6. **A/B / Canary / Shadow / Blue-Green** 适合不同风险场景。

---

## 关键术语

| 中文 | English |
|---|---|
| MLOps / LLMOps | (同名) |
| 实验管理 (W&B / MLflow) | Experiment Tracking |
| Hydra / Omegaconf | (同名) |
| 数据/张量/流水/专家并行 | DP / TP / PP / EP |
| ZeRO / FSDP | (同名) |
| vLLM / PagedAttention | (同名) |
| Continuous Batching | 连续批处理 |
| Speculative Decoding | 推测解码 |
| 蒸馏 / 剪枝 / 量化 | Distillation / Pruning / Quantization |
| GPTQ / AWQ | (同名) |
| PSI | Population Stability Index |
| Data Drift / Concept Drift | 数据/概念漂移 |
| A/B / Canary / Shadow / Blue-Green | 部署策略 |
| SRE | Site Reliability Engineering |

---

## 延伸阅读

- Huyen. *Designing Machine Learning Systems* (O'Reilly 2022) —— MLOps 圣经
- Rajbhandari et al. (2020). *ZeRO*
- Kwon et al. (2023). *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM)
- Hinton et al. (2015). *Distilling the Knowledge in a Neural Network*
- Frantar et al. (2023). *GPTQ*
- Sculley et al. (2015). *Hidden Technical Debt in Machine Learning Systems*

---

> **下一章预告 (§15 评测安全治理)**：你已经能让模型上生产。下一章是**让它在医疗、金融、司法这些高风险场景安全运行**——评测、攻击、隐私、可解释、监管，是 AI 落地高风险行业的命脉。
