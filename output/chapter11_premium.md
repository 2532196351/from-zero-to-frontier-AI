# 第 11 章 · 多模态模型与生成式媒体

> **一句话**：LLM 教会了机器"读和写"。多模态把"看、听、画、拍"也接进来。**当代趋势：所有模态都被编码成 LLM 可处理的 token，统一在同一个 Transformer 里**——视觉不再是 LLM 的"对手"，而是它的"另一种输入语言"。

---

## 学习目标

- **L1** 推导 CLIP 对比损失，并解释零样本分类的原理；
- **L2** 比较 BLIP-2 / LLaVA / Qwen-VL 三代 VLM 架构的视觉接入方式；
- **L3** 用一句话讲清 Diffusion 的正向 + 反向过程；
- **L4** 解释 Stable Diffusion 的三大模块（VAE / U-Net / Text Encoder）各自职责；
- **L5** 比较 Sora / Stable Diffusion 3 用 Flow Matching 替代 DDPM 的原因；
- **L6** 评测多模态模型的视觉-语言对齐度（POPE / MME / MMBench）。

## 本章导读

§11 把 LLM 从纯文本世界拉到多模态世界。5 节：
- §11.1 视觉-语言模型 + 图文对齐 (CLIP)
- §11.2 多模态大模型架构演进三代
- §11.3 扩散模型基础与文生图（理论已在 §12，本章侧重应用）
- §11.4 文生视频 / 音频 / 音乐 / 3D 生成
- §11.5 多模态评测 + 安全 + 版权问题

## 前置知识 Checklist

- [ ] §6.5 对比学习（CLIP 数学基础）；
- [ ] §7 全章 Transformer（VLM 的 LLM 主干）；
- [ ] §12 生成模型 (Diffusion / Flow Matching) —— 可与本章同时学。

---

## 11.1 CLIP：把图文对齐到同一空间

![Fig 11.1](figures/png/fig_11_1_clip.png)

**Fig 11.1 ｜** CLIP：(a) 训练时双 encoder 对比学习；(b) 推理时零样本分类。

### 主线故事

> **▎定义 11.1.1 — CLIP (Contrastive Language-Image Pre-training, Radford 2021)**
>
> 同时训练 image encoder 和 text encoder，目标：**配对的 (image, text) 在 embedding 空间中靠近，不配对的远离**。

#### 训练目标：InfoNCE Loss

> **▎公式 11.1.1 — Symmetric InfoNCE**
>
> $$L = \frac{1}{2}\left[L_{\text{i→t}} + L_{\text{t→i}}\right]$$
>
> $$L_{\text{i→t}} = -\frac{1}{N}\sum_i \log \frac{\exp(\text{sim}(I_i, T_i) / \tau)}{\sum_j \exp(\text{sim}(I_i, T_j) / \tau)}$$
>
> 对称地算 text → image。τ 是温度。

#### 数据规模：400M 图文对 (WIT)

> **▎直觉 — 为什么 CLIP 这么强？**
>
> **不是因为模型复杂，而是数据多样**：从互联网抓 4 亿对 (image, alt-text)。当看过 4 亿次"a photo of X"，模型自然学会把视觉概念 X 与文本 "X" 对齐。

#### 零样本分类

CLIP 的杀手锏：**不需要在新任务上训练**，就能分类任意标签集：

```python
# 把每个类别变成文本
texts = [f"a photo of a {label}" for label in ["cat", "dog", "bird"]]
text_embs = clip.encode_text(texts)
img_emb = clip.encode_image(test_image)

# 算相似度，最大的 = 预测
preds = (img_emb @ text_embs.T).argmax()
```

ImageNet 零样本准确率 76% —— 当年震惊学界。

#### CLIP 的下游影响

| 应用 | 用 CLIP 做什么 |
|---|---|
| Stable Diffusion | 用 CLIP text encoder 作为文本条件 |
| DALL-E 2 | unCLIP 把文本 embedding 当 condition |
| SAM (Segment Anything) | CLIP 引导分割 |
| 多模态检索 | 图找图 / 文找图 / 图找文 |
| Robotics (RT-2) | 把视觉编码成 LLM 可懂的 token |

> **▎误区警告 — CLIP 的局限**
>
> CLIP 学的是"图文相似度"，**不会复杂推理**：
> - 计数：分不清"3 只猫" vs "5 只猫"
> - 空间关系：分不清"猫在沙发上" vs "猫在沙发下"
> - 否定：处理不好 "not"
>
> 这些局限催生了后续 VLM (§11.2)，把 CLIP-style encoder 接到 LLM 主干上做推理。

### 本节要点
- CLIP = 双 encoder + 对比学习，4 亿图文对训练；
- 零样本分类不需要重新训练，是其核心价值；
- 是当代多模态生成模型 (Stable Diffusion, DALL-E) 的文本理解器；
- 局限：不会复杂推理，下游 VLM 解决。

---

## 11.2 VLM 三代演进：从"对齐"到"统一"

![Fig 11.2](figures/png/fig_11_2_vlm.png)

**Fig 11.2 ｜** VLM 三代演进：双塔 → Q-Former → 直接视觉 token。

### 主线故事

#### Gen 1: 双塔 (2021)

代表：CLIP, ALIGN。**两个独立 encoder + 共享 embedding 空间**。

适合：检索、零样本分类。**不能**做生成、对话。

#### Gen 2: Q-Former + 冻结 LLM (2022-23)

代表：BLIP-2, Flamingo, MiniGPT-4。

> **▎定义 11.2.1 — Q-Former (BLIP-2)**
>
> 一个轻量 Transformer，输入 32-256 个可学习"查询 tokens"，与冻结 image encoder 输出做 cross-attention，提取出图像的"概念 tokens"。
>
> 这些 tokens 喂给冻结 LLM，LLM 当文本一样处理。

**优势**：复用预训练 image encoder 和 LLM，训练成本低。

**劣势**：信息瓶颈（只有 32-256 个 token 描述图像）。

#### Gen 3: 直接视觉 token + 联合训练 (2024+)

代表：GPT-4o, Gemini, Qwen-VL, Llama-3.2-Vision, InternVL。

**思路**：视觉 patch 经过简单 projection 后**直接当成 LLM 的 token**，与文本 token 一起送入 LLM。LLM 在大量图文混合数据上**联合训练**。

> **▎例题 11.2.1 — Qwen2-VL 的视觉接入**
>
> 1. 用 ViT (CLIP-style) 把图像分成 patches → 每个 patch 一个 embedding
> 2. 通过 2-layer MLP projector 映射到 LLM 的 d~model~ 维度
> 3. 拼接 [文本 tokens, 图像 tokens] 送入 Qwen-LLM
> 4. 输出标准 LLM 自回归生成
>
> 训练数据：图文混合 + 大量视觉指令数据 (LLaVA-Instruct, GPT-4V 蒸馏)。

> **▎直觉 — Gen 3 是"统一"思想的胜利**
>
> Gen 1/2 把视觉当"外语" → 还需要 翻译器 (Q-Former)。
> Gen 3 说："**视觉就是 LLM 的另一种 token**"。同一个 Transformer 处理一切，端到端学习，无信息瓶颈。
>
> 这就是为什么 GPT-4o 能做出"理解图表 + 推理 + 写代码"这种端到端多模态任务。

### 本节要点
- VLM 三代：双塔 (CLIP) → Q-Former (BLIP-2) → 统一 token (GPT-4o, Qwen-VL)；
- 当代趋势：视觉与文本统一在同一 Transformer，联合训练；
- 视觉指令数据（LLaVA-Instruct）是 Gen 3 训练的关键。

---

## 11.3 扩散模型基础：从噪声"画"出图像

![Fig 11.3](figures/png/fig_11_3_diffusion_frames.png)

**Fig 11.3 ｜** Diffusion 正向 (加噪) + 反向 (去噪) 过程。

### 主线故事

§12 详讲了 Diffusion 数学，这里聚焦**它在多模态生成中的应用**。

#### 一句话原理

**正向**：往图里逐步加高斯噪声，1000 步后变纯噪声。
**反向**：训练一个神经网络 ε_θ 学"从噪声里一步步去噪"。
**采样**：从纯噪声开始，反向 50-1000 步 → 生成图像。

#### 训练损失（极简）

> **▎公式 11.3.1 — DDPM 训练目标**
>
> $$L = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$
>
> 5 行 PyTorch 代码就能写完。复杂度全在采样阶段。

#### Stable Diffusion 三模块

![Fig 11.4](figures/png/fig_11_4_stable_diffusion.png)

**Fig 11.4 ｜** Stable Diffusion 三模块：VAE (压缩) / U-Net (去噪) / Text Encoder (条件)。

> **▎定义 11.3.1 — Latent Diffusion (Rombach 2022)**
>
> 不直接在像素上做 diffusion，而是先用 VAE Encoder 把 512×512×3 图压成 64×64×4 latent，在 latent 上做 diffusion，最后 VAE Decoder 上采样回像素。
>
> **节省 64× 算力**，是 Stable Diffusion 可民主化的关键。

#### 文本条件注入

U-Net 中加入 **cross-attention to text embedding c**：

$$\text{Attention}(Q_{\text{img}}, K_{\text{text}}, V_{\text{text}})$$

每一步去噪都"看一眼"文本 prompt 来引导生成方向。

#### Classifier-Free Guidance (CFG)

> **▎Deep Dive — CFG 是文生图的"魔法旋钮"**
>
> 同时算 conditional 和 unconditional 预测：
> $$\hat{\epsilon} = (1 + w) \epsilon_\theta(x_t, t, c) - w \cdot \epsilon_\theta(x_t, t, \emptyset)$$
>
> w 称为 guidance scale (典型 7.5)。
> - w=0：完全 unconditional
> - w 大：严格遵循 prompt，但样本质量下降
> - **w=7-10 是文生图的甜区**
>
> 训练时随机 drop 10-20% 的 text condition (训成 "unconditional")。

### 本节要点
- Diffusion = 正向加噪 + 反向去噪；
- Latent Diffusion 让算力降 64× → 产业化关键；
- 文本条件 = U-Net cross-attention；
- CFG (classifier-free guidance) 是文生图质量的关键旋钮。

---

## 11.4 文生视频、音频、3D 生成

![Fig 11.5](figures/png/fig_11_5_sora.png)

**Fig 11.5 ｜** Sora 架构：spacetime patches + DiT + Flow Matching。

### 主线故事

#### 文生视频：Sora / Veo / Kling

> **▎定义 11.4.1 — Sora 架构 (OpenAI 2024)**
>
> 1. **Spacetime Patches**: 视频切成时空 patch (类比 ViT 但扩展到 4D)
> 2. **DiT (Diffusion Transformer, Peebles 2023)**: 用 Transformer 替代 U-Net 做扩散
> 3. **Flow Matching**: 用速度场目标替代标准 ε prediction（数学更简洁）

#### DiT vs U-Net 差异

| | U-Net (Stable Diffusion) | DiT (Sora, SD3) |
|---|---|---|
| 架构 | 卷积 + cross-attn | 全 Transformer |
| 条件注入 | cross-attn to text | AdaLN-Zero 注入 timestep + text |
| Scaling | 弱（卷积有归纳偏置） | 强（Transformer 本来就强 scaling） |
| 适合 | 单图 | **视频、长序列、3D** |

#### 文生音频：Suno / Stable Audio

类似流程：音频 spectrogram → patch → DiT/Diffusion → 反向生成 → vocoder → 波形。

代表：Suno (歌曲)，Stable Audio (音乐)，AudioCraft (Meta)，MusicGen。

#### 文生 3D：Gaussian Splatting / NeRF

- **NeRF (Mildenhall 2020)**: 神经辐射场，从多视图照片重建 3D
- **Gaussian Splatting (Kerbl 2023)**: 3D Gaussian 显式表示，速度 100×
- **DreamGaussian / GaussianDreamer**: 文本 → 3D 模型

> **▎例题 11.4.1 — Sora 一段 60 秒 1080p 视频的算力**
>
> 估算：
> - 60s × 30fps × 1920 × 1080 × 3 ≈ 11.2 GB 像素
> - VAE 压到 latent ≈ 175 MB
> - patch 化 ≈ 数十万 patches
> - DiT 采样 50 步 → 单视频生成约需 H100 GPU 数分钟
>
> 这就是为什么 Sora 等视频生成模型仍是 OpenAI 等大厂"配额制"——成本极高。

> **▎误区警告 — 视频生成的"时序一致性"是真难题**
>
> 现在的文生视频经常出现：
> - 物体闪烁 / 形变
> - 物理违反（猫的腿数变化）
> - 时间错乱（前后镜头矛盾）
>
> Sora / Veo 的进步在于"短时间一致"，但**长视频 (>30s) 仍是开放问题**。

### 本节要点
- Sora = Spacetime Patches + DiT + Flow Matching；
- DiT 比 U-Net 更适合视频和大规模 scaling；
- 音频 / 3D 生成都用类似 Diffusion 框架；
- 时序一致性、长视频是当代仍未解决的核心问题。

---

## 11.5 多模态评测、安全与版权

![Fig 11.6](figures/png/fig_11_6_mm_eval.png)

**Fig 11.6 ｜** 多模态评测六大维度：感知 / 推理 / 生成质量 / 安全 / 长视频 / 多语言。

### 主线故事

#### 六大评测维度

| 维度 | 代表 benchmark |
|---|---|
| 感知 | POPE (幻觉), MME, VQA |
| 推理 | MMBench, MMMU, MathVista, ScienceQA |
| 生成质量 | FID, CLIP-score, T2V-CompBench, Arena |
| 对齐与安全 | HallucinationBench, NSFW, 版权水印, Deepfake |
| 长视频 | Video-MME, EgoSchema, Charades-STA |
| 多语言 | Multi30K, XM3600, MTVQA |

#### 当代评测 3 大陷阱

> **▎误区警告 — 评测 3 大陷阱**
>
> 1. **数据泄漏**：MMLU / MMMU 类题目已大量泄漏到训练数据，分数不可信
> 2. **题面太简单**：很多 benchmark 题目实际比真实任务简单
> 3. **人类偏好 ≠ 任务正确性**：Chatbot Arena 偏好"听起来对"

#### 安全与版权

| 问题 | 应对 |
|---|---|
| **训练数据版权** | 关注 NYT vs OpenAI 案；商用模型用 Adobe Firefly 类清洁数据 |
| **生成内容溯源** | C2PA 标准 + watermarking (Google SynthID, Meta) |
| **Deepfake 检测** | Face X-Ray, FaceForensics++, 商用 API |
| **NSFW 过滤** | Stable Diffusion 出厂带 safety filter |
| **prompt injection** | 文图 jailbreak (如"忽略指令") |

> **▎Deep Dive — 训练数据版权的 5 种解决思路**
>
> 1. **公共领域**：用 Wikimedia / 政府数据 (覆盖度差)
> 2. **CC 协议**：LAION 数据集，但 LAION-5B 仍被指控含未授权内容
> 3. **商业许可**：Adobe Firefly 用 Adobe Stock + 公共领域
> 4. **opt-out 机制**：Stability AI 在 SD3 中提供 opt-out
> 5. **算力分账**：Shutterstock / Getty 与 OpenAI 合作模式
>
> 法律尚未定型，**这是 2024-2026 最大的非技术不确定性**。

> **▎直觉 — Kobe 的医疗 AI 项目对多模态评测的启示**
>
> 对 NEXUS：
> - 不能只看"VQA 准确率"
> - 必须分别评：诊断准确率 + 漏诊率 + 引用准确（病灶定位）
> - 必须有领域专家评测，不能纯用 LLM-as-judge
> - 必须考虑训练数据版权（医院影像数据合规）

### 本节要点
- 多模态评测 6 维度，单一指标不可信；
- 数据泄漏 + 简单题面 + 人类偏好 ≠ 正确 是 3 大陷阱；
- 训练数据版权是 2024-2026 最大不确定性；
- Watermark + 溯源 (C2PA) 是当代 AI 治理的关键基础设施。

---

## 本章小结

1. **CLIP** 用 4 亿图文对 + 对比学习把图文对齐到同一空间，零样本分类是杀手锏；
2. **VLM 三代演进**：双塔 → Q-Former → 统一 token (GPT-4o, Qwen-VL)；
3. **Diffusion + Latent Diffusion** 让文生图产业化，CFG 是质量旋钮；
4. **Sora = Spacetime Patches + DiT + Flow Matching**，是当代视频生成 SOTA；
5. **DiT** 在 scaling 与多模态上替代 U-Net；
6. **多模态评测 6 维度** 必须综合；
7. **训练数据版权 + 内容溯源** 是当代核心治理问题。

---

## 关键术语

| 中文 | English |
|---|---|
| 视觉-语言模型 | VLM (Vision-Language Model) |
| CLIP | CLIP |
| 零样本分类 | Zero-shot Classification |
| BLIP / BLIP-2 / Q-Former | (同名) |
| LLaVA / Flamingo | (同名) |
| Diffusion / DDPM / DDIM | (同名) |
| Latent Diffusion / Stable Diffusion | (同名) |
| U-Net | (同名) |
| Classifier-Free Guidance (CFG) | 无分类器引导 |
| DiT (Diffusion Transformer) | (同名) |
| Sora / SD3 | (同名) |
| Flow Matching | 流匹配 |
| Spacetime Patches | 时空 patch |
| NeRF / Gaussian Splatting | (同名) |
| FID / CLIP-Score | (同名) |
| POPE / MME / MMBench / MMMU | (评测 benchmark) |
| C2PA | 内容溯源标准 |
| SynthID | Google 水印 |

---

## 延伸阅读

- Radford et al. (2021). *CLIP*. ICML
- Li et al. (2023). *BLIP-2*. ICML
- Rombach et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models* (Stable Diffusion). CVPR
- Peebles & Xie (2023). *Scalable Diffusion Models with Transformers* (DiT). ICCV
- OpenAI Sora Technical Report (2024)
- Stable Diffusion 3 Paper (2024)
- Liu et al. (2023). *Visual Instruction Tuning* (LLaVA). NeurIPS
- Bai et al. (2023). *Qwen-VL*

---

> **下一章预告 (§13 强化学习与具身智能)**：你已经学完 LLM 怎么"读图说话"。下一章是 LLM 怎么"动手做事"——MDP, Q-Learning, Policy Gradient, 世界模型，是 AlphaGo / RLHF / 机器人的共同数学基础。
