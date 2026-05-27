# 从零到前沿 · AI 全栈教材

> 一本面向 **0 基础学习者** 的人工智能教材：从张量微积分到 Transformer / RLHF / Diffusion / Agent / AI for Science，**16 章 100% 重写 + 96 张原创插图 + 双层 Goodfellow-style 排版**。
>
> *A 0-to-frontier AI textbook in Chinese — 16 chapters fully rewritten, 96 original figures, dual-tier (main flow + Deep Dive box) pedagogy.*

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE-CODE)

---

## 📖 这是什么

如果你想从「听过 ChatGPT」到「能读懂 NeurIPS 论文」，本书提供完整路径：

| 章 | 主题 | 图数 |
|---|---|---|
| 1 | 序言：四次浪潮 + 概念家谱 + 学习者地图 | 8 |
| 2 | 数学基础：张量 / 微积分 / 概率 / 信息论 | 6 |
| 3 | 优化：SGD / Adam / 混合精度 | 5 |
| 4 | 经典 ML：SVM / 决策树 / 贝叶斯 / 集成 | 6 |
| 5 | 神经网络基础：MLP / 激活 / 归一化 / Dropout | 6 |
| 6 | 经典深度架构：CNN / RNN / GNN / 对比学习 | 5 |
| 7 | Transformer：Attention / Scaling Laws | 7 |
| 8 | 大模型训练：SFT / RLHF / DPO / LoRA / Reasoning RL | 7 |
| 9 | 前沿效率：MoE / MLA / Mamba / BitNet / FlashAttention | 6 |
| 10 | RAG + Agent：检索 / 工具调用 / 多智能体 | 6 |
| 11 | 多模态：CLIP / VLM / Diffusion / Sora | 6 |
| 12 | 生成模型：VAE / GAN / Flow / Diffusion 统一视角 | 6 |
| 13 | 强化学习 + 具身：MDP / Q-Learning / PPO / 世界模型 | 6 |
| 14 | MLOps：并行训练 / vLLM / 蒸馏 / 部署 | 6 |
| 15 | 评测 + 安全 + 治理：SAE / 对抗 / EU AI Act | 5 |
| 16 | 应用 + 未来：行业渗透 / AI for Science / 开放问题 | 5 |

**总计**：~140k 字 / 96 张原创插图 / 150+ 教学 box / 400+ 关键术语中英对照 / 150+ 延伸阅读。

---

## 🎯 三大特色

### 1. 双层 Goodfellow-Style 排版
- **主线**：高中数学水平的 0 基础叙述
- **进阶层**：研究生级深入内容下沉到 `▎Deep Dive` box，可跳过

### 2. 8 种教学 box
- **▎定义** 术语首次出现的形式化定义
- **▎直觉** 把数学概念翻译成生活类比
- **▎公式** 数学定理、损失函数、闭式解
- **▎Deep Dive** 研究生级深入
- **▎例题** worked example
- **▎历史** 论文八卦 / 人物 / 失败教训
- **▎误区警告** 常见错误理解
- **▎延伸阅读** 关键论文 / 教材 / 视频清单

### 3. 96 张原创插图
全部 Python matplotlib 源码可复跑（`figures/src/fig_*.py`），方便二次创作 / 配色调整 / 翻译。

---

## 📂 仓库结构

```
.
├── README.md                              ← 你正在读的文件
├── TEXTBOOK_BLUEPRINT.md                   ← 教材设计规范（视觉、box、章节脚手架）
├── NEXT_STEPS.md                          ← 多 session 推进路线（已 100% 完工）
├── LICENSE                                ← 内容 CC-BY-4.0
├── LICENSE-CODE                           ← 代码 MIT
│
├── output/
│   ├── AI_v3.4.docx                       ← ⭐ 主输出：完整的 .docx 教材（36 MB）
│   ├── chapter{1..16}_premium.md          ← 16 章 Markdown 源码（编辑这些来修改内容）
│   ├── scaffolds.md                       ← 章节脚手架（学习目标/小结/术语等）
│   ├── unified_book.md                    ← 拼装好的全书 Markdown（自动生成）
│   ├── assemble_book.py                   ← 装配脚本：MD → unified MD
│   └── patch_math*.py                     ← 公式排版优化脚本
│
├── figures/
│   ├── src/                               ← 96 张图的 Python matplotlib 源码
│   │   ├── style.py                       ← 共享配色 + 字体设置
│   │   └── fig_{1..16}_*.py               ← 每章对应的图脚本
│   ├── png/                               ← 96 张 PNG @ 300 DPI（用于 docx）
│   └── svg/                               ← 96 张 SVG 矢量（可编辑、印刷级）
│
├── src/
│   ├── AI_original.docx                   ← 原始稿（编辑前的版本）
│   ├── AI_source.md                       ← 原稿的 Markdown 提取
│   └── chapters/ch{01..16}.md             ← 原稿按章拆分
│
└── prompts/
    └── CARTOON_PROMPTS.md                 ← 卡通插图 GPT-Image-1 prompts (待生成 ~45 张)
```

---

## 🚀 快速使用

### 阅读
直接下载 [`output/AI_v3.4.docx`](output/AI_v3.4.docx) 用 Word / WPS / Google Docs 打开。

### 修改 / 二创
1. 编辑对应章节的 `output/chapter{N}_premium.md`
2. 如需新图，写 `figures/src/fig_{N}_*.py`（参考已有图的风格）
3. 重新生成图：
   ```bash
   cd figures/src && python3 fig_N_xxx.py
   ```
4. 重新装配 docx：
   ```bash
   cd output
   python3 assemble_book.py
   pandoc unified_book.md -o AI_v3.4.docx \
     --from markdown --to docx --toc --toc-depth=3 \
     --top-level-division=chapter \
     --resource-path=..:../figures/png
   ```

### 依赖
```bash
# Python 3.10+
pip install matplotlib numpy scipy

# Pandoc 3.x
brew install pandoc            # macOS
# 或 apt install pandoc        # Linux
```

---

## 🎨 设计哲学

| 选择 | 理由 |
|---|---|
| **双层（主线 + Deep Dive）** | 既能给 0 基础读者也能给研究生 |
| **嵌入式 worked example，无独立习题** | 例题在讲解时即时检验，不打断阅读 |
| **96 张图全部原创 Python** | 可复跑、可改色、可翻译，不依赖闭源工具 |
| **Markdown 为源、docx 为输出** | 版本控制友好；可一键转 epub / pdf / html |
| **章节模块化** | 任意 1 章可独立用于工作坊 / 单课 |

---

## 🧱 技术栈

- **内容**：Markdown + LaTeX 数学
- **图**：matplotlib (Python) + Hiragino Sans GB（中文）+ Inter（英文）
- **装配**：Python 脚本 → pandoc → docx
- **可选**：GPT-Image-1 / DALL-E 3（卡通插图）

---

## 🛣️ 路线图

- [x] v3.4：16 章 Premium 完工 + 96 张图 + 公式专业排版 + WPS 字体兼容
- [ ] 卡通插图集成（约 45 张待用 GPT-Image-1 生成）
- [ ] 英文版翻译
- [ ] EPUB / HTML / PDF 导出
- [ ] 配套代码仓库（每章关键算法的 PyTorch 实现）
- [ ] 视频讲解（B 站 / YouTube）

欢迎 PR 或开 issue 讨论。

---

## 📜 协议

- **内容**（章节文字、插图）：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **代码**（figure 脚本、装配脚本）：MIT

引用时请保留作者标识。商业使用请遵守 CC-BY 协议（标注来源即可）。

---

## 🙏 致谢

- 原稿作者：本教材在原 16 章稿件基础上进行 0 基础重写 + 视觉化增强
- 教学灵感：Goodfellow et al. *Deep Learning* / Bishop *PRML* / 3Blue1Brown
- 工具：matplotlib、pandoc、Anthropic Claude、OpenAI

---

## 📮 联系

- Issue: 通过 GitHub Issues 反馈错别字 / 建议 / 改进
- 二创：欢迎 fork 并扩展，注明出处即可

> *"AI 知识每 6 个月翻新一遍，本书是起点不是终点。"*
