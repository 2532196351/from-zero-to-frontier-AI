# 多 session 推进路线（v2.1 → v5.0+）

> **🎉 v3.0 FINAL — 100% Premium 完工** 🎉
>
> 全书 16/16 章全部 Premium 重写完成。新增 Ch 13 RL/具身 (6 图) + Ch 14 MLOps (6 图) + Ch 15 评测安全治理 (5 图) + Ch 16 应用未来 (5 图) = 22 张新图。
>
> **AI_v3.0.docx 已生成（36 MB / 96 张原创插图 / 16 章 0-基础 Premium 重写）**。

---

> 本 session 完成了什么、下一个 session 该做什么、整本书完工到 v5.0 大概需要几个 sessions。

---

## ✅ 本 session 已交付

### 设计 / 蓝图
- `TEXTBOOK_BLUEPRINT.md` —— 视觉识别、双层版面、9 种 box、章节脚手架规范
- `prompts/CARTOON_PROMPTS.md` —— 32+ 张卡通图 prompts，待你跑 GPT-Image-1

### 第 1 章 Premium（深做样板）
- `output/chapter1_premium.md` —— 0-基础重写主线 + 12 个 box（定义/直觉/Deep Dive/例题/历史/警告）+ 12 道分级习题 + 关键术语表 + 延伸阅读
- `figures/png/fig_1_1_four_waves.png` —— AI 四次浪潮时间线
- `figures/png/fig_1_2_concept_tree.png` —— AI/ML/NN/DL/FM/LLM 同心圆 + 多模态/智能体扩展
- `figures/png/fig_1_3_knowledge_dag.png` —— 学习者知识树 DAG（L0-L4 + 工程支柱）
- `figures/png/fig_1_4_lifecycle.png` —— AI 系统 8 阶段闭环 + 治理外圈
- `figures/png/fig_1_5_paper_three_pass.png` —— Keshav 论文三遍法
- `figures/png/fig_1_6_agent_loop.png` —— 智能体闭环 + LLM 大脑 + 工具 + 记忆
- `figures/png/fig_1_7_winter_cycle.png` —— AI 寒冬-复兴 5 阶段循环
- `figures/png/fig_1_8_failures_mapping.png` —— 旧失败模式 → 当代重现 → 今日对策对照表
- 所有 8 张图的 Python 源码在 `figures/src/`，SVG 在 `figures/svg/`

### 第 2-16 章脚手架
- `output/scaffolds.md` —— 15 章各自的：学习目标 / 本章导读 / 前置知识 / 推荐插图清单 / 本章小结 / 关键术语 / 练习题模板 / 延伸阅读
- 每章 5-8 张图的 **建议清单**（待后续 sessions 生成）

### 最终装配
- `output/unified_book.md` —— 拼装好的 markdown（258k 字 / 170k 中文字符）
- `output/AI_v2.docx` —— 已转为 docx，**主输出文件**
- 同名副本已放至 `/Users/yinlei/Downloads/AI_v2.docx`

---

## 📋 第 2-16 章正文当前状态

| 章 | 标题 | 脚手架 | 原稿 | 0-基础重写 | 插图 |
|---|---|---|---|---|---|
| 1 | Introduction | ✅ | — | ✅ Premium | ✅ 8 张 |
| **2** | **数学基础** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **3** | **优化理论** | ✅ | — | ✅ **Premium** | ✅ **5 张** |
| **4** | **经典 ML** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **5** | **神经网络基础** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **6** | **深度学习架构** | ✅ | — | ✅ **Premium** | ✅ **5 张** |
| **7** | **Transformer** | ✅ | — | ✅ **Premium** | ✅ **7 张** |
| **8** | **训练对齐** | ✅ | — | ✅ **Premium** | ✅ **7 张** |
| **9** | **前沿效率** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **10** | **RAG / Agent** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **11** | **多模态** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **12** | **生成模型** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **13** | **RL / 具身** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **14** | **MLOps** | ✅ | — | ✅ **Premium** | ✅ **6 张** |
| **15** | **评测安全** | ✅ | — | ✅ **Premium** | ✅ **5 张** |
| **16** | **应用未来** | ✅ | — | ✅ **Premium** | ✅ **5 张** |

---

## 🎯 建议的 multi-session 推进路线

| Session | 重点 | 交付物 |
|---|---|---|
| ~~S2 · Ch 7 Transformer Premium~~ | ~~建议先做~~ | ✅ **本 session 已完成** |
| ~~S3 · Ch 2 数学基础 Premium~~ | ~~没有数学基础，后面全章看不懂~~ | ✅ **本 session 已完成** |
| ~~S4 · Ch 8 大模型训练对齐 Premium~~ | ~~最热门话题~~ | ✅ **本 session 已完成** |
| ~~S5 · Ch 12 生成模型 Premium~~ | ~~多模态/AIGC 入口~~ | ✅ **本 session 已完成** |
| ~~S6 · Ch 5/6 神经网络 + 经典架构~~ | ~~一次完成两章~~ | ✅ **本 session 已完成** |
| ~~S7 · Ch 10 RAG/Agent Premium~~ | ~~工业最热门方向~~ | ✅ **本 session 已完成** |
| ~~S8 · Ch 3 优化 + Ch 4 经典 ML~~ | ~~一次完成~~ | ✅ **本 session 已完成** |
| ~~S9 · Ch 9 前沿效率 + Ch 11 多模态~~ | ~~一次完成~~ | ✅ **本 session 已完成** |
| **S10 · Ch 13/14/15/16** | 工程章节 + 应用章节，最后一波。 | 4 章 premium + 22 张图 |
| **S11 · 卡通图集成** | 把你跑出来的 GPT-Image-1 卡通图全部插入到对应位置。 | 32+ 张卡通图集成 |
| **S12 · 最终统稿** | 全书交叉引用编号校验 + 术语表合并 + 索引生成 + 封面 + 印刷质检。 | v5.0 final |

**估算总工作量**：约 12 个 sessions（每个 session 类似本次的密度）能达到 v5.0 出版级。

---

## 🚀 你下一步建议做的 3 件事

1. **打开 `/Users/yinlei/Downloads/AI_v2.docx`** 在 Word 里通读 Chapter 1 Premium。如果对**风格**有任何不满意（语气太严肃 / 类比不喜欢 / box 颜色搭配 / 习题难度），告诉我，我下一个 session 调整后 Ch 7 就按调整版风格做。**这是最重要的反馈窗口**——风格定下后下次起所有章节都按这个风格。

2. **运行 12 张 Cartoon 1.X 的 prompts**（用你的 OpenAI API）。生成的 PNG 命名为 `cartoon_1_1_xxx.png` 等放到 `figures/png/cartoon/`。下个 session 我可以把它们插入到 docx 对应位置作为 §1 的可视化补充。

3. **决定下个 session 做哪一章**：默认建议 Ch 7（Transformer），但如果你的医疗 AI 项目更优先要某一章，告诉我即可。

---

## ⚠️ 已知 issues / 改进 backlog

- **docx 中数学公式渲染**：pandoc 把源稿的 `$V^{\pi}(s) = \mathbb{E}_{\pi}[...]$` 风格 LaTeX 转成了 OMML，但少数复杂公式触发了 2 个非阻塞 schema warning。Word 应该能正常显示，但若打印出版需要再清理。后续 session 可以批量正则替换 LaTeX → Unicode 数学符号 + 简化版。
- **Figure 1.6 中的 "Environment" 英文** 渲染微细（字体 fallback 问题）。下次绘图全章节可以统一切换字体路径。
- **图 1.1 中第三/第四浪潮峰值靠得很近**，labels 微微重叠。这是历史现实（深度学习与基础模型在时间上确实接续），无完美解决方案。
- **第 2-16 章的原稿正文还是研究生级别**，主线还没"翻译"成 0-基础风格。这是计划内的——按上述 multi-session 路线推进即可。
- **TOC 中部分章节标题**显示为奇怪的 _Toc 锚点（如 `[15] LokiLM`）—— 这是从原稿 Word 的 toc 字段继承的，需要在下次清理。

---

## 📂 文件清单

```
/Users/yinlei/Downloads/AI_textbook_v2/
├── TEXTBOOK_BLUEPRINT.md       (设计蓝图，全书统一规范)
├── NEXT_STEPS.md                (本文件)
├── src/
│   ├── AI_original.docx         (原稿副本)
│   ├── AI_source.md             (pandoc 提取的 markdown)
│   └── chapters/ch{01..16}.md   (拆分到单章的 markdown)
├── figures/
│   ├── src/                     (Python 源码 + style.py)
│   ├── png/                     (生成的 PNG @300 DPI)
│   └── svg/                     (生成的 SVG，可编辑)
├── prompts/
│   └── CARTOON_PROMPTS.md       (GPT-Image-1 待生成卡通)
├── output/
│   ├── chapter1_premium.md      (Ch 1 Premium 完整重写)
│   ├── scaffolds.md             (Ch 2-16 教学脚手架)
│   ├── unified_book.md          (拼装好的全书 markdown)
│   ├── AI_v2.docx               (最终 docx，主交付物)
│   └── assemble_book.py         (装配脚本，可复跑)
└── unpacked/                    (原稿 docx 的 XML 结构，备用)

外副本:
/Users/yinlei/Downloads/AI_v2.docx  (方便你直接打开)
```

---

**祝阅读愉快。下次见。** 🚀
