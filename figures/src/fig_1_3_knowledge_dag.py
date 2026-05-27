"""Fig 1.3 — 学习知识树 DAG: 数学/编程 → 经典 ML → DL → Transformer → LLM → Agent + 横向支柱."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13, 8.2))

# Tier-y layout: bottom = foundations, top = frontier
# (x, y, w, h, label, fill, txt_color, sub)
boxes = [
    # tier 0: foundations
    (0.6, 0.4, 2.2, 0.7, "数学",        PALETTE["BOX_DEF"],  PALETTE["INK"], "线代 · 微积分 · 概率 · 信息论"),
    (3.4, 0.4, 2.2, 0.7, "编程",        PALETTE["BOX_DEF"],  PALETTE["INK"], "Python · NumPy · PyTorch"),
    (6.2, 0.4, 2.2, 0.7, "数据",        PALETTE["BOX_DEF"],  PALETTE["INK"], "清洗 · 标注 · pipeline"),

    # tier 1: classical ML
    (1.2, 1.8, 3.6, 0.7, "经典机器学习",  "#BFD3EA",         PALETTE["INK"], "回归 · 分类 · 集成 · 偏差方差权衡"),
    (5.6, 1.8, 3.0, 0.7, "优化与数值",    "#BFD3EA",         PALETTE["INK"], "SGD · Adam · 凸/非凸"),

    # tier 2: NN basics
    (1.2, 3.2, 3.6, 0.7, "神经网络基础",  "#7EA0C6",         "white",        "MLP · 反向传播 · 正则化"),
    (5.6, 3.2, 3.0, 0.7, "深度架构",      "#7EA0C6",         "white",        "CNN · RNN · GNN · 注意力"),

    # tier 3: Transformer & LLM
    (1.0, 4.6, 5.0, 0.75, "Transformer + 大模型预训练", "#3E6E9F", "white",
     "Tokenize · Attention · Scaling Laws"),
    (6.4, 4.6, 3.4, 0.75, "对齐与后训练", "#3E6E9F", "white",
     "SFT · RLHF · DPO · LoRA"),

    # tier 4: applications / frontier
    (0.6, 6.0, 3.0, 0.75, "RAG / Agent",  PALETTE["ACCENT"], "white",
     "检索 · 工具调用 · 规划"),
    (3.9, 6.0, 3.0, 0.75, "多模态 / 生成", PALETTE["ACCENT"], "white",
     "VLM · Diffusion · 视频音频"),
    (7.2, 6.0, 3.0, 0.75, "RL / 具身智能", PALETTE["ACCENT"], "white",
     "MDP · Policy Gradient · 世界模型"),

    # vertical pillars on the right
    (10.7, 0.4, 2.4, 5.85, "工程支柱",     "#F2EDF8",        PALETTE["INK"], ""),
]

# draw all boxes (skip pillar for now, do separately for layout)
for x, y, w, h, label, fill, tc, sub in boxes[:-1]:
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=fill, edgecolor=PALETTE["INK"],
                        linewidth=0.7)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h - 0.22, label,
            ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=tc)
    ax.text(x + w/2, y + 0.16, sub,
            ha="center", va="bottom",
            fontsize=8.2, color=tc, alpha=0.85)

# pillar on the right
px, py, pw, ph, plabel, pfill, ptc, _ = boxes[-1]
bb = FancyBboxPatch((px, py), pw, ph,
                    boxstyle="round,pad=0.04,rounding_size=0.16",
                    facecolor=pfill, edgecolor=PALETTE["INK"],
                    linewidth=0.7, alpha=0.85)
ax.add_patch(bb)
ax.text(px + pw/2, py + ph - 0.25, plabel,
        ha="center", va="top",
        fontsize=11, fontweight="bold", color=PALETTE["INK"])
pillar_items = [
    "—评测体系",
    "—鲁棒 · 公平 · 隐私",
    "—可解释性",
    "—MLOps · 部署",
    "—治理 · 伦理",
]
for i, item in enumerate(pillar_items):
    ax.text(px + 0.2, py + ph - 0.9 - 0.85 * i,
            item, ha="left", va="top",
            fontsize=9.5, color=PALETTE["INK"])

# Arrows (DAG edges) — bottom to top
arrows = [
    # foundations -> tier 1
    ((1.7, 1.1), (2.0, 1.8)),     # 数学 → ML
    ((4.5, 1.1), (4.0, 1.8)),     # 编程 → ML
    ((7.3, 1.1), (7.0, 1.8)),     # 数据 → 优化
    ((4.5, 1.1), (6.5, 1.8)),     # 编程 → 优化
    ((1.7, 1.1), (6.5, 1.8)),     # 数学 → 优化
    # tier 1 -> tier 2
    ((3.0, 2.5), (3.0, 3.2)),     # ML → NN
    ((7.1, 2.5), (7.1, 3.2)),     # 优化 → 深度架构
    ((3.0, 2.5), (7.1, 3.2)),     # ML → 架构
    # tier 2 -> tier 3
    ((3.0, 3.9), (3.5, 4.6)),     # NN → Transformer
    ((7.1, 3.9), (4.0, 4.6)),     # 架构 → Transformer
    ((7.1, 3.9), (8.1, 4.6)),     # 架构 → 对齐
    # tier 3 -> tier 4
    ((3.5, 5.35), (2.1, 6.0)),    # Transformer → RAG
    ((3.5, 5.35), (5.4, 6.0)),    # Transformer → 多模态
    ((8.1, 5.35), (8.7, 6.0)),    # 对齐 → RL
    ((8.1, 5.35), (5.4, 6.0)),    # 对齐 → 多模态
]
for (x1, y1), (x2, y2) in arrows:
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>", mutation_scale=10,
                          color=PALETTE["MUTED"], linewidth=0.85,
                          alpha=0.85, shrinkA=0, shrinkB=2)
    ax.add_patch(arr)

# tier labels on the far left
tier_y = [0.75, 2.15, 3.55, 4.95, 6.4]
tier_n = ["L0\n根基", "L1\n经典 ML", "L2\n神经网络", "L3\n大模型", "L4\n前沿应用"]
for y, n in zip(tier_y, tier_n):
    ax.text(-0.1, y, n, ha="right", va="center",
            fontsize=9, color=PALETTE["PRIMARY"], fontweight="bold")

# title and caption
ax.text(0.5, 7.4, "Fig 1.3 | 学习者视角的 AI 知识依赖 DAG",
        ha="left", va="top", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 7.1,
        "纵向：能力依赖（下层是上层的必要前置）；右栏：贯穿全栈的工程支柱，"
        "不在依赖链中但任何层都不能脱离它。",
        ha="left", va="top", fontsize=9, color=PALETTE["MUTED"], style="italic")

ax.set_xlim(-0.5, 13.5)
ax.set_ylim(0, 7.7)
ax.set_aspect("auto")
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_3_knowledge_dag")
print("saved fig_1_3_knowledge_dag")
