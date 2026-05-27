"""Fig 1.8 — 历史失败模式在当代以何种形式重现（"换皮再来"对照）."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(12.5, 7))

# Left column: old failures   Right column: modern reincarnation
rows = [
    dict(old="符号系统的脆弱性",
         old_desc="规则库覆盖不到的输入\n→ 系统瞬间崩溃",
         new="大模型的幻觉",
         new_desc="训练数据没见过的事实\n→ 自信地编造",
         counter="检索增强 (RAG) + 校准评估"),
    dict(old="专家系统知识工程瓶颈",
         old_desc="人手编码常识 → Cyc 30 年\n仍达不到 5 岁小孩",
         new="预训练数据污染 / 评测泄漏",
         new_desc="互联网数据自动收割 → 训练\n与评测集重叠不可控",
         counter="数据治理 + 动态评测 + 合成数据"),
    dict(old="浅层模型的特征工程依赖",
         old_desc="性能上限被人手特征锁死",
         new="提示工程依赖",
         new_desc="效果取决于 prompt 的运气；\n开发流程难复现",
         counter="自动提示优化 + 微调 + 智能体"),
    dict(old="算力不足导致 DL 沉睡 20 年",
         old_desc="1986 BP 算法已存在，\n等了 GPU 才起飞",
         new="对齐 / 安全慢于能力提升",
         new_desc="模型能力进步快 ≫ 我们让\n它'听话'的进度",
         counter="RLHF/DPO + 红队 + 可解释性"),
    dict(old="过度承诺触发资金断崖",
         old_desc="\"5 年内造出通用智能\"\n→ 1974 / 1987 寒冬",
         new="估值泡沫 + 期待错位",
         new_desc="\"AGI 明年到\" 的叙事 vs.\n真实落地的工程沟壑",
         counter="可计量的能力评测 + 渐进部署"),
]

# Headers
ax.text(2.5, 6.45, "历史失败模式", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["WARN"])
ax.text(7.5, 6.45, "当代重现形态", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["ACCENT"])
ax.text(11.0, 6.45, "今天的对策", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["SUCCESS"])

# Rows
row_h = 1.05
y0 = 5.5
for i, r in enumerate(rows):
    y = y0 - i * row_h
    # left box (old)
    bb_old = FancyBboxPatch((0.4, y - 0.45), 4.2, 0.85,
                            boxstyle="round,pad=0.04,rounding_size=0.1",
                            facecolor=PALETTE["BOX_WARN"], edgecolor=PALETTE["WARN"],
                            linewidth=0.8)
    ax.add_patch(bb_old)
    ax.text(0.6, y + 0.22, r["old"], ha="left", va="center",
            fontsize=10, fontweight="bold", color=PALETTE["WARN"])
    ax.text(0.6, y - 0.18, r["old_desc"], ha="left", va="center",
            fontsize=8.4, color=PALETTE["INK"])

    # arrow old -> new
    arr = FancyArrowPatch((4.7, y), (5.4, y),
                          arrowstyle="-|>", mutation_scale=14,
                          color=PALETTE["MUTED"], linewidth=1.2)
    ax.add_patch(arr)

    # new (middle)
    bb_new = FancyBboxPatch((5.5, y - 0.45), 4.0, 0.85,
                            boxstyle="round,pad=0.04,rounding_size=0.1",
                            facecolor=PALETTE["BOX_THM"], edgecolor=PALETTE["ACCENT"],
                            linewidth=0.8)
    ax.add_patch(bb_new)
    ax.text(5.7, y + 0.22, r["new"], ha="left", va="center",
            fontsize=10, fontweight="bold", color=PALETTE["ACCENT"])
    ax.text(5.7, y - 0.18, r["new_desc"], ha="left", va="center",
            fontsize=8.4, color=PALETTE["INK"])

    # arrow new -> counter
    arr2 = FancyArrowPatch((9.6, y), (10.0, y),
                           arrowstyle="-|>", mutation_scale=14,
                           color=PALETTE["MUTED"], linewidth=1.2)
    ax.add_patch(arr2)

    # counter (right)
    bb_c = FancyBboxPatch((10.05, y - 0.45), 2.4, 0.85,
                          boxstyle="round,pad=0.04,rounding_size=0.1",
                          facecolor=PALETTE["BOX_INTU"], edgecolor=PALETTE["SUCCESS"],
                          linewidth=0.8)
    ax.add_patch(bb_c)
    ax.text(11.25, y + 0.0, r["counter"], ha="center", va="center",
            fontsize=8.7, color=PALETTE["SUCCESS"], fontweight="bold")

# Title
ax.text(0.4, 6.85, "Fig 1.8 | 第一代 AI 的失败模式在当代以新外壳重现",
        ha="left", va="bottom", fontsize=12.5, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 6.65,
        "教训：每一波技术都会带来它独特的失败模式；既不能因新失败而否定整波，\n"
        "也不能因新成功而忘记旧教训。当代的对策本质上是把旧失败的边界'工程化'了。",
        ha="left", va="bottom", fontsize=9, color=PALETTE["MUTED"], style="italic")

ax.set_xlim(0, 13)
ax.set_ylim(0, 7.2)
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_8_failures_mapping")
print("saved fig_1_8_failures_mapping")
