"""Fig 16.2 — 信息获取三代范式：搜索 → RAG → Agent."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

# Gen 1: Search
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(a) Gen 1: 搜索 (1995-2022)",
             fontsize=11, fontweight="bold", color=PALETTE["WAVE2"])

ax.text(5, 7.0, "Google / Bing", ha="center", fontsize=10.5,
        color=PALETTE["INK"], fontweight="bold")

# 10 blue links
for i in range(7):
    y = 5.7 - i * 0.7
    ax.add_patch(FancyBboxPatch((1, y), 8, 0.5,
                  boxstyle="round,pad=0.02,rounding_size=0.06",
                  facecolor=PALETTE["BOX_DEF"],
                  edgecolor=PALETTE["PRIMARY"], lw=0.4))
    ax.text(1.3, y + 0.25, f"Link {i+1}: ... 蓝色链接 ...",
            fontsize=8, va="center", color=PALETTE["PRIMARY"])

ax.text(5, 0.6, "用户查 10 个蓝色链接\n自己筛选 + 综合",
        ha="center", fontsize=9, color=PALETTE["MUTED"], style="italic")

# Gen 2: RAG (chatbot)
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(b) Gen 2: RAG (2022-2025)",
             fontsize=11, fontweight="bold", color=PALETTE["PRIMARY"])

ax.text(5, 7.0, "Perplexity / ChatGPT Search", ha="center",
        fontsize=10.5, color=PALETTE["INK"], fontweight="bold")

# answer card
ax.add_patch(FancyBboxPatch((0.5, 2.5), 9.0, 3.5,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["BOX_INTU"],
              edgecolor=PALETTE["PRIMARY"], lw=1))
ax.text(5, 5.5, "直接回答：", ha="center", fontsize=9.5,
        fontweight="bold", color=PALETTE["PRIMARY"])
ax.text(5, 4.8, "巴黎是法国首都，位于...", ha="center",
        fontsize=10, color=PALETTE["INK"])
ax.text(5, 3.7, "▎ 引用 [1] [2] [3]", ha="center",
        fontsize=9, color=PALETTE["PRIMARY"], fontweight="bold")
ax.text(5, 3.1, "可点击进入原文核查", ha="center", fontsize=8.5,
        color=PALETTE["MUTED"], style="italic")

ax.text(5, 0.6, "直接答案 + 来源追溯\n用户从'淘金'变'验证'",
        ha="center", fontsize=9, color=PALETTE["MUTED"], style="italic")

# Gen 3: Agent
ax = axes[2]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(c) Gen 3: Agent (2024+)",
             fontsize=11, fontweight="bold", color=PALETTE["ACCENT"])

ax.text(5, 7.0, "Claude / GPT Agent / Manus", ha="center",
        fontsize=10.5, color=PALETTE["INK"], fontweight="bold")

# task pipeline
tasks = [
    "1. 理解任务",
    "2. 搜索 + 分析",
    "3. 编写代码 / 表格",
    "4. 自我反思",
    "5. 输出完整成品",
]
for i, t in enumerate(tasks):
    y = 5.7 - i * 0.65
    ax.add_patch(FancyBboxPatch((1, y), 8, 0.5,
                  boxstyle="round,pad=0.02,rounding_size=0.06",
                  facecolor=PALETTE["ACCENT"], alpha=0.7,
                  edgecolor=PALETTE["INK"], lw=0.3))
    ax.text(5, y + 0.25, t, ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")

ax.text(5, 0.6, "不再是'搜索'，而是'下达任务'\n用户从'操作者'变'监督者'",
        ha="center", fontsize=9, color=PALETTE["MUTED"], style="italic")

fig.suptitle("Fig 16.2 | 信息获取范式更替：搜索 → 直接回答 → 自主任务执行",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_16_2_search_evolution")
print("saved fig_16_2_search_evolution")
