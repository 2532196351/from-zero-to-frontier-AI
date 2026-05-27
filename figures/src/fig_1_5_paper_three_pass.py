"""Fig 1.5 — 论文三遍阅读法（Keshav 2007）适配 AI 论文."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(11, 6.2))

passes = [
    dict(name="第 1 遍 · 鸟瞰",
         time="5–10 分钟",
         goal="决定要不要继续读",
         what=["标题 / 摘要 / 引言",
               "节标题 + 第一句",
               "图与图注（只看图）",
               "结论段 + 参考文献是否熟悉"],
         output="5C 判断：\nCategory / Context /\nCorrectness / Contributions /\nClarity",
         color=PALETTE["WAVE2"]),
    dict(name="第 2 遍 · 提炼",
         time="约 1 小时",
         goal="把握全部论点与证据链",
         what=["认真看每张图 / 表 / 公式",
               "记笔记：方法、损失、对比",
               "标记不懂的术语",
               "翻阅引用 [1]–[N] 的来源"],
         output="能用 5 句话向同行解释：\n问题 / 假设 / 方法 /\n实验 / 局限",
         color=PALETTE["PRIMARY"]),
    dict(name="第 3 遍 · 复现",
         time="4–8 小时",
         goal="把论文 \"重做一遍\"",
         what=["重新推导关键公式",
               "在脑海里跑一遍实验",
               "想象 \"如果我是作者，下一步做什么\"",
               "尝试复现 / 跑公开代码"],
         output="能挑战论文 + 提出\n3 个改进方向 + 找出\n潜在的反例与漏洞",
         color=PALETTE["ACCENT"]),
]

# 3 horizontal big boxes
for i, p in enumerate(passes):
    x = 0.4 + i * 3.6
    # main panel
    bb = FancyBboxPatch((x, 1.0), 3.2, 4.2,
                        boxstyle="round,pad=0.05,rounding_size=0.16",
                        facecolor=PALETTE["PAPER"],
                        edgecolor=p["color"], linewidth=1.8)
    ax.add_patch(bb)
    # header band
    band = FancyBboxPatch((x, 4.6), 3.2, 0.6,
                          boxstyle="round,pad=0.05,rounding_size=0.16",
                          facecolor=p["color"], edgecolor=p["color"],
                          linewidth=1.5)
    ax.add_patch(band)
    ax.text(x + 1.6, 4.92, p["name"],
            ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="white")
    ax.text(x + 1.6, 4.45, p["time"],
            ha="center", va="center",
            fontsize=8.5, color=PALETTE["MUTED"], style="italic")
    ax.text(x + 1.6, 4.13, p["goal"],
            ha="center", va="center",
            fontsize=10, color=PALETTE["INK"], fontweight="bold")

    # checklist of "what to read"
    for j, item in enumerate(p["what"]):
        ax.text(x + 0.18, 3.7 - 0.35 * j, "▢ " + item,
                ha="left", va="top", fontsize=9, color=PALETTE["INK"])

    # output box at bottom
    out_bg = FancyBboxPatch((x + 0.15, 1.15), 2.9, 1.05,
                             boxstyle="round,pad=0.03,rounding_size=0.08",
                             facecolor=p["color"], edgecolor=p["color"],
                             alpha=0.18, linewidth=0)
    ax.add_patch(out_bg)
    ax.text(x + 1.6, 1.93, "本遍的产出",
            ha="center", va="center", fontsize=8.5,
            color=p["color"], fontweight="bold")
    ax.text(x + 1.6, 1.45, p["output"],
            ha="center", va="center", fontsize=8.5,
            color=PALETTE["INK"])

# horizontal flow arrow at top
for i in range(2):
    x_start = 3.6 + i * 3.6
    arr = FancyArrowPatch((x_start, 4.9), (x_start + 0.4, 4.9),
                          arrowstyle="-|>", mutation_scale=18,
                          color=PALETTE["MUTED"], linewidth=1.5)
    ax.add_patch(arr)

# header
ax.text(0.4, 5.85, "Fig 1.5 | 论文阅读的三遍法（Keshav 2007，适配 AI 论文）",
        ha="left", va="bottom",
        fontsize=12, fontweight="bold", color=PALETTE["INK"])
ax.text(0.4, 5.55,
        "适用于本书所有标 [n] 的引用文献。前两遍是必修；第三遍只对你要在其上做研究的论文才做。",
        ha="left", va="bottom",
        fontsize=9, color=PALETTE["MUTED"], style="italic")

# bottom takeaway
takeaway = ("一周读 5 篇第 1 遍 + 1 篇第 2 遍，比一年只啃 1 篇第 3 遍涨知识更快。\n"
            "决定深读的标准：本论文的核心 idea 对你接下来 3 个月要做的事有用吗？")
ax.text(6, 0.42, takeaway,
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["SUCCESS"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], linewidth=1))

ax.set_xlim(0, 12)
ax.set_ylim(0, 6.2)
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_5_paper_three_pass")
print("saved fig_1_5_paper_three_pass")
