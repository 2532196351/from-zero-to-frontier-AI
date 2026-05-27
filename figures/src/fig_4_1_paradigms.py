"""Fig 4.1 — 五种学习范式对比表 + 数据形式示意."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))

paradigms = [
    dict(name="监督学习\nSupervised",
         data="(x, y) 标注对", goal="学 f: x → y",
         example="分类、回归、翻译",
         color=PALETTE["PRIMARY"]),
    dict(name="无监督学习\nUnsupervised",
         data="只有 x，无 y", goal="找结构",
         example="聚类、降维、密度估计",
         color=PALETTE["WAVE2"]),
    dict(name="半监督学习\nSemi-supervised",
         data="少量 (x,y) + 大量 x", goal="用 unlabel x 辅助",
         example="医疗影像（标注贵）",
         color=PALETTE["WAVE3"]),
    dict(name="自监督学习\nSelf-supervised",
         data="x 自己定义 y", goal="预训练表征",
         example="LLM (predict next token)\nCLIP, MAE",
         color=PALETTE["ACCENT"]),
    dict(name="强化学习\nReinforcement",
         data="(s, a, r) 序列", goal="学策略 π: s → a",
         example="AlphaGo, RLHF, 机器人",
         color=PALETTE["WARN"]),
]

for i, p in enumerate(paradigms):
    ax = axes[i // 3, i % 3]
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
    # main box
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 9.2, 7.2,
                  boxstyle="round,pad=0.05,rounding_size=0.15",
                  facecolor=p["color"], alpha=0.18,
                  edgecolor=p["color"], lw=2))
    # name
    ax.text(5, 6.7, p["name"], ha="center", va="center",
            fontsize=13, fontweight="bold", color=p["color"])
    # rows
    rows = [
        ("数据形式", p["data"]),
        ("学习目标", p["goal"]),
        ("代表任务", p["example"]),
    ]
    for j, (lab, content) in enumerate(rows):
        y = 5.2 - j * 1.5
        ax.text(0.7, y + 0.4, lab + "：", fontsize=10,
                fontweight="bold", color=PALETTE["INK"])
        ax.text(0.7, y - 0.15, content, fontsize=9,
                color=PALETTE["INK"], style="italic")

# 6th panel: comparison table
ax = axes[1, 2]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.text(5, 7.5, "Modern AI 是多范式融合", ha="center",
        fontsize=11, fontweight="bold", color=PALETTE["INK"])

combos = [
    "ChatGPT", "自监督预训练 + 监督 SFT + 强化对齐",
    "AlphaGo", "监督模仿学习 + 自博弈强化",
    "Stable Diffusion", "自监督预训练 + 监督文本对齐",
    "CLIP", "对比自监督 + 多模态对齐",
    "AlphaFold", "监督学习 + 进化信息自监督",
]
for i, txt in enumerate(combos):
    y = 6.5 - (i // 2) * 1.2
    if i % 2 == 0:
        ax.text(0.5, y, txt, fontsize=10, color=PALETTE["PRIMARY"],
                fontweight="bold")
    else:
        ax.text(3.5, y, txt, fontsize=9, color=PALETTE["INK"], style="italic")

fig.suptitle("Fig 4.1 | 五种学习范式 + 现代 AI 系统的多范式融合",
             fontsize=12, fontweight="bold", y=1.0)
plt.tight_layout()
save_pub(fig, "fig_4_1_paradigms")
print("saved fig_4_1_paradigms")
