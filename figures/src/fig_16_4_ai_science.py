"""Fig 16.4 — AI for Science 闭环：假设 → 仿真 → 实验 → 数据 → 假设."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(12, 8.5))
ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
ax.set_aspect("equal"); ax.axis("off")

# 4 stages around a circle
stages = [
    ("① 假设生成", "LLM + 科学知识库\n→ 提出可检验猜想",
     PALETTE["PRIMARY"]),
    ("② 仿真验证", "神经仿真代理\nAlphaFold / OpenFold",
     PALETTE["ACCENT"]),
    ("③ 实验执行", "自动化实验室\n机器人 + 微流控",
     PALETTE["WAVE3"]),
    ("④ 数据 + 复盘", "结果分析 + 异常检测\n更新知识图谱",
     PALETTE["SUCCESS"]),
]

R = 2.8
n = len(stages)
angles = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, n, endpoint=False)
positions = [(R * np.cos(a), R * np.sin(a)) for a in angles]

for (x, y), s in zip(positions, stages):
    bb = FancyBboxPatch((x - 1.3, y - 0.8), 2.6, 1.6,
                        boxstyle="round,pad=0.05,rounding_size=0.16",
                        facecolor=s[2], alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.8)
    ax.add_patch(bb)
    ax.text(x, y + 0.4, s[0], ha="center", va="center",
            color="white", fontsize=11.5, fontweight="bold")
    ax.text(x, y - 0.2, s[1], ha="center", va="center",
            color="white", fontsize=8.5, style="italic")

# arrows
for i in range(n):
    a = positions[i]
    b = positions[(i + 1) % n]
    arr = FancyArrowPatch(a, b,
                          connectionstyle="arc3,rad=-0.28",
                          arrowstyle="-|>", mutation_scale=16,
                          color=PALETTE["INK"], lw=1.3,
                          shrinkA=30, shrinkB=30, alpha=0.75)
    ax.add_patch(arr)

# center: AI Scientist
ax.add_patch(Circle((0, 0), 1.1, facecolor=PALETTE["BOX_INTU"],
                    edgecolor=PALETTE["SUCCESS"], lw=1.5))
ax.text(0, 0.25, "AI Scientist", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["SUCCESS"])
ax.text(0, -0.25, "(自主循环)", ha="center", va="center",
        fontsize=8.5, color=PALETTE["SUCCESS"], style="italic")

# Title and examples
ax.text(-4.7, 4.6,
        "Fig 16.4 | AI for Science 闭环：从'AI 辅助科研'到'AI 主导科研'",
        ha="left", va="top",
        fontsize=12, fontweight="bold", color=PALETTE["INK"])
ax.text(-4.7, 4.2,
        "未来 10 年最大科学杠杆：AI 提出假设 + 仿真验证 + 自动实验 + 持续学习。",
        ha="left", va="top",
        fontsize=9, color=PALETTE["MUTED"], style="italic")

# Examples at bottom
ax.text(0, -4.0,
        "代表：AlphaFold (蛋白结构)、AlphaProteo (蛋白设计)、Materials Project + AI、AI Scientist (Sakana)",
        ha="center", va="center",
        fontsize=9.5, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.8))

plt.tight_layout()
save_pub(fig, "fig_16_4_ai_science")
print("saved fig_16_4_ai_science")
