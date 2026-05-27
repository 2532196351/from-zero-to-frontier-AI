"""Fig 1.7 — AI 寒冬-春天循环：过度承诺 → 投资潮 → 局限暴露 → 寒冬 → 新假设."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(10, 8))

# Five phases of the cycle
phases = [
    dict(name="①\n新假设登场",        sub="一个核心 idea 看起来\n能突破前代瓶颈",
         color="#9F7AAA", angle=90),
    dict(name="②\n投资 + 媒体狂热",   sub="资本 / 媒体 / 政府\n联手放大期待",
         color="#C6692B", angle=18),
    dict(name="③\n现实局限暴露",      sub="承诺无法兑现，\n核心假设的边界出现",
         color="#B45309", angle=-54),
    dict(name="④\n寒冬：撤资 + 寂静",  sub="项目下马 / 实验室关门 /\n人才流失",
         color="#1F2933", angle=-126),
    dict(name="⑤\n反思 → 新假设萌芽",  sub="少数研究者从教训\n出发，孕育下一波",
         color="#2F855A", angle=162),
]

R = 2.7
cx, cy = 0, 0
positions = []
for p in phases:
    a = np.deg2rad(p["angle"])
    x = cx + R * np.cos(a)
    y = cy + R * np.sin(a)
    positions.append((x, y))

# Boxes for phases
for (x, y), p in zip(positions, phases):
    bb = FancyBboxPatch((x - 1.1, y - 0.55), 2.2, 1.1,
                        boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor=p["color"], edgecolor=PALETTE["INK"],
                        linewidth=0.8, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x, y + 0.22, p["name"],
            ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")
    ax.text(x, y - 0.22, p["sub"],
            ha="center", va="center",
            fontsize=8, color="white")

# Arrows: 1->2->3->4->5->1
for i in range(5):
    a = positions[i]
    b = positions[(i + 1) % 5]
    arr = FancyArrowPatch(a, b,
                          connectionstyle="arc3,rad=-0.3",
                          arrowstyle="-|>", mutation_scale=14,
                          color=PALETTE["INK"], linewidth=1.0,
                          shrinkA=22, shrinkB=22, alpha=0.75)
    ax.add_patch(arr)

# Center: the persistent pattern
hub = Circle((0, 0), 1.0,
             facecolor=PALETTE["PAPER"],
             edgecolor=PALETTE["ACCENT"],
             linewidth=2, linestyle="--")
ax.add_patch(hub)
ax.text(0, 0.25, "重复模式",
        ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["ACCENT"])
ax.text(0, -0.05, "1956 → 1974",
        ha="center", va="center", fontsize=8, color=PALETTE["MUTED"])
ax.text(0, -0.25, "1980 → 1987",
        ha="center", va="center", fontsize=8, color=PALETTE["MUTED"])
ax.text(0, -0.45, "2000s → DL  ←  我们\n在循环中的哪里？",
        ha="center", va="center", fontsize=8, color=PALETTE["MUTED"])

# Title
ax.text(-4.7, 4.4, "Fig 1.7 | AI 历史的循环：每一次都从'新假设打破旧瓶颈'开始，\n"
                    "也都因'新假设自己的局限'触发寒冬",
        ha="left", va="top",
        fontsize=11.5, fontweight="bold", color=PALETTE["INK"])

ax.set_xlim(-4.7, 4.7)
ax.set_ylim(-4.3, 4.7)
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_7_winter_cycle")
print("saved fig_1_7_winter_cycle")
