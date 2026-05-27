"""Fig 13.6 — Sim-to-Real 迁移策略."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# Sim
ax.add_patch(FancyBboxPatch((0.4, 4.5), 3.0, 1.8,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(1.9, 5.8, "Simulation", ha="center", va="center",
        color="white", fontsize=13, fontweight="bold")
ax.text(1.9, 5.3, "MuJoCo / Isaac Sim", ha="center", va="center",
        color="white", fontsize=9, style="italic")
ax.text(1.9, 4.8, "便宜 + 快 + 安全", ha="center", va="center",
        color="white", fontsize=8.5, style="italic")

# Reality Gap
ax.add_patch(FancyBboxPatch((5.0, 4.5), 4.0, 1.8,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["WARN"], alpha=0.9,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(7.0, 5.8, "Reality Gap", ha="center", va="center",
        color="white", fontsize=13, fontweight="bold")
ax.text(7.0, 5.3, "传感器噪声 / 摩擦 / 延迟 /\n光照变化 / 部件磨损",
        ha="center", va="center", color="white", fontsize=8.5,
        style="italic")

# Real
ax.add_patch(FancyBboxPatch((10.6, 4.5), 3.0, 1.8,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(12.1, 5.8, "Real Robot", ha="center", va="center",
        color="white", fontsize=13, fontweight="bold")
ax.text(12.1, 5.3, "贵 + 慢 + 有风险", ha="center", va="center",
        color="white", fontsize=9, style="italic")

# arrows
ax.annotate("", xy=(5.0, 5.4), xytext=(3.4, 5.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.5))
ax.annotate("", xy=(10.6, 5.4), xytext=(9.0, 5.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.5))

# 4 bridging strategies (bottom)
strategies = [
    ("Domain Randomization",
     "训练时大量随机化\n光照/摩擦/噪声/质量",
     PALETTE["PRIMARY"]),
    ("System Identification",
     "测量真实参数\n精调 sim 与真实匹配",
     PALETTE["WAVE3"]),
    ("Few-shot Fine-tuning",
     "sim 预训练 +\n少量真实样本微调",
     PALETTE["SUCCESS"]),
    ("Sim-to-Real Co-training",
     "联合训 sim + real，\n让网络学跨域不变量",
     PALETTE["ACCENT"]),
]

for i, (name, desc, col) in enumerate(strategies):
    x = 0.4 + i * 3.4
    bb = FancyBboxPatch((x, 1.5), 3.0, 2.2,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=col, alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.7)
    ax.add_patch(bb)
    ax.text(x + 1.5, 3.1, name, ha="center", va="center",
            color="white", fontsize=10.5, fontweight="bold")
    ax.text(x + 1.5, 2.2, desc, ha="center", va="center",
            color="white", fontsize=8.5, style="italic")

ax.text(7, 0.9,
        "实践：往往组合用 — Domain Randomization 通常是基础。",
        ha="center", fontsize=10, color=PALETTE["INK"], style="italic")

# Title
ax.text(0.4, 6.7, "Fig 13.6 | Sim-to-Real：跨过现实鸿沟的 4 大策略",
        ha="left", va="bottom", fontsize=12, fontweight="bold")
ax.text(0.4, 6.45,
        "具身智能（机器人 / 自动驾驶）的真正瓶颈：仿真训出来的策略到真实物理世界往往不工作。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_13_6_sim2real")
print("saved fig_13_6_sim2real")
