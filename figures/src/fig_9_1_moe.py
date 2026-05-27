"""Fig 9.1 — MoE 路由架构：gate → top-k → expert (稀疏激活)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# Input
ax.add_patch(FancyBboxPatch((0.4, 3.0), 1.6, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.12",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(1.2, 3.8, "Token x", ha="center", va="center",
        color="white", fontsize=10.5, fontweight="bold")
ax.text(1.2, 3.3, "[d=4096]", ha="center", va="center",
        color="white", fontsize=8, family="monospace")

# Gate network
ax.add_patch(FancyBboxPatch((2.8, 3.0), 1.8, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.12",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(3.7, 3.8, "Gate", ha="center", va="center",
        color="white", fontsize=10.5, fontweight="bold")
ax.text(3.7, 3.3, "softmax(Wg·x)", ha="center", va="center",
        color="white", fontsize=8, family="monospace")

ax.annotate("", xy=(2.8, 3.6), xytext=(2.0, 3.6),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Gate output: probability distribution over experts
gate_probs = [0.42, 0.05, 0.31, 0.08, 0.04, 0.06, 0.02, 0.02]  # top-2: E1, E3
N = len(gate_probs)
ax.text(5.0, 5.7, "Gate scores (softmax)", fontsize=9.5, color=PALETTE["MUTED"],
        style="italic")
for i, p in enumerate(gate_probs):
    x = 5.0 + i * 0.45
    h = p * 4
    color = PALETTE["ACCENT"] if p > 0.2 else PALETTE["MUTED"]
    ax.bar(x, h, width=0.35, bottom=4.6, color=color, alpha=0.85,
           edgecolor=PALETTE["INK"], lw=0.3)
    ax.text(x, 4.5, f"{p:.2f}", ha="center", va="top", fontsize=7,
            color=PALETTE["INK"])

# Experts
expert_y = 3.5
ax.text(5.0, 3.9, "8 Experts (FFN copies)", fontsize=9.5, color=PALETTE["MUTED"],
        style="italic")
for i in range(N):
    x = 5.0 + i * 0.45
    active = gate_probs[i] > 0.2
    color = PALETTE["ACCENT"] if active else PALETTE["MUTED"]
    alpha = 1.0 if active else 0.3
    ax.add_patch(FancyBboxPatch((x - 0.18, 2.5), 0.35, 0.9,
                  boxstyle="round,pad=0.02,rounding_size=0.04",
                  facecolor=color, alpha=alpha,
                  edgecolor=PALETTE["INK"], lw=0.3))
    ax.text(x, 2.95, f"E{i+1}", ha="center", va="center",
            color="white", fontsize=8, fontweight="bold")

# Active experts highlighted
ax.text(8.6, 3.85, "← top-2 激活\n(其他 0)", fontsize=9,
        color=PALETTE["ACCENT"], fontweight="bold")

# Weighted sum
ax.add_patch(Circle((10.4, 3.0), 0.3, facecolor="white",
                    edgecolor=PALETTE["INK"], lw=1))
ax.text(10.4, 3.0, "Σ", ha="center", va="center",
        fontsize=14, color=PALETTE["INK"])

# arrows from active experts to sum
ax.annotate("", xy=(10.4, 2.7), xytext=(5.0, 2.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"],
                            lw=1, alpha=0.6, connectionstyle="arc3,rad=-0.2"))
ax.annotate("", xy=(10.4, 2.7), xytext=(5.9, 2.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"],
                            lw=1, alpha=0.6, connectionstyle="arc3,rad=-0.2"))

# Output
ax.add_patch(FancyBboxPatch((11.0, 2.4), 1.8, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.12",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(11.9, 3.2, "Output", ha="center", va="center",
        color="white", fontsize=10.5, fontweight="bold")
ax.text(11.9, 2.7, "[d=4096]", ha="center", va="center",
        color="white", fontsize=8, family="monospace")
ax.annotate("", xy=(11.0, 3.0), xytext=(10.7, 3.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Title and key insight
ax.text(0.4, 6.7, "Fig 9.1 | MoE: Top-K 路由 + 稀疏激活",
        ha="left", va="bottom", fontsize=12, fontweight="bold")
ax.text(0.4, 6.4,
        "每个 token 只走 top-2 expert (8 中选 2) → 计算量减 4×，容量保持。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

# Bottom: DeepSeek-V3 facts
ax.text(7, 1.0,
        "▎ DeepSeek-V3 (2024): 671B 总参数 / 37B 激活 / 256 routed experts + 1 shared\n"
        "→ 推理算力相当于 37B dense 模型，但容量相当于 671B",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.35",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_9_1_moe")
print("saved fig_9_1_moe")
