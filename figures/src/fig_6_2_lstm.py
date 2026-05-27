"""Fig 6.2 — LSTM 三门结构 + 信息流."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(13.5, 6.5))

ax.set_xlim(0, 14); ax.set_ylim(0, 6); ax.axis("off")

# Big LSTM cell box
ax.add_patch(FancyBboxPatch((1.5, 1.0), 11, 4.0,
              boxstyle="round,pad=0.05,rounding_size=0.2",
              facecolor=PALETTE["PAPER"],
              edgecolor=PALETTE["INK"], lw=1.5, linestyle="--"))
ax.text(7, 5.2, "LSTM Cell (时间步 t)",
        ha="center", fontsize=10, color=PALETTE["MUTED"],
        style="italic", fontweight="bold")

# input x_t (bottom)
ax.add_patch(Circle((1.0, 0.5), 0.3, facecolor=PALETTE["WAVE2"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.0, 0.5, "xₜ", ha="center", va="center", color="white",
        fontsize=10, fontweight="bold")
# h_{t-1}
ax.add_patch(Circle((0.5, 3.0), 0.3, facecolor=PALETTE["PRIMARY"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(0.5, 3.0, "hₜ₋₁", ha="center", va="center", color="white",
        fontsize=9, fontweight="bold")
# C_{t-1}
ax.add_patch(Circle((0.5, 4.5), 0.3, facecolor=PALETTE["ACCENT"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(0.5, 4.5, "Cₜ₋₁", ha="center", va="center", color="white",
        fontsize=9, fontweight="bold")

# Three gates
gates = [
    ("forget gate fₜ\nσ(W·[h,x])", 3.0, "决定 Cₜ₋₁ 留多少", PALETTE["WARN"]),
    ("input gate iₜ\nσ(W·[h,x])", 5.5, "决定新信息加多少", PALETTE["SUCCESS"]),
    ("output gate oₜ\nσ(W·[h,x])", 8.0, "决定 Cₜ 输出多少", PALETTE["PRIMARY"]),
]
for label, x, desc, col in gates:
    ax.add_patch(FancyBboxPatch((x - 0.85, 2.1), 1.7, 1.1,
                  boxstyle="round,pad=0.03,rounding_size=0.1",
                  facecolor=col, alpha=0.92,
                  edgecolor=PALETTE["INK"], lw=0.6))
    ax.text(x, 2.65, label, ha="center", va="center",
            color="white", fontsize=8.5, fontweight="bold")
    ax.text(x, 1.65, desc, ha="center", va="center",
            color=PALETTE["INK"], fontsize=7.5, style="italic")

# Candidate cell tilde C
ax.add_patch(FancyBboxPatch((6.5 - 0.85, 3.6), 1.7, 0.8,
              boxstyle="round,pad=0.03,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(6.5, 4.0, "C̃ₜ = tanh(W·[h,x])",
        ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

# Cell state line (top)
ax.plot([0.8, 13.2], [4.5, 4.5], color=PALETTE["ACCENT"], lw=2.5)
# multiplication node (forget)
ax.add_patch(Circle((3.0, 4.5), 0.18, facecolor="white",
                    edgecolor=PALETTE["INK"], lw=1))
ax.text(3.0, 4.5, "×", ha="center", va="center", fontsize=12, color=PALETTE["INK"])
# addition node (input)
ax.add_patch(Circle((6.5, 4.5), 0.18, facecolor="white",
                    edgecolor=PALETTE["INK"], lw=1))
ax.text(6.5, 4.5, "+", ha="center", va="center", fontsize=12, color=PALETTE["INK"])

# arrows from gates to cell state ops
ax.annotate("", xy=(3.0, 4.3), xytext=(3.0, 3.2),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.2))
ax.annotate("", xy=(6.5, 4.3), xytext=(6.5, 3.2),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1.2))

# Output: C_t and h_t
ax.add_patch(Circle((13.5, 4.5), 0.3, facecolor=PALETTE["ACCENT"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(13.5, 4.5, "Cₜ", ha="center", va="center", color="white",
        fontsize=9, fontweight="bold")

# h_t = o_t * tanh(C_t)
ax.add_patch(Circle((9.5, 4.5), 0.18, facecolor="white",
                    edgecolor=PALETTE["INK"], lw=1))
ax.text(9.5, 4.5, "tanh", ha="center", va="center", fontsize=7, color=PALETTE["INK"])
ax.add_patch(Circle((10.5, 4.0), 0.18, facecolor="white",
                    edgecolor=PALETTE["INK"], lw=1))
ax.text(10.5, 4.0, "×", ha="center", va="center", fontsize=12, color=PALETTE["INK"])
ax.add_patch(Circle((13.5, 3.0), 0.3, facecolor=PALETTE["PRIMARY"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(13.5, 3.0, "hₜ", ha="center", va="center", color="white",
        fontsize=9, fontweight="bold")

# arrows
ax.annotate("", xy=(10.4, 4.5), xytext=(8.0, 3.2),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["PRIMARY"], lw=1.0))
ax.annotate("", xy=(13.3, 3.0), xytext=(10.65, 3.95),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.0))

# Title and bottom
ax.text(0.5, 5.8, "Fig 6.2 | LSTM 三门 + Cell State Highway",
        ha="left", fontsize=12, fontweight="bold")
ax.text(7, 0.2,
        "Cell state Cₜ 在顶部一条 \"高速公路\"上传播，只被门控的乘加修改 → 缓解梯度消失",
        ha="center", fontsize=9.5, color=PALETTE["MUTED"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_6_2_lstm")
print("saved fig_6_2_lstm")
