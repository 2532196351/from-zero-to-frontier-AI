"""Fig 3.5 — 混合精度训练数据流：FP32 master + FP16/BF16 forward + loss scaling."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

def box(x, y, w, h, name, sub, col, txt="white"):
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=col, alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.7)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h - 0.28, name, ha="center", va="center",
            color=txt, fontsize=10, fontweight="bold")
    ax.text(x + w/2, y + 0.25, sub, ha="center", va="center",
            color=txt, fontsize=8, style="italic")

# Top: FP32 Master Weights
box(5.0, 5.5, 4.0, 1.0, "FP32 Master Weights", "完整精度，定期保存",
    PALETTE["PRIMARY"])

# Cast down to FP16/BF16
box(0.4, 3.5, 2.6, 1.0, "FP16/BF16 Weights", "推理用，节省 2× 显存",
    PALETTE["WAVE2"])

# Forward
box(3.4, 3.5, 2.6, 1.0, "Forward Pass", "FP16/BF16 GEMM → Tensor Core",
    PALETTE["WAVE3"])

# Loss with scaling
box(6.4, 3.5, 2.6, 1.0, "Loss × scale (S=1024)", "防 FP16 下溢",
    PALETTE["WARN"])

# Backward
box(9.4, 3.5, 2.6, 1.0, "Backward Pass", "Gradients FP16",
    PALETTE["WAVE3"])

# Unscale
box(11.0, 1.4, 2.6, 1.0, "Unscale (÷S)", "Grads ÷ 1024",
    PALETTE["WARN"])

# Update master
box(5.0, 0.3, 4.0, 1.0, "Apply Update (FP32)",
    "θ ← θ - lr · grad   (在 FP32 master 上更新)",
    PALETTE["ACCENT"])

# Arrows
ax.annotate("", xy=(1.7, 4.5), xytext=(5.5, 5.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.text(2.5, 5.0, "cast", fontsize=8.5, color=PALETTE["INK"], style="italic")

ax.annotate("", xy=(3.4, 4.0), xytext=(3.0, 4.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.annotate("", xy=(6.4, 4.0), xytext=(6.0, 4.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.annotate("", xy=(9.4, 4.0), xytext=(9.0, 4.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

ax.annotate("", xy=(12.3, 2.4), xytext=(12.3, 3.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.2))

ax.annotate("", xy=(8.5, 1.3), xytext=(11.5, 1.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.text(10.2, 1.3, "FP32 grads", fontsize=8, color=PALETTE["INK"], style="italic")

ax.annotate("", xy=(7.0, 5.4), xytext=(7.0, 1.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"], lw=1.5,
                            connectionstyle="arc3,rad=-0.4"))
ax.text(2.5, 2.3, "← 写回 master",
        fontsize=8.5, color=PALETTE["ACCENT"], style="italic", fontweight="bold")

# Title and benefit summary
ax.text(0.4, 6.6, "Fig 3.5 | 混合精度训练：FP32 master + FP16/BF16 算力 + Loss Scaling",
        ha="left", va="bottom", fontsize=12, fontweight="bold", color=PALETTE["INK"])

ax.text(7, 6.0,
        "节省 2× 显存  +  2-3× 速度  (Tensor Core 加速)  +  精度损失 < 0.1%",
        ha="center", va="center", fontsize=10,
        color=PALETTE["SUCCESS"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_3_5_mixed_precision")
print("saved fig_3_5_mixed_precision")
