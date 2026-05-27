"""Fig 11.5 — Sora 时空 patch + DiT 架构."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 7.5); ax.axis("off")

# Step 1: Video → spacetime patches
ax.text(0.4, 6.8, "Step 1: 视频切成 spacetime patches (4D)",
        fontsize=10.5, fontweight="bold", color=PALETTE["INK"])

# Mini cube to represent video (T frames, H×W)
for frame_idx in range(4):
    offset_x = 0.5 + frame_idx * 0.15
    offset_y = 5.5 - frame_idx * 0.15
    rect = Rectangle((offset_x, offset_y), 1.8, 1.0,
                     facecolor=PALETTE["WAVE2"], alpha=0.7,
                     edgecolor=PALETTE["INK"], lw=0.4)
    ax.add_patch(rect)
ax.text(1.4 + 0.225, 6.65, "T frames",
        ha="center", va="center", fontsize=8.5,
        color=PALETTE["INK"], style="italic")

# arrow to patches
ax.annotate("", xy=(4.5, 6.0), xytext=(3.0, 6.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.text(3.75, 6.4, "patch +\nflatten",
        ha="center", fontsize=8.5, color=PALETTE["INK"], style="italic")

# patches sequence
for i in range(12):
    x = 4.5 + i * 0.45
    rect = Rectangle((x, 5.6), 0.4, 0.6,
                     facecolor=PALETTE["PRIMARY"], alpha=0.85,
                     edgecolor=PALETTE["INK"], lw=0.3)
    ax.add_patch(rect)
ax.text(7.2, 6.5, "Sequence of (t, h, w) patches",
        ha="center", fontsize=9, color=PALETTE["PRIMARY"], fontweight="bold")
ax.text(10.5, 5.9, "... 数十万 patches",
        ha="left", va="center", fontsize=8.5, color=PALETTE["MUTED"], style="italic")

# Step 2: DiT (Diffusion Transformer)
ax.text(0.4, 4.7, "Step 2: 用 Transformer 做扩散 (Diffusion Transformer, DiT)",
        fontsize=10.5, fontweight="bold", color=PALETTE["INK"])

# DiT block
ax.add_patch(FancyBboxPatch((4.5, 2.5), 5.0, 1.8,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.8))
ax.text(7.0, 3.8, "DiT (Diffusion Transformer)", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")
ax.text(7.0, 3.2, "Self-attention 跨所有 spacetime patches\n"
                  "+ AdaLN-Zero 注入 timestep 和文本条件",
        ha="center", va="center",
        color="white", fontsize=8.5, style="italic")

# Input: noisy patches + condition
ax.add_patch(FancyBboxPatch((0.5, 2.5), 2.5, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE1"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(1.75, 3.0, "Noisy patches z_t\n+ text condition",
        ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")

ax.annotate("", xy=(4.5, 3.4), xytext=(3.0, 3.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Output: denoised
ax.add_patch(FancyBboxPatch((10.5, 2.5), 2.5, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(11.75, 3.0, "Predicted noise\n(or velocity, FM)",
        ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")
ax.annotate("", xy=(10.5, 3.4), xytext=(9.5, 3.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Step 3: Loop
ax.text(0.4, 1.6, "Step 3: 反复迭代 → 高分辨率视频",
        fontsize=10.5, fontweight="bold", color=PALETTE["INK"])

ax.add_patch(FancyBboxPatch((4.0, 0.4), 6.0, 0.9,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(7, 0.85, "采样 ~50 步 → 解码 → 1080p / 60s 视频",
        ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")

# Title
ax.text(0.4, 7.3, "Fig 11.5 | Sora 架构：Spacetime patches + DiT + Flow Matching",
        ha="left", va="bottom", fontsize=12, fontweight="bold")
ax.text(0.4, 7.0,
        "把 ViT 的 patch 思想推广到时空 4D，让视频生成走向 LLM 风格的 \"统一 token 表示\"。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_11_5_sora")
print("saved fig_11_5_sora")
