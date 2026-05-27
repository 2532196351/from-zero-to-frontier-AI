"""Fig 11.4 — Stable Diffusion 三大模块：VAE / U-Net / Text Encoder."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 7.5); ax.axis("off")

# Text input
ax.text(0.5, 6.3, "prompt:", fontsize=10, color=PALETTE["MUTED"],
        style="italic", fontweight="bold")
ax.text(0.5, 5.9, "\"a cat on the moon\"", fontsize=10.5,
        color=PALETTE["INK"], style="italic")

# Text Encoder (CLIP)
ax.add_patch(FancyBboxPatch((3.0, 5.4), 2.5, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(4.25, 6.0, "Text Encoder", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")
ax.text(4.25, 5.6, "CLIP / T5", ha="center", va="center",
        color="white", fontsize=8, style="italic")

ax.annotate("", xy=(3.0, 5.9), xytext=(2.4, 5.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# Text embedding
ax.text(6.0, 5.9, "c (text\nembedding)",
        ha="center", va="center", fontsize=8.5,
        color=PALETTE["ACCENT"], fontweight="bold")

# Initial noise (latent)
ax.add_patch(FancyBboxPatch((0.5, 2.5), 1.6, 1.6,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE1"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.3, 3.3, "z_T", ha="center", va="center",
        color="white", fontsize=14, fontweight="bold")
ax.text(1.3, 2.85, "Noise\n[64×64×4]",
        ha="center", va="center",
        color="white", fontsize=8, family="monospace")

# U-Net (the diffusion core)
ax.add_patch(FancyBboxPatch((3.5, 2.0), 4.5, 2.5,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.8))
ax.text(5.75, 4.0, "U-Net (Denoising Network)",
        ha="center", va="center",
        color="white", fontsize=11.5, fontweight="bold")
ax.text(5.75, 3.3, "Latent-space Diffusion\n+ Cross-attention to text c",
        ha="center", va="center",
        color="white", fontsize=9, style="italic")
ax.text(5.75, 2.5, "迭代 50 步 (DDIM)",
        ha="center", va="center",
        color="white", fontsize=8.5, fontweight="bold")

ax.annotate("", xy=(3.5, 3.3), xytext=(2.1, 3.3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Text conditioning arrow
ax.annotate("", xy=(5.75, 4.5), xytext=(5.75, 5.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"], lw=1.5))
ax.text(6.5, 4.95, "cross-attn", fontsize=8.5,
        color=PALETTE["ACCENT"], style="italic", fontweight="bold")

# Denoised latent z_0
ax.add_patch(FancyBboxPatch((9.0, 2.5), 1.6, 1.6,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(9.8, 3.3, "z_0", ha="center", va="center",
        color="white", fontsize=14, fontweight="bold")
ax.text(9.8, 2.85, "[64×64×4]",
        ha="center", va="center",
        color="white", fontsize=8, family="monospace")
ax.annotate("", xy=(9.0, 3.3), xytext=(8.0, 3.3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# VAE Decoder
ax.add_patch(FancyBboxPatch((11.4, 2.5), 1.8, 1.6,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(12.3, 3.5, "VAE\nDecoder", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")
ax.text(12.3, 2.8, "8× upsample", ha="center", va="center",
        color="white", fontsize=8, style="italic")
ax.annotate("", xy=(11.4, 3.3), xytext=(10.6, 3.3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# final image
ax.text(13.5, 3.3, "[猫][月]", fontsize=22, ha="center", va="center")
ax.text(13.5, 2.3, "[512×512×3]", ha="center", fontsize=8,
        color=PALETTE["MUTED"], family="monospace")
ax.annotate("", xy=(13.5, 3.6), xytext=(13.2, 3.3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# bottom: training pipeline mentioned
ax.text(7, 0.7,
        "训练时另用 VAE Encoder 把训练图压到 latent；推理时只用 Decoder。\n"
        "在 64×64 latent 上做 diffusion 比在 512×512 像素上省 64× 算力。",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.8))

# Title
ax.text(0.4, 7.2, "Fig 11.4 | Stable Diffusion (Rombach 2022)：Latent Diffusion 三大模块",
        ha="left", va="bottom", fontsize=12, fontweight="bold")

plt.tight_layout()
save_pub(fig, "fig_11_4_stable_diffusion")
print("saved fig_11_4_stable_diffusion")
