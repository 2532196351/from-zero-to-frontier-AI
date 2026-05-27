"""Fig 8.6 — Parameter-Efficient Fine-Tuning: LoRA / QLoRA / Adapter / Prefix-tuning 对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5))

def base_layer(ax, x, y, w, h, label, color=PALETTE["MUTED"], alpha=0.7):
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.05",
                        facecolor=color, edgecolor=PALETTE["INK"],
                        linewidth=0.4, alpha=alpha)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h/2, label, ha="center", va="center",
            fontsize=9, color="white" if alpha > 0.6 else PALETTE["INK"],
            fontweight="bold")

# (a) Full Fine-Tuning
ax = axes[0, 0]
ax.set_xlim(0, 8)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(a) Full Fine-Tuning (基线)",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

# all layers trainable
for i in range(5):
    base_layer(ax, 2, 0.4 + i * 0.85, 4, 0.7,
               f"Layer {i+1} (W: trainable)",
               color=PALETTE["WARN"], alpha=0.88)
ax.text(4, 4.6, "100% 参数更新 (7B 模型 = 7B 参数)",
        ha="center", va="center", fontsize=9,
        color=PALETTE["WARN"], fontweight="bold")

# (b) LoRA
ax = axes[0, 1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(b) LoRA: W' = W (frozen) + B·A (trainable, rank r)",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

# Frozen W + Low-rank update
for i in range(5):
    y = 0.4 + i * 0.85
    # frozen W
    base_layer(ax, 1, y, 3.2, 0.7, f"W{i+1} (frozen)",
               color=PALETTE["MUTED"], alpha=0.7)
    # plus sign
    ax.text(4.35, y + 0.35, "+", ha="center", va="center",
            fontsize=14, color=PALETTE["INK"], fontweight="bold")
    # B
    base_layer(ax, 4.7, y + 0.15, 1.0, 0.4, "B",
               color=PALETTE["PRIMARY"], alpha=0.9)
    # A
    base_layer(ax, 5.9, y + 0.15, 1.0, 0.4, "A",
               color=PALETTE["PRIMARY"], alpha=0.9)
    # output
    ax.text(7.5, y + 0.35, "→ Δ",
            ha="left", va="center", fontsize=9,
            color=PALETTE["ACCENT"], fontweight="bold")

ax.text(5, 4.6,
        "rank r=8: trainable ≈ 0.1% 总参数；可热插拔多 adapter",
        ha="center", va="center", fontsize=9,
        color=PALETTE["PRIMARY"], fontweight="bold")

# (c) QLoRA
ax = axes[1, 0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(c) QLoRA: LoRA + 4-bit 量化基模型",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

for i in range(5):
    y = 0.4 + i * 0.85
    base_layer(ax, 1, y, 3.2, 0.7, f"W{i+1} (4-bit 量化, frozen)",
               color="#5E89BB", alpha=0.85)
    ax.text(4.35, y + 0.35, "+", ha="center", va="center",
            fontsize=14, color=PALETTE["INK"], fontweight="bold")
    base_layer(ax, 4.7, y + 0.15, 1.0, 0.4, "B (16bit)",
               color=PALETTE["SUCCESS"], alpha=0.9)
    base_layer(ax, 5.9, y + 0.15, 1.0, 0.4, "A (16bit)",
               color=PALETTE["SUCCESS"], alpha=0.9)
    ax.text(7.5, y + 0.35, "→ Δ",
            ha="left", va="center", fontsize=9,
            color=PALETTE["SUCCESS"], fontweight="bold")

ax.text(5, 4.6,
        "65B 模型可在单卡 48GB GPU 上微调（NF4 量化 + double quantization）",
        ha="center", va="center", fontsize=9,
        color=PALETTE["SUCCESS"], fontweight="bold")

# (d) Adapter / Prefix-Tuning
ax = axes[1, 1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(d) Adapter / Prefix-Tuning",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

for i in range(5):
    y = 0.4 + i * 0.85
    base_layer(ax, 1, y, 3.2, 0.7, f"Layer {i+1} (frozen)",
               color=PALETTE["MUTED"], alpha=0.7)
    # adapter inserted
    base_layer(ax, 4.5, y + 0.15, 1.5, 0.4, "Adapter",
               color=PALETTE["ACCENT"], alpha=0.9)
    # prefix tokens
    if i == 0:
        base_layer(ax, 6.3, y + 0.15, 2.0, 0.4, "Prefix tokens (KV 注入)",
                   color=PALETTE["WAVE3"], alpha=0.9)

ax.text(5, 4.6,
        "Adapter: 在每层插小型瓶颈 MLP\nPrefix: 向 KV 注入可学习虚拟 tokens",
        ha="center", va="center", fontsize=9,
        color=PALETTE["INK"])

fig.suptitle("Fig 8.6 | 四种 PEFT 方法的『哪里加参数』对比",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_8_6_peft")
print("saved fig_8_6_peft")
