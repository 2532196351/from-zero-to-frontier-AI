"""Fig 15.4 — SAE 字典学习：从 LLM 神经元提取单义特征 (Templeton 2024)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# LLM neuron activations (polysemantic - mixed)
ax.text(0.5, 6.5, "LLM 隐层激活 (多义、纠缠)", fontsize=10, fontweight="bold",
        color=PALETTE["INK"])
np.random.seed(11)
acts = np.random.rand(8, 12)
for i in range(8):
    for j in range(12):
        col = plt.cm.gray_r(acts[i, j])
        rect = Rectangle((0.5 + j * 0.3, 5.7 - i * 0.3), 0.27, 0.27,
                         facecolor=col, edgecolor=PALETTE["INK"], lw=0.2)
        ax.add_patch(rect)

# SAE box (encoder + decoder)
ax.add_patch(FancyBboxPatch((5.0, 3.5), 3.5, 3.0,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(6.75, 5.7, "Sparse Autoencoder", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")
ax.text(6.75, 5.0, "encoder → sparse z → decoder\n"
                   "loss = recon + λ·||z||₁",
        ha="center", va="center", color="white",
        fontsize=9, family="monospace")
ax.text(6.75, 4.0, "↑ 提取出可解释 features",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Sparse features output
ax.text(9.5, 6.5, "提取的可解释 Features (单义、稀疏)",
        fontsize=10, fontweight="bold", color=PALETTE["INK"])
features_examples = [
    ("Golden Gate Bridge", 0.92, PALETTE["WARN"]),
    ("Code error", 0.85, PALETTE["WAVE2"]),
    ("Sycophantic praise", 0.78, PALETTE["WAVE3"]),
    ("Person feeling sad", 0.71, PALETTE["WAVE1"]),
    ("Deception", 0.65, PALETTE["WARN"]),
    ("Mathematical proof", 0.62, PALETTE["PRIMARY"]),
    ("Programming Python", 0.58, PALETTE["WAVE2"]),
    ("...百万级 features", 0.0, PALETTE["MUTED"]),
]
for i, (name, p, col) in enumerate(features_examples):
    y = 5.7 - i * 0.45
    if p > 0:
        ax.add_patch(Rectangle((9.5, y), 0.5 + p * 1.0, 0.3,
                                facecolor=col, alpha=0.85,
                                edgecolor=PALETTE["INK"], lw=0.3))
    ax.text(11.0, y + 0.15, name, ha="left", va="center",
            fontsize=9, color=col if p > 0 else PALETTE["MUTED"],
            fontweight="bold" if p > 0 else "normal",
            style="italic" if p == 0 else "normal")

# Arrow: LLM → SAE → Features
ax.annotate("", xy=(5.0, 4.8), xytext=(4.3, 4.8),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.3))
ax.annotate("", xy=(9.5, 4.8), xytext=(8.5, 4.8),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.3))

# Bottom: causal intervention
ax.text(7, 2.0,
        "▎因果干预：人工设置某 feature 高激活 → 模型行为相应改变\n"
        "Templeton 2024: Claude 3 Sonnet 提取数千万 features，包括 \"deception\" / \"sycophancy\" 等",
        ha="center", fontsize=10, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

# Title
ax.text(0.4, 6.8, "Fig 15.4 | SAE：把多义神经元拆成单义可解释 features",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])

plt.tight_layout()
save_pub(fig, "fig_15_4_sae")
print("saved fig_15_4_sae")
