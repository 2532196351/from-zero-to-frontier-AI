"""Fig 11.1 — CLIP 对比学习架构 + 零样本分类机制."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

# Panel a: training - dual encoder + contrastive
ax = axes[0]
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) Training: 双 encoder + 对比学习",
             fontsize=11, fontweight="bold")

# Image encoder
ax.add_patch(FancyBboxPatch((0.5, 4.5), 2.0, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.5, 5.3, "Image\nEncoder", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")
ax.text(1.5, 4.7, "(ViT)", ha="center", va="center",
        color="white", fontsize=8, style="italic")

# Text encoder
ax.add_patch(FancyBboxPatch((0.5, 1.5), 2.0, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.5, 2.3, "Text\nEncoder", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")
ax.text(1.5, 1.7, "(Transformer)", ha="center", va="center",
        color="white", fontsize=8, style="italic")

# Input image (left)
ax.text(0, 5.1, "[图]", ha="center", va="center", fontsize=24)
ax.text(0, 2.1, "[文本]", ha="center", va="center", fontsize=20)
ax.text(-0.7, 5.1, "image", fontsize=9, color=PALETTE["INK"], va="center")
ax.text(-1.6, 2.1, "'a photo of a cat'", fontsize=9,
        color=PALETTE["INK"], va="center")

# embeddings
ax.add_patch(Circle((4, 5.1), 0.35, facecolor=PALETTE["WAVE2"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(4, 5.1, "I", ha="center", va="center", color="white",
        fontsize=11, fontweight="bold")
ax.add_patch(Circle((4, 2.1), 0.35, facecolor=PALETTE["ACCENT"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(4, 2.1, "T", ha="center", va="center", color="white",
        fontsize=11, fontweight="bold")

ax.annotate("", xy=(3.7, 5.1), xytext=(2.5, 5.1),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.annotate("", xy=(3.7, 2.1), xytext=(2.5, 2.1),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# Cosine similarity matrix N×N (batch of pairs)
ax.text(7.5, 6.2, "Similarity matrix (batch)",
        ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["INK"])
N_b = 4
for i in range(N_b):
    for j in range(N_b):
        col = PALETTE["SUCCESS"] if i == j else PALETTE["MUTED"]
        alpha = 0.9 if i == j else 0.3
        rect = Rectangle((5.5 + j*0.6, 5.6 - i*0.6), 0.55, 0.55,
                         facecolor=col, alpha=alpha,
                         edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(rect)
        if i == j:
            ax.text(5.5 + j*0.6 + 0.27, 5.6 - i*0.6 + 0.27, "+",
                    ha="center", va="center", color="white",
                    fontsize=11, fontweight="bold")

ax.text(7.6, 2.8,
        "InfoNCE loss:\n对角线 (匹配对) → 拉近\n非对角 → 推远",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.6))

# Panel b: zero-shot inference
ax = axes[1]
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) Zero-shot 分类：把类别 label 当文本",
             fontsize=11, fontweight="bold")

# input image
ax.add_patch(Rectangle((0.5, 3.5), 2, 2, facecolor=PALETTE["WAVE2"], alpha=0.3,
                       edgecolor=PALETTE["INK"], lw=0.5))
ax.text(1.5, 4.5, "[猫]", ha="center", va="center", fontsize=32)
ax.text(1.5, 3.2, "test image", ha="center", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# encoder
ax.add_patch(FancyBboxPatch((3.5, 4.0), 1.5, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(4.25, 4.5, "Image Enc", ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")

# img embedding
ax.add_patch(Circle((6.5, 4.5), 0.3, facecolor=PALETTE["WAVE2"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(6.5, 4.5, "I", ha="center", va="center", color="white",
        fontsize=10, fontweight="bold")
ax.annotate("", xy=(6.2, 4.5), xytext=(5.0, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# class labels as text
labels = ["a photo of a cat", "a photo of a dog", "a photo of a bird"]
for i, lab in enumerate(labels):
    y = 2.5 - i * 0.7
    ax.text(0.4, y + 0.15, lab, fontsize=8.5,
            color=PALETTE["INK"], style="italic")
    ax.add_patch(Circle((6.5, y), 0.25, facecolor=PALETTE["ACCENT"],
                        alpha=0.85, edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(6.5, y, "T", ha="center", va="center", color="white",
            fontsize=9, fontweight="bold")

# similarities to image embedding
sims = [0.86, 0.21, 0.18]
for i, s in enumerate(sims):
    y = 2.5 - i * 0.7
    ax.plot([6.7, 8.5], [4.5, y], color=PALETTE["MUTED"],
            lw=0.5 + s*3, alpha=0.6)
    ax.text(8.6, y, f"sim = {s:.2f}", fontsize=9,
            color=PALETTE["INK"], va="center")

# Winner
ax.text(10, 4.5, "argmax\n→ \"cat\" ✓",
        ha="center", va="center", fontsize=10,
        color=PALETTE["SUCCESS"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

fig.suptitle("Fig 11.1 | CLIP (Radford 2021)：用对比学习把图文对齐到同一空间",
             fontsize=12, fontweight="bold", y=1.01)
fig.text(0.5, -0.02,
         "训练数据：4 亿图文对 (WIT)。零样本 ImageNet 准确率 76% — 不需要任何 ImageNet 训练。",
         ha="center", va="top", fontsize=10,
         color=PALETTE["INK"], style="italic")
plt.tight_layout()
save_pub(fig, "fig_11_1_clip")
print("saved fig_11_1_clip")
