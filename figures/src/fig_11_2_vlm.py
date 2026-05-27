"""Fig 11.2 — VLM 三代演进：双塔 → Q-Former → 直接视觉 token."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

def vlm_arch(ax, title, components, color):
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=color)
    for x, y, w, h, name, sub, col in components:
        bb = FancyBboxPatch((x, y), w, h,
                            boxstyle="round,pad=0.04,rounding_size=0.1",
                            facecolor=col, alpha=0.92,
                            edgecolor=PALETTE["INK"], lw=0.5)
        ax.add_patch(bb)
        ax.text(x + w/2, y + h - 0.3, name, ha="center", va="center",
                color="white", fontsize=9, fontweight="bold")
        if sub:
            ax.text(x + w/2, y + 0.25, sub, ha="center", va="center",
                    color="white", fontsize=7.5, style="italic")

# Gen 1: CLIP-style (dual tower) ~2021
vlm_arch(axes[0], "Gen 1 (2021): 双塔\nCLIP / ALIGN", [
    (1, 5.5, 3, 1.2, "Image Encoder", "ViT", PALETTE["WAVE2"]),
    (5, 5.5, 4, 1.2, "Text Encoder", "Transformer", PALETTE["ACCENT"]),
    (3, 3, 4, 1.0, "Joint Embedding Space", "对齐", PALETTE["PRIMARY"]),
], PALETTE["WAVE2"])
axes[0].annotate("", xy=(3.5, 4), xytext=(2.5, 5.5),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))
axes[0].annotate("", xy=(6.5, 4), xytext=(7, 5.5),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))
axes[0].text(5, 1.7, "适合: 图文检索 / 零样本分类\n不能: 生成、对话",
             ha="center", fontsize=8.5, color=PALETTE["MUTED"], style="italic")

# Gen 2: Q-Former / Frozen LLM ~2022-23
vlm_arch(axes[1], "Gen 2 (2022-23): Q-Former\nBLIP-2 / Flamingo", [
    (0.5, 5.7, 2.5, 1.2, "Frozen\nImage Enc", "ViT", PALETTE["WAVE2"]),
    (3.5, 5.7, 2.5, 1.2, "Q-Former", "可学习", PALETTE["WAVE3"]),
    (6.5, 5.7, 3.0, 1.2, "Frozen LLM", "T5/Vicuna", PALETTE["ACCENT"]),
    (3, 3, 4, 1.0, "Image tokens", "32-256 tokens", PALETTE["PRIMARY"]),
], PALETTE["WAVE3"])
axes[1].annotate("", xy=(3.5, 6.3), xytext=(3.0, 6.3),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
axes[1].annotate("", xy=(6.5, 6.3), xytext=(6.0, 6.3),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
axes[1].annotate("", xy=(5, 4), xytext=(5, 5.7),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.8))
axes[1].text(5, 1.7, "Q-Former 提取视觉概念压成 tokens\n注入冻结 LLM → 复用预训练能力",
             ha="center", fontsize=8.5, color=PALETTE["MUTED"], style="italic")

# Gen 3: Native multimodal ~2024+
vlm_arch(axes[2], "Gen 3 (2024+): 直接视觉 token\nGPT-4o / Gemini / Qwen-VL", [
    (0.5, 5.7, 2.5, 1.2, "Vision Enc", "ViT or patch直接", PALETTE["WAVE2"]),
    (3.5, 5.7, 2.5, 1.2, "Projector", "MLP", PALETTE["WAVE3"]),
    (6.5, 5.7, 3.0, 1.2, "Unified LLM", "共同训练", PALETTE["ACCENT"]),
    (2, 2.8, 6, 1.2, "Vision + Text tokens\n端到端 联合训练",
     "视觉与文本平等", PALETTE["PRIMARY"]),
], PALETTE["ACCENT"])
axes[2].annotate("", xy=(3.5, 6.3), xytext=(3.0, 6.3),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
axes[2].annotate("", xy=(6.5, 6.3), xytext=(6.0, 6.3),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
axes[2].text(5, 1.5, "适合: 任意图文生成 / 推理 / 多轮对话\n能力: 接近人类",
             ha="center", fontsize=8.5, color=PALETTE["MUTED"], style="italic")

fig.suptitle("Fig 11.2 | VLM 三代演进：从'图文对齐'到'视觉是 LLM 的一种 token'",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_11_2_vlm")
print("saved fig_11_2_vlm")
