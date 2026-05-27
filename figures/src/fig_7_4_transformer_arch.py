"""Fig 7.4 — 完整 Transformer encoder + decoder 架构 (Vaswani 2017 复刻)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(12, 9))

def block(ax, x, y, w, h, label, fill, tc="white", fs=9.5, bold=True):
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.06",
                        facecolor=fill, edgecolor=PALETTE["INK"],
                        linewidth=0.6, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h/2, label,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc)

def vline(ax, x, y1, y2, color=PALETTE["MUTED"], lw=0.9):
    ax.plot([x, x], [y1, y2], color=color, linewidth=lw, zorder=1)

def arrow(ax, x1, y1, x2, y2, color=PALETTE["INK"], style="-|>", lw=1.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle=style, mutation_scale=10,
                          color=color, linewidth=lw,
                          shrinkA=2, shrinkB=2)
    ax.add_patch(arr)

# Encoder stack (left column)
ex = 1.0; ew = 3.0
# Bottom: input embedding + pos enc
block(ax, ex, 0.4, ew, 0.6, "Input Embedding", PALETTE["WAVE2"])
block(ax, ex, 1.2, ew, 0.6, "+ Positional Encoding", PALETTE["MUTED"])

# encoder block (×N)
enc_blocks = [
    ("Multi-Head Self-Attention", PALETTE["PRIMARY"]),
    ("Add & Norm", "#9BB4D2"),
    ("Feed-Forward (FFN)", PALETTE["WAVE3"]),
    ("Add & Norm", "#9BB4D2"),
]
ey = 2.2
for lab, col in enc_blocks:
    block(ax, ex, ey, ew, 0.55, lab, col)
    ey += 0.7

# Encoder block wrapper label
wrapper_y = 2.05
wrapper_h = ey - 2.0
ax.add_patch(FancyBboxPatch((ex - 0.15, wrapper_y), ew + 0.3, wrapper_h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="none", edgecolor=PALETTE["WAVE2"],
            linewidth=1.6, linestyle=(0, (4, 3))))
ax.text(ex - 0.25, wrapper_y + wrapper_h/2, "Encoder × N",
        ha="right", va="center", fontsize=10,
        color=PALETTE["WAVE2"], fontweight="bold")

# Decoder stack (right column)
dx = 7.5; dw = 3.0
block(ax, dx, 0.4, dw, 0.6, "Output Embedding\n(shifted right)",
      PALETTE["WAVE2"], fs=8.5)
block(ax, dx, 1.2, dw, 0.6, "+ Positional Encoding", PALETTE["MUTED"])

dec_blocks = [
    ("Masked Multi-Head Self-Attn", PALETTE["WARN"]),
    ("Add & Norm", "#9BB4D2"),
    ("Cross-Attention (from Encoder)", PALETTE["ACCENT"]),
    ("Add & Norm", "#9BB4D2"),
    ("Feed-Forward (FFN)", PALETTE["WAVE3"]),
    ("Add & Norm", "#9BB4D2"),
]
dy = 2.2
for lab, col in dec_blocks:
    block(ax, dx, dy, dw, 0.55, lab, col)
    dy += 0.7

dec_wrapper_h = dy - 2.0
ax.add_patch(FancyBboxPatch((dx - 0.15, 2.05), dw + 0.3, dec_wrapper_h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="none", edgecolor=PALETTE["ACCENT"],
            linewidth=1.6, linestyle=(0, (4, 3))))
ax.text(dx + dw + 0.25, 2.05 + dec_wrapper_h/2, "Decoder × N",
        ha="left", va="center", fontsize=10,
        color=PALETTE["ACCENT"], fontweight="bold")

# Decoder top: Linear + Softmax
top_y = dy + 0.1
block(ax, dx, top_y, dw, 0.55, "Linear", PALETTE["PRIMARY"])
block(ax, dx, top_y + 0.7, dw, 0.55, "Softmax → output prob", PALETTE["SUCCESS"])

# Cross-attention arrow (encoder K,V → decoder cross-attn)
cross_y = 2.2 + 2*0.7 + 0.275  # 3rd dec block: cross-attn
enc_top_y = 2.2 + 3*0.7 + 0.55  # encoder top
arrow(ax, ex + ew + 0.0, enc_top_y - 0.2, dx, cross_y,
      color=PALETTE["ACCENT"], lw=1.2,
      style="-|>")
ax.text((ex + ew + dx)/2, (enc_top_y + cross_y)/2 + 0.35,
        "encoder\nK, V", ha="center", va="center",
        fontsize=8, color=PALETTE["ACCENT"], style="italic",
        fontweight="bold")

# Title + sub
ax.text(0.5, 8.6,
        "Fig 7.4 | Vaswani 2017 原始 Transformer：Encoder × N + Decoder × N",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 8.3,
        "三种当代变体：① Encoder-only (BERT) — 只保留左半边；"
        "② Decoder-only (GPT/Claude/LLaMA) — 只保留右半边、去掉 cross-attn；"
        "③ Encoder-Decoder (T5/BART) — 保留全图。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# Side notes
notes = [
    (5.6, 2.4, "残差连接\n+ LayerNorm\n每个子层都有"),
    (5.6, 5.0, "FFN = 2 层 MLP\n中间维度 4×d_model"),
    (5.6, 6.2, "训练并行 / 推理顺序\n是 Transformer 速度的核心"),
]
for x, y, txt in notes:
    ax.text(x, y, txt, ha="center", va="center",
            fontsize=8, color=PALETTE["MUTED"], style="italic",
            bbox=dict(boxstyle="round,pad=0.25",
                      facecolor=PALETTE["PAPER"],
                      edgecolor=PALETTE["MUTED"],
                      linewidth=0.5))

# Inputs/outputs labels
ax.text(ex + ew/2, 0.05, "Inputs (源语言)",
        ha="center", va="center", fontsize=9,
        color=PALETTE["INK"], style="italic")
ax.text(dx + dw/2, 0.05, "Outputs (目标语言, t < current)",
        ha="center", va="center", fontsize=9,
        color=PALETTE["INK"], style="italic")
ax.text(dx + dw/2, top_y + 1.55, "Output probability for next token",
        ha="center", va="center", fontsize=9,
        color=PALETTE["SUCCESS"], style="italic", fontweight="bold")

ax.set_xlim(0, 12)
ax.set_ylim(0, 9.0)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_7_4_transformer_arch")
print("saved fig_7_4_transformer_arch")
