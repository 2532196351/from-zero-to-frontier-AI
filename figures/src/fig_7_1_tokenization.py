"""Fig 7.1 — Tokenization 粒度演进：字符级 / 词级 / 子词 (BPE) 对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13, 6.2))

# Three rows: char-level, word-level, BPE
sentence_zh = "人工智能改变世界"
sentence_en = "Tokenization is fundamental"

rows = [
    dict(name="字符级 (Character-level)",
         tokens=list(sentence_zh) + ["▁"] + list(sentence_en.replace(" ", "▁")),
         desc="✓ 无 OOV  ✗ 序列长，语义稀薄",
         color=PALETTE["WAVE1"]),
    dict(name="词级 (Word-level)",
         tokens=["人工", "智能", "改变", "世界", "▁", "Tokenization", "is", "fundamental"],
         desc="✓ 语义密度高  ✗ 词表爆炸，OOV 严重",
         color=PALETTE["WAVE2"]),
    dict(name="子词 BPE (Byte-Pair Encoding)",
         tokens=["人工", "智能", "改变", "世", "界", "▁", "Token", "ization", "▁is", "▁fund", "amental"],
         desc="✓ 平衡：词表可控 + 无 OOV",
         color=PALETTE["PRIMARY"]),
]

y_positions = [4.8, 3.0, 1.2]
for (name, y) in zip(rows, y_positions):
    # row label on left
    ax.text(0.2, y + 0.0, name["name"],
            ha="left", va="center",
            fontsize=11, fontweight="bold", color=name["color"])
    ax.text(0.2, y - 0.55, name["desc"],
            ha="left", va="center",
            fontsize=8.5, color=PALETTE["INK"], style="italic")
    # token boxes
    x = 3.0
    for tok in name["tokens"]:
        w = max(0.4, 0.18 * len(tok) + 0.25)
        bb = FancyBboxPatch((x, y - 0.32), w, 0.64,
                            boxstyle="round,pad=0.02,rounding_size=0.06",
                            facecolor=name["color"], edgecolor=PALETTE["INK"],
                            linewidth=0.5, alpha=0.85)
        ax.add_patch(bb)
        ax.text(x + w/2, y, tok if tok != "▁" else "·",
                ha="center", va="center",
                fontsize=9.5, color="white", fontweight="bold")
        x += w + 0.08

# Title and explanation
ax.text(0.2, 5.8, "Fig 7.1 | Tokenization 三种粒度对同一句子的切分对比",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.2, 5.55,
        "原文："  + sentence_zh + "  /  " + sentence_en,
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

# Bottom takeaway box
takeaway = (
    "为什么子词 BPE 成为现代 LLM 标准？\n"
    "(1) 词表大小可控（典型 32k-200k）；(2) 无 OOV：罕见词被拆为可组合的子词单元；\n"
    "(3) 不同语言之间共享子词，利好多语言；(4) 数学/代码/URL 中的结构化片段保持完整性。"
)
ax.text(7.0, 0.15, takeaway,
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"],
                  linewidth=1))

ax.set_xlim(0, 14)
ax.set_ylim(-0.4, 6.1)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_7_1_tokenization")
print("saved fig_7_1_tokenization")
