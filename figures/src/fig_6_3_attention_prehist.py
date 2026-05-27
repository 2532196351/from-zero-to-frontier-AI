"""Fig 6.3 — 注意力机制的史前史：从 RNN encoder-decoder 到 attention as alignment."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel (a): vanilla seq2seq (bottleneck)
ax = axes[0]
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(a) 朴素 Seq2Seq (2014): 单一 hidden state 瓶颈",
             fontsize=11, fontweight="bold")

src = ["I", "love", "AI", "now"]
tgt = ["我", "现在", "爱", "AI"]

# encoder RNNs
for i, w in enumerate(src):
    x = 0.7 + i * 1.0
    ax.add_patch(Circle((x, 4.0), 0.3, facecolor=PALETTE["WAVE2"],
                        edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(x, 4.0, "h", ha="center", va="center", color="white",
            fontsize=9, fontweight="bold")
    ax.text(x, 3.4, w, ha="center", fontsize=8.5, color=PALETTE["INK"])

# arrows between encoder
for i in range(3):
    ax.annotate("", xy=(0.7 + (i+1)*1.0 - 0.3, 4.0),
                xytext=(0.7 + i*1.0 + 0.3, 4.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.8))

# context vector (bottleneck)
ax.add_patch(FancyBboxPatch((4.8, 2.6), 1.0, 1.1,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WARN"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.8))
ax.text(5.3, 3.15, "context\nvector", ha="center", va="center",
        color="white", fontsize=8.5, fontweight="bold")
# arrows from encoder to context
for i in range(4):
    ax.annotate("", xy=(5.0, 3.3), xytext=(0.7 + i*1.0, 3.8),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.5, alpha=0.5))

# decoder
for i, w in enumerate(tgt):
    x = 7.0 + i * 1.0
    ax.add_patch(Circle((x, 2.0), 0.3, facecolor=PALETTE["ACCENT"],
                        edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(x, 2.0, "h", ha="center", va="center", color="white",
            fontsize=9, fontweight="bold")
    ax.text(x, 1.4, w, ha="center", fontsize=8.5, color=PALETTE["INK"])
ax.annotate("", xy=(7.0, 2.0), xytext=(5.7, 3.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.2))
for i in range(3):
    ax.annotate("", xy=(7.0 + (i+1)*1.0 - 0.3, 2.0),
                xytext=(7.0 + i*1.0 + 0.3, 2.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.8))

ax.text(5.3, 0.4,
        "瓶颈：长句子的所有信息压到一个固定大小 vector → 翻译质量随长度暴跌",
        ha="center", fontsize=8.5, color=PALETTE["WARN"],
        style="italic", fontweight="bold")

# Panel (b): with attention
ax = axes[1]
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(b) Attention (Bahdanau 2014): 每输出动态选择 alignment",
             fontsize=11, fontweight="bold")

# encoder
for i, w in enumerate(src):
    x = 0.7 + i * 1.0
    ax.add_patch(Circle((x, 4.5), 0.3, facecolor=PALETTE["WAVE2"],
                        edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(x, 4.5, "h", ha="center", va="center", color="white",
            fontsize=9, fontweight="bold")
    ax.text(x, 3.9, w, ha="center", fontsize=8.5, color=PALETTE["INK"])

# decoder
for i, w in enumerate(tgt):
    x = 7.0 + i * 1.0
    ax.add_patch(Circle((x, 1.5), 0.3, facecolor=PALETTE["ACCENT"],
                        edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(x, 1.5, "h", ha="center", va="center", color="white",
            fontsize=9, fontweight="bold")
    ax.text(x, 0.9, w, ha="center", fontsize=8.5, color=PALETTE["INK"])

# alignment heatmap: target word i attends to source word j
align = np.array([
    [0.85, 0.05, 0.05, 0.05],   # 我 ← I
    [0.05, 0.10, 0.05, 0.80],   # 现在 ← now
    [0.10, 0.80, 0.05, 0.05],   # 爱 ← love
    [0.05, 0.05, 0.85, 0.05],   # AI ← AI
])
for i in range(4):  # target
    for j in range(4):  # source
        alpha = align[i, j]
        if alpha > 0.15:
            ax.plot([0.7 + j, 7.0 + i], [4.3, 1.7],
                    color=PALETTE["PRIMARY"], alpha=alpha,
                    lw=2.0 * alpha + 0.5)

ax.text(5.5, 3.0, "动态加权 α(t,s)",
        ha="center", fontsize=10, color=PALETTE["PRIMARY"],
        fontweight="bold", style="italic")

fig.suptitle("Fig 6.3 | Attention 起源：从瓶颈到动态对齐 (2014)",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_6_3_attention_prehist")
print("saved fig_6_3_attention_prehist")
