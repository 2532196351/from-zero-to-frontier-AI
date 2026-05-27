"""Fig 15.3 — 幻觉检测三种方法：自一致性 / 检索校验 / 不确定性估计."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

# Panel a: self-consistency
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) Self-Consistency\nSampling K 次取众数",
             fontsize=11, fontweight="bold", color=PALETTE["PRIMARY"])

ax.text(5, 5.5, "Q: 法国首都?", ha="center", fontsize=10,
        fontweight="bold", color=PALETTE["INK"])

answers = [("Paris", 0.85, PALETTE["SUCCESS"]),
           ("Paris", 0.82, PALETTE["SUCCESS"]),
           ("Paris", 0.78, PALETTE["SUCCESS"]),
           ("Paris", 0.81, PALETTE["SUCCESS"]),
           ("Marseille", 0.40, PALETTE["WARN"])]
for i, (ans, p, col) in enumerate(answers):
    y = 4.5 - i * 0.6
    ax.text(3, y, f"Sample {i+1}:", fontsize=9, color=PALETTE["MUTED"])
    ax.text(5, y, ans, fontsize=9.5, color=col, fontweight="bold")
    ax.text(7.5, y, f"prob={p:.2f}", fontsize=8.5, color=PALETTE["MUTED"])

ax.text(5, 0.8, "✓ 一致 (4/5 → Paris) → 高置信\n⚠ 不一致 → 标记为可能幻觉",
        ha="center", fontsize=9, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.6))

# Panel b: retrieval verification
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) Retrieval Verification\n用 RAG 校验生成内容",
             fontsize=11, fontweight="bold", color=PALETTE["ACCENT"])

ax.add_patch(FancyBboxPatch((0.5, 5), 9, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(5, 5.5, "LLM 输出: \"爱因斯坦 1925 年获诺贝尔奖\"",
        ha="center", va="center", color="white",
        fontsize=9.5, fontweight="bold")

ax.annotate("", xy=(5, 4.0), xytext=(5, 5.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.text(5, 4.5, "检索 + 校验", ha="center", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

ax.add_patch(FancyBboxPatch((0.5, 3.0), 9, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(5, 3.5, "Wikipedia: \"爱因斯坦 1921 年获诺贝尔奖\"",
        ha="center", va="center", color="white",
        fontsize=9.5, fontweight="bold")

ax.text(5, 1.7, "❌ 不一致 (1925 vs 1921)\n→ 触发幻觉警告 + 修正",
        ha="center", fontsize=10, color=PALETTE["WARN"],
        fontweight="bold", style="italic")

# Panel c: uncertainty
ax = axes[2]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(c) Uncertainty\n模型 confidence 估计",
             fontsize=11, fontweight="bold", color=PALETTE["WAVE3"])

# bar chart of top-k token probabilities
tokens = ["Paris", "Lyon", "Nice", "Rome", "London"]
probs = [0.85, 0.06, 0.04, 0.03, 0.02]
y_pos = np.arange(len(tokens))[::-1]
for y, t, p in zip(y_pos, tokens, probs):
    bar_h = 0.5
    ax.add_patch(FancyBboxPatch((2, y + 1.3), p * 6, bar_h,
                  boxstyle="square,pad=0", facecolor=PALETTE["PRIMARY"],
                  alpha=0.85, edgecolor=PALETTE["INK"], lw=0.3))
    ax.text(1.7, y + 1.55, t, ha="right", va="center", fontsize=9,
            color=PALETTE["INK"])
    ax.text(2 + p * 6 + 0.1, y + 1.55, f"{p:.2f}",
            ha="left", va="center", fontsize=8, color=PALETTE["INK"])

ax.text(5, 6.5, "Top-5 token 概率", ha="center", fontsize=10,
        fontweight="bold", color=PALETTE["INK"])
ax.text(5, 0.7,
        "Top-1 概率 ↑ → 高置信\n熵 ↑ → 不确定 → 可能幻觉",
        ha="center", fontsize=9, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.6))

fig.suptitle("Fig 15.3 | 幻觉检测三种主流方法：实际中常组合使用",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_15_3_hallucination")
print("saved fig_15_3_hallucination")
